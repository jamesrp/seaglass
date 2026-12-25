"""The counters Patch 37.2 added (`late_counters`): in both observations and both encoders, the last
block of the player vector; and loading a network saved before they were inputs (`checkpoint.load`)."""

from __future__ import annotations

import numpy as np
import pytest
import seaglass
import torch

from seaglass_rl import checkpoint, explore, features
from seaglass_rl.features import NUM_SLOTS, PLAYER_DIM, SLOT_NUM_DIM, encode_observation, fast_encode, symlog
from seaglass_rl.judge import judge_from
from seaglass_rl.model import BattlegroundsMLP, Judge
from seaglass_rl.play import LobbyConfig
from seaglass_rl.transformer import EntityTransformer

SMALL = dict(d_model=32, layers=1, heads=2, ff=32, head_dim=16, card_embed_dim=8)
OLD_DIM = 203
BLOCK = slice(features.LATE_COUNTERS_OFFSET, features.LATE_COUNTERS_OFFSET + features.LATE_COUNTERS_DIM)

# A different value for each, one of them negative (the log scale keeps the sign).
VALUES = {
    "beast_bonus_atk": 2,
    "beast_bonus_hp": 3,
    "tavern_t3_below_atk": -4,
    "tavern_t3_below_hp": 5,
    "hero_damage_taken": 17,
    "tavern_spells_cast_this_turn": 6,
    "minions_bought_this_turn": 7,
    "next_battlecry_discounts": 8,
    "bonus_chronum": 9,
}


def test_the_late_counters_are_the_last_block_of_the_player_vector() -> None:
    assert seaglass.late_counter_names() == features.LATE_COUNTER_NAMES == list(VALUES)
    assert features.LATE_COUNTERS_OFFSET == OLD_DIM and features.LATE_COUNTERS_DIM == 9
    assert PLAYER_DIM == OLD_DIM + 9
    assert not set(VALUES) & set(seaglass.player_counter_names())


def test_both_encoders_see_the_late_counters() -> None:
    game = LobbyConfig(players=2).make(5)
    game.begin_phase()
    game.end_phase()
    game.begin_phase()
    text = game.belief_tavern(0, 0).save_state()
    # A counter at 0 is left out of the saved state.
    assert "\nauras:\n" in text and not any(f"  {name}:" in text for name in VALUES)
    lines = "".join(f"  {name}: {v}\n" for name, v in VALUES.items())
    tavern = seaglass.TavernGame.from_state(text.replace("\nauras:\n", "\nauras:\n" + lines), seed=0, catalog="full")
    obs = tavern.observe()
    assert obs.late_counters == list(VALUES.values())

    want = np.array([symlog(v) for v in VALUES.values()], dtype=np.float32)
    before = encode_observation(game.observe(0))[0]
    assert not before[BLOCK].any()
    pv = encode_observation(obs)[0]
    assert np.array_equal(pv[BLOCK], want)

    enc = features.rust_encoder()
    if enc is None:
        pytest.skip("the extension has no seaglass.Encoder")
    got = features.fast_encode_tavern(enc, tavern, None, False)
    for a, b in zip(got, encode_observation(obs)):
        assert np.array_equal(a, b)
    # And in a lobby seat that was given the Tavern's counters.
    game.set_warband(0, tavern)
    assert game.observe(0).late_counters == list(VALUES.values())
    got = fast_encode(enc, game, 0, False, True)
    for a, b in zip(got, encode_observation(game.observe(0), game.context(0))):
        assert np.array_equal(a, b)
    assert np.array_equal(got[0][BLOCK], want)


def test_duos_observations_have_the_late_counters() -> None:
    game = LobbyConfig(duos=True).make(2)
    game.begin_phase()
    assert game.observe(game.active_players()[0]).late_counters == [0] * 9


def _batch(rows: int = 4) -> tuple[torch.Tensor, ...]:
    g = torch.Generator().manual_seed(1)
    pv = torch.randn(rows, PLAYER_DIM, generator=g)
    ids = torch.randint(1, 50, (rows, NUM_SLOTS), generator=g)
    num = torch.randn(rows, NUM_SLOTS, SLOT_NUM_DIM, generator=g)
    return pv, ids, num


def _step(model: torch.nn.Module, optimizer: torch.optim.Optimizer) -> None:
    logits, value = model(*_batch())[:2]
    optimizer.zero_grad()
    (value.sum() + torch.log_softmax(logits, -1)[:, 0].sum()).backward()
    optimizer.step()


def _adam(model: torch.nn.Module, explored: bool) -> torch.optim.Optimizer:
    """As the trainers make it: `train_lobby.py` with `--explore-cards` (two groups), else one."""
    if explored:
        return torch.optim.Adam(explore.param_groups(model, 1e-3, 1e-2), eps=1e-5)
    return torch.optim.Adam(model.parameters(), lr=1e-3, eps=1e-5)


def _old_checkpoint(path, model: EntityTransformer, optimizer: torch.optim.Optimizer, judge: Judge) -> dict:
    """`model` cut to the layout before the late counters and saved to `path`."""
    state = {k: v.detach().clone() for k, v in judge.state_dict().items()}
    checkpoint.save(path, model, optimizer, iteration=3, extra={"judge": {"config": dict(judge.config), "state": state}})
    ckpt = torch.load(path, weights_only=False)
    ckpt["feature_spec"]["player_dim"] = OLD_DIM
    for weights in (ckpt["model_state"], ckpt["extra"]["judge"]["state"]):
        for key in [k for k in weights if k.endswith("player_in.weight")]:
            weights[key] = weights[key][:, :OLD_DIM].clone()
    cut = 0
    for moments in ckpt["optimizer_state"]["state"].values():
        for key in ("exp_avg", "exp_avg_sq"):
            if moments[key].ndim == 2 and moments[key].shape[1] == PLAYER_DIM:
                moments[key] = moments[key][:, :OLD_DIM].clone()
                cut += 1
    assert cut == 2
    torch.save(ckpt, path)
    return ckpt


@pytest.mark.parametrize("bonus, explored", [(False, False), (True, True), (True, False)])
def test_a_network_saved_without_the_late_counters_loads_and_scores_as_before(
    tmp_path, bonus: bool, explored: bool
) -> None:
    torch.manual_seed(0)
    model = EntityTransformer(seed=0, kind_prior=True, value_places=8, **SMALL)
    if bonus:
        model = explore.with_card_bonus(model)
    optimizer = _adam(model, explored)
    _step(model, optimizer)
    judge = judge_from(model)
    judge.far = judge_from(model, seed=1)
    path = tmp_path / "old.pt"
    old = _old_checkpoint(path, model, optimizer, judge)

    loaded, ckpt = checkpoint.load(path)
    assert ckpt["feature_spec"] == checkpoint.FEATURE_SPEC and ckpt["iteration"] == 3
    got, want = loaded.state_dict(), model.state_dict()
    for key, w in want.items():
        if key == "player_in.weight":
            assert torch.equal(got[key][:, :OLD_DIM], w[:, :OLD_DIM]) and not got[key][:, OLD_DIM:].any()
        else:
            assert torch.equal(got[key], w), key
    judge_keys = [k for k in old["extra"]["judge"]["state"] if k.endswith("player_in.weight")]
    assert sorted(judge_keys) == ["far.net.player_in.weight", "net.player_in.weight"]
    for key in judge_keys:
        w = loaded.judge.state_dict()[key]
        assert torch.equal(w[:, :OLD_DIM], old["extra"]["judge"]["state"][key][:, :OLD_DIM])
        assert not w[:, OLD_DIM:].any()

    # The new inputs change nothing.
    pv, ids, num = _batch()
    zeroed = pv.clone()
    zeroed[:, OLD_DIM:] = 0.0
    assert pv[:, OLD_DIM:].all()
    loaded.eval()
    with torch.no_grad():
        for net in (loaded, loaded.judge.net, loaded.judge.far.net):
            for a, b in zip(net(pv, ids, num)[:2], net(zeroed, ids, num)[:2]):
                assert torch.equal(a, b)

    # The optimizer goes on: its moments are padded with zeros and a step works.
    fresh = _adam(loaded, explored)
    fresh.load_state_dict(ckpt["optimizer_state"])
    moments = fresh.state[loaded.player_in.weight]
    for key in ("exp_avg", "exp_avg_sq"):
        assert torch.equal(moments[key][:, :OLD_DIM], optimizer.state[model.player_in.weight][key][:, :OLD_DIM])
        assert not moments[key][:, OLD_DIM:].any()
    for p, q in zip(loaded.parameters(), model.parameters()):
        if p in fresh.state:
            assert fresh.state[p]["exp_avg"].shape == p.shape
            if p is not loaded.player_in.weight:
                assert torch.equal(fresh.state[p]["exp_avg"], optimizer.state[q]["exp_avg"])
    loaded.train()
    _step(loaded, fresh)
    assert loaded.player_in.weight[:, OLD_DIM:].any()  # and the new inputs are trained


def test_other_layouts_are_still_refused(tmp_path) -> None:
    model = EntityTransformer(seed=0, **SMALL)
    path = tmp_path / "m.pt"
    checkpoint.save(path, model)
    good = torch.load(path, weights_only=False)
    for change in ({"player_dim": 200}, {"player_dim": OLD_DIM, "num_slots": NUM_SLOTS - 1}):
        ckpt = {**good, "feature_spec": {**good["feature_spec"], **change}}
        torch.save(ckpt, path)
        with pytest.raises(ValueError, match="other features"):
            checkpoint.load(path)
    # Only a transformer is widened.
    checkpoint.save(path, BattlegroundsMLP(hidden_dim=32, card_embed_dim=4, seed=0))
    ckpt = torch.load(path, weights_only=False)
    ckpt["feature_spec"]["player_dim"] = OLD_DIM
    torch.save(ckpt, path)
    with pytest.raises(ValueError, match="other features"):
        checkpoint.load(path)
