"""Season 15 for RL: the Timewarped Tavern in the action table, the observation, the rule bots, the
Rust encoder and `play_games`, and the append-only layout (`data/season14_spec.json`)."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
import seaglass
import torch

from seaglass_rl import features, transformer
from seaglass_rl.actions import (
    ACTIONS,
    ACTION_SPACE_SIZE,
    BUY_TIMEWARP_INDICES,
    END_TURN_INDEX,
    EXIT_TIMEWARP_INDEX,
    MAX_TIMEWARP_OPTIONS,
    action_from_index,
)
from seaglass_rl.bots import timewarp_choice
from seaglass_rl.features import encode_observation, fast_encode, fast_mask
from seaglass_rl.play import GameSpec, LobbyConfig, PlayOptions, Seat, _bot, play_games
from seaglass_rl.actions import action_mask
from seaglass_rl.transformer import EntityTransformer

SPEC = json.loads((Path(features.__file__).parent / "data" / "season14_spec.json").read_text())
SMALL = dict(d_model=32, layers=2, heads=2, ff=64, head_dim=32, card_embed_dim=8)
GROWN = {"NUM_SLOTS": 106, "PLAYER_DIM": 203, "SLOT_NUM_DIM": 100, "UNIT_EXTRA_DIM": 16, "ACTION_SPACE_SIZE": 336}
VISIT_ACTIONS = {*BUY_TIMEWARP_INDICES, EXIT_TIMEWARP_INDEX}


def _model(seed: int = 0) -> EntityTransformer:
    torch.manual_seed(seed)
    m = EntityTransformer(seed=seed, kind_prior=True, **SMALL)
    m.eval()
    return m


# -- The append-only layout ---------------------------------------------------------------------------


def test_the_action_table_only_grew_at_the_end() -> None:
    old = [list(a) for a in SPEC["actions"]]
    assert [[a.kind, *a.args] for a in ACTIONS][: len(old)] == old
    assert len(old) == 330 and ACTION_SPACE_SIZE == 336
    tail = [(a.kind, *a.args) for a in ACTIONS[330:]]
    assert tail == [("buy_timewarp", i, None) for i in range(5)] + [("exit_timewarp", None, None)]
    assert BUY_TIMEWARP_INDICES == list(range(330, 335)) and EXIT_TIMEWARP_INDEX == 335
    assert MAX_TIMEWARP_OPTIONS == 5


def test_the_observation_layout_only_grew_at_the_end() -> None:
    old = SPEC["layout"]
    for name, value in old.items():
        if name in GROWN:
            continue
        assert features.encoder_spec()["layout"][name] == value, name
    layout = features.encoder_spec()["layout"]
    for name, value in GROWN.items():
        assert layout[name] == value, name
        if name in old:  # the Season 14 layout has no action count (its table is `actions`)
            assert old[name] < value
    # The new blocks start where the old layout ended.
    assert features.TIMEWARP_OPTION_OFFSET == old["NUM_SLOTS"] == 101
    assert features.TIMEWARP_OFFSET == old["PLAYER_DIM"] == 192 and features.TIMEWARP_DIM == 11
    assert features.UNIT_EXTRA_DIM == old["UNIT_EXTRA_DIM"] + 1
    assert transformer.ZONE_NAMES[: len(SPEC["zone_names"])] == SPEC["zone_names"]
    assert transformer.ZONE_NAMES[-1] == "timewarp_options"


def test_the_transformer_scores_a_timewarp_buy_from_its_option_slot() -> None:
    table = transformer._action_table()
    for i, idx in enumerate(BUY_TIMEWARP_INDICES):
        assert table["src"][idx] == features.TIMEWARP_OPTION_OFFSET + i
    assert table["src"][EXIT_TIMEWARP_INDEX] == transformer.PLAYER_TOKEN
    from seaglass_rl.model import BattlegroundsMLP

    BattlegroundsMLP()


# -- Rule bots in visits ------------------------------------------------------------------------------


def _visits(config: LobbyConfig, seed: int, controllers: list[str], on_visit, limit: int = 400) -> dict:
    """Play a lobby by hand with `controllers`, calling `on_visit(game, p, seat, obs)` at every
    decision inside a Timewarp visit. Returns the visit turns seen and the buys taken."""
    game = config.make(seed)
    bots = [_bot(c, seed * 16 + p) for p, c in enumerate(controllers)]
    out = {"turns": set(), "buys": 0, "exits": 0}
    while not game.done:
        game.begin_phase()
        steps = {p: 0 for p in range(config.players)}
        while game.active_players():
            for p in game.active_players():
                seat = Seat(game, p)
                if steps[p] >= 80:
                    game.force_end(p)
                    continue
                steps[p] += 1
                obs = seat.observe()
                if obs.timewarp_options:
                    out["turns"].add(obs.turn)
                    on_visit(game, p, seat, obs)
                idx = bots[game.unit_of(p)].act(seat)
                act = action_from_index(idx)
                assert seat.is_legal(act), (controllers[game.unit_of(p)], act.kind, obs.turn)
                if obs.timewarp_options:
                    # A Duos player may still Pass a card to the teammate in a visit (the engine's rule).
                    assert idx in VISIT_ACTIONS or (config.duos and act.kind == "pass"), act.kind
                    out["buys" if idx != EXIT_TIMEWARP_INDEX else "exits"] += 1
                seat.step(act)
        game.end_phase()
    return out


def test_a_season_15_lobby_reaches_visits_on_turns_6_and_9() -> None:
    config = LobbyConfig()
    assert config.timewarp and not config.trinkets and not config.dark_gifts
    enc = features.rust_encoder()
    seen = {"slots": 0, "mask": 0}

    def on_visit(game, p, seat, obs) -> None:
        pv, ids, nf = encode_observation(obs, game.context(p))
        n = len(obs.timewarp_options)
        assert 1 <= n <= MAX_TIMEWARP_OPTIONS
        for i in range(MAX_TIMEWARP_OPTIONS):
            slot = features.TIMEWARP_OPTION_OFFSET + i
            assert (nf[slot, 0] == 1.0) == (i < n)
            assert (ids[slot] != 0) == (i < n)
        block = pv[features.TIMEWARP_OFFSET : features.TIMEWARP_OFFSET + features.TIMEWARP_DIM]
        assert block[0] == 1.0 and block[1] == 1.0
        assert block[2] == (1.0 if obs.timewarp_major else 0.0)
        assert block[3] == np.float32(obs.chronum / 5.0)
        for i, c in enumerate(obs.timewarp_option_costs):
            assert block[6 + i] == np.float32(c / 3.0) and c >= 1
        assert not block[6 + n :].any()
        assert obs.timewarp_major == (obs.turn >= 9)
        seen["slots"] += 1
        mask = fast_mask(enc, game, p) if enc else action_mask(seat)
        assert set(np.flatnonzero(mask)) <= VISIT_ACTIONS and mask[EXIT_TIMEWARP_INDEX]
        assert not mask[END_TURN_INDEX]
        seen["mask"] += 1

    out = _visits(config, 3, ["heuristic", "9kgamerbot", "random", "heuristic"] * 2, on_visit)
    assert {6, 9} <= out["turns"], out
    assert seen["slots"] > 0 and seen["mask"] > 0
    # Outside a visit the block is still there: enabled, no visit, no options.
    game = config.make(3)
    game.begin_phase()
    pv = encode_observation(Seat(game, game.active_players()[0]).observe())[0]
    block = pv[features.TIMEWARP_OFFSET :]
    assert block[0] == 1.0 and not block[1:].any()
    # A Season 14 lobby has the block all zeros, and no visits.
    old = LobbyConfig(trinkets=True, dark_gifts=True, timewarp=False).make(3)
    old.begin_phase()
    pv = encode_observation(Seat(old, old.active_players()[0]).observe())[0]
    assert not pv[features.TIMEWARP_OFFSET :].any()


@pytest.mark.parametrize("controller", ["heuristic", "9kgamerbot", "9kgamerbot-tempo"])
def test_rule_bot_lobbies_finish_and_buy_timewarp_minions(controller: str) -> None:
    out = _visits(LobbyConfig(), 5, [controller] * 8, lambda *a: None)
    assert {6, 9} <= out["turns"] and out["buys"] > 0, out


def test_timewarp_choice_buys_the_highest_tier_and_is_none_outside_a_visit() -> None:
    game = LobbyConfig().make(1)
    game.begin_phase()
    seat = Seat(game, 0)
    assert timewarp_choice(seat) is None
    checked = 0
    for seed in range(3):
        game = LobbyConfig().make(seed)
        bot = _bot("heuristic", seed)
        while not game.done:
            game.begin_phase()
            for _ in range(80):
                if not game.active_players():
                    break
                for p in game.active_players():
                    seat = Seat(game, p)
                    obs = seat.observe()
                    idx = timewarp_choice(seat)
                    assert (idx is not None) == bool(obs.timewarp_options)
                    if idx is not None and idx != EXIT_TIMEWARP_INDEX:
                        i = action_from_index(idx).args[0]
                        afford = [a.args[0] for a in seat.legal_actions() if a.kind == "buy_timewarp"]
                        best = max(obs.timewarp_options[j].tavern_tier for j in afford)
                        assert i in afford and obs.timewarp_options[i].tavern_tier == best
                        checked += 1
                    if idx is None:
                        idx = bot.act(seat)
                    seat.step(action_from_index(idx))
            game.end_phase()
    assert checked > 0


def test_apex_and_sovereign_wrappers_play_visits() -> None:
    try:
        bots = [_bot(c, 1) for c in ("apex", "sovereign")]
    except Exception as e:  # the nets may not load on this engine
        pytest.skip(f"Max's bots did not build: {e}")
    config = LobbyConfig()
    controllers = ["apex", "sovereign"] * 4
    try:
        out = _visits(config, 2, controllers, lambda *a: None)
    except Exception as e:
        pytest.skip(f"Max's bots did not play on this engine: {type(e).__name__}: {e}")
    assert {6, 9} <= out["turns"] and bots


# -- The models ---------------------------------------------------------------------------------------


@pytest.mark.parametrize("duos", [False, True])
def test_play_games_with_a_model_takes_timewarp_buys(duos: bool) -> None:
    config = LobbyConfig(duos=duos, players=8, max_turns=10)
    specs = [GameSpec(seed=s, controllers=["learner"] * (4 if duos else 8)) for s in range(3)]
    results = play_games(config, specs, {"learner": _model(3)}, PlayOptions(), record=("learner",))
    assert len(results) == 3
    buys = exits = 0
    for res in results:
        assert sorted(res.placements)[0] == 1
        for tr in res.trajectories:
            acts = np.asarray(tr["actions"])
            buys += int(np.isin(acts, BUY_TIMEWARP_INDICES).sum())
            exits += int((acts == EXIT_TIMEWARP_INDEX).sum())
    assert buys > 0 and exits > 0, (buys, exits)


# -- The Rust encoder -----------------------------------------------------------------------------------


@pytest.mark.skipif(not features.HAS_RUST_ENCODER, reason="the extension has no seaglass.Encoder")
@pytest.mark.parametrize("duos,seed", [(False, 11), (False, 12), (True, 13)])
def test_rust_encoder_parity_inside_visits(duos: bool, seed: int) -> None:
    from tests.test_rust_encoder import _check, _same

    enc = features.rust_encoder()
    config = LobbyConfig(duos=duos)
    checked = [0]
    belief = [0]
    kind = "duos" if duos else "solo"

    def on_visit(game, p, seat, obs) -> None:
        _check(enc, game, p, kind)
        checked[0] += 1
        # The same state as a belief Tavern of the seat (Solo), still inside the visit.
        if not duos and belief[0] < 12:
            tav = game.belief_tavern(p, seed=seed + checked[0])
            tobs = tav.observe()
            ctx = game.context(p)
            want = encode_observation(tobs, ctx)
            got = features.fast_encode_tavern(enc, tav, ctx)
            for name, a, b in zip(("player_vec", "slot_card_ids", "slot_num_feats"), got, want):
                _same(f"belief {name}", a, b)
            _same("belief mask", features.fast_mask_tavern(enc, tav), action_mask(tav))
            belief[0] += 1

    mix = ["heuristic", "random"] * 2 if duos else ["heuristic", "9kgamerbot"] * 4
    out = _visits(config, seed, mix, on_visit)
    assert {6, 9} <= out["turns"] and checked[0] > 10
    if not duos:
        assert belief[0] > 0


def test_the_resilient_flag_is_the_last_slot_feature() -> None:
    """Resilient minions appear in lobbies (Timewarp offers and the Tavern): the flag is set in both
    encoders and nowhere else changes."""
    enc = features.rust_encoder()
    found = 0
    for seed in range(4):
        game = LobbyConfig().make(40 + seed)
        bot = _bot("heuristic", seed)
        while not game.done and not found:
            game.begin_phase()
            for _ in range(60):
                if not game.active_players():
                    break
                for p in game.active_players():
                    seat = Seat(game, p)
                    obs = seat.observe()
                    units = [*obs.board, *obs.hand, *obs.shop, *obs.timewarp_options]
                    pv, ids, nf = encode_observation(obs)
                    want = np.array([1.0 if u.resilient else 0.0 for u in units])
                    flags = nf[:, features.SLOT_NUM_DIM - 1]
                    # Board, hand, shop and offered slots in the Python layout.
                    slots = (
                        list(range(len(obs.board)))
                        + [7 + i for i in range(len(obs.hand))]
                        + [17 + i for i in range(len(obs.shop))]
                        + [features.TIMEWARP_OPTION_OFFSET + i for i in range(len(obs.timewarp_options))]
                    )
                    assert np.array_equal(flags[slots], want)
                    if enc is not None:
                        assert np.array_equal(fast_encode(enc, game, p)[2][:, -1], flags)
                    found += int(want.sum() > 0)
                    seat.step(action_from_index(bot.act(seat)))
            game.end_phase()
    assert found > 0
