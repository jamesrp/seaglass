"""The PPO critic's mixed target (`--value-lam`), the seat's own Health as auxiliary targets
(`--aux-own`), and an `--init` network that gains aux heads."""

from __future__ import annotations

import json

import numpy as np
import pytest
import torch

from seaglass_rl import checkpoint, features, train_lobby, train_search
from seaglass_rl.model import BattlegroundsMLP
from seaglass_rl.play import GameSpec, LobbyConfig, PlayOptions, play_games
from seaglass_rl.ppo import TURN_SCALE, build_batch, own_targets, ppo_update, value_targets
from seaglass_rl.probe import ProbeSpec
from seaglass_rl.transformer import EntityTransformer

SMALL_PROBE = ProbeSpec(lobbies=4, per_turn=8, min_boards=4)
SMALL = dict(d_model=32, layers=2, heads=2, ff=64, head_dim=32, card_embed_dim=8)
K = 4


def played(**opts):
    config = LobbyConfig(players=K, max_turns=6)
    spec = GameSpec(seed=3, controllers=["heuristic"] * K)
    return play_games(config, [spec], {}, PlayOptions(**opts), record=("heuristic",))[0].trajectories


def mlp(places: int = K, aux: int = 0) -> BattlegroundsMLP:
    torch.manual_seed(0)
    return BattlegroundsMLP(hidden_dim=32, card_embed_dim=4, seed=0, value_places=places, aux_heads=aux)


def one_hots(trajs, lam: float = 1.0, probs=None):
    out = []
    for tr in trajs:
        T = len(tr["actions"])
        p = np.full((T, K), 1.0 / K, np.float32) if probs is None else probs
        out.append(value_targets(p, tr["turn_end"], int(tr["place"]), lam))
    return out


def update(batch, **kw) -> dict[str, float]:
    torch.manual_seed(1)
    model = mlp(aux=kw.pop("aux", 0))
    opt = torch.optim.Adam(model.parameters(), lr=1e-3)
    return ppo_update(model, opt, batch, epochs=1, minibatch_size=64, target_kl=None, **kw)


# -- --value-lam ----------------------------------------------------------------------------------


def test_one_hot_place_targets_match_the_hard_loss() -> None:
    trajs = played()
    hard = update(build_batch(trajs, 1.0, 0.95))
    soft = update(build_batch(trajs, 1.0, 0.95, place_targets=one_hots(trajs)))
    assert hard["value_loss"] > 0
    assert abs(hard["value_loss"] - soft["value_loss"]) < 1e-5


def test_a_soft_target_changes_the_value_loss() -> None:
    trajs = played()
    rng = np.random.default_rng(0)
    probs = [rng.dirichlet(np.ones(K), size=len(t["actions"])).astype(np.float32) for t in trajs]
    targets = [value_targets(p, t["turn_end"], int(t["place"]), 0.5) for p, t in zip(probs, trajs)]
    hard = update(build_batch(trajs, 1.0, 0.95, place_targets=one_hots(trajs)))
    soft = update(build_batch(trajs, 1.0, 0.95, place_targets=targets))
    assert np.isfinite(soft["value_loss"]) and soft["value_loss"] > 0
    assert abs(soft["value_loss"] - hard["value_loss"]) > 1e-4


def test_unknown_places_have_no_loss() -> None:
    trajs = played()
    zeros = [np.zeros((len(t["actions"]), K), np.float32) for t in trajs]
    assert update(build_batch(trajs, 1.0, 0.95, place_targets=zeros))["value_loss"] == 0.0


def test_build_batch_carries_place_targets_by_row() -> None:
    trajs = played()
    rng = np.random.default_rng(1)
    targets = [rng.random((len(t["actions"]), K)).astype(np.float32) for t in trajs]
    batch = build_batch(trajs, 1.0, 0.95, place_targets=targets)
    assert batch["place_target"].dtype == torch.float32
    assert batch["place_target"].shape == (batch["actions"].shape[0], K)
    np.testing.assert_array_equal(batch["place_target"].numpy(), np.concatenate(targets))
    late = build_batch(trajs, 1.0, 0.95, first_turn=3, place_targets=targets)
    rows = [np.flatnonzero(t["player_vec"][:, 0] * TURN_SCALE >= 2.5) for t in trajs]
    assert 0 < late["actions"].shape[0] < batch["actions"].shape[0]
    np.testing.assert_array_equal(late["place_target"].numpy(), np.concatenate([x[r] for x, r in zip(targets, rows)]))
    assert "place_target" not in build_batch(trajs, 1.0, 0.95)


FAST = ["--players", "8", "--games", "2", "--workers", "0", "--threads", "1", "--eval-ladder", "heuristic",
        "--eval-games", "2", "--max-turns", "6", "--device", "cpu", "--minibatch", "256"]  # fmt: skip


def log(run) -> list[dict]:
    return [json.loads(line) for line in (run / "log.jsonl").read_text().splitlines()]


def test_train_lobby_smoke_with_value_lam(tmp_path) -> None:
    run = tmp_path / "run"
    train_lobby.main(["--run-dir", str(run), "--iterations", "2", "--value-lam", "0.9", *FAST])
    rows = log(run)
    assert len(rows) == 2 and all(np.isfinite(r["value_loss"]) and r["value_loss"] > 0 for r in rows)


@pytest.mark.parametrize(
    "flags",
    [
        ["--value-lam", "1.5"],
        ["--value-lam", "-0.1"],
        ["--value-lam", "0.9", "--value-head", "scalar"],
        ["--value-lam", "0.9", "--late-from", "3", "--early-net", "x.pt"],
    ],
)
def test_value_lam_refusals(tmp_path, flags) -> None:
    with pytest.raises(SystemExit):
        train_lobby.main(["--run-dir", str(tmp_path / "r"), "--iterations", "1", *FAST, *flags])


def test_value_lam_defaults() -> None:
    assert train_lobby.parse_args(["--run-dir", "x"]).value_lam == 1.0
    assert train_search.parse_args(["--run-dir", "x"]).value_lam == 0.9


# -- own_targets ----------------------------------------------------------------------------------


def traj(turns, health, armor=None, done=True, place=3):
    """A trajectory's arrays for `own_targets`: one decision per entry of `turns`."""
    pv = np.zeros((len(turns), features.PLAYER_DIM), np.float32)
    pv[:, 0] = np.asarray(turns, np.float32) / TURN_SCALE
    pv[:, 1] = np.asarray(health, np.float32) / 30.0
    if armor is not None:
        pv[:, 2] = np.asarray(armor, np.float32) / 10.0
    return {"player_vec": pv, "done": np.bool_(done), "place": np.int64(place)}


def test_own_targets_values_and_masks() -> None:
    # Turns 0 (hero), 1 (two decisions), 2, 3, 4; Health 30, 40 effective on turn 1 and 30 on turn 3.
    tr = traj([0, 1, 1, 2, 3, 4], [30, 40, 40, 40, 30, 15], place=5)
    y, m = own_targets(tr, (1, 2))
    assert y.shape == (6, 2) and y.dtype == np.float32 and m.dtype == np.bool_
    assert not m[0].any() and (y[0] == 0).all()
    assert (y[1] == y[2]).all() and (m[1] == m[2]).all()
    assert y[1, 1] == pytest.approx(0.75) and m[1, 1]  # 40 -> 30, two turns on
    assert y[1, 0] == pytest.approx(1.0)  # 40 -> 40
    assert y[4, 0] == pytest.approx(0.5) and m[4, 0]  # 30 -> 15
    # Knocked out (place 5): past its last turn the target is 0 and counts.
    assert m[5].all() and (y[5] == 0).all() and m[4, 1] and y[4, 1] == 0.0
    # Armor counts: 20 Health and 10 Armor on turn 1, 15 effective on turn 2.
    y, _ = own_targets(traj([1, 2], [20, 15], armor=[10, 0]), (1,))
    assert y[0, 0] == pytest.approx(0.5)


def test_own_targets_clip_a_gain_and_leave_the_unknown_masked() -> None:
    tr = traj([0, 1, 2, 3], [30, 20, 25, 30], place=1)
    y, m = own_targets(tr, (1, 2))
    assert y[1, 0] == 1.0 and y[1, 1] == 1.0
    # The winner has no decision past its last turn, and was not knocked out: masked.
    assert not m[2, 1] and not m[3, 0] and not m[3, 1] and (y[~m] == 0).all()
    # An unfinished trajectory too.
    assert not own_targets(traj([1, 2], [30, 30], done=False, place=5), (1,))[1][1, 0]


def test_own_targets_a_lobby_cut_off_at_last_turn_knocks_no_one_out() -> None:
    tr = traj([1, 2, 3], [30, 30, 30], place=3)
    assert own_targets(tr, (1,))[1][2, 0]
    assert not own_targets(tr, (1,), last_turn=3)[1][2, 0]
    assert own_targets(tr, (1,), last_turn=4)[1][2, 0]


def test_own_targets_edges() -> None:
    y, m = own_targets(traj([], []), (1, 3))
    assert y.shape == (0, 2) and m.shape == (0, 2)
    for bad in ((0,), (-1,), (1, 0)):
        with pytest.raises(ValueError):
            own_targets(traj([1], [30]), bad)


def test_own_targets_agree_with_a_played_game() -> None:
    for tr in played(pack=True):
        y, m = own_targets(tr, (1, 2), last_turn=6)
        assert ((y >= 0) & (y <= 1)).all() and (y[~m] == 0).all() and not m[0].any()


# -- build_batch with own horizons ----------------------------------------------------------------


def test_build_batch_appends_own_columns_to_the_probe_ones() -> None:
    trajs = played(aux_probe=SMALL_PROBE, pack=True)
    base = build_batch(trajs, 1.0, 0.95)
    assert base["aux_target"].shape[1] == 3
    both = build_batch(trajs, 1.0, 0.95, own_horizons=(1, 3), last_turn=6)
    assert both["aux_target"].shape == (base["aux_target"].shape[0], 5) and both["aux_mask"].shape[1] == 5
    assert both["aux_target"].dtype == torch.float32 and both["aux_mask"].dtype == torch.bool
    torch.testing.assert_close(both["aux_target"][:, :3], base["aux_target"])
    assert torch.equal(both["aux_mask"][:, :3], base["aux_mask"])
    own = [own_targets(t, (1, 3), 6) for t in trajs]
    np.testing.assert_array_equal(both["aux_target"][:, 3:].numpy(), np.concatenate([o[0] for o in own]))
    np.testing.assert_array_equal(both["aux_mask"][:, 3:].numpy(), np.concatenate([o[1] for o in own]))
    late = build_batch(trajs, 1.0, 0.95, first_turn=3, own_horizons=(1, 3), last_turn=6)
    keep = np.concatenate([t["player_vec"][:, 0] * TURN_SCALE >= 2.5 for t in trajs])
    assert torch.equal(late["aux_target"], both["aux_target"][torch.from_numpy(keep)])


def test_build_batch_own_columns_alone() -> None:
    trajs = played(pack=True)
    assert "aux_target" not in build_batch(trajs, 1.0, 0.95)
    batch = build_batch(trajs, 1.0, 0.95, own_horizons=(1, 3), last_turn=6)
    assert batch["aux_target"].shape == (batch["actions"].shape[0], 2) and batch["aux_mask"].shape[1] == 2
    assert update(batch, aux=2, aux_coef=0.1)["aux_loss"] > 0


# -- with_aux_heads -------------------------------------------------------------------------------


def make(arch: str, aux: int = 0):
    torch.manual_seed(0)
    if arch == "mlp":
        return BattlegroundsMLP(hidden_dim=32, card_embed_dim=4, seed=0, value_places=4, aux_heads=aux)
    return EntityTransformer(seed=0, value_places=4, aux_heads=aux, **SMALL)


def inputs(n: int = 5):
    tr = played()[0]
    return (
        torch.from_numpy(tr["player_vec"][:n]),
        torch.from_numpy(tr["slot_card_ids"][:n].astype(np.int64)),
        torch.from_numpy(tr["slot_num_feats"][:n].astype(np.float32)),
        torch.from_numpy(tr["action_mask"][:n]),
    )


@pytest.mark.parametrize("arch", ["mlp", "transformer"])
def test_with_aux_heads_keeps_the_network(arch: str) -> None:
    old = make(arch).eval()
    new = checkpoint.with_aux_heads(old, 5)
    assert type(new) is type(old) and new.config["aux_heads"] == 5 and old.config["aux_heads"] == 0
    x = inputs()
    with torch.no_grad():
        a = old(*x, return_value_logits=True)
        b = new(*x, return_value_logits=True)
        *_, aux = new(*x, return_aux=True)
    for u, v in zip(a, b):
        torch.testing.assert_close(u, v, rtol=0, atol=0)
    assert aux.shape == (5, 5)
    assert not new.training
    with pytest.raises(ValueError):
        checkpoint.with_aux_heads(new, 2)


# -- train_lobby, aux-own and --init --------------------------------------------------------------


def test_train_lobby_init_gains_heads(tmp_path) -> None:
    first = tmp_path / "first"
    train_lobby.main(["--run-dir", str(first), "--iterations", "1", *FAST])
    base, _ = checkpoint.load(first / "latest.pt")
    assert base.config["aux_heads"] == 0
    init = str(first / "latest.pt")

    both = tmp_path / "both"
    train_lobby.main(["--run-dir", str(both), "--iterations", "2", "--aux-coef", "0.1", "--aux-own", "1,3", "--init", init, *FAST])
    rows = log(both)
    assert len(rows) == 2 and all(r["aux_loss"] > 0 for r in rows)
    model, _ = checkpoint.load(both / "latest.pt")
    assert model.config["aux_heads"] == 5

    own = tmp_path / "own"
    train_lobby.main(["--run-dir", str(own), "--iterations", "2", "--aux-coef", "0.1", "--aux-horizons", "none",
                      "--aux-own", "1,3", "--init", init, *FAST])  # fmt: skip
    rows = log(own)
    assert len(rows) == 2 and all(r["aux_loss"] > 0 for r in rows)
    model, _ = checkpoint.load(own / "latest.pt")
    assert model.config["aux_heads"] == 2

    # A network with other heads is refused, as is a resume with other horizons.
    with pytest.raises(SystemExit):
        train_lobby.main(["--run-dir", str(tmp_path / "r2"), "--iterations", "1", "--aux-coef", "0.1",
                          "--aux-horizons", "0,1", "--init", str(both / "latest.pt"), *FAST])  # fmt: skip
    with pytest.raises(SystemExit):
        train_lobby.main(["--run-dir", str(tmp_path / "r3"), "--iterations", "1", "--aux-coef", "0.1",
                          "--aux-horizons", "none", "--aux-own", "1", "--resume", init, *FAST])  # fmt: skip


def test_aux_horizons_none_needs_own_targets(tmp_path) -> None:
    with pytest.raises(SystemExit):
        train_lobby.main(["--run-dir", str(tmp_path / "r"), "--iterations", "1", "--aux-coef", "0.1",
                          "--aux-horizons", "none", *FAST])  # fmt: skip
    args = train_lobby.parse_args(["--run-dir", "x", "--aux-coef", "0.1", "--aux-horizons", "none", "--aux-own", "1,3"])
    assert train_lobby.aux_horizons(args) == () and train_lobby.aux_own(args) == (1, 3)
    assert train_lobby.play_options(args, aux=True).aux_probe is None
    off = train_lobby.parse_args(["--run-dir", "x", "--aux-own", "1,3"])
    assert train_lobby.aux_horizons(off) == () and train_lobby.aux_own(off) == ()
