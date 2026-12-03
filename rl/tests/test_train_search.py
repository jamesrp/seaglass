"""The closed loop (`train_search.py`): the value targets, the share of decisions searched, the window
and the update, and a short run."""

from __future__ import annotations

import json

import numpy as np
import pytest
import torch

from seaglass_rl import checkpoint, explore, features, ladder, packing, train_search
from seaglass_rl.actions import ACTION_SPACE_SIZE
from seaglass_rl.play import GameSpec, LobbyConfig, PlayOptions, play_games
from seaglass_rl.search import SearchSpec
from seaglass_rl.train_search import Quota, Window, make_chunk, place_predictions, update, value_targets
from seaglass_rl.transformer import EntityTransformer

SMALL = dict(d_model=32, layers=2, heads=2, ff=64, head_dim=32, card_embed_dim=8)
SPEC = SearchSpec(top_m=4, sims=8, lines=False, gumbel_noise=True)


def _model(seed: int = 5, places: int = 8) -> EntityTransformer:
    torch.manual_seed(seed)
    m = EntityTransformer(seed=seed, kind_prior=True, value_places=places, **SMALL)
    m.eval()
    return m


def _play(share=None, pack: bool = False, spec=SPEC, seed: int = 4):
    config = LobbyConfig(players=4, max_turns=5)
    specs = [GameSpec(seed=seed, controllers=["learner", "heuristic", "learner", "random"])]
    extra = {} if share is None else {"search_share": share}
    options = PlayOptions(search=spec, search_controllers=("learner",), pack=pack, **extra)
    return play_games(config, specs, {"learner": _model()}, options, record=("learner",))[0]


def _searched(res) -> list[np.ndarray]:
    return [t["search_policy"].astype(np.float32).sum(axis=1) > 0.5 for t in res.trajectories]


# -- value_targets --------------------------------------------------------------------------------


def _probs(T: int, K: int = 4, seed: int = 0) -> np.ndarray:
    p = np.random.default_rng(seed).random((T, K)).astype(np.float32) + 0.1
    return p / p.sum(1, keepdims=True)


# Three segments: decisions 0-1, 2-3-4 and 5 (a last segment with no turn end).
ENDS = np.array([False, True, False, False, True, False])


def test_lam_1_is_the_final_place_on_every_row() -> None:
    t = value_targets(_probs(6), ENDS, place=3, lam=1.0)
    assert t.dtype == np.float32
    np.testing.assert_array_equal(t, np.tile(np.eye(4, dtype=np.float32)[2], (6, 1)))


def test_lam_0_is_the_next_segments_mean() -> None:
    p = _probs(6)
    t = value_targets(p, ENDS, place=2, lam=0.0)
    np.testing.assert_allclose(t[:2], np.tile(p[2:5].mean(0), (2, 1)), atol=1e-6)
    np.testing.assert_allclose(t[2:5], np.tile(p[5], (3, 1)), atol=1e-6)
    np.testing.assert_array_equal(t[5], np.eye(4, dtype=np.float32)[1])


def test_a_middle_lam_follows_the_recursion() -> None:
    p, lam = _probs(6, seed=3), 0.7
    m1, m2 = p[2:5].mean(0), p[5]
    g2 = np.eye(4, dtype=np.float32)[0]
    g1 = (1 - lam) * m2 + lam * g2
    g0 = (1 - lam) * m1 + lam * g1
    t = value_targets(p, ENDS, place=1, lam=lam)
    np.testing.assert_allclose(t, np.stack([g0, g0, g1, g1, g1, g2]), atol=1e-6)
    np.testing.assert_allclose(t.sum(1), 1.0, atol=1e-6)


def test_a_trajectory_ending_on_a_turn_end_has_no_extra_segment() -> None:
    p = _probs(4)
    t = value_targets(p, np.array([False, True, False, True]), place=4, lam=0.5)
    np.testing.assert_array_equal(t[2:], np.tile(np.eye(4, dtype=np.float32)[3], (2, 1)))
    np.testing.assert_allclose(t[0], 0.5 * p[2:].mean(0) + 0.5 * np.eye(4, dtype=np.float32)[3], atol=1e-6)
    np.testing.assert_array_equal(t[0], t[1])


def test_an_unknown_place_gives_zeros() -> None:
    t = value_targets(_probs(6), ENDS, place=0, lam=0.9)
    assert t.shape == (6, 4) and not t.any()


# -- search_share ---------------------------------------------------------------------------------


def test_search_share_draws_some_decisions_and_replays() -> None:
    full, half, again = _play(1.0), _play(0.5), _play(0.5)
    s_full, s_half, s_again = _searched(full), _searched(half), _searched(again)
    assert sum(int(s.sum()) for s in s_full) > 0
    for a, b in zip(s_half, s_again):
        assert np.array_equal(a, b)
    for x, y in zip(half.trajectories, again.trajectories):
        assert np.array_equal(x["actions"], y["actions"])
    n_half = sum(int(s.sum()) for s in s_half)
    assert 0 < n_half < sum(int(s.sum()) for s in s_full)


def test_search_share_0_searches_nothing_and_1_is_the_default() -> None:
    for s in _searched(_play(0.0)):
        assert not s.any()
    a, b = _play(1.0), _play(None)
    assert a.placements == b.placements
    for x, y in zip(a.trajectories, b.trajectories):
        assert np.array_equal(x["actions"], y["actions"])
        assert np.array_equal(x["search_policy"], y["search_policy"])


@pytest.mark.parametrize("share", [-0.1, 1.5])
def test_search_share_out_of_range_raises(share: float) -> None:
    with pytest.raises(ValueError, match="search_share"):
        _play(share)


# -- make_chunk and the window --------------------------------------------------------------------


@pytest.fixture(scope="module")
def played():
    res = _play(0.5, pack=True)
    model = _model()
    probs, metrics = place_predictions(model, res.trajectories, torch.device("cpu"), minibatch=7)
    return res, probs, metrics


def _dense(t: dict, rows: np.ndarray):
    feats = packing.unpack_rows(t["num_ptr"], t["num_idx"], t["num_val"], rows)
    mask = packing.unpack_mask(t["mask_bits"], rows)
    return t["slot_card_ids"][rows].astype(np.int64), mask, feats


def test_place_predictions_are_distributions_and_batch_independent(played) -> None:
    res, probs, metrics = played
    assert len(probs) == len(res.trajectories)
    for t, p in zip(res.trajectories, probs):
        assert p.shape == (len(t["actions"]), 8) and p.dtype == np.float32
        np.testing.assert_allclose(p.sum(1), 1.0, atol=1e-5)
    other, _ = place_predictions(_model(), res.trajectories, torch.device("cpu"), minibatch=100_000)
    for a, b in zip(probs, other):
        np.testing.assert_allclose(a, b, atol=1e-5)
    assert metrics["search_kl"] >= 0.0 and 0.0 <= metrics["search_agree"] <= 1.0


def test_make_chunk_and_sampled_rows_are_rows_of_the_data(played) -> None:
    res, probs, _ = played
    chunk = make_chunk(res.trajectories, probs, 0.9)
    n = sum(len(t["actions"]) for t in res.trajectories)
    assert len(chunk["actions"]) == n and chunk["value_target"].shape == (n, 8)
    assert chunk["value_target"].dtype == np.float16 and chunk["searched"].dtype == np.bool_
    assert chunk["searched"].sum() == len(chunk["policy"]) > 0
    assert (chunk["policy_row"][~chunk["searched"]] == -1).all()
    assert len(chunk["num_ptr"]) == n + 1

    # The originals, dense, keyed by their features.
    originals: dict[bytes, list[tuple[np.ndarray, bool]]] = {}
    for t in res.trajectories:
        rows = np.arange(len(t["actions"]))
        ids, mask, feats = _dense(t, rows)
        sp = t["search_policy"].astype(np.float32)
        for i in rows:
            key = ids[i].tobytes() + mask[i].tobytes() + feats[i].tobytes()
            searched = bool(sp[i].sum() > 0.5)
            originals.setdefault(key, []).append((sp[i] if searched else np.zeros(ACTION_SPACE_SIZE, np.float32), searched))

    window = Window(2)
    window.add(chunk)
    window.add(chunk)
    assert len(window) == 2 and window.rows == 2 * n
    b = window.sample(300, np.random.default_rng(0))
    assert b["player_vec"].dtype == torch.float32 and b["card_ids"].dtype == torch.int64
    assert b["num_feats"].dtype == torch.float32 and b["mask"].dtype == torch.bool
    assert b["target"].shape == (300, ACTION_SPACE_SIZE) and b["value_target"].shape == (300, 8)
    assert b["searched"].any() and not b["searched"].all()
    for i in range(300):
        key = b["card_ids"][i].numpy().tobytes() + b["mask"][i].numpy().tobytes() + b["num_feats"][i].numpy().tobytes()
        assert any(
            s == bool(b["searched"][i]) and np.array_equal(t, b["target"][i].numpy()) for t, s in originals[key]
        )


def test_the_window_drops_the_oldest_chunk(played) -> None:
    res, probs, _ = played
    window = Window(2)
    chunks = [make_chunk(res.trajectories[:1], probs[:1], lam) for lam in (0.1, 0.5, 0.9)]
    for c in chunks:
        window.add(c)
    assert len(window) == 2 and window.chunks[0] is chunks[1] and window.rows == 2 * len(chunks[0]["actions"])


# -- update ---------------------------------------------------------------------------------------


def test_update_lowers_the_policy_loss_and_leaves_the_model_in_eval(played) -> None:
    res, probs, _ = played
    window = Window(4)
    window.add(make_chunk(res.trajectories, probs, 0.9))
    model = _model()
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3, eps=1e-5)
    rng = np.random.default_rng(0)

    def measure() -> float:
        b = window.sample(256, np.random.default_rng(1))
        with torch.no_grad():
            logits, _ = model(b["player_vec"], b["card_ids"], b["num_feats"], b["mask"])
        s = b["searched"]
        target = b["target"][s]
        logp = torch.log_softmax(logits[s], dim=-1)
        return float(-torch.where(target > 0, target * logp, torch.zeros_like(target)).sum(-1).mean())

    before = measure()
    m = update(model, optimizer, window, steps=15, minibatch=64, vf_coef=0.5, policy_coef=1.0, rng=rng)
    assert measure() < before
    assert not model.training
    assert set(m) == {"policy_loss", "value_loss", "anchor_loss", "entropy", "kl"} and m["entropy"] > 0 and m["value_loss"] > 0


# -- the run --------------------------------------------------------------------------------------

def test_anchor_rows_are_the_unsearched_choices_of_the_hero_phase_and_the_end_of_turn_step(played) -> None:
    res, probs, _ = played
    chunk = make_chunk(res.trajectories, probs, 0.9)
    pv = chunk["player_vec"]
    legal = packing.unpack_mask(chunk["mask_bits"], np.arange(len(pv))).sum(axis=1)
    want = ((pv[:, 0] == 0) | (pv[:, features.PHASE_OFFSET] > 0.5)) & (legal >= 2)
    assert chunk["anchor"].dtype == np.bool_ and (chunk["anchor"] == want).all()
    assert chunk["anchor"].any() and not (chunk["anchor"] & chunk["searched"]).any()
    # A hero pick with a choice is one of them, and no shopping decision is.
    shopping = (pv[:, 0] > 0) & (pv[:, features.PHASE_OFFSET] < 0.5)
    assert not chunk["anchor"][shopping].any()
    window = Window(2)
    window.add(chunk)
    b = window.sample(256, np.random.default_rng(0))
    assert b["anchor"].dtype == torch.bool and b["actions"].dtype == torch.int64 and int(b["anchor"].sum()) > 0


def test_imitate_anchors_every_unsearched_choice(played) -> None:
    res, probs, _ = played
    chunk = make_chunk(res.trajectories, probs, 0.9, imitate=True)
    legal = packing.unpack_mask(chunk["mask_bits"], np.arange(len(chunk["actions"]))).sum(axis=1)
    assert (chunk["anchor"] == ((legal >= 2) & ~chunk["searched"])).all()
    plain = make_chunk(res.trajectories, probs, 0.9)
    assert chunk["anchor"].sum() > plain["anchor"].sum() and (chunk["anchor"] | ~plain["anchor"]).all()


def test_the_anchor_alone_raises_the_played_actions_and_is_off_at_0(played) -> None:
    res, probs, _ = played
    window = Window(2)
    window.add(make_chunk(res.trajectories, probs, 0.9))

    def run(coef: float) -> tuple[dict, float]:
        torch.manual_seed(0)
        model = _model()
        before = {k: v.clone() for k, v in model.state_dict().items()}
        opt = torch.optim.Adam(model.parameters(), lr=1e-3)
        stats = [
            update(model, opt, window, 4, 128, 0.0, 0.0, np.random.default_rng(1), anchor_coef=coef) for _ in range(6)
        ]
        moved = max(float((v - before[k]).abs().max()) for k, v in model.state_dict().items())
        return stats, moved

    stats, moved = run(1.0)
    assert moved > 0 and stats[-1]["anchor_loss"] < stats[0]["anchor_loss"]
    stats0, moved0 = run(0.0)
    assert moved0 == 0.0 and stats0[0]["anchor_loss"] == 0.0


FAST = [
    "--model", "transformer", "--d-model", "32", "--layers", "2", "--heads", "2", "--ff", "64", "--embed", "8",
    "--players", "8", "--games", "2", "--workers", "0", "--threads", "1", "--device", "cpu", "--max-turns", "6",
    "--minibatch", "256", "--warmup", "1", "--window", "2", "--snapshot-every", "2", "--eval-every", "3",
    "--eval-ladder", "heuristic", "--eval-games", "2", "--search-m", "4", "--search-sims", "8",
    "--search-share", "0.5", "--no-reposition", "--max-steps-per-turn", "20",
]  # fmt: skip


def test_train_search_runs_and_resumes(tmp_path) -> None:
    run = tmp_path / "run"
    train_search.main(["--run-dir", str(run), "--iterations", "3", *FAST])
    rows = [json.loads(line) for line in (run / "log.jsonl").read_text().splitlines()]
    assert [r["iter"] for r in rows] == [1, 2, 3]
    keys = {"steps", "searched", "learner_place", "turns", "play_s", "wait_s", "ingest_s", "update_s", "window_rows",
            "grad_steps", "policy_loss", "value_loss", "anchor_loss", "entropy", "kl", "search_kl", "search_agree"}  # fmt: skip
    for r in rows:
        assert keys <= set(r) and r["grad_steps"] > 0 and r["steps"] > 0
    assert sum(r["searched"] for r in rows) > 0 and "eval_vs_heuristic" in rows[2] and "eval_vs_heuristic" not in rows[0]
    assert rows[2]["window_rows"] == rows[1]["steps"] + rows[2]["steps"]
    model, ckpt = checkpoint.load(run / "latest.pt")
    assert ckpt["iteration"] == 3 and model.config["value_places"] == 8
    assert ladder.checkpoint_options(str(run / "latest.pt")).max_steps_per_turn == 20
    assert (run / "snapshots" / "iter_00002.pt").exists()

    train_search.main(["--run-dir", str(run), "--resume", str(run / "latest.pt"), "--iterations", "1", *FAST])
    rows = [json.loads(line) for line in (run / "log.jsonl").read_text().splitlines()]
    assert len(rows) == 4 and rows[3]["iter"] == 4


@pytest.mark.parametrize(
    "flags",
    [
        ["--duos"],
        ["--aux-coef", "0.1"],
        ["--search-share", "0"],
        ["--search-share", "1.5"],
        ["--window", "0"],
        ["--reuse", "0"],
        ["--warmup", "0"],
        ["--value-lam", "1.5"],
        ["--explore-cards", "0.1"],
        ["--shaping", "0.1"],
        ["--model", "mlp", "--value-head", "scalar"],
        ["--teach", "2"],
        ["--teach", "-1", "--teacher", "x.pt"],
        ["--explore-quota", "1.5"],
        ["--explore-quota", "-0.1"],
    ],
)
def test_train_search_refuses(tmp_path, flags) -> None:
    base = ["--run-dir", str(tmp_path / "r"), "--games", "1", "--workers", "0", "--device", "cpu", "--eval-ladder", "heuristic"]
    with pytest.raises(SystemExit):
        train_search.main([*base, *flags])


# -- the teacher and the quota --------------------------------------------------------------------


def _shop_traj(card: int, buys: int, offers: int) -> dict[str, np.ndarray]:
    """`offers` decisions with `card` in the first shop slot, bought at the first `buys` of them."""
    ids = np.zeros((offers, features.NUM_SLOTS), dtype=np.int64)
    ids[:, explore.SHOP_OFFSET] = card
    mask = np.zeros((offers, ACTION_SPACE_SIZE), dtype=np.bool_)
    mask[:, explore.BUY[0]] = True
    actions = np.zeros(offers, dtype=np.int64)
    actions[:buys] = explore.BUY[0]
    return {"actions": actions, "slot_card_ids": ids, "action_mask": mask}


def test_quota_keeps_the_eligible_cards_under_their_share() -> None:
    names = explore.card_names()
    high = next(i for i, (_, tier) in names.items() if tier >= 4)
    low = next(i for i, (_, tier) in names.items() if tier == 1)
    q = Quota(0.05, 4, window=2)
    assert set(q.under()) == set(np.flatnonzero(explore.eligible(4))) and low not in q.under()
    q.add([_shop_traj(high, 1, 10)])
    assert high not in q.under()  # 1 buy >= max(1, 0.5)
    assert high in Quota(0.5, 4, window=2).under()
    loose = Quota(0.5, 4, window=2)
    loose.add([_shop_traj(high, 1, 10)])
    assert high in loose.under()  # 1 < 5
    q.add([_shop_traj(low, 1, 10)])
    assert low not in q.under()
    assert high not in q.under()
    # The window is two iterations: the first one's buy is gone after the third.
    q.add([_shop_traj(high, 0, 10)])
    assert high in q.under()
    rep = q.report()
    assert [r["name"] for r in rep] == sorted(r["name"] for r in rep) and len(rep) == int(explore.eligible(4).sum())
    mine = next(r for r in rep if r["card"] == high)
    assert mine["offers"] == 10 and mine["buys"] == 0 and mine["under"] and mine["tier"] >= 4


def _rows(run) -> list[dict]:
    return [json.loads(line) for line in (run / "log.jsonl").read_text().splitlines()]


def test_train_search_with_a_teacher(tmp_path) -> None:
    first = tmp_path / "first"
    train_search.main(["--run-dir", str(first), "--iterations", "2", *FAST])
    run = tmp_path / "second"
    # A larger student than the teacher.
    flags = list(FAST)
    flags[flags.index("--d-model") + 1] = "48"
    flags[flags.index("--ff") + 1] = "96"
    flags[flags.index("--snapshot-every") + 1] = "1"
    train_search.main(
        ["--run-dir", str(run), "--iterations", "3", "--teacher", str(first / "latest.pt"), "--teach", "2", *flags]
    )
    rows = _rows(run)
    assert [bool(r.get("teaching")) for r in rows] == [True, True, False]
    assert not (run / "snapshots" / "iter_00001.pt").exists() and not (run / "snapshots" / "iter_00002.pt").exists()
    assert (run / "snapshots" / "iter_00003.pt").exists()
    model, ckpt = checkpoint.load(run / "latest.pt")
    assert ckpt["iteration"] == 3 and model.config["d_model"] == 48
    assert all(r["grad_steps"] > 0 for r in rows)


def test_train_search_with_an_explore_quota(tmp_path) -> None:
    run = tmp_path / "run"
    train_search.main(
        ["--run-dir", str(run), "--iterations", "3", "--explore-quota", "0.05", "--explore-tier", "1", *FAST]
    )
    rows = _rows(run)
    for r in rows:
        e = r["explore"]
        assert e["kept"] > 0 and e["offers"] >= e["buys"] >= 0
    entries = json.loads((run / "explore.json").read_text())
    assert len(entries) == int(explore.eligible(1).sum())
    assert {"card", "name", "tier", "offers", "buys", "under"} <= set(entries[0])
    assert [e["name"] for e in entries] == sorted(e["name"] for e in entries)
