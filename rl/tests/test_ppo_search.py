"""PPO with the search's target (`train_lobby --search-share`): the batch's `search_policy` and `searched`,
the update's surrogate left to the rows the policy played and the cross-entropy to the search's policy on
the others, the play options, the refusals and a short run."""

from __future__ import annotations

import json

import numpy as np
import pytest
import torch

from seaglass_rl import train_lobby
from seaglass_rl.actions import ACTION_SPACE_SIZE
from seaglass_rl.model import BattlegroundsMLP
from seaglass_rl.play import LEARNER, GameSpec, LobbyConfig, PlayOptions, play_games
from seaglass_rl.ppo import build_batch, ppo_update

K = 4
FAST = ["--players", "8", "--games", "2", "--workers", "0", "--threads", "1", "--eval-ladder", "heuristic",
        "--eval-games", "2", "--max-turns", "6", "--device", "cpu", "--minibatch", "256"]
SEARCH = ["--search-share", "0.5", "--search-m", "4", "--search-sims", "4"]


def played() -> list[dict]:
    config = LobbyConfig(players=K, max_turns=6)
    spec = GameSpec(seed=3, controllers=["heuristic"] * K)
    return play_games(config, [spec], {}, PlayOptions(), record=("heuristic",))[0].trajectories


def with_search(trajs: list[dict], every: int | None = None) -> list[dict]:
    """The trajectories with a `search_policy`: all zeros, but at one row in `every` (the first
    if None), a target of 0.7 on the first legal action and 0.3 on the last (1.0 if there is one)."""
    out = []
    for tr in trajs:
        T = len(tr["actions"])
        sp = np.zeros((T, ACTION_SPACE_SIZE), np.float16)
        for t in range(T) if every else [0]:
            if every and t % every:
                continue
            legal = np.flatnonzero(tr["action_mask"][t])
            if len(legal) == 1:
                sp[t, legal[0]] = 1.0
            else:
                sp[t, legal[0]], sp[t, legal[-1]] = 0.7, 0.3
        out.append({**tr, "search_policy": sp})
    return out


def mlp() -> BattlegroundsMLP:
    torch.manual_seed(0)
    return BattlegroundsMLP(hidden_dim=32, card_embed_dim=4, seed=0, value_places=K)


# -- build_batch ----------------------------------------------------------------------------------


def test_build_batch_carries_the_search_policy_by_row() -> None:
    trajs = with_search(played())
    batch = build_batch(trajs, 1.0, 0.95)
    n = batch["actions"].shape[0]
    assert batch["search_policy"].shape == (n, ACTION_SPACE_SIZE) and batch["search_policy"].dtype == torch.float16
    assert batch["searched"].dtype == torch.bool and batch["searched"].shape == (n,)
    first = np.cumsum([0] + [len(t["actions"]) for t in trajs[:-1]])
    assert np.flatnonzero(batch["searched"].numpy()).tolist() == first.tolist()
    np.testing.assert_array_equal(batch["search_policy"].numpy(), np.concatenate([t["search_policy"] for t in trajs]))


def test_build_batch_first_turn_keeps_the_same_rows() -> None:
    trajs = with_search(played(), every=3)
    full = build_batch(trajs, 1.0, 0.95)
    late = build_batch(trajs, 1.0, 0.95, first_turn=3)
    # The rows of turn 3 and later, in order, from the whole batch.
    keep = torch.cat([torch.from_numpy(np.flatnonzero(t["player_vec"][:, 0] * 20.0 >= 2.5) + off)
                      for t, off in zip(trajs, np.cumsum([0] + [len(t["actions"]) for t in trajs[:-1]]))])
    assert 0 < len(keep) < len(full["actions"])
    assert torch.equal(late["search_policy"], full["search_policy"][keep])
    assert torch.equal(late["searched"], full["searched"][keep])
    assert torch.equal(late["actions"], full["actions"][keep])


def test_build_batch_without_search_policy_has_neither_key() -> None:
    batch = build_batch(played(), 1.0, 0.95)
    assert "search_policy" not in batch and "searched" not in batch


def test_build_batch_with_a_mix_raises() -> None:
    trajs = played()
    mixed = [with_search(trajs)[0], *trajs[1:]]
    with pytest.raises(ValueError):
        build_batch(mixed, 1.0, 0.95)


# -- ppo_update -----------------------------------------------------------------------------------


def searched_batch(every: int | None = 2, advantage: float | None = None) -> dict:
    batch = build_batch(with_search(played(), every=every), 1.0, 0.95)
    if advantage is not None:
        batch["advantages"] = torch.full_like(batch["advantages"], advantage) * torch.linspace(1, 2, len(batch["advantages"]))
    return batch


def test_rows_all_searched_with_no_coef_have_no_policy_loss() -> None:
    batch = searched_batch(every=1, advantage=1000.0)
    assert bool(batch["searched"].all())
    model = mlp()
    before = {k: v.clone() for k, v in model.state_dict().items()}
    stats = ppo_update(model, torch.optim.SGD(model.parameters(), lr=0.1), batch, epochs=2, minibatch_size=64,
                       vf_coef=0.0, ent_coef=0.0, target_kl=None, search_coef=0.0)
    assert stats["policy_loss"] == 0.0 and stats["clip_frac"] == 0.0
    for k, v in model.state_dict().items():
        assert torch.equal(v, before[k]), k


def test_the_cross_entropy_to_the_search_policy_falls() -> None:
    batch = searched_batch(every=2)
    model = mlp()
    opt = torch.optim.Adam(model.parameters(), lr=3e-3)
    first = ppo_update(model, opt, batch, epochs=1, minibatch_size=64, target_kl=None, search_coef=1.0)
    for _ in range(4):
        last = ppo_update(model, opt, batch, epochs=3, minibatch_size=64, target_kl=None, search_coef=1.0)
    assert last["search_loss"] < first["search_loss"]
    assert last["search_kl"] < first["search_kl"]
    for stats in (first, last):
        assert {"search_loss", "search_kl", "search_agree"} <= stats.keys()
        assert 0.0 <= stats["search_agree"] <= 1.0 and stats["search_kl"] >= 0.0


def test_a_batch_with_no_searched_rows_reports_no_search_stats() -> None:
    batch = build_batch(with_search(played()), 1.0, 0.95)
    batch["searched"][:] = False
    model = mlp()
    stats = ppo_update(model, torch.optim.Adam(model.parameters()), batch, epochs=1, minibatch_size=64, search_coef=1.0)
    assert not {"search_loss", "search_kl", "search_agree"} & stats.keys()


OLD_KEYS = {"policy_loss", "value_loss", "entropy", "kl", "clip_frac", "aux_loss", "epochs", "explained_var"}


def test_without_searched_the_update_is_the_old_one() -> None:
    batch = build_batch(played(), 1.0, 0.95)

    def run(coef: float):
        torch.manual_seed(4)
        model = mlp()
        stats = ppo_update(model, torch.optim.Adam(model.parameters(), lr=1e-3), batch, epochs=2, minibatch_size=64,
                           search_coef=coef)
        return stats, model.state_dict()

    (s1, w1), (s2, w2) = run(0.0), run(1.0)
    assert set(s1) == OLD_KEYS == set(s2)
    assert s1 == s2
    assert all(torch.equal(w1[k], w2[k]) for k in w1)


# -- play_options ---------------------------------------------------------------------------------


def parse(*flags: str):
    return train_lobby.parse_args(["--run-dir", "x", *flags])


def test_play_options_search_only_in_training() -> None:
    args = parse("--search-share", "0.25", "--search-m", "5", "--search-sims", "7", "--search-c-scale", "2.0")
    opts = train_lobby.play_options(args, aux=True)
    assert opts.search is not None and not opts.search.lines and opts.search.gumbel_noise
    assert (opts.search.top_m, opts.search.sims, opts.search.c_scale) == (5, 7, 2.0)
    assert opts.search_controllers == (LEARNER,) and opts.search_share == 0.25
    assert train_lobby.play_options(args).search is None
    assert train_lobby.play_options(args, deterministic=True).search is None
    assert train_lobby.play_options(parse(), aux=True).search is None
    assert train_lobby.play_options(parse("--search-share", "0"), aux=True).search is None


def test_play_options_with_a_namespace_that_has_no_search_flags() -> None:
    args = parse()
    for name in ("search_share", "search_m", "search_sims", "search_c_scale", "search_coef"):
        delattr(args, name)
    assert train_lobby.play_options(args, aux=True).search is None


# -- refusals -------------------------------------------------------------------------------------


@pytest.mark.parametrize(
    "flags",
    [
        ["--search-share", "1.5"],
        ["--search-share", "-0.1"],
        ["--search-share", "0.5", "--late-from", "3", "--early-net", "x.pt"],
        ["--search-share", "0.5", "--school-boards", "3"],
        ["--search-share", "0.5", "--duos"],
        ["--search-share", "0.5", "--search-m", "0"],
        ["--search-share", "0.5", "--search-coef", "-1"],
    ],
)
def test_search_share_refusals(flags) -> None:
    with pytest.raises(SystemExit):
        train_lobby.settings(parse(*flags))


def test_search_share_is_accepted_in_a_solo_lobby() -> None:
    train_lobby.settings(parse("--search-share", "0.5"))
    train_lobby.settings(parse("--search-share", "1"))


# -- a run ----------------------------------------------------------------------------------------


def test_train_lobby_smoke_with_search(tmp_path, monkeypatch) -> None:
    seen = []
    real = train_lobby.play_options

    def spy(args, deterministic=False, aux=False):
        opts = real(args, deterministic, aux)
        seen.append((aux, opts.search is not None))
        return opts

    monkeypatch.setattr(train_lobby, "play_options", spy)
    run = tmp_path / "run"
    train_lobby.main(["--run-dir", str(run), "--iterations", "2", *SEARCH, *FAST])
    rows = [json.loads(line) for line in (run / "log.jsonl").read_text().splitlines()]
    assert len(rows) == 2
    for r in rows:
        assert 0 < r["searched"] <= 1 and np.isfinite(r["search_loss"]) and r["search_loss"] > 0
        assert 0.0 <= r["search_agree"] <= 1.0
    assert "eval_vs_heuristic" in rows[-1]
    assert (True, True) in seen and all(searched == aux for aux, searched in seen)
