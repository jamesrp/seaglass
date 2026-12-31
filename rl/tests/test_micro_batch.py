"""Micro-batches (`ppo_update(micro_batch=...)`, `train_lobby --micro-batch`): the plain path is unchanged, and a
minibatch split into chunks takes the same step as the minibatch in one go (the chunks' gradients add up)."""

from __future__ import annotations

import json

import numpy as np
import pytest
import torch

from seaglass_rl.play import GameSpec, LobbyConfig, PlayOptions, play_games
from seaglass_rl.ppo import build_batch, ppo_update
from seaglass_rl.transformer import EntityTransformer

SMALL = dict(d_model=32, layers=2, heads=2, ff=64, head_dim=32, card_embed_dim=8)


@pytest.fixture(scope="module")
def batch() -> dict:
    config = LobbyConfig(players=4, max_turns=6)
    specs = [GameSpec(seed=s, controllers=["heuristic"] * 4) for s in range(2)]
    results = play_games(config, specs, {}, PlayOptions(pack=True), record=("heuristic",))
    return build_batch([t for r in results for t in r.trajectories], 0.97, 0.95)


def _update(batch: dict, minibatch: int, micro: int | None, places: int = 0, **kw) -> tuple[dict, list[torch.Tensor]]:
    torch.manual_seed(0)
    model = EntityTransformer(seed=0, kind_prior=True, value_places=places, **SMALL)
    # Plain SGD: the step is the gradient itself, so the comparison is not hidden by Adam's normalization.
    opt = torch.optim.SGD(model.parameters(), lr=0.1)
    torch.manual_seed(1)
    stats = ppo_update(model, opt, batch, epochs=1, minibatch_size=minibatch, target_kl=None, max_grad_norm=1e9,
                       micro_batch=micro, **kw)  # fmt: skip
    return stats, [p.detach().clone() for p in model.parameters()]


def test_no_micro_batch_is_the_plain_path(batch) -> None:
    s0, p0 = _update(batch, 64, None)
    for micro in (64, 128):  # not smaller than the minibatch: one chunk
        s1, p1 = _update(batch, 64, micro)
        assert s0 == s1
        assert all(torch.equal(a, b) for a, b in zip(p0, p1))


@pytest.mark.parametrize("places", [0, 8])
def test_chunks_take_the_minibatch_step(batch, places) -> None:
    n = int(batch["actions"].shape[0])
    big = 4 * (n // 8)  # at least two minibatches' worth, chunks of equal size
    assert big >= 32
    _, whole = _update(batch, big, None, places=places)
    stats, chunked = _update(batch, big, big // 4, places=places)
    start = [p.detach().clone() for p in EntityTransformer(seed=0, kind_prior=True, value_places=places, **SMALL).parameters()]
    moved = max(float((a - s).abs().max()) for a, s in zip(whole, start))
    assert moved > 1e-4
    diff = max(float((a - b).abs().max()) for a, b in zip(whole, chunked))
    # Equal chunks of each mean: the same gradient up to float error (the games ended, so every place is known and
    # no chunk's mean leaves rows out).
    assert diff < 1e-6 * max(1.0, moved), (diff, moved)
    for k in ("policy_loss", "value_loss", "entropy", "kl"):
        assert np.isfinite(stats[k]), k


def test_train_lobby_micro_batch_flag(tmp_path) -> None:
    """`train_lobby --micro-batch` trains on the CPU; `train_search` refuses it."""
    from seaglass_rl import train_lobby, train_search

    fast = ["--players", "8", "--games", "2", "--workers", "0", "--threads", "1", "--eval-ladder", "heuristic",
            "--eval-games", "2", "--max-turns", "6", "--device", "cpu", "--minibatch", "256",
            "--model", "transformer", "--iterations", "1"]  # fmt: skip
    run = tmp_path / "run"
    train_lobby.main(["--run-dir", str(run), "--micro-batch", "64", *fast])
    rows = [json.loads(line) for line in (run / "log.jsonl").read_text().splitlines()]
    assert len(rows) == 1 and np.isfinite(rows[0]["policy_loss"]) and np.isfinite(rows[0]["value_loss"])
    assert json.loads((run / "args.json").read_text())["micro_batch"] == 64
    with pytest.raises(SystemExit):
        train_search.main(["--run-dir", str(tmp_path / "s"), "--micro-batch", "64", *fast])
