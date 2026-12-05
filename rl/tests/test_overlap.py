"""`--overlap`: the next iteration's games play while this iteration's update runs."""

from __future__ import annotations

import json
import math
import threading

import pytest

from seaglass_rl import train_lobby
from seaglass_rl.play import LostPlay, Player

ARGS = [
    "--games", "2", "--workers", "0", "--device", "cpu", "--threads", "1", "--minibatch", "256", "--epochs", "1",
    "--no-reposition", "--max-steps-per-turn", "12", "--max-turns", "6", "--eval-ladder", "heuristic",
    "--eval-games", "2",
]  # fmt: skip


def rows(run) -> list[dict]:
    return [json.loads(line) for line in (run / "log.jsonl").read_text().splitlines()]


def test_an_overlapped_run_logs_the_wait_and_the_iteration(tmp_path) -> None:
    run = tmp_path / "run"
    train_lobby.main(["--run-dir", str(run), "--iterations", "3", "--eval-every", "100", "--overlap", *ARGS])
    got = rows(run)
    assert [r["iter"] for r in got] == [1, 2, 3]
    for r in got:
        assert "wait_s" in r and "iter_s" in r and "play_s" in r and "update_s" in r
        assert math.isfinite(r["policy_loss"]) and math.isfinite(r["value_loss"])


def test_no_play_overlaps_another_or_a_check(tmp_path, monkeypatch) -> None:
    lock = threading.Lock()
    main = threading.current_thread()
    state = {"jobs": 0, "max_jobs": 0, "checks": 0, "bad": 0, "job_calls": 0}

    def play_wrapper(real):
        # The trainer's own plays run in the executor's thread; a check's plays run in this one.
        def wrapper(*args, **kwargs):
            if threading.current_thread() is main:
                return real(*args, **kwargs)
            with lock:
                state["jobs"] += 1
                state["job_calls"] += 1
                state["max_jobs"] = max(state["max_jobs"], state["jobs"])
                state["bad"] += state["checks"]
            try:
                return real(*args, **kwargs)
            finally:
                with lock:
                    state["jobs"] -= 1

        return wrapper

    def check_wrapper(real):
        def wrapper(*args, **kwargs):
            with lock:
                state["bad"] += state["jobs"]
                state["checks"] += 1
            try:
                return real(*args, **kwargs)
            finally:
                with lock:
                    state["checks"] -= 1

        return wrapper

    monkeypatch.setattr(Player, "play", play_wrapper(Player.play))
    monkeypatch.setattr(train_lobby, "evaluate", check_wrapper(train_lobby.evaluate))
    monkeypatch.setattr(train_lobby.ladder, "rate", check_wrapper(train_lobby.ladder.rate))
    run = tmp_path / "run"
    train_lobby.main(["--run-dir", str(run), "--iterations", "4", "--eval-every", "2", "--overlap", *ARGS])
    assert len(rows(run)) == 4
    assert state["job_calls"] == 4 and state["max_jobs"] == 1 and state["bad"] == 0


def test_the_first_iteration_is_the_same_with_and_without_overlap(tmp_path) -> None:
    out = []
    for flags in ([], ["--overlap"]):
        run = tmp_path / ("on" if flags else "off")
        train_lobby.main(["--run-dir", str(run), "--iterations", "2", "--eval-every", "100", "--seed", "5", *flags, *ARGS])
        out.append(rows(run)[0])
    assert out[0]["learner_place"] == out[1]["learner_place"] and out[0]["steps"] == out[1]["steps"]


def test_overlap_is_not_for_explore_cards(tmp_path) -> None:
    with pytest.raises(SystemExit, match="--explore-cards"):
        train_lobby.main(["--run-dir", str(tmp_path / "r"), "--overlap", "--explore-cards", "0.1", "--model", "transformer", *ARGS])


def test_a_lost_overlapped_play_is_played_again_on_other_seeds(tmp_path, monkeypatch, capsys) -> None:
    real, calls = Player.play, []

    def flaky(self, config, specs, *args, **kwargs):
        if kwargs.get("record") == ("heuristic",):
            return real(self, config, specs, *args, **kwargs)
        calls.append([spec.seed for spec in specs])
        if len(calls) - 1 == 0:
            raise LostPlay("the engine panicked (a test)")
        return real(self, config, specs, *args, **kwargs)

    monkeypatch.setattr(Player, "play", flaky)
    run = tmp_path / "run"
    train_lobby.main(["--run-dir", str(run), "--seed", "3", "--iterations", "2", "--eval-every", "100", "--overlap", *ARGS])
    assert calls[0] == [3 * 10_000_019 + 1000, 3 * 10_000_019 + 1001]
    assert calls[1] == [seed + 500 for seed in calls[0]]
    assert [r["iter"] for r in rows(run)] == [1, 2]
    assert "lost play 1 (the run stops past 3): iteration 1" in capsys.readouterr().out
