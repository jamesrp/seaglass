"""`--anneal-time`: the learning rate falls with the share of `--time-limit` used, in both trainers."""

import json

import pytest

from seaglass_rl import train_lobby, train_search
from tests.test_train_search import FAST


def _args(*flags: str):
    return train_lobby.build_parser().parse_args(["--run-dir", "unused", *flags])


def test_anneal_by_iterations_is_unchanged() -> None:
    args = _args("--anneal-lr", "--iterations", "10")
    assert train_lobby.anneal_frac(args, it=1, start=0, t_start=0.0) == 1.0
    assert train_lobby.anneal_frac(args, it=6, start=0, t_start=0.0) == pytest.approx(0.5)
    assert train_lobby.anneal_frac(args, it=16, start=10, t_start=0.0) == pytest.approx(0.5)


def test_anneal_by_time(monkeypatch) -> None:
    args = _args("--anneal-lr", "--anneal-time", "--time-limit", "2", "--iterations", "3000")
    monkeypatch.setattr(train_lobby.time, "time", lambda: 1000.0 + 3600.0)
    assert train_lobby.anneal_frac(args, it=2900, start=0, t_start=1000.0) == pytest.approx(0.5)
    monkeypatch.setattr(train_lobby.time, "time", lambda: 1000.0 + 3 * 3600.0)
    assert train_lobby.anneal_frac(args, it=5, start=0, t_start=1000.0) == 0.0


@pytest.mark.parametrize(
    "flags",
    [("--anneal-time",), ("--anneal-time", "--anneal-lr"), ("--anneal-time", "--time-limit", "1")],
)
def test_anneal_time_needs_anneal_lr_and_time_limit(flags) -> None:
    with pytest.raises(SystemExit, match="--anneal-time"):
        train_lobby.settings(_args(*flags))


def test_anneal_time_accepted() -> None:
    train_lobby.settings(_args("--anneal-time", "--anneal-lr", "--time-limit", "1"))


def test_train_search_runs_with_anneal_time(tmp_path) -> None:
    run = tmp_path / "run"
    train_search.main(
        ["--run-dir", str(run), "--iterations", "2", "--anneal-lr", "--anneal-time", "--time-limit", "1", *FAST]
    )
    rows = [json.loads(line) for line in (run / "log.jsonl").read_text().splitlines()]
    assert [r["iter"] for r in rows] == [1, 2]
