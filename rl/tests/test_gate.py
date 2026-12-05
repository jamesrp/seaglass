"""The gate of the closed loop (`train_search --gate-every`): the generator that plays the learner's seats,
the race that promotes the network, the league of generators, and the logs."""

from __future__ import annotations

import json

import pytest
import torch

from seaglass_rl import checkpoint, ladder, train_lobby, train_search
from seaglass_rl.play import LEARNER, Player

FAST = [
    "--model", "transformer", "--d-model", "32", "--layers", "2", "--heads", "2", "--ff", "64", "--embed", "8",
    "--players", "8", "--games", "2", "--workers", "0", "--threads", "1", "--device", "cpu", "--max-turns", "6",
    "--minibatch", "256", "--warmup", "1", "--window", "2", "--snapshot-every", "2", "--eval-every", "3",
    "--eval-ladder", "heuristic", "--eval-games", "2", "--search-m", "4", "--search-sims", "8",
    "--search-share", "0.5", "--no-reposition", "--max-steps-per-turn", "20",
]  # fmt: skip


def _rows(run) -> list[dict]:
    return [json.loads(line) for line in (run / "log.jsonl").read_text().splitlines()]


def _fake_versus(monkeypatch, places: list[float]) -> list[dict]:
    """`ladder.versus` says the first argument placed `places[i]` on its i-th call (the last one goes on)."""
    calls: list[dict] = []

    def versus(a, b, games=200, **kw):
        place = places[min(len(calls), len(places) - 1)]
        calls.append({"a": a, "b": b, "games": games, **kw})
        return {"a": {"avg_place": place, "stderr": 0.03}, "b": {"avg_place": 9 - place, "stderr": 0.03}}

    monkeypatch.setattr(ladder, "versus", versus)
    return calls


def _learner_sources(monkeypatch) -> list[dict[str, torch.Tensor]]:
    """The state dict that each play of the training games gives the learner's seats."""
    sent: list[dict[str, torch.Tensor]] = []
    play = Player.play

    def spy(self, config, specs, sources, *a, **kw):
        if LEARNER in sources:
            sent.append(sources[LEARNER][1])
        return play(self, config, specs, sources, *a, **kw)

    monkeypatch.setattr(Player, "play", spy)
    return sent


def _same(a: dict[str, torch.Tensor], b: dict[str, torch.Tensor]) -> bool:
    return a.keys() == b.keys() and all(torch.equal(a[k], b[k]) for k in a)


def _state(path) -> dict[str, torch.Tensor]:
    model, _ = checkpoint.load(path)
    return {k: v.cpu() for k, v in model.state_dict().items()}


@pytest.mark.parametrize(
    "flags",
    [
        ["--gate-every", "-1"],
        ["--gate-every", "2", "--gate-games", "0"],
        ["--gate-every", "2", "--gate-margin", "-0.1"],
        ["--gate-every", "2", "--teach", "2", "--teacher", "x.pt"],
    ],
)
def test_the_gate_refuses(tmp_path, flags) -> None:
    base = ["--run-dir", str(tmp_path / "r"), "--games", "1", "--workers", "0", "--device", "cpu", "--eval-ladder", "heuristic"]
    with pytest.raises(SystemExit):
        train_search.main([*base, *flags])


def test_a_gate_off_is_the_loop_as_it_was(tmp_path) -> None:
    run = tmp_path / "run"
    train_search.main(["--run-dir", str(run), "--iterations", "2", *FAST])
    for r in _rows(run):
        assert not {"gate", "gate_s", "generator"} & set(r)
    assert not (run / "generator.pt").exists() and not (run / "gates").exists()


def test_a_network_that_wins_is_promoted(tmp_path, monkeypatch, capsys) -> None:
    calls = _fake_versus(monkeypatch, [4.40])
    run = tmp_path / "run"
    train_search.main(["--run-dir", str(run), "--iterations", "2", "--gate-every", "1", "--gate-games", "2", *FAST])
    rows = _rows(run)
    assert [r["gate"]["promoted"] for r in rows] == [True, True]
    assert [r["generator"] for r in rows] == [1, 2] and [r["gate"]["generator"] for r in rows] == [1, 2]
    assert rows[0]["gate"]["place"] == 4.40 and rows[0]["gate"]["pm"] == pytest.approx(0.06) and "gate_s" in rows[0]
    assert (run / "generator.pt").exists() and (run / "gates" / "gen_00001.pt").exists() and (run / "gates" / "gen_00002.pt").exists()
    assert checkpoint.load(run / "generator.pt")[1]["iteration"] == 2
    assert [c["games"] for c in calls] == [2, 2] and calls[0]["seed"] == 7_950_000 + 1000
    assert "| gate 4.40 ± 0.06 promoted" in capsys.readouterr().out


def test_a_network_that_does_not_win_is_not(tmp_path, monkeypatch, capsys) -> None:
    _fake_versus(monkeypatch, [4.60])
    run = tmp_path / "run"
    train_search.main(["--run-dir", str(run), "--iterations", "2", "--gate-every", "1", "--gate-games", "2", *FAST])
    rows = _rows(run)
    assert [r["gate"]["promoted"] for r in rows] == [False, False]
    assert [r["generator"] for r in rows] == [0, 0]
    assert not (run / "generator.pt").exists() and not list((run / "gates").glob("*.pt"))
    assert "| gate 4.60 ± 0.06 kept 0" in capsys.readouterr().out


def test_the_margin_decides(tmp_path, monkeypatch) -> None:
    _fake_versus(monkeypatch, [4.48])
    run = tmp_path / "run"
    flags = ["--gate-every", "1", "--gate-games", "2", *FAST]
    train_search.main(["--run-dir", str(run), "--iterations", "1", "--gate-margin", "0.05", *flags])
    assert _rows(run)[0]["gate"]["promoted"] is False
    train_search.main(["--run-dir", str(tmp_path / "b"), "--iterations", "1", "--gate-margin", "0.02", *flags])
    assert _rows(tmp_path / "b")[0]["gate"]["promoted"] is True


def test_the_learners_seats_play_the_generator(tmp_path, monkeypatch) -> None:
    flags = ["--gate-every", "1", "--gate-games", "2", "--snapshot-every", "1"]
    _fake_versus(monkeypatch, [4.60])
    sent = _learner_sources(monkeypatch)
    never = tmp_path / "never"
    train_search.main(["--run-dir", str(never), "--iterations", "2", *FAST, *flags])
    assert len(sent) == 2 and _same(sent[0], sent[1])
    assert not _same(sent[1], _state(never / "snapshots" / "iter_00001.pt"))  # the network has moved

    _fake_versus(monkeypatch, [4.40])
    sent.clear()
    always = tmp_path / "always"
    train_search.main(["--run-dir", str(always), "--iterations", "2", *FAST, *flags])
    assert len(sent) == 2 and not _same(sent[0], sent[1])
    assert _same(sent[1], _state(always / "snapshots" / "iter_00001.pt"))


def test_the_league_is_the_generators(tmp_path, monkeypatch) -> None:
    pools: list[list[str]] = []
    draw = train_lobby.opponent_set

    def spy(pool, *a, **kw):
        pools.append(list(pool))
        return draw(pool, *a, **kw)

    monkeypatch.setattr(train_lobby, "opponent_set", spy)
    _fake_versus(monkeypatch, [4.60, 4.40, 4.60])
    run = tmp_path / "run"
    checkpoint.save(run / "snapshots" / "iter_00000.pt", train_lobby.build_model(train_search.parse_args(["--run-dir", "x", *FAST]), kind_prior=True, units=8))
    flags = ["--gate-every", "1", "--gate-games", "2", "--snapshot-every", "1"]
    train_search.main(["--run-dir", str(run), "--iterations", "3", *FAST, *flags])
    names = [[p.split("/run/")[1] for p in pool] for pool in pools]
    start, gen2 = "snapshots/iter_00000.pt", "gates/gen_00002.pt"
    assert names == [[start], [start], [start, gen2]]
    assert len(list((run / "snapshots").glob("iter_*.pt"))) == 4  # the trainee's snapshots are still saved


def test_a_resume_goes_on_with_the_generator(tmp_path, monkeypatch) -> None:
    _fake_versus(monkeypatch, [4.40, 4.60])
    run = tmp_path / "run"
    flags = ["--gate-every", "1", "--gate-games", "2", *FAST]
    train_search.main(["--run-dir", str(run), "--iterations", "2", *flags])
    gen = _state(run / "generator.pt")
    assert not _same(gen, _state(run / "latest.pt"))  # promoted at 1, not at 2
    _fake_versus(monkeypatch, [4.60])
    sent = _learner_sources(monkeypatch)
    train_search.main(["--run-dir", str(run), "--resume", str(run / "latest.pt"), "--iterations", "1", *flags])
    assert _same(sent[0], gen)
    rows = _rows(run)
    assert rows[2]["iter"] == 3 and rows[2]["generator"] == 1 and rows[2]["gate"]["promoted"] is False


def test_a_gate_lost_to_a_crash_does_not_promote(tmp_path, monkeypatch, capsys) -> None:
    def versus(*a, **kw):
        raise train_search.LostPlay("boom")

    monkeypatch.setattr(ladder, "versus", versus)
    run = tmp_path / "run"
    train_search.main(["--run-dir", str(run), "--iterations", "1", "--gate-every", "1", "--gate-games", "2", *FAST])
    row = _rows(run)[0]
    assert row["gate"] == {"place": None, "pm": None, "promoted": False, "generator": 0}
    assert "| gate lost" in capsys.readouterr().out


def test_a_real_gate_runs(tmp_path) -> None:
    run = tmp_path / "run"
    train_search.main(["--run-dir", str(run), "--iterations", "1", "--gate-every", "1", "--gate-games", "2", *FAST])
    gate = _rows(run)[0]["gate"]
    assert 1 <= gate["place"] <= 8 and gate["pm"] >= 0 and isinstance(gate["promoted"], bool)
