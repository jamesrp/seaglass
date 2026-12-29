"""Engine starts (`train_lobby --engine-cores`): a learner seat is given a finished warband as a late
turn starts (`engine_starts.py`, `GameSpec.handovers`)."""

from __future__ import annotations

import json
import random
from collections import Counter
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest
import seaglass
import torch

from seaglass_rl import checkpoint, engine_starts, train_lobby, train_search
from seaglass_rl.engine_starts import Core, EngineStarts, load_cores, log_row
from seaglass_rl.play import LEARNER, LobbyConfig, PlayOptions, play_games
from seaglass_rl.transformer import EntityTransformer

SMALL = dict(d_model=32, layers=2, heads=2, ff=64, head_dim=32, card_embed_dim=8)
CONFIG = LobbyConfig(players=4, max_turns=6)
CARDS = sorted(t.card_id for t in seaglass.catalog("full"))[:9]


def _model(seed: int) -> EntityTransformer:
    torch.manual_seed(seed)
    model = EntityTransformer(seed=seed, value_places=4, **SMALL)
    with torch.no_grad():
        model.actor_out.weight.normal_(std=1.0)
    return model.eval()


def _file(tmp_path, entries) -> str:
    path = tmp_path / "cores.json"
    path.write_text(entries if isinstance(entries, str) else json.dumps(entries))
    return str(path)


def _entry(required: list[str], cards: list[int]) -> dict:
    return dict(rank=1, name="a core", required=required, core=cards, hold=None, lock_turn=0)


def _specs(engines: EngineStarts | None, games: int = 40, **kwargs):
    kwargs = dict(learner_units=2, opponents=["snap"], bots=["heuristic"], p_bot=0.5) | kwargs
    return train_lobby.make_specs(CONFIG, games, rng=random.Random(3), seed=500, engines=engines, **kwargs)


def test_the_loader_reads_the_cores(tmp_path) -> None:
    path = _file(tmp_path, [_entry(["beast", "undead"], CARDS), _entry([], CARDS[:1])])
    assert load_cores(path) == (Core(frozenset({"beast", "undead"}), tuple(CARDS)), Core(frozenset(), (CARDS[0],)))


@pytest.mark.parametrize(
    ("entries", "message"),
    [
        ("", "no cores"),
        ([], "no cores"),
        ("[{", "cannot read"),
        ([{"required": []}], "needs `required` and `core`"),
        ([_entry([], [10**9])], "unknown minion card ids"),
        ([_entry(["beasts"], CARDS)], "unknown minion types"),
        ([_entry([], [])], "0 cards"),
        ([_entry([], CARDS * 2)], "18 cards"),
    ],
)
def test_the_loader_refuses_a_bad_file(tmp_path, entries, message: str) -> None:
    with pytest.raises(ValueError, match=message):
        load_cores(_file(tmp_path, entries))


@pytest.mark.parametrize("tribes", [(), ((1, 0.5),)])
def test_specs_are_the_same_but_for_the_handovers(tribes) -> None:
    types = LobbyConfig().make(1).tribes
    engines = EngineStarts((Core(frozenset(), tuple(CARDS)), Core(frozenset(types[:1]), tuple(CARDS[:3]))), 3, 5)
    plain, given = _specs(None, type_mix=tribes), _specs(engines, type_mix=tribes)
    assert [replace(s, handovers=()) for s in given] == plain
    turns = set()
    for spec in given:
        # Every learner unit has one (the first core fits every lobby), and no league seat.
        assert [h.unit for h in spec.handovers] == [u for u, c in enumerate(spec.controllers) if c == LEARNER]
        lobby = set(spec.config(CONFIG).make(spec.seed).tribes)
        for h in spec.handovers:
            turns.add(h.turn)
            assert h.tier == 6 and not any(golden for _, golden in h.board + h.hand)
            cards = tuple(c for c, _ in h.board + h.hand)
            assert cards == tuple(CARDS) and len(h.board) == 7 or cards == tuple(CARDS[:3]) and types[0] in lobby
    assert turns == {3, 4, 5}


def test_a_core_is_given_only_where_its_types_are_and_to_its_share() -> None:
    wanted = LobbyConfig().make(500).tribes[0]
    engines = EngineStarts((Core(frozenset({wanted}), tuple(CARDS[:3])),), 4, 4)
    fits = [wanted in spec.config(CONFIG).make(spec.seed).tribes for spec in _specs(None)]
    assert 0 < sum(fits) < len(fits)
    assert [bool(spec.handovers) for spec in _specs(engines)] == fits
    half = EngineStarts((Core(frozenset(), tuple(CARDS[:3])),), 4, 4, share=0.5)
    got = sum(len(spec.handovers) for spec in _specs(half, games=200))
    assert 160 < got < 240  # of 400 learner units


def test_a_core_can_come_with_cards_missing_and_on_a_lower_tier() -> None:
    whole = EngineStarts((Core(frozenset(), tuple(CARDS)),), 3, 5)
    # Ranges of one number leave every other draw where it was.
    assert _specs(replace(whole, missing=(0, 0), tier=(6, 6))) == _specs(whole)
    given = [h for spec in _specs(replace(whole, missing=(1, 3), tier=(4, 5)), games=100) for h in spec.handovers]
    cards = [[c for c, _ in h.board + h.hand] for h in given]
    assert {len(c) for c in cards} == {6, 7, 8} and {h.tier for h in given} == {4, 5}
    assert all(c == sorted(set(c)) and set(c) < set(CARDS) and len(h.board) == min(7, len(c)) for c, h in zip(cards, given, strict=True))
    assert set().union(*({*CARDS} - set(c) for c in cards)) == set(CARDS)  # any card can be the missing one
    assert not any(h.keep for h in given) and all(h.keep for spec in _specs(replace(whole, keep=True)) for h in spec.handovers)
    small = EngineStarts((Core(frozenset(), tuple(CARDS[:2])),), 3, 3, missing=(4, 4))
    assert all(len(h.board) == 1 for spec in _specs(small) for h in spec.handovers)


def test_a_seat_can_keep_its_own_minions_beside_the_core() -> None:
    engines = EngineStarts((Core(frozenset(), tuple(CARDS[:3])),), 4, 4, tier=(5, 5), keep=True)
    specs = _specs(engines, games=4)
    held: dict[tuple[int, int, int], tuple[list[int], int]] = {}

    def on_decision(g: int, p: int, game: seaglass.LobbyGame, mask: np.ndarray) -> None:
        obs = game.observe(p)
        held.setdefault((g, p, game.turn), ([u.card_id for u in obs.board], obs.tavern_tier))

    models = {LEARNER: _model(0), "snap": _model(1)}
    play_games(CONFIG, specs, models, PlayOptions(max_steps_per_turn=12), record=(), on_decision=on_decision)
    boards = [held[g, h.unit, 4] for g, spec in enumerate(specs) for h in spec.handovers]
    assert boards and all(cards[-3:] == CARDS[:3] and tier == 5 for cards, tier in boards)
    assert any(len(cards) > 3 for cards, _ in boards)


@pytest.mark.parametrize("tribes", [(), ((1, 1.0),)])
def test_the_seat_plays_from_the_core_in_the_lobby_that_was_drawn_for(tribes) -> None:
    engines = EngineStarts((Core(frozenset(), tuple(CARDS)),), 3, 4)
    specs = _specs(engines, games=4, type_mix=tribes)
    due = {(g, h.unit): h for g, spec in enumerate(specs) for h in spec.handovers}
    seen: dict[tuple[int, int], tuple[list[int], list[int]]] = {}
    lobbies: dict[int, list[str]] = {}

    def on_decision(g: int, p: int, game: seaglass.LobbyGame, mask: np.ndarray) -> None:
        lobbies[g] = list(game.tribes)
        if (g, p) in due and game.turn == due[g, p].turn and (g, p) not in seen:
            obs = game.observe(p)
            seen[g, p] = ([u.card_id for u in obs.board], [u.card_id for u in obs.hand])

    opts = PlayOptions(max_steps_per_turn=12)
    play_games(CONFIG, specs, {LEARNER: _model(0), "snap": _model(1)}, opts, record=(), on_decision=on_decision)
    for g, spec in enumerate(specs):
        assert lobbies[g] == spec.config(CONFIG).make(spec.seed).tribes
    assert due and seen.keys() == due.keys()
    for key, (board, hand) in seen.items():
        assert board == CARDS[:7] and hand == CARDS[7:], key


def test_the_log_compares_the_seats_with_and_without_a_core() -> None:
    specs = _specs(EngineStarts((Core(frozenset(), tuple(CARDS)),), 3, 3, share=0.5), games=4)
    opts = PlayOptions(max_steps_per_turn=12, pack=True)
    results = play_games(CONFIG, specs, {LEARNER: _model(0), "snap": _model(1)}, opts)
    places: dict[bool, list[int]] = {True: [], False: []}
    for spec, result in zip(specs, results):
        for u, controller in enumerate(spec.controllers):
            if controller == LEARNER:  # nobody is out by turn 3
                places[u in {h.unit for h in spec.handovers}].append(result.placements[u])
    assert places[True] and places[False]
    assert log_row(specs, results, 3) == dict(
        engine_seats=len(places[True]), engine_place=np.mean(places[True]), own_place=np.mean(places[False])
    )
    # On a turn no game reaches, nobody gets a core.
    late = [replace(s, handovers=tuple(replace(h, turn=99) for h in s.handovers)) for s in specs]
    assert log_row(late, results, 99) == dict(engine_seats=0)


def test_the_search_loop_has_no_engine_starts(tmp_path) -> None:
    cores = _file(tmp_path, [_entry([], CARDS)])
    with pytest.raises(SystemExit, match="engine-cores"):
        train_search.main(["--run-dir", str(tmp_path / "loop"), "--engine-cores", cores, "--engine-turn", "4"])


@pytest.mark.parametrize("overlap", [False, True])
def test_train_lobby_runs_engine_starts(tmp_path, overlap: bool) -> None:
    early_path = tmp_path / "early.pt"
    checkpoint.save(early_path, _model(1), args={"max_steps_per_turn": 12})
    cores = _file(tmp_path, [_entry([], CARDS)])
    common = [
        "--iterations", "2", "--games", "2", "--workers", "0", "--device", "cpu", "--threads", "1", "--minibatch", "256",
        "--epochs", "1", "--no-reposition", "--max-steps-per-turn", "12", "--eval-games", "2", "--no-eval-probe",
        "--no-eval-yardstick", "--snapshot-every", "1", "--eval-every", "1", "--players", "4", "--max-turns", "6",
        "--eval-ladder", "heuristic",
    ]  # fmt: skip
    late = ["--late-from", "4", "--early-net", str(early_path)]
    if not overlap:
        for extra in (
            ["--engine-cores", cores],  # no turn
            ["--engine-turn", "4"],  # no cores
            ["--engine-share", "0.5"],
            ["--engine-missing", "1"],
            ["--engine-tier", "5"],
            ["--engine-keep"],
            ["--engine-cores", cores, "--engine-turn", "0"],
            ["--engine-cores", cores, "--engine-turn", "5-4"],
            ["--engine-cores", cores, "--engine-turn", "4-7"],
            ["--engine-cores", cores, "--engine-turn", "4-"],
            ["--engine-cores", cores, "--engine-turn", "4", "--engine-share", "0"],
            ["--engine-cores", cores, "--engine-turn", "4", "--engine-share", "1.5"],
            ["--engine-cores", cores, "--engine-turn", "4", "--engine-missing", "3-1"],
            ["--engine-cores", cores, "--engine-turn", "4", "--engine-missing", "-1"],
            ["--engine-cores", cores, "--engine-turn", "4", "--engine-tier", "5-7"],
            ["--engine-cores", cores, "--engine-turn", "4", "--engine-tier", "x"],
            ["--engine-cores", cores, "--engine-turn", "4", "--duos"],
            ["--engine-cores", cores, "--engine-turn", "4", "--pure", "--p-bot", "0"],
            ["--engine-cores", str(tmp_path / "none.json"), "--engine-turn", "4"],
        ):
            with pytest.raises(SystemExit, match="engine|pure"):
                train_lobby.main(["--run-dir", str(tmp_path / "bad"), *common, *extra])

    run = tmp_path / "run"
    extra = ["--overlap"] if overlap else []
    train_lobby.main(["--run-dir", str(run), *common, *late, "--engine-cores", cores, "--engine-missing", "1-2", "--engine-tier", "5", "--engine-keep", *extra])
    rows = [json.loads(line) for line in (run / "log.jsonl").read_text().splitlines()]
    assert len(rows) == 2
    for row in rows:
        # Two learner units in each of two games: nobody is out by turn 4, so all four get the core.
        assert row["engine_seats"] == 4 and 1 <= row["engine_place"] <= 4 and "own_place" not in row


@pytest.mark.parametrize(("trained", "tested", "count"), [("train", "test", 10), ("wide_train", "test", 10), ("wide_train", "wide_test", 40)])
def test_the_shipped_cores_load_and_the_test_builds_are_unseen(trained: str, tested: str, count: int) -> None:
    data = Path(engine_starts.__file__).parent / "data/engine_cores"
    train, test = load_cores(data / f"{trained}.json"), load_cores(data / f"{tested}.json")
    assert len(train) >= 17 and len(test) == count
    for core in test:
        for other in train:
            a, b = Counter(core.cards), Counter(other.cards)
            assert (a & b).total() <= 0.5 * (a | b).total()
