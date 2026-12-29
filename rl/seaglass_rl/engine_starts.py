"""Engine starts (`train_lobby --engine-cores`): a learner seat is given a finished warband, a "core",
as a late turn starts, and plays on from there (`play.Handover`).

The network, handed a strong late-game warband, plays it far worse than it could: in its own games it
hardly ever holds one, so it has never learned what to do with it. Training on these positions shows
them to it. The cores are a search's (`scripts/review/prize.py cores`), not positions the network
reached, so this is a scaffold: it is to be taken away step by step. A smaller share of the seats gets
one (`--engine-share`), it comes with cards missing that the network has to find itself
(`--engine-missing`), or on a lower Tavern Tier (`--engine-tier`), or beside what the seat has
(`--engine-keep`).

A core file is a JSON list. An entry's `required` is the minion types the lobby must have, and `core`
its card ids: the first `MAX_BOARD` are the board, the rest the hand, none Golden. The other keys are
not used here, except `rank` and `name` to say which entry is wrong.
"""

from __future__ import annotations

import json
import random
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import seaglass

from .actions import MAX_BOARD, MAX_HAND
from .features import CARD_ID_TO_IDX, LOBBY_TRIBE_NAMES
from .play import LEARNER, GameResult, GameSpec, Handover, LobbyConfig
from .ppo import TURN_SCALE


@dataclass(frozen=True)
class Core:
    required: frozenset[str]
    cards: tuple[int, ...]


def load_cores(path: str | Path) -> tuple[Core, ...]:
    """The cores of the JSON file `path`. A `ValueError` says what is wrong with it."""
    try:
        text = Path(path).read_text(encoding="utf-8")
        entries = json.loads(text) if text.strip() else []
    except (OSError, ValueError) as e:
        raise ValueError(f"cannot read {path}: {e}") from None
    if not isinstance(entries, list) or not entries:
        raise ValueError(f"{path}: no cores (a JSON list of them)")
    # A hero or a spell has an index too, and the engine hands over only minions.
    minions = {t.card_id for t in seaglass.catalog("full")}
    cores = []
    for i, entry in enumerate(entries):
        try:
            required, cards = list(entry["required"]), list(entry["core"])
            where = f"{path}: core {entry.get('rank', i + 1)} {entry.get('name', '')}".rstrip()
        except (TypeError, KeyError):
            raise ValueError(f"{path}: entry {i + 1} needs `required` and `core`") from None
        unknown = [c for c in cards if c not in CARD_ID_TO_IDX or c not in minions]
        if unknown:
            raise ValueError(f"{where}: unknown minion card ids {unknown}")
        unknown = [t for t in required if t not in LOBBY_TRIBE_NAMES]
        if unknown:
            raise ValueError(f"{where}: unknown minion types {unknown} (of {', '.join(LOBBY_TRIBE_NAMES)})")
        if not 1 <= len(cards) <= MAX_BOARD + MAX_HAND:
            raise ValueError(f"{where}: {len(cards)} cards, a warband has 1 to {MAX_BOARD + MAX_HAND}")
        cores.append(Core(frozenset(required), tuple(cards)))
    return tuple(cores)


@dataclass(frozen=True)
class EngineStarts:
    """Which cores the learner's seats are given, and when."""

    cores: tuple[Core, ...]
    # The turns a seat can be given its core on, both ends included.
    first: int
    last: int
    # The chance that a learner unit starts with a core.
    share: float = 1.0
    # How many cards of its core, drawn at random, a seat is not given: the fewest and the most. One card
    # at least is always given.
    missing: tuple[int, int] = (0, 0)
    # The Tavern Tier the seat stands on with its core: the lowest and the highest.
    tier: tuple[int, int] = (6, 6)
    # Whether a seat keeps its own strongest minions in the places its core leaves free, and its hand.
    keep: bool = False

    def handovers(self, config: LobbyConfig, spec: GameSpec, rng: random.Random) -> tuple[Handover, ...]:
        """The cores of the game `spec`: one draw for each learner unit, from the cores whose types
        are all in the lobby. A league seat never gets one. A range that is one number takes no draw, so
        that whole cores on Tier 6 are the same ones with and without these options."""
        lobby = set(spec.config(config).make(spec.seed).tribes)
        fits = [c for c in self.cores if c.required <= lobby]
        out = []
        for u, controller in enumerate(spec.controllers):
            if controller != LEARNER or rng.random() >= self.share or not fits:
                continue
            cards = tuple((c, False) for c in rng.choice(fits).cards)
            turn = rng.randint(self.first, self.last)
            gone = min(_draw(self.missing, rng), len(cards) - 1)
            if gone:
                kept = sorted(rng.sample(range(len(cards)), len(cards) - gone))
                cards = tuple(cards[i] for i in kept)
            tier = _draw(self.tier, rng)
            out.append(Handover(unit=u, turn=turn, board=cards[:MAX_BOARD], hand=cards[MAX_BOARD:], tier=tier, keep=self.keep))
        return tuple(out)


def _draw(ends: tuple[int, int], rng: random.Random) -> int:
    return ends[0] if ends[0] == ends[1] else rng.randint(*ends)


def log_row(specs: list[GameSpec], results: list[GameResult], first: int) -> dict[str, Any]:
    """The iteration's engine starts, for the training log. `engine_seats` counts the learner units that
    were still in when their core was due, so that they got it, and `engine_place` is their mean final
    place. `own_place` is that of the learner units with no core that were still in on turn `first`:
    a unit knocked out before the cores are given is in neither. `specs[g]` is the game of `results[g]`."""
    given, own = [], []
    for spec, result in zip(specs, results, strict=True):
        due = {h.unit: h.turn for h in spec.handovers}
        # Solo: a unit is its player, and the learner's trajectories are in the order of the players.
        mine = [u for u, controller in enumerate(result.controllers) if controller == LEARNER]
        for u, trajectory in zip(mine, result.trajectories, strict=True):
            reached = int(np.rint(trajectory["player_vec"][:, 0] * TURN_SCALE).max())
            if reached >= due.get(u, first):
                (given if u in due else own).append(result.placements[u])
    row: dict[str, Any] = {"engine_seats": len(given)}
    if given:
        row["engine_place"] = float(np.mean(given))
    if own:
        row["own_place"] = float(np.mean(own))
    return row
