"""The toy games: the engine's Season 14 pool and rules, simplified for training.

`full` is today's game. `vanilla` has no heroes, trinkets or Dark Gifts, and a player starts with 15
Armor; its lobbies still draw 5 minion types at random. `five` is vanilla with a fixed set of five
types, and `mech` is vanilla with one type. Every game keeps the Tavern spells.

The game sets the defaults of `play.LobbyConfig`; an argument given to it wins. The chosen game is
process-wide, in `$SEAGLASS_GAME` (default `full`), so worker processes and scripts that call
`LobbyConfig()` play it with no edits.
"""

from __future__ import annotations

import argparse
import os
import sys
from typing import Any

ENV = "SEAGLASS_GAME"

_VANILLA: dict[str, Any] = {"heroes": False, "trinkets": False, "dark_gifts": False, "armor": 15}

# The `LobbyConfig` fields each game sets (a field not listed keeps its usual default).
GAMES: dict[str, dict[str, Any]] = {
    "full": {},
    "vanilla": dict(_VANILLA),
    "five": {**_VANILLA, "lobby_tribes": ("dragon", "demon", "quilboar", "pirate", "murloc")},
    "mech": {**_VANILLA, "lobby_tribes": ("mech",)},
}

_noted: set[str] = set()


def _check(name: str) -> str:
    if name not in GAMES:
        raise ValueError(f"unknown game {name!r}: choose from {', '.join(GAMES)}")
    return name


def current() -> str:
    """The game this process plays: `$SEAGLASS_GAME`, else `full`."""
    return _check(os.environ.get(ENV) or "full")


def default(field: str, fallback: Any) -> Any:
    """The current game's value for a `LobbyConfig` field, else `fallback`."""
    return GAMES[current()].get(field, fallback)


def use(name: str | None) -> str:
    """Play `name` in this process and its workers (None: keep the current game). Returns the game."""
    if name is not None:
        os.environ[ENV] = _check(name)
    return current()


def add_argument(parser: argparse.ArgumentParser) -> None:
    """The `--game` option; read it with `use(args.game)` before anything else is made."""
    parser.add_argument(
        "--game",
        choices=list(GAMES),
        default=None,
        help=f"the game to play (default: ${ENV}, else full): full is the whole game; vanilla, five and mech are "
        "toys with no heroes, trinkets or Dark Gifts (five and mech also fix the minion types)",
    )


def note_checkpoint(path: Any, args: dict[str, Any] | None) -> None:
    """Say once per path if a checkpoint was trained on another game than this process plays."""
    trained = (args or {}).get("game", "full")
    key = str(path)
    if key in _noted or trained == current():
        return
    _noted.add(key)
    print(f"note: {path} was trained on game '{trained}'; this process plays '{current()}'", file=sys.stderr)
