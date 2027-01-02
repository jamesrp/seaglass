"""The three files of a game: the engine replay, the per-turn JSON log and the one-player
step-through page.

The JSON is the format of the review's `watch.py` (later analysis scripts read its keys), built
after the game from the re-simulated replay and the boards seen as each turn's shopping ended.
"""

from __future__ import annotations

import json
import subprocess
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import seaglass

from . import texts
from .state import GIFTS, HEROES, TRINKETS

UNIT_KEYWORDS = ("divine_shield", "reborn", "taunt", "venomous", "windfury", "stealth")


def unit_dict(u: Any) -> dict[str, Any]:
    d: dict[str, Any] = {"name": u.name, "tier": u.tavern_tier, "atk": u.attack, "hp": u.health, "tribe": u.tribe}
    if u.is_golden:
        d["golden"] = True
    kw = [k for k in UNIT_KEYWORDS if getattr(u, k)]
    if kw:
        d["kw"] = kw
    if u.dark_gifts:
        d["gifts"] = [GIFTS.get(g, str(g)) for g in u.dark_gifts]
    if u.is_spell:
        d["spell"] = True
    return d


def _star(u: Any) -> str:
    return u.name + ("*" if u.is_golden else "")


def describe(kind: str, args: tuple, o: Any) -> str | None:
    """A short text for an action, from the acting player's state just before it. None for End Turn."""
    a0, a1 = args
    try:
        if kind == "end_turn":
            return None
        if kind == "buy":
            return f"buy {o.shop[a0].name}"
        if kind == "sell":
            return f"sell {_star(o.board[a0])}"
        if kind in ("play", "play_on_shop"):
            return f"play {_star(o.hand[a0])}"
        if kind == "reposition":
            return f"move {o.board[a0].name} {a0}->{a1}"
        if kind == "choose_discover":
            opts = [u.name for u in o.discover_pending] if o.discover_pending else []
            pick = opts[a0] if a0 is not None and a0 < len(opts) else "?"
            return f"discover {pick} (of {', '.join(opts)})"
        if kind == "choose_trinket":
            opts = [TRINKETS.get(t, str(t)) for t in o.trinket_options]
            return f"trinket {opts[a0]} (of {', '.join(opts)})"
        if kind == "buy_timewarp":
            opts = [f"{u.name} ({cost})" for u, cost in zip(o.timewarp_options, o.timewarp_option_costs)]
            return f"timewarp {opts[a0]} (of {', '.join(opts)})"
        if kind == "exit_timewarp":
            return f"leave timewarp ({o.chronum} Chronum left)"
        if kind == "choose_hero":
            opts = [HEROES.get(h, str(h)) for h in o.hero_options]
            return f"hero {opts[a0]} (of {', '.join(opts)})"
        if kind == "upgrade_tavern":
            return f"LEVEL->{o.tavern_tier + 1} ({o.upgrade_cost}g)"
        if kind == "refresh":
            return "roll"
        if kind == "toggle_freeze":
            return "freeze"
        if kind in ("hero_power", "hero_power_2", "dark_discovery"):
            return kind
        if kind == "activate":
            return f"activate {o.board[a0].name}" if a0 is not None else "activate"
    except (IndexError, TypeError):
        return f"{kind}?"
    return kind


class Recorder:
    """Every living player's turn as its shopping ended (`play_games(on_turn_end=...)`)."""

    def __init__(self, players: int) -> None:
        self.heroes: dict[int, str] = {}
        self.turns: dict[int, list[dict[str, Any]]] = {p: [] for p in range(players)}

    def turn_end(self, game: Any, p: int, obs: Any) -> None:
        self.heroes.setdefault(p, HEROES.get(obs.hero_id, str(obs.hero_id)))
        self.turns[p].append(
            {
                "turn": game.turn,
                "tier": obs.tavern_tier,
                "gold_left": obs.gold,
                "max_gold": obs.max_gold,
                "health": obs.health + obs.armor,
                "board": [unit_dict(u) for u in obs.board],
                "hand": [_star(u) for u in obs.hand],
                "trinkets": [TRINKETS.get(t, str(t)) for t in obs.trinkets],
                "frozen": bool(obs.is_frozen),
                "dd_left": obs.dark_discoveries_left,
                "actions": [],
                "combat": None,
            }
        )


def _fill_from_timeline(recorder: Recorder, timeline: Any, names: list[str]) -> None:
    """Add each turn's actions and combat, read from the re-simulated replay."""
    by_turn = {p: {t["turn"]: t for t in turns} for p, turns in recorder.turns.items()}
    combats: dict[int, dict[int, dict[str, Any]]] = {p: {} for p in recorder.turns}
    prev = None
    for i in range(len(timeline)):
        frame = timeline[i]
        if frame.kind == "act" and prev is not None and frame.action is not None:
            p = frame.player
            text = describe(frame.action.kind, frame.action.args, prev.players[p])
            turn = by_turn.get(p, {}).get(max(frame.turn, 1))
            if text is not None and turn is not None:
                turn["actions"].append(text)
        elif frame.kind in ("combat", "ghost_combat") and frame.combatants is not None:
            a, b = frame.combatants
            damage = frame.hero_damage or 0
            ghost = frame.kind == "ghost_combat"
            sides = [(a, b, "a_win", "b_win")] if ghost else [(a, b, "a_win", "b_win"), (b, a, "b_win", "a_win")]
            for seat, other, win, lose in sides:
                result = "won" if frame.outcome == win else "lost" if frame.outcome == lose else "tie"
                combats[seat][frame.turn] = {
                    "vs": other,
                    "vs_name": names[other],
                    "ghost": ghost,
                    "result": result,
                    "damage": 0 if result == "tie" else damage,
                }
        prev = frame
    for p, turns in recorder.turns.items():
        for t in turns:
            t["combat"] = combats[p].get(t["turn"]) or {"vs": None, "vs_name": None, "ghost": False, "result": "bye", "damage": 0}


@dataclass
class Files:
    replay: str
    json: str
    html: str | None


def git_head() -> str | None:
    try:
        done = subprocess.run(
            ["git", "rev-parse", "HEAD"], cwd=texts.repo_root(), capture_output=True, text=True, timeout=10, check=True
        )
        return done.stdout.strip() or None
    except (OSError, subprocess.SubprocessError):
        return None


def export_game(
    out_dir: str | Path,
    stem: str,
    replay: bytes,
    recorder: Recorder,
    log: dict[str, Any],
    human_seat: int,
) -> Files:
    """Write `<stem>.replay.pb`, `<stem>.json` and `<stem>.p<seat>.html` (with `match_replay`, if
    it is built; else the command to run is printed). `log` holds the JSON's game-level keys."""
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    replay_path = out / f"{stem}.replay.pb"
    replay_path.write_bytes(replay)
    faithful = False
    try:
        timeline = seaglass.Timeline.from_bytes(replay)
        faithful = bool(timeline.is_faithful)
        _fill_from_timeline(recorder, timeline, log["names"])
    except ValueError as e:
        print(f"warning: could not re-simulate the replay: {e}")
    record = {
        **log,
        "faithful": faithful,
        "engine": seaglass.ENGINE_VERSION,
        "commit": git_head(),
        "players": {
            str(p): {"hero": recorder.heroes.get(p), "turns": turns} for p, turns in recorder.turns.items()
        },
    }
    json_path = out / f"{stem}.json"
    json_path.write_text(json.dumps(record))
    html_path = out / f"{stem}.p{human_seat}.html"
    html: str | None = None
    binary = texts.find_binary()
    command = ["match_replay", "html", str(replay_path), "--player", str(human_seat), "-o", str(html_path)]
    if binary:
        command[0] = binary
        done = subprocess.run(command, capture_output=True, text=True)
        if done.returncode == 0 and html_path.is_file():
            html = str(html_path)
        else:
            print(f"warning: match_replay html failed: {done.stderr.strip()[-300:]}")
    else:
        print(f"match_replay is not built, so no step-through page: build it (`{texts.BUILD}`), then run\n  {' '.join(command)}")
    return Files(str(replay_path), str(json_path), html)
