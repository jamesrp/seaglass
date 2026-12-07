"""`python -m seaglass_rl.humanplay OPPONENT [OPPONENT ...] [options]`: parse the lobby, play the
games one after another in a worker thread and serve the page."""

from __future__ import annotations

import argparse
import dataclasses
import datetime
import itertools
import os
import sys
import threading
import time
import traceback
import webbrowser
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import seaglass

from .. import checkpoint, play
from ..curriculum import parse_curve
from ..ladder import _RULES, checkpoint_options
from . import export, texts as texts_mod
from .server import Server, serve
from .session import HUMAN, HumanSeat, Quit, Session, human_bot
from .state import Tracker, ordinal, plain_status

SEATS = 8


# -- The opponents ------------------------------------------------------------------------------


@dataclass(frozen=True)
class Opponent:
    """What fills a seat: a bot (`path` is None) or a checkpoint. `label` is its `play_games`
    controller name."""

    label: str
    path: str | None = None


def checkpoint_label(path: str) -> str:
    """`runs/school/l2/latest.pt` -> `l2`; `nets/l2.pt` -> `l2`."""
    p = Path(path)
    if p.name == "latest.pt" and p.parent.name:
        return p.parent.name
    return p.stem


def parse_opponent(text: str) -> Opponent:
    """A bot name, a checkpoint path, or `LABEL=PATH`."""
    if text in play.BOTS and text != HUMAN:
        return Opponent(text)
    label, path = text.split("=", 1) if "=" in text else (None, text)
    if not path:
        raise ValueError(f"{text!r}: no checkpoint path")
    label = label or checkpoint_label(path)
    if not label:
        raise ValueError(f"{text!r}: cannot make a label from this path, write LABEL=PATH")
    if label in play.BOTS or label == HUMAN:
        raise ValueError(f"{text!r}: the label {label!r} is a bot's name (or the human's)")
    return Opponent(label, path)


def parse_opponents(texts: list[str]) -> list[Opponent]:
    """The opponents as given. Two different paths with one label are an error."""
    if not texts:
        raise ValueError("name at least one opponent: a checkpoint, LABEL=PATH or a bot (" + ", ".join(play.BOTS) + ")")
    if len(texts) > SEATS - 1:
        raise ValueError(f"{len(texts)} opponents for {SEATS - 1} seats")
    opponents = [parse_opponent(t) for t in texts]
    paths: dict[str, str] = {}
    for o in opponents:
        if o.path is None:
            continue
        here = os.path.abspath(o.path)
        if paths.setdefault(o.label, here) != here:
            raise ValueError(f"two checkpoints are called {o.label!r} ({paths[o.label]} and {here}): give one a LABEL=")
    return opponents


def fill_seats(opponents: list[Opponent], human_seat: int) -> list[Opponent | None]:
    """The 8 seats: the human's is None, the others take the list cycled, in order."""
    cycle = itertools.cycle(opponents)
    return [None if s == human_seat else next(cycle) for s in range(SEATS)]


# -- The lobby ----------------------------------------------------------------------------------


@dataclass
class HumanLobbyConfig(play.LobbyConfig):
    """The lobby's rules with the players' names and extra replay header entries."""

    names: tuple[str, ...] = ()
    extra_meta: tuple[tuple[str, str], ...] = ()
    # The browser page has no Timewarped Tavern UI yet, so human games play without it.
    timewarp: bool = False

    def make(self, seed: int, meta: dict[str, str] | None = None) -> seaglass.LobbyGame:
        return seaglass.LobbyGame(
            players=self.players,
            duos=self.duos,
            seed=seed,
            max_turns=self.max_turns,
            heroes=self.heroes,
            hero_offers=self.hero_offers,
            trinkets=self.trinkets,
            dark_gifts=self.dark_gifts,
            timewarp=self.timewarp,
            catalog=self.catalog,
            first_fighter_switch_chance=self.first_fighter_switch_chance,
            avoid_recent=self.avoid_recent,
            damage_caps=self.damage_caps,
            flat_damage_cap=self.flat_damage_cap,
            turn_timer=self.turn_timer,
            action_ms=self.action_ms,
            tribes=self.tribes,
            names=list(self.names) or None,
            meta={**(meta or {}), **dict(self.extra_meta)},
        )


@dataclass
class Settings:
    """What the command line asked for."""

    opponents: list[Opponent]
    games: int = 1
    seed: int = 0
    seat: int = 0
    name: str = "human"
    turn_seconds: float = 0.0
    out: str = "human_games"
    greedy: bool = False
    force_curve: str = "checkpoint"
    search: bool = False
    threads: int = 2
    seats: list[Opponent | None] = field(init=False)

    def __post_init__(self) -> None:
        if not 0 <= self.seat < SEATS:
            raise ValueError(f"--seat is 0..{SEATS - 1}")
        if self.games < 1:
            raise ValueError("--games is at least 1")
        if self.turn_seconds < 0:
            raise ValueError("--turn-seconds is 0 (no clock) or more")
        self.seats = fill_seats(self.opponents, self.seat)

    @property
    def controllers(self) -> list[str]:
        return [HUMAN if o is None else o.label for o in self.seats]

    @property
    def names(self) -> list[str]:
        return [self.name if o is None else f"{o.label}_p{s}" for s, o in enumerate(self.seats)]

    @property
    def sources(self) -> dict[str, str]:
        """Each checkpoint label's absolute path."""
        return {o.label: os.path.abspath(o.path) for o in self.opponents if o.path is not None}


def play_options(settings: Settings) -> play.PlayOptions:
    """The move rules of the first checkpoint (the others must agree), with the replay notes kept,
    the forced curve per checkpoint, and the options of the command line."""
    sources = settings.sources
    options = play.PlayOptions()
    if sources:
        mine = {label: checkpoint_options(path) for label, path in sources.items()}
        first = next(iter(mine.values()))
        for label, other in mine.items():
            diff = [r for r in _RULES if getattr(first, r) != getattr(other, r)]
            if diff:
                raise ValueError(f"the checkpoints play under different move rules ({', '.join(diff)}): {label}")
        options = first
        labels = tuple(sources)
        if settings.force_curve == "off":
            curve, forced = None, None
        elif settings.force_curve == "checkpoint":
            curves = {label: tuple(o.forced_curve) for label, o in mine.items() if o.forced_curve}
            if len(set(curves.values())) > 1:
                raise ValueError("the checkpoints are on different forced curves: pass --force-curve off or a curve")
            curve, forced = next(iter(curves.values()), None), tuple(curves) or None
        else:
            curve, forced = parse_curve(settings.force_curve), labels
        options = dataclasses.replace(options, forced_curve=curve, forced_controllers=forced)
        if settings.greedy:
            options = dataclasses.replace(options, greedy_controllers=labels)
        if settings.search:
            from ..search import SearchSpec

            options = dataclasses.replace(options, search=SearchSpec(), search_controllers=labels)
    return dataclasses.replace(options, keep_replays=True)


def load_models(settings: Settings) -> dict[str, Any]:
    """Each checkpoint once, on the CPU, with its own random stream for sampling."""
    models = {}
    for k, (label, path) in enumerate(settings.sources.items()):
        if not os.path.isfile(path):
            raise ValueError(f"checkpoint not found: {path}")
        model, _ = checkpoint.load(path)
        model._np_rng = np.random.default_rng(settings.seed + k)
        models[label] = model
    return models


# -- Playing ------------------------------------------------------------------------------------


class Runner:
    """Plays the games one after another (the worker thread), publishing to the `Session`."""

    def __init__(self, settings: Settings, session: Session, tx: texts_mod.Texts | None = None, models: dict | None = None) -> None:
        self.settings = settings
        self.session = session
        self.texts = tx if tx is not None else texts_mod.load()
        self.options = play_options(settings)
        self.models = models if models is not None else load_models(settings)
        self.exit_code = 0
        # One entry per game played: its files and placements.
        self.results: list[dict[str, Any]] = []

    def run(self) -> int:
        """Play every game, then wait for the page to quit. Saves what exists on a quit or an error."""
        s = self.settings
        self.session.publish(plain_status("starting", self.texts.note or "Starting..."))
        try:
            for i in range(s.games):
                last = i == s.games - 1
                self.play_one(i, last)
                if not last and self.session.wait_command() == "quit":
                    return self.exit_code
            self.session.wait_command()
        except Quit:
            self.save_partial("quit")
        except Exception:
            self.exit_code = 1
            text = traceback.format_exc()
            print(text, file=sys.stderr)
            self.save_partial("error")
            self.session.publish(plain_status("error", text))
            self.session.wait_command()
        return self.exit_code

    def info(self, index: int, seed: int) -> dict[str, Any]:
        s = self.settings
        return {"index": index + 1, "of": s.games, "seed": seed, "tribes": [], "human_seat": s.seat, "names": s.names}

    def play_one(self, index: int, last: bool) -> None:
        s, session = self.settings, self.session
        seed = s.seed + index
        started = datetime.datetime.now()
        t0 = time.monotonic()
        stem = f"{started:%Y%m%d-%H%M%S}_seed{seed}"
        info = self.info(index, seed)
        self.stem, self.started, self.t0, self.seed = stem, started, t0, seed
        session.game = None
        session.drain()
        session.publish(plain_status("starting", f"Starting game {index + 1} of {s.games}...", info))
        tracker = Tracker(info, self.texts)
        human = HumanSeat(session, tracker, s.turn_seconds, self.texts.note)
        recorder = export.Recorder(SEATS)
        self.tracker, self.human, self.recorder = tracker, human, recorder
        spectated = [0]

        def on_turn_end(g: int, p: int, game: Any, obs: Any) -> None:
            recorder.turn_end(game, p, obs)
            tracker.turn_end(game, p, obs)
            if p == s.seat and session.current()["status"] in ("hero", "shop"):
                human.waiting(game)
            if game.placements[s.seat] is not None and spectated[0] != game.turn:
                spectated[0] = game.turn
                tracker.knockouts(game)
                place = game.placements[s.seat]
                message = f"You finished {ordinal(place)}. Finishing the lobby..."
                session.publish(tracker.snapshot(game, "spectating", message=message))

        meta = (
            ("source", "seaglass_rl.humanplay"),
            ("human_seat", str(s.seat)),
            ("human_name", s.name),
            ("turn_seconds", f"{s.turn_seconds:g}"),
            ("opponents", ",".join(f"{o.label}={o.path}" if o.path else o.label for o in dict.fromkeys(s.opponents))),
            ("commit", export.git_head() or ""),
        )
        config = HumanLobbyConfig(names=tuple(s.names), extra_meta=meta)
        spec = play.GameSpec(seed=seed, controllers=s.controllers)
        print(f"Game {index + 1} of {s.games}: seed {seed}, you are seat {s.seat} ({s.name})", flush=True)
        with human_bot(human):
            (res,) = play.play_games(config, [spec], self.models, self.options, record=(), on_turn_end=on_turn_end)
        game = session.game
        files = self.export(res.replay, res.placements, res.turns, True, game)
        placements = [
            {"seat": q, "name": s.names[q], "hero": recorder.heroes.get(q), "place": res.placements[q]} for q in range(SEATS)
        ]
        placements.sort(key=lambda row: row["place"])
        result = {
            "place": res.placements[s.seat],
            "placements": placements,
            "files": {"replay": files.replay, "json": files.json, "html": files.html},
            "html_url": f"/files/{Path(files.html).name}" if files.html else None,
        }
        self.results.append(result)
        print(f"  you finished {ordinal(res.placements[s.seat])} of {SEATS}", flush=True)
        for label, path in (("replay", files.replay), ("json", files.json), ("page", files.html)):
            print(f"  {label}: {path or '(not written)'}", flush=True)
        status = "done" if last else "game_over"
        message = "All games played." if last else f"Game {index + 1} of {s.games} is over."
        try:
            state = tracker.snapshot(game, status, message=message, result=result)
        except Exception:
            state = plain_status(status, message, info, result=result)
        session.publish(state)

    def export(self, replay: bytes, placements: list, turns: int, finished: bool, game: Any) -> export.Files:
        s = self.settings
        log = {
            "tribes": list(game.tribes),
            "seed": self.seed,
            "mode": "human",
            "search": "default" if s.search else "none",
            "controllers": s.controllers,
            "names": s.names,
            "sources": s.sources,
            "human_seat": s.seat,
            "human_name": s.name,
            "turn_seconds": s.turn_seconds,
            "placements": list(placements),
            "turns": turns,
            "finished": finished,
            "started": self.started.isoformat(timespec="seconds"),
            "seconds": round(time.monotonic() - self.t0, 1),
            "timeouts": list(self.human.timeouts),
            "human_clock": {str(t): round(v, 1) for t, v in sorted(self.human.clock.items()) if t > 0},
        }
        return export.export_game(s.out, self.stem, replay, self.recorder, log, s.seat)

    def save_partial(self, why: str) -> None:
        """Save the game in progress (a quit or an error): its replay so far and its JSON."""
        game = self.session.game
        if game is None or game.done:
            return
        try:
            files = self.export(bytes(game.replay_bytes()), list(game.placements), game.turn, False, game)
            print(f"{why}: saved the unfinished game: {files.replay}, {files.json}", flush=True)
        except Exception:
            traceback.print_exc()


# -- Command line ---------------------------------------------------------------------------------


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="python -m seaglass_rl.humanplay",
        description="Play one seat of an 8-player Solo lobby against checkpoints and rule bots, in a browser.",
    )
    p.add_argument(
        "opponents",
        nargs="+",
        metavar="OPPONENT",
        help="a checkpoint path, LABEL=PATH, or a bot (" + ", ".join(play.BOTS) + "); the list is cycled to fill the 7 other seats",
    )
    p.add_argument("--games", type=int, default=1, help="lobbies to play one after another (default 1)")
    p.add_argument("--seed", type=int, default=None, help="game i uses seed S + i (default: from the clock, printed)")
    p.add_argument("--seat", type=int, default=0, help="your seat, 0..7 (default 0)")
    p.add_argument("--name", default="human", help="your name in the replay (default human)")
    p.add_argument(
        "--turn-seconds",
        type=float,
        default=0.0,
        help="your wall-clock budget per turn, e.g. 90 for the engine's turn timer (default 0: no clock)",
    )
    p.add_argument("--out", default="human_games", help="where the exports go (default human_games)")
    p.add_argument("--port", type=int, default=8765, help="0: any free port (default 8765)")
    p.add_argument("--host", default="127.0.0.1", help="the address to bind (default 127.0.0.1, this machine only)")
    p.add_argument("--no-browser", action="store_true", help="do not open the page")
    p.add_argument("--greedy", action="store_true", help="the nets take their most likely action (default: they sample)")
    p.add_argument("--force-curve", default="checkpoint", metavar="checkpoint|off|CURVE", help="as `ladder rate` (default checkpoint)")
    p.add_argument("--search", action="store_true", help="the nets search inside their turns (slow: every action of yours waits for them)")
    p.add_argument("--threads", type=int, default=2, help="torch threads (default 2)")
    return p


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        opponents = parse_opponents(args.opponents)
        seed = args.seed if args.seed is not None else int(time.time()) % 1_000_000_000
        settings = Settings(
            opponents=opponents,
            games=args.games,
            seed=seed,
            seat=args.seat,
            name=args.name,
            turn_seconds=args.turn_seconds,
            out=args.out,
            greedy=args.greedy,
            force_curve=args.force_curve,
            search=args.search,
            threads=args.threads,
        )
        import torch

        torch.set_num_threads(max(1, args.threads))
        session = Session()
        runner = Runner(settings, session)
    except ValueError as e:
        parser.error(str(e))
    if args.search:
        print("warning: with --search every action you take waits for the nets' searches", file=sys.stderr)
    if runner.texts.note:
        print(f"note: {runner.texts.note}", file=sys.stderr)
    print(f"seed {seed}; seats: " + ", ".join(f"{s}:{n}" for s, n in enumerate(settings.names)))
    server = Server((args.host, args.port), session, settings.out)
    serve(server)
    print(f"Open {server.url} (Ctrl-C to stop)", flush=True)
    worker = threading.Thread(target=runner.run, name="humanplay-game", daemon=True)
    worker.start()
    if not args.no_browser:
        webbrowser.open(server.url)
    try:
        while worker.is_alive():
            worker.join(0.2)
    except KeyboardInterrupt:
        print("\nStopping...", flush=True)
        session.request("quit")
        worker.join()
    finally:
        server.shutdown()
        server.server_close()
    return runner.exit_code
