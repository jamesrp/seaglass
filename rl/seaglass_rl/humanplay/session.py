"""The bridge between the game thread and the HTTP thread, and the human's seat.

The game runs in a worker thread (`play.play_games`), in lockstep: the human's `act` blocks the whole
lobby until they act. The HTTP thread never touches the `LobbyGame`: it reads the latest published
snapshot (a plain dict) and puts commands on a queue.
"""

from __future__ import annotations

import contextlib
import queue
import threading
import time
from typing import Any, Callable, Iterator

from .. import play
from ..actions import END_TURN_INDEX, action_from_index
from .state import Tracker, plain_status

HUMAN = "human"
LONG_POLL = 20.0
SLICE = 0.5


class Quit(Exception):
    """The player quit: unwinds `play_games`."""


@contextlib.contextmanager
def human_bot(controller: Any) -> Iterator[None]:
    """Register `controller` as the bot "human" of `play.play_games` while the block runs.
    `play_games` knows bots by name (`play.BOTS`, `play._bot`), so both are patched and restored."""
    bots, make = play.BOTS, play._bot
    play.BOTS = bots + (HUMAN,)
    play._bot = lambda name, seed: controller if name == HUMAN else make(name, seed)
    try:
        yield
    finally:
        play.BOTS, play._bot = bots, make


class Session:
    """The latest snapshot, a long-poll for it, and the commands from the page."""

    def __init__(self) -> None:
        self._cond = threading.Condition()
        self.version = 0
        self.state: dict[str, Any] = {"version": 0, **plain_status("starting", "Starting...")}
        self._acts: queue.Queue = queue.Queue()
        self._accepted = -1
        self._command: str | None = None
        self.quit_requested = False
        # The lobby being played, for saving a partial replay.
        self.game: Any = None

    def publish(self, state: dict[str, Any]) -> int:
        """Make `state` the current snapshot (the game thread; `state` is not changed afterwards)."""
        with self._cond:
            self.version += 1
            self.state = {"version": self.version, **state}
            self._cond.notify_all()
            return self.version

    def current(self) -> dict[str, Any]:
        with self._cond:
            return self.state

    def wait_for(self, since: int, timeout: float = LONG_POLL) -> dict[str, Any]:
        """The latest snapshot once its version is above `since`, or after `timeout` seconds."""
        deadline = time.monotonic() + timeout
        with self._cond:
            while self.version <= since:
                left = deadline - time.monotonic()
                if left <= 0:
                    break
                self._cond.wait(left)
            return self.state

    def submit(self, action_id: Any, version: Any) -> tuple[bool, str | None]:
        """Queue the human's action. Refused (with the reason) if the page's `version` is stale,
        the human is not to act, or the id is not one of the snapshot's actions."""
        with self._cond:
            state = self.state
            if version != self.version or version == self._accepted:
                return False, "The game moved on: your click was for an older state."
            if state["status"] not in ("hero", "shop"):
                return False, "It is not your turn."
            if not isinstance(action_id, int) or isinstance(action_id, bool) or action_id not in {a["id"] for a in state["actions"]}:
                return False, "That action is not legal now."
            self._accepted = version
        self._acts.put(("act", action_id))
        return True, None

    def request(self, command: str) -> tuple[bool, str | None]:
        """`"next"` (only between games) or `"quit"`, from the page."""
        with self._cond:
            if command == "quit":
                self.quit_requested = True
            elif command == "next":
                if self.state["status"] != "game_over":
                    return False, "There is no next game to start."
                self._command = "next"
            else:
                return False, f"unknown command {command!r}"
            self._cond.notify_all()
        if command == "quit":
            self._acts.put(("quit", None))
        return True, None

    def take(self, timeout: float) -> tuple[str, Any] | None:
        """The next command for a waiting human seat, or None after `timeout`."""
        try:
            return self._acts.get(timeout=timeout)
        except queue.Empty:
            return None

    def drain(self) -> None:
        while self.take(0) is not None:
            pass

    def wait_command(self, stop: Callable[[], bool] = lambda: False) -> str:
        """Block until the page sends `next` or `quit` (the game thread, between games)."""
        with self._cond:
            while self._command is None and not self.quit_requested and not stop():
                self._cond.wait(SLICE)
            command = "quit" if self.quit_requested else self._command or "quit"
            self._command = None
            return command


class HumanSeat:
    """The bot `play_games` runs for the human: `act(seat)` publishes the Tavern and waits for a click.

    The clock counts only the time spent waiting here. When the turn's budget is spent, `act` plays
    for the human: the pending Trinket or Discover choice, out of the Timewarped Tavern, else End Turn."""

    def __init__(self, session: Session, tracker: Tracker, turn_seconds: float, texts_note: str | None = None) -> None:
        self.session = session
        self.tracker = tracker
        self.turn_seconds = turn_seconds
        self.timeouts: list[int] = []
        # Seconds the human was waited on, by turn.
        self.clock: dict[int, float] = {}
        self._turn = -1
        self._note = texts_note

    def _legal(self, seat: play.Seat) -> list[Any]:
        return seat.legal_actions()

    def act(self, seat: play.Seat) -> int:
        session, game, p = self.session, seat.game, seat.player
        session.game = game
        if session.quit_requested:
            raise Quit()
        in_turn = game.phase == "turn"
        turn = game.turn if in_turn else 0
        if turn != self._turn:
            self._turn = turn
            self.clock.setdefault(turn, 0.0)
        obs = seat.observe()
        ctx = game.context(p)
        if in_turn:
            self.tracker.start_turn(game, obs, ctx)
        legal = self._legal(seat)
        budget = self.turn_seconds if in_turn and self.turn_seconds > 0 else 0.0
        status = "shop" if in_turn else "hero"
        message, self._note = self._note, None
        while True:
            used = self.clock[turn]
            clock = {"budget": budget, "left": max(0.0, budget - used), "running": True} if budget else None
            state = self.tracker.snapshot(game, status, legal=legal, clock=clock, message=message, obs=obs, ctx=ctx)
            ids = {a["id"] for a in state["actions"]}
            session.publish(state)
            message = None
            while True:
                if session.quit_requested:
                    raise Quit()
                left = budget - self.clock[turn] if budget else None
                if left is not None and left <= 0:
                    return self._timed_out(seat, turn, ids)
                started = time.monotonic()
                item = session.take(SLICE if left is None else min(left, SLICE))
                self.clock[turn] += time.monotonic() - started
                if item is None:
                    continue
                kind, value = item
                if kind == "quit":
                    raise Quit()
                if value in ids and seat.is_legal(action_from_index(value)):
                    self._after(seat, value)
                    return value
                message = "That action is no longer legal."
                break

    def _after(self, seat: play.Seat, idx: int) -> None:
        """After End Turn or the hero choice the human waits for the others: say so now."""
        if idx == END_TURN_INDEX or action_from_index(idx).kind == "choose_hero":
            self.waiting(seat.game)

    def waiting(self, game: Any, message: str | None = None) -> None:
        self.session.publish(self.tracker.snapshot(game, "waiting", message=message or "Waiting for the lobby..."))

    def _timed_out(self, seat: play.Seat, turn: int, ids: set[int]) -> int:
        """The action taken for a human whose turn budget is spent."""
        if turn not in self.timeouts:
            self.timeouts.append(turn)
            seat.game.set_meta("human_timeouts", ",".join(map(str, self.timeouts)))
            self.tracker.add_log(f"Turn {turn}: out of time")
        legal = sorted(ids)
        kinds = {i: action_from_index(i).kind for i in legal}
        for kind in ("choose_trinket", "choose_discover", "exit_timewarp"):
            for i in legal:
                if kinds[i] == kind:
                    return i
        if END_TURN_INDEX in ids:
            self.waiting(seat.game, "Time is up: your turn was ended.")
            return END_TURN_INDEX
        return legal[0]
