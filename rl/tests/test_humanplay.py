"""Playing a lobby against the nets in a browser (`seaglass_rl.humanplay`): the bridge to the game
thread, the snapshots and their labels, the clock, the exports and the HTTP server."""

from __future__ import annotations

import http.client
import json
import random
import threading
from pathlib import Path
from typing import Any

import pytest
import seaglass

from seaglass_rl import checkpoint, play
from seaglass_rl.actions import ACTION_TO_INDEX, END_TURN_INDEX, action_from_index
from seaglass_rl.humanplay import cli, export, server as server_mod, state, texts as texts_mod
from seaglass_rl.humanplay.session import HumanSeat, Session, human_bot
from seaglass_rl.model import BattlegroundsMLP

HAVE_BINARY = texts_mod.find_binary() is not None


def tiny_checkpoint(path: Path, **args: Any) -> str:
    checkpoint.save(path, BattlegroundsMLP(hidden_dim=16, card_embed_dim=4), args=args)
    return str(path)


class Scripted(threading.Thread):
    """A human who reads the snapshots and submits random legal actions (End Turn now and then)."""

    def __init__(self, session: Session, seed: int = 0, answer: bool = True, quit_after_turn: int | None = None) -> None:
        super().__init__(daemon=True)
        self.session = session
        self.rng = random.Random(seed)
        self.answer = answer
        self.quit_after_turn = quit_after_turn
        self.states: list[dict[str, Any]] = []

    def run(self) -> None:
        since = -1
        while True:
            st = self.session.wait_for(since, 1.0)
            if st["version"] <= since:
                continue
            since = st["version"]
            self.states.append(st)
            if st["status"] in ("done", "error"):
                return
            if st["status"] == "game_over":
                self.session.request("next")
            elif self.quit_after_turn is not None and st["turn"] >= self.quit_after_turn:
                self.session.request("quit")
                return
            elif st["status"] in ("hero", "shop") and (self.answer or st["status"] == "hero"):
                actions = st["actions"]
                others = [a for a in actions if a["kind"] != "end_turn"]
                pick = self.rng.choice(actions) if not others or self.rng.random() < 0.1 else self.rng.choice(others)
                self.session.submit(pick["id"], st["version"])


def play_game(
    tmp_path: Path, opponents: list[str], seed: int = 3, games: int = 1, tx: texts_mod.Texts | None = None, **kw: Any
) -> tuple[cli.Runner, Scripted]:
    """A whole session with a scripted human; returns once the games are played and the runner has quit."""
    script = {k: kw.pop(k) for k in ("answer", "quit_after_turn") if k in kw}
    settings = cli.Settings(
        opponents=cli.parse_opponents(opponents), games=games, seed=seed, out=str(tmp_path / "out"), turn_seconds=kw.pop("turn_seconds", 0), **kw
    )
    session = Session()
    runner = cli.Runner(settings, session, tx if tx is not None else texts_mod.load())
    human = Scripted(session, seed, **script)
    worker = threading.Thread(target=runner.run, daemon=True)
    worker.start()
    human.start()
    human.join(120)
    assert not human.is_alive(), "the scripted human never saw the end"
    session.request("quit")
    worker.join(30)
    assert not worker.is_alive()
    return runner, human


def check_exports(runner: cli.Runner, human: Scripted, seat: int = 0) -> dict[str, Any]:
    (result,) = runner.results[-1:]
    files = result["files"]
    data = json.loads(Path(files["json"]).read_text())
    assert Path(files["replay"]).stat().st_size > 0
    timeline = seaglass.Timeline.load(files["replay"])
    assert timeline.is_faithful
    assert data["faithful"] and data["finished"] and data["mode"] == "human"
    for key in ("tribes", "seed", "search", "controllers", "names", "sources", "human_seat", "human_name", "turn_seconds",
                "placements", "turns", "engine", "commit", "started", "seconds", "timeouts", "human_clock", "players"):
        assert key in data, key
    assert sorted(data["placements"]) == list(range(1, 9))
    assert sorted(data["players"]) == [str(p) for p in range(8)]
    assert data["controllers"][seat] == "human" and len(data["names"]) == 8
    for p, rec in data["players"].items():
        assert rec["hero"] and rec["turns"], p
        turn = rec["turns"][0]
        for key in ("turn", "tier", "gold_left", "max_gold", "health", "board", "hand", "trinkets", "frozen", "dd_left", "actions", "combat"):
            assert key in turn, key
        assert turn["combat"]["result"] in ("won", "lost", "tie", "bye")
    assert any(t["actions"] for t in data["players"][str(seat)]["turns"])
    assert data["players"][str(seat)]["turns"][0]["actions"][0].startswith("hero ")
    assert timeline.header["meta"]["human_seat"] == str(seat)
    assert [p["name"] for p in timeline.header["players"]] == data["names"]
    if HAVE_BINARY:
        assert Path(files["html"]).name == f"{Path(files['replay']).name[: -len('.replay.pb')]}.p{seat}.html"
        assert "<html" in Path(files["html"]).read_text()[:2000].lower()
    return data


# -- Opponents ----------------------------------------------------------------------------------


def test_opponent_parsing() -> None:
    assert cli.parse_opponents(["nets/l2.pt"]) == [cli.Opponent("l2", "nets/l2.pt")]
    assert cli.checkpoint_label("runs/school/l2/latest.pt") == "l2"
    assert cli.checkpoint_label("nets/l2.pt") == "l2"
    got = cli.parse_opponents(["big=a/x.pt", "sovereign", "heuristic"])
    assert got == [cli.Opponent("big", "a/x.pt"), cli.Opponent("sovereign"), cli.Opponent("heuristic")]
    # Cycled to the 7 other seats, in order, around the human's.
    seats = cli.fill_seats(cli.parse_opponents(["nets/l2.pt"]), 3)
    assert seats[3] is None and [o.label for o in seats if o] == ["l2"] * 7
    seats = cli.fill_seats(cli.parse_opponents(["a=x.pt", "sovereign"]), 0)
    assert [o.label for o in seats[1:]] == ["a", "sovereign"] * 3 + ["a"]
    settings = cli.Settings(opponents=cli.parse_opponents(["a=x.pt", "heuristic"]), seat=1, name="me")
    assert settings.controllers == ["a", "human", "heuristic", "a", "heuristic", "a", "heuristic", "a"]
    assert settings.names[1] == "me" and settings.names[0] == "a_p0" and settings.names[2] == "heuristic_p2"
    assert settings.sources == {"a": str(Path("x.pt").resolve())}
    # The same checkpoint twice is fine; two checkpoints with one label, or a label that is a bot's, are not.
    assert len(cli.parse_opponents(["a/x.pt", "a/x.pt"])) == 2
    with pytest.raises(ValueError, match="two checkpoints"):
        cli.parse_opponents(["a/l2.pt", "b/l2.pt"])
    for bad in (["heuristic=x.pt"], ["human=x.pt"], [], ["x.pt"] * 8):
        with pytest.raises(ValueError):
            cli.parse_opponents(bad)
    with pytest.raises(ValueError):
        cli.Settings(opponents=cli.parse_opponents(["heuristic"]), seat=8)


def test_move_rules_and_curves(tmp_path: Path) -> None:
    a = tiny_checkpoint(tmp_path / "a.pt", force_curve="3:2,6:3")
    b = tiny_checkpoint(tmp_path / "b.pt", force_curve="3:2,6:3")
    c = tiny_checkpoint(tmp_path / "c.pt", force_curve="4:2")
    d = tiny_checkpoint(tmp_path / "d.pt", no_reposition=True)

    def options(opponents: list[str], **kw: Any) -> play.PlayOptions:
        return cli.play_options(cli.Settings(opponents=cli.parse_opponents(opponents), **kw))

    opts = options([a, "heuristic"])
    assert opts.keep_replays and opts.forced_curve == ((3, 2), (6, 3)) and opts.forced_controllers == ("a",)
    assert options([a, b]).forced_controllers == ("a", "b")
    assert options([a, b, "sovereign"], greedy=True).greedy_controllers == ("a", "b")
    with pytest.raises(ValueError, match="different forced curves"):
        options([a, c])
    assert options([a, c], force_curve="off").forced_curve is None
    assert options([a, c], force_curve="5:2").forced_controllers == ("a", "c")
    with pytest.raises(ValueError, match="move rules"):
        options([a, d])
    with pytest.raises(ValueError):
        options([a], force_curve="nonsense")
    searching = options([a], search=True)
    assert searching.search is not None and searching.search_controllers == ("a",)
    bots = options(["heuristic", "random"])
    assert bots.keep_replays and bots.forced_curve is None and bots.search is None
    with pytest.raises(ValueError, match="not found"):
        cli.load_models(cli.Settings(opponents=cli.parse_opponents([str(tmp_path / "missing.pt")])))


# -- The bot registration -------------------------------------------------------------------------


def test_human_bot_is_registered_only_inside_the_block() -> None:
    # `play_games` knows bots by name: if these go away, the registration must be redone.
    assert isinstance(play.BOTS, tuple) and callable(play._bot)
    bots, make = play.BOTS, play._bot
    controller = object()
    with human_bot(controller):
        assert "human" in play.BOTS and play._bot("human", 0) is controller
        assert play._bot("heuristic", 0) is not None
    assert play.BOTS == bots and play._bot is make
    with pytest.raises(RuntimeError):
        with human_bot(controller):
            raise RuntimeError("boom")
    assert play.BOTS == bots and play._bot is make and "human" not in play.BOTS


# -- Whole games ----------------------------------------------------------------------------------


def test_full_lobby_against_heuristic_bots(tmp_path: Path) -> None:
    bots = play.BOTS
    runner, human = play_game(tmp_path, ["heuristic"], seat=2, name="James")
    assert play.BOTS == bots
    data = check_exports(runner, human, seat=2)
    assert data["human_name"] == "James" and data["names"][2] == "James" and data["names"][0] == "heuristic_p0"
    assert runner.results[0]["place"] == data["placements"][2]
    statuses = [s["status"] for s in human.states]
    assert statuses[0] == "starting" and statuses[-1] == "done" and "hero" in statuses and "shop" in statuses
    final = human.states[-1]
    assert final["result"]["place"] == data["placements"][2] and len(final["result"]["placements"]) == 8
    assert [r["place"] for r in final["result"]["placements"]] == list(range(1, 9))
    # The header names the human and the opponents.
    meta = seaglass.Timeline.load(final["result"]["files"]["replay"]).header["meta"]
    assert meta["source"] == "seaglass_rl.humanplay" and meta["human_name"] == "James" and meta["opponents"] == "heuristic"


def test_full_lobby_against_a_net_and_two_games(tmp_path: Path) -> None:
    net = tiny_checkpoint(tmp_path / "tiny.pt", max_steps_per_turn=40)
    runner, human = play_game(tmp_path, [net, "random"], seed=5, games=2)
    assert len(runner.results) == 2
    statuses = [s["status"] for s in human.states]
    assert statuses.count("game_over") == 1 and statuses[-1] == "done" and statuses.count("hero") >= 2
    data = check_exports(runner, human)
    assert data["sources"] == {"tiny": str(Path(net).resolve())} and data["seed"] == 6
    assert data["controllers"] == ["human", "tiny", "random", "tiny", "random", "tiny", "random", "tiny"]
    first = json.loads(Path(runner.results[0]["files"]["json"]).read_text())
    assert first["seed"] == 5
    assert first["human_clock"]  # the time the human was waited on, by turn


def test_last_combat_matches_the_replay(tmp_path: Path) -> None:
    runner, human = play_game(tmp_path, ["heuristic"], seed=8)
    data = json.loads(Path(runner.results[0]["files"]["json"]).read_text())
    turns = {t["turn"]: t for t in data["players"]["0"]["turns"]}
    seen = 0
    for st in human.states:
        last = st.get("last_combat")
        if st["status"] != "shop" or not last:
            continue
        combat = turns[last["turn"]]["combat"]
        assert last["result"] == combat["result"]
        assert last["opponent"] == combat["vs"] and last["ghost"] == combat["ghost"]
        if last["result"] == "lost":
            assert 0 <= last["damage_taken"] <= combat["damage"] + 5
        seen += 1
    assert seen > 5
    assert any("lost to" in line or "won against" in line for line in human.states[-2]["log"])


def test_clock_ends_every_turn_of_an_absent_human(tmp_path: Path) -> None:
    runner, human = play_game(tmp_path, ["heuristic"], seed=4, answer=False, turn_seconds=0.05)
    data = json.loads(Path(runner.results[0]["files"]["json"]).read_text())
    # Every turn the human lived through timed out, and the replay says so.
    assert data["timeouts"] == [t["turn"] for t in data["players"]["0"]["turns"]] and data["timeouts"]
    meta = seaglass.Timeline.load(runner.results[0]["files"]["replay"]).header["meta"]
    assert meta["human_timeouts"] == ",".join(map(str, data["timeouts"]))
    shop = [s for s in human.states if s["status"] == "shop"]
    assert shop and shop[0]["clock"]["budget"] == 0.05 and 0 <= shop[0]["clock"]["left"] <= 0.05
    # A hero choice has no clock.
    assert human.states[1]["status"] == "hero" and human.states[1]["clock"] is None


def test_timeout_picks_the_pending_choice() -> None:
    game = play.LobbyConfig().make(1)
    seat = play.Seat(game, 0)
    human = HumanSeat(Session(), state.Tracker({"names": ["x"] * 8, "human_seat": 0}, texts_mod.Texts()), 1.0)

    def index(kind: str, i: int | None = None) -> int:
        return ACTION_TO_INDEX[(kind, i, None)]

    discover = {index("choose_discover", 0), index("choose_discover", 2)}
    assert human._timed_out(seat, 4, discover) == index("choose_discover", 0)
    both = discover | {index("choose_trinket", 1), index("choose_trinket", 3)}
    assert human._timed_out(seat, 4, both) == index("choose_trinket", 1)
    visit = {index("buy_timewarp", 0), index("exit_timewarp")}
    assert human._timed_out(seat, 6, visit) == index("exit_timewarp")
    assert human._timed_out(seat, 5, {index("buy", 0), END_TURN_INDEX}) == END_TURN_INDEX
    assert game.meta["human_timeouts"] == "4,6,5"


def test_quit_and_errors_save_the_game_so_far(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    runner, human = play_game(tmp_path, ["heuristic"], quit_after_turn=3)
    assert runner.results == [] and runner.exit_code == 0
    (stem,) = {p.name.split(".")[0] for p in (tmp_path / "out").iterdir()}
    data = json.loads((tmp_path / "out" / f"{stem}.json").read_text())
    assert data["finished"] is False and len(data["players"]) == 8 and data["turns"] >= 3
    assert (tmp_path / "out" / f"{stem}.replay.pb").is_file()
    assert seaglass.Timeline.load(str(tmp_path / "out" / f"{stem}.replay.pb")).is_faithful

    original = export.Recorder.turn_end

    def boom(self: export.Recorder, game: Any, p: int, obs: Any) -> None:
        if game.turn == 2:
            raise RuntimeError("boom")
        original(self, game, p, obs)

    monkeypatch.setattr(export.Recorder, "turn_end", boom)
    runner, human = play_game(tmp_path / "err", ["heuristic"])
    assert runner.exit_code == 1 and human.states[-1]["status"] == "error" and "boom" in human.states[-1]["message"]
    assert list((tmp_path / "err" / "out").glob("*.replay.pb"))


# -- Snapshots ------------------------------------------------------------------------------------


@pytest.mark.parametrize("with_texts", [True, False])
def test_every_legal_action_has_a_label_and_valid_refs(tmp_path: Path, with_texts: bool) -> None:
    if with_texts and not HAVE_BINARY:
        pytest.skip("match_replay is not built")
    tx = texts_mod.load() if with_texts else texts_mod.Texts()
    checked, visits = 0, set()
    for seed in (1, 2):
        _, human = play_game(tmp_path / str(seed), ["heuristic"], seed=seed, tx=tx)
        for st in human.states:
            if st["status"] not in ("hero", "shop"):
                continue
            me = st["me"]
            sizes = {
                "shop": len(me["shop"]),
                "hand": len(me["hand"]),
                "board": len(me["board"]),
                "gap": len(me["board"]) + 1,
                "slot": len(me["board"]),
                "discover": len(me["discover"] or []),
                "hero": len(me["hero_options"]),
                "trinket": len(me["trinket_options"]),
                "timewarp": len(me["timewarp"]["options"]) if me["timewarp"] else 0,
                "power": 3,
            }
            ids = [a["id"] for a in st["actions"]]
            assert ids == sorted(set(ids)) and ids
            legal = len(ids)
            for a in st["actions"]:
                assert isinstance(a["label"], str) and a["label"] and a["kind"]
                a0, a1 = action_from_index(a["id"]).args
                assert (a["kind"], a0, a1) in ACTION_TO_INDEX
                for ref in (a["src"], a["dst"]):
                    if ref is not None and ref["zone"] != "pair":
                        assert 0 <= ref["index"] < sizes[ref["zone"]] or (ref["zone"] == "power" and ref["index"] in (1, 2)), a
                if a["kind"] in ("buy", "sell", "choose_discover", "choose_hero", "choose_trinket", "buy_timewarp"):
                    assert a["src"] is not None and a["dst"] is None
                if a["kind"] == "end_turn":
                    assert a["src"] is None and a["dst"] is None
                # Moves point at a position, never at a card, so they cannot hide an Activate's target.
                assert (a["kind"] == "reposition") == (a["dst"] is not None and a["dst"]["zone"] == "slot"), a
            assert legal
            checked += 1
            if me["timewarp"]:
                visits.add((st["turn"], me["timewarp"]["major"]))
                assert me["chronum"] > 0 and any(a["kind"] == "exit_timewarp" for a in st["actions"])
                assert all(c["cost"] in (1, 2, 3) and (c["text"] or not with_texts) for c in me["timewarp"]["options"])
    assert checked > 100
    assert (6, False) in visits


def finish(game: Any, p: int) -> None:
    """Player `p`'s phase, played out: End Turn, or whatever choice is pending."""
    while not game.is_done(p):
        legal = game.legal_actions(p)
        end = [a for a in legal if a.kind == "end_turn"]
        game.step(p, (end or legal)[0])


def test_the_snapshot_reads_only_the_humans_seat() -> None:
    class Spy:
        def __init__(self, game: Any) -> None:
            self.game, self.calls = game, []

        def __getattr__(self, name: str) -> Any:
            attr = getattr(self.game, name)
            if not callable(attr):
                return attr

            def call(*args: Any, **kwargs: Any) -> Any:
                self.calls.append((name, args))
                return attr(*args, **kwargs)

            return call

    for human in (0, 5):
        game = play.LobbyConfig().make(9)
        names = [f"p{i}" for i in range(8)]
        tracker = state.Tracker({"names": names, "human_seat": human}, texts_mod.Texts())
        rng = random.Random(human)
        game.begin_phase()
        visits = []
        for turn in range(11):
            for p in game.active_players():
                if p != human:
                    finish(game, p)
            spy = Spy(game)
            if game.phase == "turn":
                for _ in range(rng.randrange(0, 4)):
                    acts = [a for a in game.legal_actions(human) if a.kind in ("buy", "refresh")]
                    if acts:
                        game.step(human, rng.choice(acts))
            legal = spy.legal_actions(human)
            snap = tracker.snapshot(spy, "shop" if game.phase == "turn" else "hero", legal=legal)
            json.dumps(snap)
            if snap["me"]["timewarp"]:
                visits.append((game.turn, snap["me"]["timewarp"]["major"]))
            players = {a[0] for _, a in spy.calls if a and isinstance(a[0], int)}
            assert players <= {human}, spy.calls
            # Hands, shops and trinkets are only the human's; the others show a name, a hero, numbers and a seen board.
            keys = {"seat", "name", "hero", "hero_text", "health", "armor", "tier", "win_streak", "alive", "place", "is_me", "is_next",
                    "is_last", "seen_turn", "seen_board"}
            assert len(snap["lobby"]["players"]) == 8
            assert all(set(p) == keys for p in snap["lobby"]["players"])
            assert snap["me"]["seat"] == human and snap["me"]["name"] == f"p{human}"
            mine = game.observe(human)
            assert [c["name"] for c in snap["me"]["shop"]] == [u.name for u in mine.shop]
            if game.phase == "turn":
                assert all(not p["seen_board"] for p in snap["lobby"]["players"] if p["is_me"])
            finish(game, human)
            game.end_phase()
            if game.done:
                break
            game.begin_phase()
        assert visits == [(6, False), (9, True)]


@pytest.mark.skipif(not HAVE_BINARY, reason="match_replay is not built")
def test_rules_texts_reach_the_cards() -> None:
    tx = texts_mod.load()
    assert tx.available and tx.note is None
    poet = next(c for c in (tx.card(i) for i in range(1, 2000)) if c and c["text"] and "Divine Shield" in c["text"])
    assert poet["activate"] == "None"
    zones = {tx.power_zone(int(pid)) for pid in tx.data["powers"]}
    assert {"none", "board", "shop"} <= zones
    assert tx.dark_discovery_price() == 3
    # Hover text: a Dark Gift's rules, a spell's, an opponent's Hero Power.
    gift = int(next(iter(tx.data["gifts"])))
    assert state.gift_view(gift, tx)["text"]
    assert tx.text(807) == "Give a minion +2/+2."
    hero = int(next(iter(tx.data["heroes"])))
    assert state.hero_power_text(hero, tx)
    runner_texts = texts_mod.load("/nonexistent/match_replay")
    assert not runner_texts.available and "cargo build" in runner_texts.note


# -- HTTP -----------------------------------------------------------------------------------------


def test_http_server(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(server_mod, "LONG_POLL", 0.3)
    page = tmp_path / "page.html"
    page.write_text("<html>hello</html>")
    out = tmp_path / "out"
    out.mkdir()
    (out / "g.json").write_text("{}")
    (tmp_path / "secret.txt").write_text("no")
    session = Session()
    srv = server_mod.Server(("127.0.0.1", 0), session, out, page)
    server_mod.serve(srv)
    port = srv.server_address[1]

    def request(method: str, path: str, body: Any = None, headers: dict | None = None) -> tuple[int, bytes]:
        conn = http.client.HTTPConnection("127.0.0.1", port, timeout=10)
        conn.request(method, path, json.dumps(body) if body is not None else None, headers or {})
        resp = conn.getresponse()
        data = resp.read()
        conn.close()
        return resp.status, data

    try:
        assert request("GET", "/") == (200, b"<html>hello</html>")
        code, data = request("GET", "/api/state")
        assert code == 200 and json.loads(data)["status"] == "starting"
        version = session.publish({"status": "shop", "actions": [{"id": END_TURN_INDEX}, {"id": 5}], "log": []})
        code, data = request("GET", f"/api/state?since={version - 1}")
        assert code == 200 and json.loads(data)["version"] == version
        # Nothing newer: the long poll ends with the same snapshot.
        assert json.loads(request("GET", f"/api/state?since={version}")[1])["version"] == version
        # A stale version, an unknown id, a wrong status and a foreign origin are refused.
        code, data = request("POST", "/api/act", {"id": 5, "version": version - 1})
        assert code == 409 and json.loads(data)["version"] == version and json.loads(data)["message"]
        assert request("POST", "/api/act", {"id": 99, "version": version})[0] == 409
        assert request("POST", "/api/act", {"id": 5, "version": version}, {"Origin": "http://evil.example"})[0] == 403
        assert request("POST", "/api/act", {"id": True, "version": version})[0] == 409
        assert request("POST", "/api/act", "[1]")[0] == 400
        assert request("POST", "/api/next", {})[0] == 409
        assert session.take(0) is None
        # A good action is queued once, and the reply is the next snapshot.
        threading.Timer(0.1, lambda: session.publish({"status": "waiting", "actions": [], "log": []})).start()
        code, data = request("POST", "/api/act", {"id": 5, "version": version})
        assert code == 200 and json.loads(data)["status"] == "waiting"
        assert session.take(1) == ("act", 5) and session.take(0) is None
        assert request("POST", "/api/act", {"id": 5, "version": version})[0] == 409
        # Files: only plain names inside the output directory.
        assert request("GET", "/files/g.json") == (200, b"{}")
        for bad in ("/files/../secret.txt", "/files/%2e%2e/secret.txt", "/files/..%2fsecret.txt", "/files//etc/passwd",
                    "/files/.hidden", f"/files/{tmp_path}/secret.txt"):
            assert request("GET", bad)[0] in (403, 404), bad
        assert request("GET", "/files/missing.json")[0] == 404
        assert request("POST", "/api/quit", {})[0] == 200 and session.quit_requested
    finally:
        srv.shutdown()
        srv.server_close()


@pytest.mark.skipif(not HAVE_BINARY, reason="match_replay is not built")
def test_live_text_numbers() -> None:
    """Card texts carry the numbers the card will use now: the Tavern spell bonus, Blood Gem
    bonuses and countdowns; the Choose One options have texts."""
    from types import SimpleNamespace

    from seaglass_rl.humanplay.livetext import live_name, live_text

    tx = texts_mod.load()
    unit = lambda card_id, name="", **kw: SimpleNamespace(**{"card_id": card_id, "name": name, "is_golden": False, "locked_turns": 0, **kw})
    flag = 986 + 1  # CHOICE_ALLIANCE_HP: "Alliance Flag (+1/+3)"
    pc = {"spell_bonus_atk": 0, "spell_bonus_hp": 1}
    # Giant Dewdrop (Patch 37.2 doubled it: +1 before)
    assert tx.text(985) == "Your Tavern spells give an extra +2 (+4 if Golden) Health this game."
    assert live_text(unit(flag), tx.text(flag), tx.stat_buffs(flag), pc) == "Give the target +1/+4."
    assert live_name(unit(flag, "Alliance Flag (+1/+3)"), tx.stat_buffs(flag), pc) == "Alliance Flag (+1/+4)"
    assert live_text(unit(flag), tx.text(flag), tx.stat_buffs(flag), {}) == "Give the target +1/+3."
    spells = [int(k) for k, c in tx.data["cards"].items() if c.get("stat_buffs") and int(k) < 973]
    flag_spell = next(i for i in spells if tx.stat_buffs(i) == [[3, 1], [1, 3]])
    assert "+3/+2" in live_text(unit(flag_spell), tx.text(flag_spell), tx.stat_buffs(flag_spell), pc)
    gem = live_text(unit(950), tx.text(950), [], {"blood_gem_bonus_atk": 1, "blood_gem_bonus_hp": 2})
    assert gem.startswith("Give a minion +2/+3")
    assert live_text(unit(952, locked_turns=2), tx.text(952), [], {}).startswith("Opens in 2 turns")
    assert live_text(unit(952, locked_turns=1), tx.text(952), [], {}).startswith("Opens in 1 turn ")


def test_token_texts_name_real_tokens() -> None:
    """Every fallback token text is keyed by a name the engine gives a token, and the page uses it."""
    from types import SimpleNamespace

    from seaglass_rl.humanplay.texts import TOKEN_TEXT, Texts

    root = Path(__file__).resolve().parents[2] / "engine" / "src" / "cards"
    source = (root / "tokens.rs").read_text() + (root / "deities.rs").read_text()
    assert [n for n in TOKEN_TEXT if f'"{n}"' not in source] == []
    fields = {k: 0 for k in ("tier", "attack", "health", "spell_cost", "counter", "locked_turns")}
    drake = SimpleNamespace(card_id=920, name="Blue Chromadrake", is_golden=False, is_spell=False, costs_health=False,
                            tribe="dragon", tribes=["dragon"], frozen=False, dark_gifts=[], tavern_tier=3, **fields)
    for k in state.KEYWORDS:
        setattr(drake, k, False)
    assert state.card_view(drake, Texts())["text"].startswith("Battlecry: Get a random 2-Cost Tavern spell")
