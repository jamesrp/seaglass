"""Step 1 of the Mech toy: does it reward the human Mech comps? (`games.py`, `SEAGLASS_GAME=mech`)

A measurement: the cards are named here to ask one question of one network. The lobbies are the real
game's (no `final_turn`, no damage cap): they play to the end, in the process's game (`LobbyConfig()`
reads `$SEAGLASS_GAME`; `--armor A` overrides the Armor).

Plain arm (no `--cards`, no `--curve`): all eight seats play NET. Pushed arm: in each lobby four seats
(shuffled as in `forcebuy.py`) play NET with `--bonus` on buying and playing `--cards` (a card bonus,
`EntityTransformer(card_bonus=True)`) and/or on the forced levelling curve `--curve`
(`curriculum.CURVES`; the other four seats are left off it); the other four play NET as it is.

Per side the script saves and prints: the average place (2 standard errors over lobbies), the lobby
length (once per lobby), by turn the seats' Tavern Tier, board stats, Health plus Armor, minions of Tier
`HIGH_TIER`+ and the share still alive (with `--yardstick NAME` the mean score per scale), at the
`--turns` the share of boards that hold each watched card and each published comp's core cards, and the
Tier 5+ purchases.

    SEAGLASS_GAME=mech python toycheck.py NET SEED N OUT.json [--armor A] [--cards "C1,C2"] [--bonus 25]
                       [--curve standard] [--turns 10,12,14] [--watch "C1,C2"] [--yardstick NAME] [--workers 4]
    python toycheck.py --report OUT1.json [OUT2.json ...]
"""

import json
import os
import random
import statistics as st
import sys
import tempfile
import time
from collections import Counter

import seaglass
import torch
from lateboards import card, comp_summary, last_boards, published_comps

from seaglass_rl import checkpoint, games
from seaglass_rl.curriculum import CURVES
from seaglass_rl.features import CARD_ID_TO_IDX
from seaglass_rl.ladder import AGENT, RIVAL, checkpoint_options
from seaglass_rl.play import HIGH_TIER, GameSpec, LobbyConfig, Player
from seaglass_rl.transformer import with_card_bonus
from seaglass_rl.yardstick import YardstickSpec

COMPS = "hspulse-2026-11-30"
WATCH = ["Utility Drone", "Resourceful Robot", "Drakkari Enchanter", "Spark Snapper", "Auto Reveille", "Polarizing Beatboxer", "Glambot", "Balinda Stonehearth"]
MAX_TURN = 18


def med(xs):
    return float(st.median(xs)) if xs else None


def mean(xs):
    return float(st.mean(xs)) if xs else None


def pct(xs, q):
    xs = sorted(xs)
    return float(xs[int(round(q * (len(xs) - 1)))]) if xs else None


def buys(replay: bytes, tier_of: dict[int, int]) -> dict[int, list[tuple[int, int]]]:
    """{player: [(turn, Tier)]} of the Tier 5+ minions bought (the replay's Buy actions)."""
    with tempfile.NamedTemporaryFile(suffix=".replay.pb", delete=False) as f:
        f.write(replay)
    out: dict[int, list[tuple[int, int]]] = {}
    try:
        tl = seaglass.Timeline.load(f.name)
        turn = 0
        for i in range(len(tl)):
            e = tl[i]
            if e.turn is not None:
                turn = e.turn
            if e.kind == "act" and repr(e.action).startswith("Buy") and tier_of.get(e.card_id, 0) >= HIGH_TIER:
                out.setdefault(e.player, []).append((turn, tier_of[e.card_id]))
    finally:
        os.unlink(f.name)
    return out


def summarize(seats: list[dict], lobby_places: list[float], turns: list[int], watch: list[str], comps: list[dict], yard: bool) -> dict:
    """One side: `seats` are {"place", "stats": [TurnStat], "boards": {turn: board}, "t5": [(turn, tier)]}."""
    by_turn = {}
    for t in range(1, MAX_TURN + 1):
        rows = [s for seat in seats for s in seat["stats"] if s.turn == t]
        d = {"alive": len(rows) / len(seats) if seats else 0.0, "seats": len(rows)}
        if rows:
            d.update(
                tier_mean=mean([s.tier for s in rows]), tier_median=med([s.tier for s in rows]),
                stats_median=med([s.stats for s in rows]), health_mean=mean([s.health for s in rows]),
                minions_mean=mean([s.board for s in rows]), high_mean=mean([s.high for s in rows]),
                gold_left_mean=mean([s.gold_left for s in rows]),
            )  # fmt: skip
            ys = [s.yardstick for s in rows if s.yardstick is not None]
            if yard and ys:
                d["yardstick"] = [mean([y[k] for y in ys]) for k in range(len(ys[0]))]
        by_turn[t] = d
    at = {}
    for t in turns:
        boards = [seat["boards"][t] for seat in seats if t in seat["boards"]]
        held = [{card(u) for u in b} for b in boards]
        # A minion of no Mech type: not Mech, not neutral, and not an Amalgam (every type).
        foreign = Counter(card(u) for b in boards for u in b if u.tribe != "all" and "mech" not in u.tribes and set(u.tribes) - {"none"})
        at[t] = {
            "boards": len(boards),
            "watch": {c: mean([c in h for h in held]) for c in watch},
            "comps": comp_summary(boards, comps) if boards else [],
            "foreign_types": dict(foreign),
        }
    t5 = [seat["t5"] for seat in seats]
    first = [min(t for t, _ in b) for b in t5 if b]
    return {
        "seats": len(seats),
        "place": mean([s["place"] for s in seats]),
        # A lobby's seats on a side share its luck: the error is taken over lobbies.
        "place_2se": 2 * st.pstdev(lobby_places) / len(lobby_places) ** 0.5 if len(lobby_places) > 1 else None,
        "by_turn": by_turn,
        "at": at,
        "t5": {"per_seat": mean([len(b) for b in t5]), "median_first_turn": med(first), "seats_with": len(first)},
    }


def main(argv) -> None:
    net, seed0, n, out = argv[0], int(argv[1]), int(argv[2]), argv[3]
    opt = lambda name, default: argv[argv.index(name) + 1] if name in argv else default  # noqa: E731
    names = lambda text: [c.strip() for c in text.split(",") if c.strip()]  # noqa: E731
    cards, bonus = names(opt("--cards", "")), float(opt("--bonus", 25))
    curve_name = opt("--curve", None)
    turns = sorted(int(t) for t in names(opt("--turns", "10,12,14")))
    watch = names(opt("--watch", "")) or list(WATCH)
    watch += [c for c in cards if c not in watch]
    yard = opt("--yardstick", None)
    workers = int(opt("--workers", 4))
    by_name = {t.name: t for t in seaglass.catalog()}
    unknown = [c for c in cards + watch if c not in by_name]
    if unknown:
        raise SystemExit(f"unknown cards: {unknown}")
    if curve_name is not None and curve_name not in CURVES:
        raise SystemExit(f"--curve is a name from {', '.join(CURVES)}")
    pushed = bool(cards or curve_name)
    tier_of = {t.card_id: t.tavern_tier for t in by_name.values()}
    config = LobbyConfig(armor=int(opt("--armor", 0))) if "--armor" in argv else LobbyConfig()
    game = {"game": games.current(), "armor": config.armor, "heroes": config.heroes, "trinkets": config.trinkets,
            "dark_gifts": config.dark_gifts, "lobby_tribes": list(config.lobby_tribes), "tribes": config.tribes}  # fmt: skip
    print(f"game {game['game']} | armor {game['armor']} | heroes {game['heroes']} | lobby types {game['lobby_tribes'] or 'random ' + str(game['tribes'])}", flush=True)

    opts = checkpoint_options(net)
    opts.keep_replays = True
    opts.turn_stats = True
    if curve_name is not None:
        opts.forced_curve = CURVES[curve_name]
    if yard:
        opts.yardstick = YardstickSpec(name=yard, min_turn=min(turns), max_turn=max(turns))
    rng = random.Random(seed0)
    specs = []
    for g in range(n):
        seats = [AGENT] * 4 + [RIVAL] * 4 if pushed else [AGENT] * 8
        rng.shuffle(seats)
        specs.append(
            GameSpec(
                seed=seed0 + g, controllers=seats,
                probe_units=tuple(range(8)) if yard else (),
                unforced_units=tuple(u for u, c in enumerate(seats) if c == RIVAL) if curve_name is not None else (),
            )  # fmt: skip
        )
    comps = published_comps(COMPS)
    t0 = time.time()
    with tempfile.TemporaryDirectory() as tmp:
        pushed_net = net
        if cards:
            model, ckpt = checkpoint.load(net)
            model = with_card_bonus(model)
            with torch.no_grad():
                for c in cards:
                    model.card_bonus[CARD_ID_TO_IDX[by_name[c].card_id]] = bonus
            pushed_net = os.path.join(tmp, "boosted.pt")
            checkpoint.save(pushed_net, model, iteration=int(ckpt.get("iteration", 0)), args=ckpt.get("args"), extra=ckpt.get("extra"))
        player = Player(workers)
        try:
            results = player.play(config, specs, {AGENT: pushed_net, RIVAL: net}, opts, record=(), seed=seed0)
        finally:
            player.close()
    play_secs = time.time() - t0
    seats_of = {s.seed: s.controllers for s in specs}
    sides = ("pushed", "plain") if pushed else ("all",)
    side_of = {AGENT: "pushed", RIVAL: "plain"} if pushed else {AGENT: "all"}
    seats = {s: [] for s in sides}
    lobby_places = {s: [] for s in sides}
    lengths = []
    for r in results:
        lengths.append(r.turns)
        t5 = buys(r.replay, tier_of)
        boards = {t: last_boards(r.replay, t) for t in turns}
        mine = {s: [] for s in sides}
        for u, c in enumerate(seats_of[r.seed]):
            s = side_of[c]
            mine[s].append(r.placements[u])
            seats[s].append({
                "place": r.placements[u], "stats": r.turn_stats[u],
                "boards": {t: boards[t][u] for t in turns if u in boards[t]}, "t5": t5.get(u, []),
            })  # fmt: skip
        for s in sides:
            lobby_places[s].append(st.mean(mine[s]))
    res = {
        "net": net, "seed": seed0, "lobbies": n, "game": game, "pushed": pushed, "cards": cards, "bonus": bonus if cards else None,
        "curve": curve_name, "forced_curve": [list(x) for x in opts.forced_curve] if opts.forced_curve else None,
        "turns": turns, "watch": watch, "yardstick": yard, "comps_set": COMPS, "play_seconds": round(play_secs, 1),
        "lobby_length": {"mean": mean(lengths), "median": med(lengths), "p10": pct(lengths, 0.1), "p90": pct(lengths, 0.9), "all": lengths},
        "sides": {s: summarize(seats[s], lobby_places[s], turns, watch, comps, bool(yard)) for s in sides},
    }  # fmt: skip
    with open(out, "w") as f:
        json.dump(res, f, indent=1)
    print(report([json.loads(json.dumps(res))]))
    print(f"played in {play_secs:.0f}s, {time.time() - t0:.0f}s with the summaries", flush=True)


# -- The report ---------------------------------------------------------------------------------


def f1(x, w=1):
    return "-" if x is None else f"{x:.{w}f}"


def table(cols: list[str], rows: list[tuple[str, list[str]]], lw: int = 22, cw: int = 9) -> list[str]:
    out = [" " * lw + "".join(c[:cw].rjust(cw + 1) for c in cols)]
    for label, cells in rows:
        out.append(label[:lw].ljust(lw) + "".join(c.rjust(cw + 1) for c in cells))
    return out


def report(results: list[dict]) -> str:
    lines, cols, sums = [], [], []
    for i, r in enumerate(results):
        g = r["game"]
        arm = "push" if r["pushed"] else "plain"
        what = ", ".join(x for x in (f"bonus {r['bonus']:g} on {', '.join(r['cards'])}" if r["cards"] else "", f"curve {r['curve']}" if r["curve"] else "") if x)
        L = r["lobby_length"]
        lines.append(
            f"[{i + 1}] {arm}: {r['lobbies']} lobbies, seed {r['seed']}, {os.path.basename(r['net'])} | game {g['game']}, armor {g['armor']},"
            f" heroes {g['heroes']}, types {','.join(g['lobby_tribes']) or 'random'}" + (f" | {what}" if what else "")
            + (f" | yardstick {r['yardstick']}" if r["yardstick"] else "") + f" | {r.get('play_seconds', '?')}s"
        )  # fmt: skip
        lines.append(f"    lobby length (turns): mean {L['mean']:.1f}, median {L['median']:g}, 10th {L['p10']:g}, 90th {L['p90']:g}")
        for side, s in r["sides"].items():
            cols.append(f"[{i + 1}]{side}"[:9])
            sums.append((r, s))
    rows = [("average place", [f1(s["place"], 2) for _, s in sums]),
            ("  2 se over lobbies", [f1(s["place_2se"], 2) for _, s in sums]),
            ("seats", [str(s["seats"]) for _, s in sums]),
            ("T5+ buys per seat", [f1(s["t5"]["per_seat"], 2) for _, s in sums]),
            ("  median 1st-buy turn", [f1(s["t5"]["median_first_turn"], 0) for _, s in sums]),
            ("  seats with a buy", [str(s["t5"]["seats_with"]) for _, s in sums])]  # fmt: skip
    lines += [""] + table(cols, rows)

    def turn_block(title, key, fmt):
        rows = []
        for t in range(1, MAX_TURN + 1):
            cells = []
            for _, s in sums:
                d = s["by_turn"][str(t)] if str(t) in s["by_turn"] else s["by_turn"][t]
                cells.append(fmt(d) if key in d else "-")
            if any(c != "-" for c in cells):
                rows.append((f"turn {t}", cells))
        return ["", title] + table(cols, rows, lw=8)

    def get(d, k):
        return d[k]

    lines += turn_block("share of the side's seats alive (seats)", "alive", lambda d: f"{d['alive']:.0%}")
    lines += turn_block("Tavern Tier mean/median", "tier_mean", lambda d: f"{d['tier_mean']:.1f}/{d['tier_median']:g}")
    lines += turn_block("median board stats", "stats_median", lambda d: f"{d['stats_median']:,.0f}")
    lines += turn_block("mean minions / of Tier 5+", "minions_mean", lambda d: f"{d['minions_mean']:.1f}/{d['high_mean']:.1f}")
    lines += turn_block("mean Health + Armor", "health_mean", lambda d: f"{d['health_mean']:.1f}")
    if any(s["by_turn"][t].get("yardstick") for _, s in sums for t in s["by_turn"]):
        scales = next(s["by_turn"][t]["yardstick"] for _, s in sums for t in s["by_turn"] if s["by_turn"][t].get("yardstick"))
        lines += turn_block(f"yardstick mean score ({len(scales)} scales: 1.0, 0.1)", "yardstick", lambda d: "/".join(f"{x:.2f}" for x in d["yardstick"]))

    # Boards at the --turns: the union of every file's turns.
    all_turns = sorted({t for r in results for t in r["turns"]})
    bcols = [f"{c}@{t}" for t in all_turns for c in cols]
    pairs = [(t, s) for t in all_turns for _, s in sums]

    def cell(s, t, f):
        d = s["at"].get(str(t))
        return f(d) if d and d["boards"] else "-"

    lines += ["", "boards at the --turns (cols: side@turn): boards counted"]
    lines += table(bcols, [("boards", [cell(s, t, lambda d: str(d["boards"])) for t, s in pairs])], lw=24, cw=12)
    lines += ["", "share of boards holding each watched card"]
    watch = []
    for r in results:
        watch += [c for c in r["watch"] if c not in watch]
    wrows = [(c, [cell(s, t, lambda d: f"{d['watch'][c]:.0%}" if c in d["watch"] else "-") for t, s in pairs]) for c in watch]
    lines += table(bcols, wrows, lw=24, cw=12)
    lines += ["", "off-type minions (no Mech type, not neutral or Amalgam) on the boards"]
    lines += table(bcols, [("copies", [cell(s, t, lambda d: str(sum(d["foreign_types"].values()))) for t, s in pairs])], lw=24, cw=12)

    lines += ["", f"published comps ({results[0]['comps_set']}): share of boards holding every core card (cards held on average); those above zero and the Mech comps"]
    names = []
    for _, s in sums:
        for d in s["at"].values():
            for c in d["comps"]:
                if c["comp"] not in names:
                    names.append(c["comp"])

    def comp(s, t, name):
        d = s["at"].get(str(t))
        c = next((c for c in d["comps"] if c["comp"] == name), None) if d else None
        return "-" if c is None else f"{c['all']:.0%}({c['held']:.1f})"

    crows = []
    for name in names:
        cells = [comp(s, t, name) for t, s in pairs]
        shares = [c["all"] for _, s in sums for d in s["at"].values() for c in d["comps"] if c["comp"] == name]
        if name.startswith("Mech") or any(x > 0 for x in shares):
            crows.append((name, cells))
    lines += table(bcols, crows, lw=24, cw=12)
    return "\n".join(lines)


if __name__ == "__main__":
    if sys.argv[1] == "--report":
        print(report([json.load(open(p)) for p in sys.argv[2:]]))
    else:
        main(sys.argv[1:])
