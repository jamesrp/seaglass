"""The prize check: from which turn does a build of the build finder beat a network, and what does
it cost to get there?

The build finder (`tools/src/build_finder/`) reports what a warband grows to when it is handed over
whole and played by the finder's own turn planner. This script puts those boards against the boards a
network (NET) makes in its own lobbies. It takes the finder's cores (`cores`, from a published table or
a `--json` report), has `build_boards` roll each one out for the minion types of the lobby it is used
in, and measures three things, each from a handover turn: the turn the seat is given the core, fresh
and not Golden, on Tavern Tier 6.

    fights    the build's board of each turn against the boards of the seats still in on that turn, in
              lobbies the build is not in: win rate, and the damage of a loss and of a win
    lobbies   one seat of the lobby fights with the build's boards from the handover turn on
              (`LobbyGame.set_warband`), the other seven are the network: its final place. With
              `--stall K` the seat's board stands still for the K turns before the handover, as if
              it spent them on getting there
    pilot     one seat is given the core (`GameSpec.handovers`) and the network plays it from there,
              with no training: its final place, and its board against the planner's. With `--missing K`
              the seat gets the core without K of its cards, drawn at random (the same first cards for
              every K), and with `--tier T` it stands on a lower Tavern Tier: what an unfinished engine
              is worth, and whether the network finishes it. With `--keep` the seat keeps its own
              strongest minions in the free places

`plain` is the same seat of the same lobbies with nothing handed over. It also counts the most cards of
any one engine of the file on the seat's own board, which says whether the network goes for engines by itself.
With `--curve 7:4,8:5` that seat alone levels on a forced curve (`curriculum.py`): what the Tavern Tiers an
engine needs cost it. `pilot --missing 99 --tier T --keep` is the other side, the Tier for nothing.

What makes the build's boards a ceiling: the planner buys what the shop odds give on average, not what
a shop shows, its combats on the way are against a sparring board, and nobody else takes its cards.

    python prize.py cores TABLE.md|REPORT.json CORES.json
    python prize.py run NET CORES.json OUT.json --mode fights|lobbies|pilot|plain [--turn 10]
                    [--stall 0] [--missing 0] [--tier 6] [--keep] [--curve TURN:TIER,...] [--seed 9400000] [--games 200] [--ranks 1-10] [--workers 4] [--chunk 10]
    python prize.py report OUT.json [OUT.json ...]
"""

import argparse
import dataclasses
import json
import multiprocessing as mp
import os
import random
import re
import statistics as st
import subprocess
import sys
import tempfile
from collections import Counter, defaultdict
from pathlib import Path

import seaglass
from seaglass_rl.curriculum import parse_curve
from seaglass_rl.play import GameSpec, Handover, LobbyConfig, play_games

REPO = Path(__file__).resolve().parents[3]
BUILD_BOARDS = os.environ.get("BUILD_BOARDS", str(REPO / "target/release/build_boards"))
NET = "net"
TURNS = 12  # of a rollout: a build handed over on turn 8 is followed to turn 19
FIGHTS = 4  # of one build's board against one seat's


# -- The finder's cores ---------------------------------------------------------------------------


def cores_of(path: str) -> list[dict]:
    """The finder's builds in `path` (its Markdown table or its JSON report) as cores: the rank, the
    label, the minion types it needs, its cards, and the card held in hand until `lock_turn`."""
    ids = {}
    for t in seaglass.catalog("full"):
        ids.setdefault(t.name, t.card_id)
    text = Path(path).read_text(encoding="utf-8")
    out = []
    if path.endswith(".json"):
        for b in json.loads(text)["builds"]:
            hold = ids[b["ramp_in_hold"]] if b.get("ramp_in_hold") else None
            out.append(
                dict(rank=b["rank"], name=b["label"], required=b["required_tribes"], core=b["core"], hold=hold, lock_turn=b["ramp_in_lock_turn"])
            )
        return out
    for part in text.split("\n### #")[1:]:
        rank, name = part.split("\n", 1)[0].split(". ", 1)
        required = re.search(r"5-Tribe Eval Lobby:\*\* ([a-z, ]+)", part).group(1).strip().split(", ")
        hold = re.search(r"hold ([^)]*?) in hand T1-(\d+)", part)
        core = []
        for row in part.split("| Pos |", 1)[1].split("\n\n", 1)[0].split("\n")[2:]:
            card = re.sub(r"\s*\[Golden\]", "", row.strip("|").split("|")[1]).strip()
            if card in ids:  # a held Tavern spell is not part of the core
                core.append(ids[card])
        out.append(
            dict(
                rank=int(rank),
                name=name,
                required=required,
                core=core,
                hold=ids[hold.group(1)] if hold else None,
                lock_turn=int(hold.group(2)) + 1 if hold else 0,
            )
        )
    return out


def rollouts(jobs: list[dict], seed: int, threads: int, turns: int = TURNS) -> list[dict]:
    """`build_boards` for every core of `jobs` (each with its lobby's `tribes`), in order."""
    with tempfile.TemporaryDirectory() as d:
        a, b = f"{d}/cores.json", f"{d}/boards.jsonl"
        Path(a).write_text(json.dumps(jobs), encoding="utf-8")
        cmd = [BUILD_BOARDS, a, b, "--samples", "1", "--turns", str(turns), "--seed", str(seed), "--threads", str(threads)]
        subprocess.run(cmd, check=True)
        with open(b, encoding="utf-8") as f:
            return [json.loads(line) for line in f]


# -- Playing --------------------------------------------------------------------------------------

_MODEL = {}


def _model(path: str):
    if path not in _MODEL:
        import torch

        from seaglass_rl import checkpoint
        from seaglass_rl.ladder import checkpoint_options

        torch.set_num_threads(1)
        _MODEL[path] = (checkpoint.load(path)[0], checkpoint_options(path))
    return _MODEL[path]


def total(board) -> int:
    return sum(u.attack + u.health for u in board)


def core_left(core, board) -> int:
    """How many of the cards of `core` are still on `board`; a Golden minion stands for three."""
    have = Counter()
    for u in board:
        have[u.card_id] += 3 if u.is_golden else 1
    return sum(min(n, have[c]) for c, n in Counter(core).items())


def fight(a, b, seed: int) -> int:
    """The damage Tavern `a` deals the hero of `b` (negative: takes) in one uncapped fight."""
    r = a.copy().resolve_combat_with(b.copy(), seed)
    return {"a_win": r.hero_damage, "b_win": -r.hero_damage, "draw": 0}[r.outcome]


def _chunk(job: tuple) -> list[dict]:
    net, mode, turn, stall, missing, tier, keep, curve, items = job
    model, opts = _model(net)
    if curve:
        opts = dataclasses.replace(opts, forced_curve=parse_curve(curve))
    states = []
    for it in items:
        r = it["rollout"]
        states.append([seaglass.TavernGame.from_state(t) for t in r["turns"]] if r else [])
    rows = [
        dict(seed=it["seed"], seat=it["seat"], build=it["build"], mode=mode, turn=turn, stall=stall, seats=[], fights=[], core=[], near=[]) for it in items
    ]
    frozen = {}

    def on_turn_end(g, p, game, obs):
        it, row, now = items[g], rows[g], game.turn
        mine = p == it["seat"]
        if mode == "fights":
            own = game.belief_tavern(p, 0)
            row["seats"].append((now, obs.tavern_tier, total(obs.board), obs.health + obs.armor))
            for start in range(turn, now + 1):
                k = now - start
                if k < len(states[g]) and obs.board:
                    hits = [fight(states[g][k], own, it["seed"] * 31 + now * 1_009 + p * 101 + start * 7 + i) for i in range(FIGHTS)]
                    row["fights"].append((start, now, hits))
            return
        if not mine:
            return
        if mode == "lobbies":
            if stall and now == turn - stall - 1:
                frozen[g] = game.belief_tavern(p, 0)
            if turn - stall <= now < turn and g in frozen:
                game.set_warband(p, frozen[g])
            elif 0 <= now - turn < len(states[g]):
                game.set_warband(p, states[g][now - turn])
        seen = game.observe(p)
        row["seats"].append((now, seen.tavern_tier, total(seen.board), seen.health + seen.armor))
        if mode == "pilot" and now >= turn:
            row["core"].append(core_left(it["rollout"]["board"], seen.board))
        if mode == "plain" and now >= turn:
            row["near"].append(max(core_left(c, seen.board) for c in it["cores"]))

    specs = []
    for it in items:
        gifts = ()
        if mode == "pilot":
            r = it["rollout"]
            given = [("board", c) for c in r["board"]] + [("hand", c) for c in r["hand"]]
            gone = set(random.Random(it["seed"]).sample(range(len(given)), len(given))[:missing])
            board, hand = (tuple((c, False) for i, (to, c) in enumerate(given) if to == part and i not in gone) for part in ("board", "hand"))
            gifts = (Handover(it["seat"], turn, board, hand, tier, keep),)
        specs.append(GameSpec(seed=it["seed"], controllers=[NET] * 8, handovers=gifts, unforced_units=tuple(u for u in range(8) if u != it["seat"])))
    for row, res, sts in zip(rows, play_games(LobbyConfig(), specs, {NET: model}, opts, record=(), on_turn_end=on_turn_end), states):
        row["place"], row["turns"] = res.placements[row["seat"]], res.turns
        row["planner"] = [total(t.observe().board) for t in sts]
    return rows


def run(args) -> None:
    if (args.missing or args.tier != 6 or args.keep) and args.mode != "pilot":
        raise SystemExit("--missing, --tier and --keep are for --mode pilot")
    if args.curve and args.mode != "plain":
        raise SystemExit("--curve is for --mode plain")
    lo, hi = (int(x) for x in args.ranks.split("-"))
    cores = [c for c in json.loads(Path(args.cores).read_text(encoding="utf-8")) if lo <= c["rank"] <= hi]
    items, skipped, seed = [], 0, args.seed
    while len(items) < args.games:
        # The lobbies are the same for every mode and turn of a seed: a lobby with no build is skipped.
        tribes = list(LobbyConfig().make(seed).tribes)
        rng = random.Random(seed)
        fits = [c for c in cores if set(c["required"]) <= set(tribes)]
        if fits:
            c = rng.choice(fits)
            items.append(dict(seed=seed, seat=rng.randrange(8), build=c["rank"], job=dict(c, tribes=tribes)))
            if args.mode == "plain":
                items[-1]["cores"] = [x["core"] for x in fits]
        else:
            skipped += 1
        seed += 1
    rolled = rollouts([it.pop("job") for it in items], args.seed, args.workers) if args.mode != "plain" else [None] * len(items)
    for it, r in zip(items, rolled):
        it["rollout"] = r
    jobs = [(args.net, args.mode, args.turn, args.stall, args.missing, args.tier, args.keep, args.curve, items[i : i + args.chunk]) for i in range(0, len(items), args.chunk)]
    if args.workers > 1:
        with mp.get_context("spawn").Pool(args.workers) as pool:
            rows = [r for part in pool.imap(_chunk, jobs) for r in part]
    else:
        rows = [r for j in jobs for r in _chunk(j)]
    out = dict(net=args.net, mode=args.mode, turn=args.turn, stall=args.stall, missing=args.missing, tier=args.tier, keep=args.keep, curve=args.curve, seed=args.seed, ranks=args.ranks, no_build=skipped, rows=rows)
    Path(args.out).write_text(json.dumps(out), encoding="utf-8")
    print(report(out))


# -- Reading --------------------------------------------------------------------------------------


def _mean(xs) -> float:
    return st.mean(xs) if xs else float("nan")


def _se(xs) -> float:
    return st.stdev(xs) / len(xs) ** 0.5 if len(xs) > 1 else float("nan")


def report(res: dict) -> str:
    rows = res["rows"]
    games = len(rows)
    head = f"{res['mode']} | {games} lobbies, builds ranked {res['ranks']} | {games / (games + res['no_build']):.0%} of lobbies have the types of one"
    lines = [head]
    if res["mode"] == "fights":
        cell, seats = defaultdict(list), defaultdict(list)
        for r in rows:
            for start, now, hits in r["fights"]:
                cell[start, now].append(hits)
            for now, tier, stats, health in r["seats"]:
                seats[now].append((stats, tier, health))
        lines.append("turn | seats in | their median stats, Tier | the build's median stats, win rate, damage taken in a loss, dealt in a win; by handover turn")
        for now in sorted(seats):
            if now < res["turn"] or len(seats[now]) < 20:
                continue
            s = seats[now]
            parts = []
            for start in range(res["turn"], now + 1):
                hits = [h for hs in cell[start, now] for h in hs]
                own = [r["planner"][now - start] for r in rows if now - start < len(r["planner"])]
                if hits:
                    lost, won = [-h for h in hits if h < 0], [h for h in hits if h > 0]
                    win = (len(won) + 0.5 * (len(hits) - len(won) - len(lost))) / len(hits)
                    parts.append(f"T{start}: {st.median(own):,.0f} {win:.0%} -{_mean(lost):.0f} +{_mean(won):.0f}")
            lines.append(f"{now} | {len(s) / games:.1f} | {st.median(x[0] for x in s):,.0f}, {_mean([x[1] for x in s]):.1f} | " + " | ".join(parts))
        return "\n".join(lines)
    places = [r["place"] for r in rows]
    lines[0] += f" | handover turn {res['turn']}, stall {res['stall']}"
    if res.get("missing") or res.get("tier", 6) != 6:
        lines[0] += f" | {'all' if res['missing'] > 9 else res['missing']} cards missing, Tier {res['tier']}" + (", beside its own" if res.get("keep") else "")
    if res.get("curve"):
        lines[0] += f" | the seat on the curve {res['curve']}"
    # The seats that were still in on the handover turn: before it nothing differs from `plain`.
    alive = [r for r in rows if any(s[0] >= res["turn"] for s in r["seats"])]
    kept = [r["place"] for r in alive]
    lines.append(
        f"place {_mean(places):.2f} ± {_se(places):.2f} | in on the handover turn: {len(alive)} seats, place {_mean(kept):.2f} ± {_se(kept):.2f},"
        f" first {_mean([p == 1 for p in kept]):.0%}, top four {_mean([p <= 4 for p in kept]):.0%}"
    )
    by_turn = defaultdict(list)
    for r in alive:
        for now, tier, stats, health in r["seats"]:
            by_turn[now].append((stats, tier, health, r["planner"][now - res["turn"]] if 0 <= now - res["turn"] < len(r["planner"]) else None))
    for now in sorted(by_turn):
        s = by_turn[now]
        if now < res["turn"] - 1 or len(s) < 5:
            continue
        plan = [x[3] for x in s if x[3] is not None]
        lines.append(
            f"  turn {now}: {len(s)} seats in, median stats {st.median(x[0] for x in s):,.0f}"
            + (f" (the planner's {st.median(plan):,.0f})" if plan else "")
            + f", Tier {_mean([x[1] for x in s]):.1f}, Health {_mean([x[2] for x in s]):.0f}"
        )
    builds = defaultdict(list)
    for r in alive:
        builds[r["build"]].append(r["place"])
    if len(builds) <= 50:
        lines.append("  place by build: " + ", ".join(f"#{b} {_mean(v):.2f} ({len(v)})" for b, v in sorted(builds.items())))
    # How close the seat's own board comes to any engine of the file that fits its lobby.
    if any(r.get("near") for r in alive):
        near = [[r["near"][k] for r in alive if k < len(r["near"])] for k in range(5)]
        lines.append(f"  most cards of one engine on its own board on turns +0 to +4: {', '.join(f'{_mean(n):.2f} ± {_se(n):.2f}' for n in near if n)}")
    # How much of the core the network keeps, and its board against the planner's, by build.
    if any(r.get("core") for r in alive):
        held = [[r["core"][k] for r in alive if k < len(r["core"])] for k in range(5)]
        lines.append(f"  core cards held at the end of turns +0 to +4: {', '.join(f'{_mean(h):.1f}' for h in held)}")
        for b in sorted(builds):
            mine = [r for r in alive if r["build"] == b and r.get("core")]
            cells = []
            for k in (0, 1, 2, 4):
                left = [r["core"][k] for r in mine if k < len(r["core"])]
                own = {r["seed"]: dict((s[0], s[2]) for s in r["seats"]).get(res["turn"] + k) for r in mine}
                pairs = [(own[r["seed"]], r["planner"][k]) for r in mine if own[r["seed"]] is not None and k < len(r["planner"])]
                if left and pairs:
                    cells.append(f"+{k}: {_mean(left):.1f} left, {st.median(a for a, _ in pairs):,.0f} of {st.median(p for _, p in pairs):,.0f}")
            lines.append(f"  build #{b}, core cards left and stats against the planner's: " + "; ".join(cells))
    return "\n".join(lines)


def main(argv: list[str]) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    c = sub.add_parser("cores")
    c.add_argument("source")
    c.add_argument("cores")
    r = sub.add_parser("run")
    r.add_argument("net")
    r.add_argument("cores")
    r.add_argument("out")
    r.add_argument("--mode", choices=("fights", "lobbies", "pilot", "plain"), required=True)
    r.add_argument("--turn", type=int, default=10)
    r.add_argument("--stall", type=int, default=0)
    r.add_argument("--missing", type=int, default=0)
    r.add_argument("--tier", type=int, default=6)
    r.add_argument("--keep", action="store_true")
    r.add_argument("--curve", help="plain: this seat alone is on a forced leveling curve (curriculum.py), turn:tier,...")
    r.add_argument("--seed", type=int, default=9_400_000)
    r.add_argument("--games", type=int, default=200)
    r.add_argument("--ranks", default="1-10")
    r.add_argument("--workers", type=int, default=4)
    r.add_argument("--chunk", type=int, default=10)
    p = sub.add_parser("report")
    p.add_argument("files", nargs="+")
    args = ap.parse_args(argv)
    if args.cmd == "cores":
        cores = cores_of(args.source)
        Path(args.cores).write_text(json.dumps(cores, indent=1), encoding="utf-8")
        for x in cores:
            print(f"#{x['rank']} {x['name']} | {', '.join(x['required'])} | {len(x['core'])} minions")
    elif args.cmd == "run":
        run(args)
    else:
        for f in args.files:
            print(report(json.loads(Path(f).read_text(encoding="utf-8"))), end="\n\n")


if __name__ == "__main__":
    main(sys.argv[1:])
