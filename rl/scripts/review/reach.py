"""How much of an engine the shops offer a seat, and how much of that it takes.

An engine core has 6 or 7 cards (`data/engine_cores/`). `prize.py` says what K of them are worth when a
seat is given them. This says how many a seat could have had: over the turns up to T, every minion its
shops showed while it had the Gold to buy one (3 or more) and every option of its Discovers is counted, and of all the engines of the file
that fit the lobby's minion types the best covered one is taken.

    offered   the most cards of one engine that the seat had been shown by the end of turn T. A ceiling: the
              engine is picked with hindsight, and nobody asks whether the seat could pay for them all
    bought    the same, of the minions the seat bought
    held      the same, of the minions on its board and in its hand as turn T ends

    python reach.py NET CORES.json [--games 60] [--workers 4] [--seed 9600000] [--curve 6:4,8:5] [--turns 6,8,10,12]

All eight seats are NET. `--curve` puts all of them on a forced leveling curve (`curriculum.py`).
"""

import argparse
import dataclasses
import json
import multiprocessing as mp
import statistics as st
from collections import Counter
from pathlib import Path

from seaglass_rl import checkpoint
from seaglass_rl.curriculum import parse_curve
from seaglass_rl.ladder import checkpoint_options
from seaglass_rl.play import GameSpec, LobbyConfig, play_games

KINDS = ("offered", "bought", "held")


def covered(core: Counter, have: Counter) -> int:
    return sum(min(n, have[c]) for c, n in core.items())


def _worker(job: tuple) -> list[dict]:
    net, cores_file, curve, turns, seeds = job
    import torch

    torch.set_num_threads(1)
    cores = json.loads(Path(cores_file).read_text(encoding="utf-8"))
    model, opts = checkpoint.load(net)[0], checkpoint_options(net)
    if curve:
        opts = dataclasses.replace(opts, forced_curve=parse_curve(curve))
    rows = []
    for seed in seeds:
        fits = None
        offered, bought = [Counter() for _ in range(8)], [Counter() for _ in range(8)]
        looking: list = [None] * 8  # the shop each seat saw last: (turn, cards), to tell a new one from a bought card

        choices = [[(), ()] for _ in range(8)]  # the Discover and Timewarp options each seat saw last

        def on_decision(g, p, game, mask):
            o = game.observe(p)
            for k, options in enumerate((o.discover_pending, o.timewarp_options)):
                ids = tuple(u.card_id for u in options or () if not getattr(u, "is_spell", False))
                if ids and ids != choices[p][k]:
                    offered[p].update(ids)
                choices[p][k] = ids
            shop = Counter(u.card_id for u in o.shop if not u.is_spell)
            before = looking[p]
            looking[p] = (game.turn, shop, o.gold)
            if before is not None and before[0] == game.turn and not shop - before[1]:
                gone = before[1] - shop  # the same shop with a minion less: bought (or eaten by a Demon)
                if o.gold < before[2]:
                    bought[p].update(gone)
                return
            if o.gold >= 3:
                offered[p].update(shop)

        def on_turn_end(g, p, game, obs):
            nonlocal fits
            if fits is None:
                fits = [Counter(c["core"]) for c in cores if set(c["required"]) <= set(game.tribes)]
            if game.turn not in turns or not fits:
                return
            held = Counter()
            for u in list(obs.board) + list(obs.hand):
                held[u.card_id] += 3 if u.is_golden else 1
            have = dict(offered=offered[p], bought=bought[p], held=held)
            row = dict(seed=seed, seat=p, turn=game.turn, tier=obs.tavern_tier)
            for k in KINDS:
                row[k] = max(covered(c, have[k]) for c in fits)
            rows.append(row)

        play_games(LobbyConfig(), [GameSpec(seed=seed, controllers=["net"] * 8)], {"net": model}, opts, record=(), on_turn_end=on_turn_end, on_decision=on_decision)
    return rows


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("net")
    ap.add_argument("cores")
    ap.add_argument("--games", type=int, default=60)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--seed", type=int, default=9_600_000)
    ap.add_argument("--curve")
    ap.add_argument("--turns", default="6,8,10,12")
    a = ap.parse_args()
    turns = [int(t) for t in a.turns.split(",")]
    seeds = list(range(a.seed, a.seed + a.games))
    jobs = [(a.net, a.cores, a.curve, turns, seeds[i :: a.workers]) for i in range(a.workers)]
    with mp.get_context("spawn").Pool(a.workers) as pool:
        rows = [r for part in pool.map(_worker, jobs) for r in part]
    print(f"{a.net} | {a.games} lobbies | {Path(a.cores).name} | curve {a.curve or 'off'}: the most cards of one engine, by the end of the turn")
    for t in turns:
        mine = [r for r in rows if r["turn"] == t]
        if not mine:
            continue
        cells = [f"{k} {st.mean(r[k] for r in mine):.2f} ({sum(r[k] >= 3 for r in mine) / len(mine):.0%} have 3)" for k in KINDS]
        print(f"  turn {t}: {len(mine)} seats, Tier {st.mean(r['tier'] for r in mine):.1f}, " + ", ".join(cells))


if __name__ == "__main__":
    main()
