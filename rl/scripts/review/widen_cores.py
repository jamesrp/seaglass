"""A wide set of cores for the engine starts (`train_lobby --engine-cores`), grown from the finder's.

The first engine run learned the 34 cores it trained on and failed on a build whose cards were in none
of them (docs/results/engines/README.md). This search looks for width in place of the one best build:
for every minion of the Tavern, a few cores that hold it and that the finder's planner grows well.

It keeps an archive with SHELF places for each minion. A round proposes cores for random lobbies of
five types: a core of the archive with one to three cards exchanged, two cores mixed, or cards around a
minion whose shelf is poor. `build_boards` plays each out with the finder's planner, and a core's
score is its board's stats on its sixth turn. A core enters the shelf of each of its minions where it
beats the worst one. At the end the archive is thinned: no core may share more than MAX_OVERLAP of its
cards with a better one or with a core of an AWAY file (the held-out builds), and each is played out
again in other lobbies and must hold MIN_STATS there.

    python widen_cores.py OUT_DIR --start CORES.json ... --away CORES.json ... [--rounds 40] [--batch 1200]
                          [--keep 400] [--test 40] [--seed 1] [--workers 4]

Writes OUT_DIR/wide_train.json and wide_test.json (`--test` cores drawn at random, from which the
training cores keep the same distance).
"""

import argparse
import json
import random
from collections import Counter, defaultdict
from pathlib import Path

import seaglass
from engine_cores import MAX_OVERLAP, MIN_STATS, SIXTH, overlap
from prize import rollouts, total
from seaglass_rl.features import LOBBY_TRIBE_NAMES

SHELF = 12
SIZE = (6, 7)  # cards of a core
LOW_TIER = 3  # minions below this Tier come in only from the cores the search starts from

CARDS = {t.card_id: t for t in seaglass.catalog("full") if t.tavern_tier <= 6}
TYPES = {c: () if t.tribe in ("none", "all") else tuple(t.tribe.split("_")) for c, t in CARDS.items()}


def required(core: list[int]) -> list[str]:
    """The minion types a lobby needs for every card of `core` to be in it."""
    need = {TYPES[c][0] for c in core if len(TYPES[c]) == 1}
    for c in core:
        if len(TYPES[c]) > 1 and not need & set(TYPES[c]):
            need.add(next(t for t in TYPES[c] if t in LOBBY_TRIBE_NAMES))
    return sorted(need)


def lobby(core: list[int], rng: random.Random) -> list[str]:
    need = required(core)
    return need + rng.sample([t for t in LOBBY_TRIBE_NAMES if t not in need], 5 - len(need))


def score(cores: list[list[int]], rng: random.Random, workers: int) -> list[int]:
    """The stats of each core's board on its sixth turn in the hands of the finder's planner, 0 if it does not get there."""
    jobs = [dict(name="", core=c, tribes=lobby(c, rng), hold=None, lock_turn=0) for c in cores]
    played = rollouts(jobs, rng.randrange(10**6), workers, SIXTH + 1)
    return [total(seaglass.TavernGame.from_state(r["turns"][SIXTH]).observe().board) if len(r["turns"]) > SIXTH else 0 for r in played]


def propose(archive: dict[int, list], rng: random.Random) -> list[int]:
    kept = [core for shelf in archive.values() for _, core in shelf]
    kind = rng.random()
    if kind < 0.35:  # around the minion with the poorest shelf of a few drawn at random
        drawn = rng.sample([c for c, t in CARDS.items() if t.tavern_tier >= LOW_TIER], 12)
        seed = min(drawn, key=lambda c: sum(s for s, _ in archive[c]))
        mates = [core for core in rng.sample(kept, min(60, len(kept))) if len(set(required([*core, seed]))) <= 4]
        core = list(rng.choice(mates or kept))
        for i in rng.sample(range(len(core)), rng.choice((1, 1, 2))):
            core[i] = seed
    elif kind < 0.75:
        core = list(rng.choice(kept))
    else:
        a, b = rng.choice(kept), rng.choice(kept)
        core = rng.sample(a + b, rng.choice(SIZE))
    fits = [c for c, t in CARDS.items() if t.tavern_tier >= LOW_TIER and len(set(required([*core, c]))) <= 4]
    if kind < 0.75 and fits:
        for i in rng.sample(range(len(core)), rng.choice((0, 1, 2) if kind < 0.35 else (1, 1, 2, 3))):
            core[i] = rng.choice(fits)
    if len(core) < SIZE[1] and fits and rng.random() < 0.3:
        core.append(rng.choice(fits))
    return sorted(core)


def admit(archive: dict[int, list], stats: int, core: list[int]) -> bool:
    entered = False
    for c in set(core):
        shelf = archive[c]
        # A shelf holds different cores: one that is close to a core of the shelf can only take its place.
        near = [x for x in shelf if overlap(x[1], core) > MAX_OVERLAP]
        if near and stats <= max(x[0] for x in near):
            continue
        shelf[:] = sorted([x for x in shelf if x not in near] + [(stats, core)], key=lambda x: -x[0])[:SHELF]
        entered |= any(x[1] == core for x in shelf)
    return entered


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("out")
    p.add_argument("--start", nargs="+", required=True)
    p.add_argument("--away", nargs="+", default=[])
    p.add_argument("--rounds", type=int, default=40)
    p.add_argument("--batch", type=int, default=1200)
    p.add_argument("--keep", type=int, default=400)
    p.add_argument("--test", type=int, default=40)
    p.add_argument("--seed", type=int, default=1)
    p.add_argument("--workers", type=int, default=4)
    args = p.parse_args()
    rng = random.Random(args.seed)
    read = lambda files: [sorted(c["core"]) for f in files for c in json.loads(Path(f).read_text(encoding="utf-8"))]  # noqa: E731
    away, start = read(args.away), [c for c in read(args.start) if all(x in CARDS for x in c)]
    archive, seen = defaultdict(list), set()
    batch = start
    for n in range(args.rounds + 1):
        for stats, core in zip(score(batch, rng, args.workers), batch, strict=True):
            admit(archive, stats, core)
        good = [c for c in CARDS if archive[c] and archive[c][0][0] >= MIN_STATS]
        print(f"round {n}: {len(seen) + len(start)} played, {len(good)} minions in a core of {MIN_STATS:,}+", flush=True)
        batch = []
        while n < args.rounds and len(batch) < args.batch:
            core = propose(archive, rng)
            if tuple(core) not in seen and SIZE[0] <= len(core) <= SIZE[1] + 1 and len(required(core)) <= 5:
                seen.add(tuple(core))
                if not any(overlap(core, x) > MAX_OVERLAP for x in away):
                    batch.append(core)

    # Shelf by shelf, the best of each first, so that the rare minions keep their cores.
    order, cores = [], []
    for place in range(SHELF):
        order += [archive[c][place] for c in sorted(archive, key=lambda c: len(archive[c])) if place < len(archive[c])]
    pool = list(dict.fromkeys(tuple(core) for stats, core in order if stats >= MIN_STATS))
    again = [min(x) for x in zip(*(score([list(c) for c in pool], rng, args.workers) for _ in range(2)), strict=True)]
    for core, stats in zip(pool, again, strict=True):
        if stats >= MIN_STATS and not any(overlap(core, x) > MAX_OVERLAP for x in [*away, *(c for c, _ in cores)]):
            cores.append((list(core), stats))
    cores = cores[: args.keep + args.test]
    held = set(rng.sample(range(len(cores)), min(args.test, len(cores) // 5)))
    for name, part in (("wide_test", [c for i, c in enumerate(cores) if i in held]), ("wide_train", [c for i, c in enumerate(cores) if i not in held])):
        rows = [
            dict(rank=k + 1, name=f"{'/'.join(required(c)) or 'any'} {s}", required=required(c), core=c, hold=None, lock_turn=0, source="widen_cores")
            for k, (c, s) in enumerate(part)
        ]
        Path(args.out, f"{name}.json").write_text(json.dumps(rows, indent=1) + "\n", encoding="utf-8")
        minions = Counter(c for core, _ in part for c in set(core))
        stats = sorted(s for _, s in part)
        print(f"{name}: {len(part)} cores, {len(minions)} minions, median stats {stats[len(stats) // 2]:,}")


if __name__ == "__main__":
    main()
