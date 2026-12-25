"""The core files of the engine starts (`train_lobby --engine-cores`): one to train on, one to test on.

TEST.json holds the published builds of ranks 1 to 10, the ones the prize check used. TRAIN.json holds what
the other sources give (the rest of the published table, other tables, `build_finder --json` reports), less

- a core that shares more than half of its cards with a test core, so that the test asks for piloting and not
  for memory (the overlap is the finder's own: the Jaccard index of the two multisets of cards);
- a core that shares more than half with one already kept;
- a core the finder's planner does not grow to MIN_STATS by its sixth turn. A net's own board has a median of
  1,910 there when the core comes on turn 8 (docs/results/engines/README.md).

    python engine_cores.py PUBLISHED.md OUT_DIR SOURCE.md|SOURCE.json ...
"""

import json
import random
import sys
from collections import Counter
from pathlib import Path

import seaglass
from prize import cores_of, rollouts, total
from seaglass_rl.features import LOBBY_TRIBE_NAMES

TEST_RANKS = 10
MAX_OVERLAP = 0.5
MIN_STATS = 2_500
SIXTH = 5


def overlap(a: list[int], b: list[int]) -> float:
    x, y = Counter(a), Counter(b)
    return sum((x & y).values()) / sum((x | y).values())


def main(published: str, out_dir: str, *sources: str) -> None:
    table = cores_of(published)
    test = [c for c in table if c["rank"] <= TEST_RANKS]
    found = [(Path(published).stem, c) for c in table if c["rank"] > TEST_RANKS]
    found += [(Path(s).stem, c) for s in sources for c in cores_of(s)]
    # Each core is rolled out in a lobby of its own types and random others.
    jobs = []
    for i, (_, c) in enumerate(found):
        others = [t for t in LOBBY_TRIBE_NAMES if t not in c["required"]]
        jobs.append(dict(c, tribes=c["required"] + random.Random(i).sample(others, 5 - len(c["required"]))))
    kept, dropped = [], Counter()
    for (source, c), r in zip(found, rollouts(jobs, seed=77, threads=4), strict=True):
        stats = total(seaglass.TavernGame.from_state(r["turns"][SIXTH]).observe().board)
        if any(overlap(c["core"], x["core"]) > MAX_OVERLAP for x in test):
            dropped["too close to a test core"] += 1
        elif any(overlap(c["core"], x["core"]) > MAX_OVERLAP for x in kept):
            dropped["too close to a kept core"] += 1
        elif stats < MIN_STATS:
            dropped[f"under {MIN_STATS:,} stats on the sixth turn"] += 1
        else:
            kept.append(dict(c, rank=len(kept) + 1, source=f"{source} #{c['rank']}"))
            print(f"{len(kept):3d} {stats:7,d} {', '.join(c['required'])} | {c['name']} ({kept[-1]['source']})")
    print(f"{len(found)} cores read, {len(kept)} kept; dropped: {dict(dropped)}")
    for name, cores in (("test", test), ("train", kept)):
        Path(out_dir, f"{name}.json").write_text(json.dumps(cores, indent=1) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main(*sys.argv[1:])
