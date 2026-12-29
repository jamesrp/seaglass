"""Which cards of an engine it is handed does a network keep?

One seat of eight is given a core of the build finder and the network plays it on, as in the prize
check's `pilot` (`prize.py`). For each card of the cores: the share of its copies that the seat still
has, on the board or in hand, at the end of the handover turn and of the four turns after it. Only
seats still in count, so the later columns lean to the seats that did well.

    python core_cards.py NET CORES.json OUT.json [--turn 8] [--games 160] [--seed 9500000] [--workers 4]
"""

import argparse
import json
import multiprocessing as mp
import random
from collections import Counter, defaultdict
from pathlib import Path

import prize
import seaglass
from seaglass_rl.play import GameSpec, Handover, LobbyConfig, play_games

AFTER = 5  # turns followed, the handover turn first


def _chunk(job: tuple) -> list[dict]:
    net, turn, items = job
    model, opts = prize._model(net)
    rows = [dict(build=it["build"], core=it["rollout"]["board"], left={}) for it in items]

    def on_turn_end(g, p, game, obs):
        k = game.turn - turn
        if p != items[g]["seat"] or not 0 <= k < AFTER:
            return
        seen, have = game.observe(p), Counter()
        for u in [*seen.board, *(u for u in seen.hand if not getattr(u, "is_spell", False))]:
            have[u.card_id] += 3 if u.is_golden else 1
        rows[g]["left"][k] = {c: min(n, have[c]) for c, n in Counter(rows[g]["core"]).items()}

    specs = []
    for it in items:
        r = it["rollout"]
        gift = Handover(it["seat"], turn, tuple((c, False) for c in r["board"]), tuple((c, False) for c in r["hand"]))
        specs.append(GameSpec(seed=it["seed"], controllers=[prize.NET] * 8, handovers=(gift,)))
    for _ in play_games(LobbyConfig(), specs, {prize.NET: model}, opts, record=(), on_turn_end=on_turn_end):
        pass
    return rows


def report(rows: list[dict], least: int = 10) -> str:
    names = {t.card_id: f"{t.name} (Tier {t.tavern_tier}, {t.attack}/{t.health})" for t in seaglass.catalog("full")}
    left, copies = defaultdict(lambda: [0] * AFTER), defaultdict(lambda: [0] * AFTER)
    for r in rows:
        for c, n in Counter(r["core"]).items():
            for k, now in r["left"].items():
                left[c][int(k)] += now[c]
                copies[c][int(k)] += n
    total = [f"{sum(left[c][k] for c in left) / max(1, sum(copies[c][k] for c in copies)):4.0%}" for k in range(AFTER)]
    lines = [f"card | copies handed over | share kept at the end of turns +0 to +{AFTER - 1}", f"all | {sum(v[0] for v in copies.values())} | " + " ".join(total)]
    for c in sorted(copies, key=lambda c: -copies[c][0]):
        if copies[c][0] >= least:
            cells = [f"{left[c][k] / copies[c][k]:4.0%}" if copies[c][k] else "   -" for k in range(AFTER)]
            lines.append(f"{names[c]} | {copies[c][0]} | " + " ".join(cells))
    return "\n".join(lines)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("net")
    p.add_argument("cores")
    p.add_argument("out")
    p.add_argument("--turn", type=int, default=8)
    p.add_argument("--games", type=int, default=160)
    p.add_argument("--seed", type=int, default=9_500_000)
    p.add_argument("--workers", type=int, default=4)
    args = p.parse_args()
    cores, items, seed = json.loads(Path(args.cores).read_text(encoding="utf-8")), [], args.seed
    while len(items) < args.games:
        tribes, rng = list(LobbyConfig().make(seed).tribes), random.Random(seed)
        fits = [c for c in cores if set(c["required"]) <= set(tribes)]
        if fits:
            c = rng.choice(fits)
            items.append(dict(seed=seed, seat=rng.randrange(8), build=c["rank"], job=dict(c, tribes=tribes)))
        seed += 1
    for it, r in zip(items, prize.rollouts([it.pop("job") for it in items], args.seed, args.workers)):
        it["rollout"] = r
    jobs = [(args.net, args.turn, items[i : i + 10]) for i in range(0, len(items), 10)]
    with mp.get_context("spawn").Pool(args.workers) as pool:
        rows = [r for part in pool.imap(_chunk, jobs) for r in part]
    Path(args.out).write_text(json.dumps(rows), encoding="utf-8")
    print(report(rows))


if __name__ == "__main__":
    main()
