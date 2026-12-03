"""A tier list from the critic: what buying each minion is worth, as the network's own critic sees it.

Eight seats of the net (NET) play N lobbies, every seat recorded. Every shopping decision is searched
with no lines (`SearchSpec(lines=False)`): the candidate actions are each applied to a copy of the
seat's shop and the critic values the state that leaves. `accept="none"` plays the net's own first
choice, so the games are the net's own and the search only measures. Every Buy is a candidate
wherever it is legal (`keep_cards`), so each minion on offer is rated.

At a decision with two candidates or more, a candidate has two numbers, both in places (one unit of
value is 3.5 places). Its worth is the critic's value of the state after it minus the critic's value
of the decision itself, which is what the net's usual play from there is worth: the advantage of the
action over leaving the choice to the policy. Its gap is its value minus the best of the other
candidates': positive when it is the best candidate, by that much, and negative when it is behind the
best by that much. A mean gap is below zero for nearly every action, since the best of a dozen others
is hard to beat; the worth has no such lean. A Buy is keyed by the minion in the shop position, any
other candidate by its kind of action, and Upgrade by the seat's Tavern Tier. For each key the file
keeps the sums the table needs: the offers (times it was a candidate), the sums and sums of squares
of the worths and the gaps, how often it was the best candidate, how often the net played it, and the
sum of the turns.

The table prints the minions by mean worth (Worth), with two standard errors of it (±), the mean gap
to the best other candidate (To best), the share of offers at which the minion was the best candidate
(Best), the share at which the net bought it (Bought) and the mean turn of the offers, then the other
actions the same way. It reads what the critic of the net thinks, not what wins: a card the critic
overrates is overrated here, and a card the net never buys is one the critic has seen little of.

    NET=ckpt python tierlist.py SEED0 N OUT.json [--m 16] [--sims 32] [--workers 4] [--chunk 20]
    python tierlist.py --table OUT.json [MORE.json ...] [--min 30] [--tier T]
"""

import dataclasses
import json
import math
import os
import sys
import time

import numpy as np

PLACES = 3.5  # one unit of value is 3.5 places (+1 for first, -1 for eighth)
FIELDS = ("n", "adv_sum", "adv_sq", "gap_sum", "gap_sq", "best", "played", "turn_sum")
REAL = ("adv_sum", "adv_sq", "gap_sum", "gap_sq")


def _fold(sums, tr, buy_at, minions) -> int:
    """Adds one trajectory's searched decisions to `sums`; returns how many decisions it added. A Buy of
    something that is not a minion (a Tavern spell) is a candidate, but is not given a key."""
    from seaglass_rl.actions import action_from_index
    from seaglass_rl.transformer import SHOP_OFFSET

    q = tr["search_q"].astype(np.float32)
    rows = 0
    for i in range(len(q)):
        cands = np.nonzero(np.isfinite(q[i]))[0]
        if len(cands) < 2:
            continue
        rows += 1
        vals = q[i][cands]
        top = np.argsort(-vals, kind="stable")[:2]
        best, second = float(vals[top[0]]), float(vals[top[1]])
        root = float(tr["values"][i])  # the critic's value of the decision (`SearchResult.root_value`)
        tier = int(round(float(tr["player_vec"][i, 3]) * 6))
        turn = int(round(float(tr["player_vec"][i, 0]) * 20))
        played = int(tr["actions"][i])
        for j, a in enumerate(cands):
            a = int(a)
            gap = ((best - second) if j == top[0] else (float(vals[j]) - best)) * PLACES
            if a in buy_at:
                card = int(tr["slot_card_ids"][i, SHOP_OFFSET + buy_at[a]])
                if card not in minions:
                    continue
                key = ("buy", card)
            else:
                kind = action_from_index(a).kind
                key = ("upgrade", tier) if kind == "upgrade_tavern" else ("kind", kind)
            s = sums.setdefault(key, dict.fromkeys(FIELDS, 0.0))
            adv = (float(vals[j]) - root) * PLACES
            s["n"] += 1
            s["adv_sum"] += adv
            s["adv_sq"] += adv * adv
            s["gap_sum"] += gap
            s["gap_sq"] += gap * gap
            s["best"] += gap > 0
            s["played"] += a == played
            s["turn_sum"] += turn
    return rows


def collect(model, seed0, n, config=None, m=16, sims=32, workers=0, chunk=20, options=None, net="", log=print):
    """Plays `n` lobbies of `model`'s seats from `seed0` in chunks and returns the output (`meta`, `keys`)."""
    from seaglass_rl.device import cpu_state_dict
    from seaglass_rl.explore import card_names
    from seaglass_rl.play import GameSpec, LobbyConfig, Player, PlayOptions
    from seaglass_rl.search import _BUY, SearchSpec

    config = config or LobbyConfig()
    names = card_names()
    spec = SearchSpec(
        top_m=m, sims=sims, lines=False, gumbel_noise=True, accept="none", keep_cards=tuple(sorted(names))
    )
    options = dataclasses.replace(
        options or PlayOptions(), search=spec, search_controllers=("agent",), search_q=True
    )
    source = (dict(model.config), cpu_state_dict(model))
    buy_at = {a: s for s, a in enumerate(_BUY)}
    sums, rows, t0 = {}, 0, time.time()
    player = Player(workers)
    try:
        for lo in range(0, n, chunk):
            hi = min(n, lo + chunk)
            specs = [
                GameSpec(seed=seed0 + g, controllers=["agent"] * config.units, tribes=config.tribes)
                for g in range(lo, hi)
            ]
            results = player.play(config, specs, {"agent": source}, options, record=("agent",))
            for res in sorted(results, key=lambda r: r.seed):
                for tr in res.trajectories:
                    rows += _fold(sums, tr, buy_at, names)
            del results
            log(f"lobbies {hi}/{n}: {rows} decisions, {len(sums)} keys, {time.time() - t0:.0f}s", flush=True)
    finally:
        player.close()
    keys = []
    for (kind, x), s in sorted(sums.items()):
        row = {"kind": kind, "name": "", "tier": None}
        if kind == "buy":
            row.update(card=x, name=names.get(x, (f"card {x}", 0))[0], tier=names.get(x, ("", 0))[1])
        elif kind == "upgrade":
            row.update(name="upgrade", tier=x)
        else:
            row["name"] = x
        row.update({f: (float(s[f]) if f in REAL else int(s[f])) for f in FIELDS})
        keys.append(row)
    meta = {"net": net, "seed0": seed0, "lobbies": n, "m": m, "sims": sims, "decisions": rows}
    return {"meta": meta, "keys": keys}


def run(argv):
    from seaglass_rl import checkpoint
    from seaglass_rl.ladder import checkpoint_options

    net = os.environ["NET"]
    seed0, n, out = int(argv[0]), int(argv[1]), argv[2]

    def opt(name, default):
        return type(default)(argv[argv.index(name) + 1]) if name in argv else default

    model, _ = checkpoint.load(net)
    result = collect(
        model,
        seed0,
        n,
        m=opt("--m", 16),
        sims=opt("--sims", 32),
        workers=opt("--workers", 4),
        chunk=opt("--chunk", 20),
        options=checkpoint_options(net),
        net=net,
    )
    tmp = out + ".tmp"
    with open(tmp, "w") as f:
        json.dump(result, f)
    os.replace(tmp, out)


def _label(k) -> str:
    if k["kind"] == "buy":
        return k["name"]
    if k["kind"] == "upgrade":
        return f"Upgrade from Tier {k['tier']}"
    return k["name"].replace("_", " ").capitalize()


def _merge(paths):
    merged, lobbies, decisions = {}, 0, 0
    for p in paths:
        with open(p) as f:
            data = json.load(f)
        lobbies += data["meta"]["lobbies"]
        decisions += data["meta"]["decisions"]
        for k in data["keys"]:
            ident = (k["kind"], k.get("card"), k["tier"] if k["kind"] == "upgrade" else None, k["name"])
            if ident in merged:
                for f in FIELDS:
                    merged[ident][f] += k[f]
            else:
                merged[ident] = dict(k)
    return list(merged.values()), lobbies, decisions


def _line(label, k, tier_col):
    n = k["n"]
    mean = k["adv_sum"] / n
    var = max(0.0, k["adv_sq"] / n - mean * mean) * n / max(1, n - 1)
    se2 = 2 * math.sqrt(var / n)
    cols = [label] + ([str(k["tier"])] if tier_col else [])
    cols += [str(n), f"{mean:+.3f}", f"{se2:.3f}", f"{k['gap_sum'] / n:+.3f}", f"{k['best'] / n:.0%}"]
    cols += [f"{k['played'] / n:.0%}", f"{k['turn_sum'] / n:.1f}"]
    return mean, cols


def _align(head, rows):
    cells = [head] + rows
    widths = [max(len(r[i]) for r in cells) for i in range(len(head))]
    return [
        "  ".join(c.ljust(w) if i == 0 else c.rjust(w) for i, (c, w) in enumerate(zip(r, widths))).rstrip()
        for r in cells
    ]


def table(paths, min_n=30, tier=None) -> list[str]:
    """The two tables of the files in `paths`, summed, as lines of text."""
    keys, lobbies, decisions = _merge(paths)
    out = [
        f"From {lobbies} lobbies, {decisions} searched decisions. Worth: places gained by the action against the "
        "net's usual play from the same decision; To best: against the best other candidate (the critic's view)."
    ]
    minions = [_line(k["name"], k, True) for k in keys if k["kind"] == "buy" and k["n"] >= min_n and (tier is None or k["tier"] == tier)]
    minions.sort(key=lambda x: -x[0])
    out += ["", "Minions"] + _align(["Card", "Tier", "Offers", "Worth", "±", "To best", "Best", "Bought", "Turn"], [c for _, c in minions])
    others = [_line(_label(k), k, False) for k in keys if k["kind"] != "buy" and k["n"] >= min_n]
    others.sort(key=lambda x: -x[0])
    out += ["", "Other actions"] + _align(["Action", "Offers", "Worth", "±", "To best", "Best", "Bought", "Turn"], [c for _, c in others])
    return out


def main(argv):
    if "--table" in argv:
        rest = argv[argv.index("--table") + 1 :]
        paths = []
        for i, a in enumerate(rest):
            if a.startswith("--"):
                break
            paths.append(a)

        def opt(name, default):
            return int(argv[argv.index(name) + 1]) if name in argv else default

        t = opt("--tier", None) if "--tier" in argv else None
        print("\n".join(table(paths, opt("--min", 30), t)))
    else:
        run(argv)


if __name__ == "__main__":
    main(sys.argv[1:])
