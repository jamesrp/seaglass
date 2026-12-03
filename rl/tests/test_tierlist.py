"""The critic's tier list (`scripts/review/tierlist.py`)."""

from __future__ import annotations

import json
import os
import sys

import numpy as np

from seaglass_rl.explore import card_names
from seaglass_rl.play import GameSpec, LobbyConfig, PlayOptions, play_games
from seaglass_rl.search import SearchSpec
from seaglass_rl.transformer import EntityTransformer
import torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "scripts", "review"))
import tierlist  # noqa: E402

SMALL = dict(d_model=32, layers=2, heads=2, ff=64, head_dim=32, card_embed_dim=8)
CONFIG = LobbyConfig(players=4, max_turns=5)


def _model(seed: int = 0) -> EntityTransformer:
    torch.manual_seed(seed)
    m = EntityTransformer(seed=seed, kind_prior=True, **SMALL)
    m.eval()
    return m


def _collect():
    return tierlist.collect(_model(5), 100, 2, config=CONFIG, m=4, sims=8, workers=0, chunk=1, log=lambda *a, **k: None)


def test_collect_counts_are_consistent_and_deterministic() -> None:
    out = _collect()
    keys = out["keys"]
    assert keys and all(k["n"] > 0 for k in keys)
    for k in keys:
        assert 0 <= k["best"] <= k["n"] and 0 <= k["played"] <= k["n"]
    buys = [k for k in keys if k["kind"] == "buy"]
    assert buys and all(k["name"] and k["tier"] >= 1 for k in buys)
    assert sum(k["played"] for k in keys) <= out["meta"]["decisions"]
    assert out["meta"]["decisions"] > 0
    assert _collect() == out


def test_a_rows_gaps_are_the_best_over_the_second_best() -> None:
    from seaglass_rl.search import _BUY

    spec = SearchSpec(top_m=4, sims=8, lines=False, gumbel_noise=True, accept="none", keep_cards=tuple(card_names()))
    options = PlayOptions(search=spec, search_controllers=("agent",), search_q=True)
    (res,) = play_games(CONFIG, [GameSpec(seed=4, controllers=["agent"] * CONFIG.units)], {"agent": _model(5)}, options, record=("agent",))
    rows = 0
    for tr in res.trajectories:
        q = tr["search_q"].astype(np.float32)
        for i in range(len(q)):
            cands = np.nonzero(np.isfinite(q[i]))[0]
            if len(cands) < 2:
                continue
            vals = np.sort(q[i][cands])[::-1]
            gaps = {int(a): (q[i][a] - np.max(np.delete(q[i][cands], j))) * 3.5 for j, a in enumerate(cands)}
            top = max(gaps, key=gaps.get)
            if vals[0] > vals[1]:
                assert gaps[top] > 0 and abs(gaps[top] - (vals[0] - vals[1]) * 3.5) < 1e-5
                assert all(g < 0 for a, g in gaps.items() if a != top)
            else:
                assert all(g == 0 for g in gaps.values() if g >= 0)
            rows += 1
        # The script's own sums agree with the hand count.
        sums = {}
        tierlist._fold(sums, tr, {a: s for s, a in enumerate(_BUY)}, card_names())
        assert sum(s["best"] for s in sums.values()) <= sum(s["n"] for s in sums.values())
        assert sum(s["best"] for s in sums.values()) <= rows
        # A candidate's worth is its value less the critic's value of the decision, in places.
        want = sum(
            float(((q[i][np.isfinite(q[i])] - tr["values"][i]) * 3.5).sum())
            for i in range(len(q))
            if np.isfinite(q[i]).sum() >= 2
        )
        named = sum(s["adv_sum"] for s in sums.values())
        spells = [
            (i, int(a))
            for i in range(len(q))
            if np.isfinite(q[i]).sum() >= 2
            for s, a in enumerate(_BUY)
            if np.isfinite(q[i][a]) and int(tr["slot_card_ids"][i, tierlist_shop() + s]) not in card_names()
        ]
        named += sum(float((q[i][a] - tr["values"][i]) * 3.5) for i, a in spells)
        assert abs(named - want) < 1e-3
    assert rows > 0


def tierlist_shop() -> int:
    from seaglass_rl.transformer import SHOP_OFFSET

    return SHOP_OFFSET


def _file(path, scale=1):
    def key(kind, name, tier, mean, card=None):
        n = 50 * scale
        row = dict(kind=kind, name=name, tier=tier, n=n, adv_sum=mean * n, adv_sq=(mean * mean + 0.25) * n, gap_sum=(mean - 1) * n,
                   gap_sq=((mean - 1) ** 2 + 0.25) * n, best=n // 2, played=n // 5, turn_sum=6 * n)  # fmt: skip
        if card is not None:
            row["card"] = card
        return row

    keys = [key("buy", "Worse", 2, -0.5, 1), key("buy", "Better", 3, 0.4, 2), key("buy", "Rare", 1, 1.0, 3), key("upgrade", "upgrade", 3, -0.1)]
    keys[2]["n"] = 5 * scale
    keys[2]["adv_sum"] = 5 * scale
    path.write_text(json.dumps({"meta": {"lobbies": 10, "decisions": 100 * scale}, "keys": keys}))
    return str(path)


def test_table_orders_filters_and_merges(tmp_path) -> None:
    a, b = _file(tmp_path / "a.json"), _file(tmp_path / "b.json")
    lines = tierlist.table([a])
    text = "\n".join(lines)
    assert text.index("Better") < text.index("Worse") and "Rare" not in text
    assert "Upgrade from Tier 3" in text and "10 lobbies" in lines[0]
    assert "Rare" in "\n".join(tierlist.table([a], min_n=5))
    assert "Better" not in "\n".join(tierlist.table([a], tier=2)) and "Worse" in "\n".join(tierlist.table([a], tier=2))
    both = "\n".join(tierlist.table([a, b]))
    assert "20 lobbies" in both
    assert [l for l in both.splitlines() if l.startswith("Better")][0].split()[2] == "100"
