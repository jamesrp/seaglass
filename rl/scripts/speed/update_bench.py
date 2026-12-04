"""The PPO update's cost and where it goes: one epoch over N realistic rows (tiled from the rows
rollout_prof.py captured), packed as the trainer packs them, minibatch 4096, on the CPU.

    python update_bench.py cap16.pkl clone_t.pt [--rows 52000] [--threads 4] [--sizes 1x,4x]
"""
from __future__ import annotations

import argparse
import collections
import pickle
import time

import numpy as np
import torch

from seaglass_rl import checkpoint, packing, ppo
from fwd_bench import SIZES  # same directory

T = collections.defaultdict(float)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("cap")
    ap.add_argument("ckpt")
    ap.add_argument("--rows", type=int, default=52000)
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--sizes", default="1x,4x")
    ap.add_argument("--minibatch", type=int, default=4096)
    ap.add_argument("--epochs", type=int, default=1)
    a = ap.parse_args()
    torch.set_num_threads(a.threads)
    cap = pickle.load(open(a.cap, "rb"))
    pv = np.concatenate([c[0] for c in cap])
    ci = np.concatenate([c[1] for c in cap])
    nf = np.concatenate([c[2] for c in cap])
    mk = np.concatenate([c[3] for c in cap])
    rng = np.random.default_rng(0)
    idx = rng.integers(0, len(pv), a.rows)
    pv, ci, nf, mk = pv[idx], ci[idx], nf[idx], mk[idx]
    # A legal action per row, and made-up returns: the cost does not depend on them.
    acts = np.array([rng.choice(np.flatnonzero(m)) for m in mk])
    ptr, nidx, nval = packing.pack_rows(nf.astype(np.float16))
    batch = {
        "packed": True,
        "num_ptr": ptr, "num_idx": nidx, "num_val": nval,
        "mask_bits": packing.pack_mask(mk),
        "player_vec": torch.from_numpy(pv),
        "slot_card_ids": torch.from_numpy(ci.astype(np.int64)),
        "actions": torch.from_numpy(acts),
        "old_log_probs": torch.full((a.rows,), -2.0),
        "old_values": torch.zeros(a.rows),
        "advantages": torch.from_numpy(rng.standard_normal(a.rows).astype(np.float32)),
        "returns": torch.zeros(a.rows),
        "places": torch.from_numpy(rng.integers(0, 8, a.rows)),
    }
    print(f"{a.rows} rows, packed nonzeros {len(nval)} ({len(nval)/a.rows:.0f}/row), threads {a.threads}")

    up, um = packing.unpack_rows, packing.unpack_mask

    def t_up(*x):
        t = time.perf_counter(); r = up(*x); T["unpack"] += time.perf_counter() - t; return r

    def t_um(*x):
        t = time.perf_counter(); r = um(*x); T["unpack"] += time.perf_counter() - t; return r
    packing.unpack_rows, packing.unpack_mask = t_up, t_um

    base, _ = checkpoint.load(a.ckpt)
    for name in SIZES:
        if name.split()[0] not in a.sizes.split(","):
            continue
        cfg = dict(base.config)
        cfg.update(SIZES[name])
        m = checkpoint.model_from_config(cfg)
        m.eval()
        fwd = m.forward

        def f(*x, **k):
            t = time.perf_counter(); r = fwd(*x, **k); T["forward"] += time.perf_counter() - t; return r
        m.forward = f
        opt = torch.optim.Adam(m.parameters(), lr=1e-5)
        T.clear()
        t0 = time.perf_counter()
        ppo.ppo_update(m, opt, batch, epochs=a.epochs, minibatch_size=a.minibatch, target_kl=None)
        tot = time.perf_counter() - t0
        n = a.rows * a.epochs
        rest = tot - T["forward"] - T["unpack"]
        print(f"\n{name} ({sum(p.numel() for p in m.parameters())/1e6:.2f}M): {tot:.1f}s for {n} row-passes = "
              f"{1e6*tot/n:.0f} us/row ({n/tot:.0f} rows/s)")
        print(f"  forward {T['forward']:.1f}s ({100*T['forward']/tot:.0f}%), unpack {T['unpack']:.1f}s "
              f"({100*T['unpack']/tot:.0f}%), backward+optimizer+loss {rest:.1f}s ({100*rest/tot:.0f}%)")


if __name__ == "__main__":
    main()
