"""Forward-pass cost by batch size and model size, on realistic rollout rows (captured by
rollout_prof.py --capture). One CPU thread unless --threads. Also times the backward pass with
--train (the update's cost per row).

    python fwd_bench.py cap16.pkl [--threads 1] [--train]
"""
from __future__ import annotations

import argparse
import pickle
import time

import numpy as np
import torch

from seaglass_rl import checkpoint

SIZES = {
    "1x 64x3 (L2)": dict(d_model=64, layers=3, heads=4, ff=128, head_dim=64),
    "4x 128x4": dict(d_model=128, layers=4, heads=4, ff=256, head_dim=128),
    "16x 256x6": dict(d_model=256, layers=6, heads=8, ff=512, head_dim=256),
}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("cap")
    ap.add_argument("ckpt")
    ap.add_argument("--threads", type=int, default=1)
    ap.add_argument("--train", action="store_true")
    ap.add_argument("--sizes", default=None)
    ap.add_argument("--batches", default="1,4,16,64,256,1024,4096")
    a = ap.parse_args()
    torch.set_num_threads(a.threads)
    cap = pickle.load(open(a.cap, "rb"))
    pv = np.concatenate([c[0] for c in cap])
    ci = np.concatenate([c[1] for c in cap])
    nf = np.concatenate([c[2] for c in cap])
    mk = np.concatenate([c[3] for c in cap])
    R = len(pv)
    nz = ((ci != 0) | (nf[..., 0] != 0)).sum(1)
    print(f"{R} rows; non-empty slots mean {nz.mean():.1f}, p50 {np.median(nz):.0f}, p90 {np.percentile(nz, 90):.0f}, "
          f"max {nz.max()}; legal actions mean {mk.sum(1).mean():.1f}")
    base, _ = checkpoint.load(a.ckpt)
    rng = np.random.default_rng(0)
    names = list(SIZES) if a.sizes is None else [n for n in SIZES if n.split()[0] in a.sizes.split(",")]
    for name in names:
        cfg = dict(base.config)
        cfg.update(SIZES[name])
        m = checkpoint.model_from_config(cfg)
        m.eval()
        params = sum(p.numel() for p in m.parameters())
        print(f"\n{name}: {params/1e6:.2f}M params")
        for B in [int(x) for x in a.batches.split(",")]:
            reps = max(3, min(200, 4000 // B))
            times = []
            for r in range(reps):
                idx = rng.integers(0, R, B)
                args = (pv[idx], ci[idx], nf[idx], mk[idx])
                if a.train:
                    m.train()
                    t = time.perf_counter()
                    logits, v = m(torch.from_numpy(args[0]), torch.from_numpy(args[1].astype(np.int64)),
                                  torch.from_numpy(args[2].astype(np.float32)), torch.from_numpy(args[3]))
                    loss = torch.log_softmax(logits, -1).max(-1).values.mean() + v.mean()
                    loss.backward()
                    times.append(time.perf_counter() - t)
                    m.zero_grad(set_to_none=True)
                else:
                    t = time.perf_counter()
                    m.act_batch(*args)
                    times.append(time.perf_counter() - t)
            t = np.median(times[1:]) if len(times) > 1 else times[0]
            print(f"  B={B:5d}: {1e3*t:8.2f} ms/call  {1e6*t/B:8.1f} us/row")


if __name__ == "__main__":
    main()
