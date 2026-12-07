"""Update and inference cost on an accelerator (MPS or CUDA; CPU works too, for testing), by net size.

For each size it reports, per row:
  ppo     the trainer's own `ppo.ppo_update` (packed batch on the CPU, densified per minibatch,
          copied to the device), one epoch, minibatch 4096: what an iteration pays today;
  floor   the same forward, loss, backward and Adam step with every minibatch already on the device
          (no unpacking, no copies, no per-minibatch .item()): what is left once the data path is fixed;
  floor16 the floor under autocast (float16 on MPS, bfloat16 on CUDA), if --amp;
  infer   a no-grad forward at batch sizes 256, 1024 and 4096, rows on the device (a rollout
          inference server's cost);
  buckets the floor with other numbers of length buckets per minibatch, if --buckets;
  compile the floor under torch.compile, if --compile.

    python device_bench.py CAPTURE.pkl CKPT --device mps [--rows 16384] [--sizes 1x,4x,16x] [--amp]
"""
from __future__ import annotations

import argparse
import pickle
import platform
import subprocess
import time

import numpy as np
import torch

from seaglass_rl import checkpoint, packing, ppo

SIZES = {
    "1x 64x3 (L2)": dict(d_model=64, layers=3, heads=4, ff=128, head_dim=64),
    "4x 128x4": dict(d_model=128, layers=4, heads=4, ff=256, head_dim=128),
    "16x 256x6": dict(d_model=256, layers=6, heads=8, ff=512, head_dim=256),
}


def sync(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize()
    elif device.type == "mps":
        torch.mps.synchronize()


def machine() -> str:
    out = [platform.platform(), f"torch {torch.__version__}"]
    if platform.system() == "Darwin":
        for key in ("machdep.cpu.brand_string", "hw.perflevel0.physicalcpu", "hw.perflevel1.physicalcpu", "hw.memsize"):
            try:
                out.append(f"{key}={subprocess.check_output(['sysctl', '-n', key], text=True).strip()}")
            except Exception:
                pass
    if torch.cuda.is_available():
        out.append(torch.cuda.get_device_name())
    return " | ".join(out)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("cap")
    ap.add_argument("ckpt")
    ap.add_argument("--device", default="mps")
    ap.add_argument("--rows", type=int, default=16384)
    ap.add_argument("--sizes", default="1x,4x,16x")
    ap.add_argument("--minibatch", type=int, default=4096)
    ap.add_argument("--threads", type=int, default=2)
    ap.add_argument("--amp", action="store_true")
    ap.add_argument("--buckets", default="", help="also time the floor with these bucket counts, e.g. 1,2,4,16")
    ap.add_argument("--compile", action="store_true", help="also time the floor under torch.compile")
    ap.add_argument("--no-ppo", action="store_true", help="skip the trainer's own update (time the floors only)")
    ap.add_argument("--no-infer", action="store_true", help="skip the inference timings")
    a = ap.parse_args()
    torch.set_num_threads(a.threads)
    device = torch.device(a.device)
    print(machine())
    cap = pickle.load(open(a.cap, "rb"))
    pv = np.concatenate([c[0] for c in cap])
    ci = np.concatenate([c[1] for c in cap])
    nf = np.concatenate([c[2] for c in cap]).astype(np.float32)
    mk = np.concatenate([c[3] for c in cap])
    rng = np.random.default_rng(0)
    idx = rng.integers(0, len(pv), a.rows)
    pv, ci, nf, mk = pv[idx], ci[idx], nf[idx], mk[idx]
    acts = np.array([rng.choice(np.flatnonzero(m)) for m in mk])
    ptr, nidx, nval = packing.pack_rows(nf.astype(np.float16))
    adv = rng.standard_normal(a.rows).astype(np.float32)
    places = rng.integers(0, 8, a.rows)
    batch = {
        "packed": True, "num_ptr": ptr, "num_idx": nidx, "num_val": nval, "mask_bits": packing.pack_mask(mk),
        "player_vec": torch.from_numpy(pv), "slot_card_ids": torch.from_numpy(ci.astype(np.int64)),
        "actions": torch.from_numpy(acts), "old_log_probs": torch.full((a.rows,), -2.0),
        "old_values": torch.zeros(a.rows), "advantages": torch.from_numpy(adv),
        "returns": torch.zeros(a.rows), "places": torch.from_numpy(places),
    }
    print(f"{a.rows} rows, device {device}, minibatch {a.minibatch}")
    # Every minibatch resident on the device, dense (the floor).
    mbs = []
    for s in range(0, a.rows, a.minibatch):
        sl = slice(s, s + a.minibatch)
        mbs.append(tuple(torch.from_numpy(np.ascontiguousarray(x[sl])).to(device) for x in (
            pv, ci.astype(np.int64), nf.astype(np.float32), mk, acts, adv, places)))
    base, _ = checkpoint.load(a.ckpt)
    for name, size in SIZES.items():
        if name.split()[0] not in a.sizes.split(","):
            continue
        cfg = dict(base.config)
        cfg.update(size)
        torch.manual_seed(0)
        m = checkpoint.model_from_config(cfg).to(device)
        m.eval()
        opt = torch.optim.Adam(m.parameters(), lr=1e-6)
        print(f"\n{name}: {sum(p.numel() for p in m.parameters())/1e6:.2f}M params")
        t_ppo = float("nan")
        if not a.no_ppo:
            # Warm up (kernel compiles, caches).
            ppo.ppo_update(m, opt, {**batch, **{k: v[: 2 * a.minibatch] for k, v in batch.items() if torch.is_tensor(v)},
                                    "num_ptr": ptr[: 2 * a.minibatch + 1], "mask_bits": batch["mask_bits"][: 2 * a.minibatch]},
                           epochs=1, minibatch_size=a.minibatch, target_kl=None)
            sync(device)
            t = time.perf_counter()
            ppo.ppo_update(m, opt, batch, epochs=1, minibatch_size=a.minibatch, target_kl=None)
            sync(device)
            t_ppo = time.perf_counter() - t
            print(f"  ppo     {1e6*t_ppo/a.rows:7.1f} us/row  ({a.rows/t_ppo:7.0f} rows/s)")

        def floor(amp: bool, net=None) -> float:
            # The forward's index_add mixes a float32 pre-activation with half-precision sources
            # under autocast: cast the source (the model would need the same one-line change).
            orig = torch.Tensor.index_add

            def index_add(self, dim, index, source, *x, **k):
                return orig(self, dim, index, source.to(self.dtype), *x, **k)
            torch.Tensor.index_add = index_add
            # ... and fills illegal actions with -1e9, which float16 cannot hold.
            full = torch.full

            def full16(size, value, *x, dtype=None, **k):
                if dtype == torch.float16 and value == -1e9:
                    value = -6e4
                return full(size, value, *x, dtype=dtype, **k)
            torch.full = full16
            m.train()
            dtype = torch.bfloat16 if device.type == "cuda" else torch.float16
            for rep in range(2):  # the first pass warms up
                sync(device)
                t = time.perf_counter()
                for p_, c_, n_, k_, a_, adv_, pl_ in mbs:
                    with torch.autocast(device.type, dtype=dtype, enabled=amp):
                        logits, values, vlog = (m if net is None else net)(p_, c_, n_, k_, return_value_logits=True)
                        lp = torch.log_softmax(logits.float(), -1)
                        new = lp.gather(1, a_.unsqueeze(-1)).squeeze(-1)
                        ratio = (new + 2.0).exp()
                        surr = -torch.min(ratio * adv_, ratio.clamp(0.8, 1.2) * adv_).mean()
                        ent = -(lp.exp() * lp.clamp(min=-20)).sum(-1).mean()
                        vl = torch.nn.functional.cross_entropy(vlog.float(), pl_)
                        loss = surr + 0.5 * vl - 0.01 * ent
                    opt.zero_grad(set_to_none=True)
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(m.parameters(), 0.5)
                    opt.step()
                sync(device)
                dt = time.perf_counter() - t
            m.eval()
            torch.Tensor.index_add = orig
            torch.full = full
            return dt

        t_floor = floor(False)
        print(f"  floor   {1e6*t_floor/a.rows:7.1f} us/row  ({a.rows/t_floor:7.0f} rows/s)  ppo/floor {t_ppo/t_floor:.2f}x")
        if a.amp:
            try:
                t16 = floor(True)
                print(f"  floor16 {1e6*t16/a.rows:7.1f} us/row  ({a.rows/t16:7.0f} rows/s)  floor/floor16 {t_floor/t16:.2f}x")
            except Exception as e:  # autocast not supported for some op on this device
                print(f"  floor16 failed: {type(e).__name__}: {e}")
        # Step 2b: fewer GPU operations. The encoder runs once per length bucket (`BUCKETS` per
        # minibatch); fewer buckets pad more but launch fewer kernels.
        for k in [int(x) for x in a.buckets.split(",") if x]:
            m.BUCKETS = k
            t = floor(False)
            print(f"  buckets {k:2d} {1e6*t/a.rows:7.1f} us/row  ({a.rows/t:7.0f} rows/s)  vs floor {t_floor/t:.2f}x")
        m.__dict__.pop("BUCKETS", None)
        if a.compile:
            try:
                t = floor(False, torch.compile(m, dynamic=True))
                print(f"  compile {1e6*t/a.rows:7.1f} us/row  ({a.rows/t:7.0f} rows/s)  vs floor {t_floor/t:.2f}x")
            except Exception as e:
                print(f"  compile failed: {type(e).__name__}: {str(e)[:300]}")
        with torch.no_grad():
            for B in () if a.no_infer else (256, 1024, 4096):
                xs = [tuple(x[:B] for x in mb[:4]) for mb in mbs if mb[0].shape[0] >= B]
                if not xs:
                    continue
                for rep in range(2):
                    sync(device)
                    t = time.perf_counter()
                    for x in xs:
                        lg, v = m(*x)
                        torch.log_softmax(lg, -1).cpu()
                    sync(device)
                    dt = time.perf_counter() - t
                print(f"  infer B={B:5d} {1e6*dt/(B*len(xs)):7.1f} us/row  ({1e3*dt/len(xs):7.1f} ms/call)")


if __name__ == "__main__":
    main()
