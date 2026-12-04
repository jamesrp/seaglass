"""Where a training rollout's time goes, in one worker process (as `Player` runs `_play_chunk`).

Replicates one worker's share of a train_lobby iteration: the learner in 4 of 8 units, 8 snapshot
opponents (distinct models, as the league), 15% rule-bot seats, L2's school mix and curve flags.
Wraps the hot calls with timers. Usage:
    python rollout_prof.py CKPT LOBBIES [--opponents N] [--d-model D --layers L --heads H --ff F] [--capture F.pkl]

`forward[...]` is inside `act_batch[...]`. With --d-model the nets are fresh (random) ones of that size,
so their games differ; compare per-decision costs, not lobbies per second. --opponents 1 seats one
snapshot net in every opponent seat: an upper bound on batching all the snapshots in one forward.
"""
from __future__ import annotations

import argparse
import collections
import pickle
import random
import time

import numpy as np
import torch

from seaglass_rl import play, checkpoint
from seaglass_rl.play import LEARNER, play_games
from seaglass_rl import train_lobby as tl

T = collections.defaultdict(float)
N = collections.defaultdict(int)
BATCH = collections.defaultdict(list)
CAPTURE: list = []


def timed(name, fn):
    def w(*a, **k):
        t = time.perf_counter()
        try:
            return fn(*a, **k)
        finally:
            T[name] += time.perf_counter() - t
            N[name] += 1
    return w


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("ckpt")
    ap.add_argument("lobbies", type=int)
    ap.add_argument("--opponents", type=int, default=8)
    ap.add_argument("--d-model", type=int, default=0)
    ap.add_argument("--layers", type=int, default=3)
    ap.add_argument("--heads", type=int, default=4)
    ap.add_argument("--ff", type=int, default=128)
    ap.add_argument("--capture", default=None, help="pickle the learner's act_batch inputs here")
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--p-bot", type=float, default=0.15)
    a = ap.parse_args()
    torch.set_num_threads(1)

    args = tl.parse_args([
        "--run-dir", "/tmp/prof_run", "--model", "transformer", "--max-steps-per-turn", "80", "--no-reposition",
        "--p-bot", str(a.p_bot), "--force-curve", "standard", "--force-share", "0.0", "--school-tribes", "1:0.3,2:0.2",
    ])
    config, learner_units, bots, mix = tl.settings(args)
    base, _ = checkpoint.load(a.ckpt)
    cfg = dict(base.config)
    if a.d_model:
        cfg.update(d_model=a.d_model, layers=a.layers, heads=a.heads, ff=a.ff, head_dim=a.d_model)
        print("model:", cfg)

    def make(i: int):
        torch.manual_seed(i)
        m = checkpoint.model_from_config(cfg)
        if not a.d_model:
            m.load_state_dict(base.state_dict())
        m.eval()
        m._np_rng = np.random.default_rng(i)
        return m

    opponents = [f"snap{i}" for i in range(a.opponents)]
    models = {LEARNER: make(0), **{o: make(i + 1) for i, o in enumerate(opponents)}}
    print("params:", sum(p.numel() for p in models[LEARNER].parameters()))
    rng = random.Random(a.seed)
    specs = tl.make_specs(config, a.lobbies, learner_units, opponents, bots, args.p_bot, rng,
                          seed=a.seed * 1000, force_share=args.force_share, type_mix=mix,
                          buys_share=args.school_buys_share)

    # Wrap the hot calls.
    play.fast_encode = timed("encode", play.fast_encode)
    play.fast_mask = timed("mask", play.fast_mask)
    play._record = timed("record", play._record)
    play._apply = timed("apply(engine step)", play._apply)
    for name, m in models.items():
        orig_fwd = m.forward
        tag = "learner" if name == LEARNER else "opp"

        def fwd(*x, _o=orig_fwd, _t=tag, **k):
            t = time.perf_counter()
            r = _o(*x, **k)
            T[f"forward[{_t}]"] += time.perf_counter() - t
            N[f"forward[{_t}]"] += 1
            BATCH[_t].append(x[0].shape[0])
            return r
        m.forward = fwd
        orig_act = m.act_batch

        def act(pv, ci, nf, mk, deterministic=False, _o=orig_act, _t=tag):
            if a.capture and _t == "learner":
                CAPTURE.append((pv.copy(), ci.copy(), nf.astype(np.float16), mk.copy()))
            return _o(pv, ci, nf, mk, deterministic=deterministic)
        m.act_batch = timed(f"act_batch[{tag}]", act)
    # Bots act through Seat-level calls inside play_games: time via the bot objects' act.
    orig_bot = play._bot

    def bot_factory(ctrl, seed):
        b = orig_bot(ctrl, seed)
        if b is not None:
            b.act = timed("bot.act", b.act)
        return b
    play._bot = bot_factory

    t0 = time.perf_counter()
    results = play_games(config, specs, models, tl.play_options(args, aux=True), (LEARNER,))
    total = time.perf_counter() - t0

    decisions = sum(len(t["actions"]) for r in results for t in r.trajectories)
    turns = np.mean([r.turns for r in results])
    print(f"\n{a.lobbies} lobbies in {total:.2f}s ({a.lobbies/total:.2f} lobbies/s), mean turns {turns:.1f}, "
          f"learner decisions {decisions} ({decisions/a.lobbies:.0f}/lobby)")
    for k, t, n in sorted(((k, T[k], N[k]) for k in T), key=lambda r: -r[1]):
        print(f"  {k:24s} {t:7.2f}s {100*t/total:5.1f}%  calls {n:7d}  {1e6*t/max(n,1):8.1f} us/call")
    for tag, bs in BATCH.items():
        bs = np.array(bs)
        print(f"  batch[{tag}]: calls {len(bs)}, mean rows {bs.mean():.1f}, median {np.median(bs):.0f}, "
              f"rows total {bs.sum()}, share of calls with <=8 rows {np.mean(bs<=8):.2f}")
    if a.capture:
        with open(a.capture, "wb") as f:
            pickle.dump(CAPTURE, f)
        print("captured", len(CAPTURE), "batches")


if __name__ == "__main__":
    main()
