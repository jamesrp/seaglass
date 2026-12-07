"""How much bigger the forward batches get if each lobby ran its own phases (no wait for the
slowest lobby) — from the decisions every model seat makes in every turn."""
import random, sys, collections
import numpy as np, torch
from seaglass_rl import checkpoint
from seaglass_rl.play import LEARNER, play_games
from seaglass_rl import train_lobby as tl

def main():
    L = int(sys.argv[2]); torch.set_num_threads(1)
    args = tl.parse_args(["--run-dir", "/tmp/x", "--model", "transformer", "--max-steps-per-turn", "80", "--no-reposition",
        "--p-bot", "0.15", "--force-curve", "standard", "--force-share", "0.0", "--school-tribes", "1:0.3,2:0.2"])
    config, lu, bots, mix = tl.settings(args)
    base, _ = checkpoint.load(sys.argv[1]); base.eval()
    opps = [f"snap{i}" for i in range(8)]
    models = {LEARNER: base, **{o: base for o in opps}}
    specs = tl.make_specs(config, L, lu, opps, bots, 0.15, random.Random(3), seed=5000, force_share=0.0, type_mix=mix, buys_share=1.0)
    res = play_games(config, specs, models, tl.play_options(args, aux=True), tuple([LEARNER] + opps))
    # per lobby, per turn index: max decisions over its model seats; per model per turn: rows
    per = collections.defaultdict(lambda: collections.defaultdict(int))  # (g)->turn->max
    for gi, r in enumerate(res):
        for t in r.trajectories:
            te = np.asarray(t["turn_end"]); n = len(te)
            k = 0; turn = 0
            for i in range(n):
                k += 1
                if te[i]:
                    per[gi][turn] = max(per[gi][turn], k); k = 0; turn += 1
    turns = max(max(d) for d in per.values()) + 1
    lock = sum(max(per[g].get(t, 0) for g in per) for t in range(turns))
    asyn = [sum(per[g].values()) for g in per]
    rows = sum(len(t["actions"]) for r in res for t in r.trajectories)
    print(f"{L} lobbies: model rows {rows}; lockstep steps {lock}; async steps max {max(asyn)}, mean {np.mean(asyn):.0f}")
    print(f"  mean rows per step (all models together): lockstep {rows/lock:.1f}, async ~{rows/np.mean(asyn):.1f} (while all lobbies are in flight)")
if __name__ == "__main__": main()
