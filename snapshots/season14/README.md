# Season 14 snapshot (`season14-final`)

The strongest networks trained on Patch 37.0.2 (Season 14), saved before the move to Patch 37.2. This
commit sits on top of `jpfeiff-updates` at 762ce6e, after #16 and #17 were merged. Only the tag
`season14-final` points at it; it was never merged into a branch, so the network files don't travel
upstream.

## Using a network

The networks only load with this commit's code. Patch 37.2 changes the card vocabulary (1,044 to 1,372
rows) and the static card features (279 to 300 columns), so `checkpoint.load` on later code refuses
them; moving one to 37.2 needs a migration that maps rows by card id (jamesrp/seaglass#19).

    git checkout season14-final
    cd rl && maturin develop --release --manifest-path ../engine/Cargo.toml --features python
    python -m seaglass_rl.ladder versus ../snapshots/season14/nets/size_big.pt ../snapshots/season14/nets/l2.pt --games 2000

The files are the runs' `latest.pt` with the optimizer state removed (`extra["snapshot"]` names the
source). They load with `seaglass_rl.checkpoint.load`; checked on this commit (Linux, CPU), with a
40-lobby `versus` of `size_big` against `l2` (4.24 against 4.76).

## The networks

| File | Run on the Mac mini | Started from | Size | Updates | Head to head (2,000 lobbies, 4 seats a side, ± 0.04) |
|---|---|---|---|---|---|
| `nets/l2.pt` | `runs/school/l2` (Stage 6c, no curve) | run L1, from run F | 64 wide, 3 layers, 176k parameters | 1,200 | 0.44 places ahead of iteration 1870, 0.43 ahead of run F (both with no curve) |
| `nets/ppo_big.pt` | `runs/amber/ppo_big` (PPO, 256 lobbies an update, 1 epoch) | L2 | same | 740 | 4.31 against L2's 4.69 |
| `nets/size_small.pt` | `runs/amber/size_small` (PPO 6.5 h, `--anneal-time`) | ppo_big | same | 407 | 4.26 against L2's 4.74; 4.46 against ppo_big's 4.54 |
| `nets/size_big.pt` | `runs/amber/size_big` (PPO 6.5 h, `--anneal-time`) | a 4x student distilled from ppo_big | 128 wide, 4 layers, 698k parameters | 248 | 4.26 against L2's 4.74; 4.41 against ppo_big's 4.59; 4.49 against size_small's 4.51 |

`size_small` and `size_big` are the best two and level with each other: at equal training hours the
4x network did not pull ahead. All four nets play by sampling, with no search, as they were rated.

## What else is here

- `logs/NAME.log.jsonl`: each run's training log (one row an update: losses, entropy, KL, place in the
  training lobbies, and the periodic checks against the rule bots and the probe). `logs/size_*.args.json`
  are the size test's command lines.
- `races/`: the head-to-head results behind the table and the Amber Eye runs' other races, as written by
  `ladder versus` (`.txt` summary, `.json` per lobby).

## Where the results are written up

- `docs/neural-opponents-sprint.md`: the sprint, Stages 1 to 6, with every gate and run (the curve, the
  schools, the solver and the learned judge, runs L1 and L2).
- `docs/review-2026-11-27.md`: the review after Stage 4.
- `docs/amber-eye-plan.md`: the search inside the training games, the closed loop, PPO at larger
  batches, and the size test's report (training curves, levelling, direction, board size by turn).
- `docs/results/`: the result files of each stage.
