# Speed Plan: Bigger Networks in Reasonable Time

James's question (2026-12-04): how far can self-play and the training update be sped up, so that
larger networks (4 times the size and beyond) train in reasonable time? This is an engineering
question only. The learning rules and the architecture stay as they are.

This document has the measured breakdown, a ranked plan with the gain expected from each step, and
what remains unknown until the Mac mini is measured. The scripts are in
[`rl/scripts/speed/`](../rl/scripts/speed/README.md).

## Short Answer

Measured on the Mac mini on 2026-12-05 ([Mac Results](#mac-results-2026-12-05)) and verified in
real training runs on 2026-12-06 ([Verification Run](#verification-run-2026-12-06)). It is an Apple
M4 with 4 performance cores, 6 efficiency cores, a 10-core GPU and 16 GB. One 256-lobby, 1-epoch
iteration costs:

| Net | Today | With `--overlap` (built) | What limits it |
| :--- | :--- | :--- | :--- |
| 1x (0.18M) | 31.7 s (measured) | 22.1 s (measured, 1.43x) | The GPU update, slowed by the self-play beside it |
| 4x (0.70M) | about 56 s | about 40 to 45 s | The GPU update: self-play hides under it |
| 16x (3.6M) | about 2.8 min | about 2 to 2.5 min | The GPU update (minibatch 2048 for memory) |

- **Playing the next games during the update is the large gain.** It is built
  (`train_lobby --overlap`). In a real run it gave 1.43 times on today's net, with no cost to
  learning that 1,000 lobbies can see. It is less than the 1.8 times first estimated because the
  two slow each other by about a quarter when they share the Mac (the update 17.3 → 21.9 s, self-play
  14.4 → 18.2 s). The 4x and 16x figures above assume the same slowdown; they are estimates.
- **After that, the update on the Mac's GPU is the wall at every size.** The steps that looked next
  measured small. Preparing the data on the GPU would save 5 to 18% of the update. Float16 saves
  about 6% in a real run. Other bucket counts and `torch.compile` are slower on MPS. Bigger self-play batches would save 15 to 30% of self-play, which already runs hidden
  under the update.
- **So a 4x net trains at about today's speed per iteration, and a 16x net at about 4 times
  today's.** Beyond that it is hardware. The M4's GPU runs the update about 1.4 to 1.7 times as
  fast as its 4 performance cores. A GPU with ten times its throughput, such as an RTX 4090-class
  card or an M-series Max or Ultra, is what makes 16x and larger practical.

The first estimates (2026-12-04, below) were close for 4x and 16x, and too hopeful for 1x. They
assumed most of the update's time was the data path; on the Mac it is 15%.

## What an Iteration Costs Today

On the Mac mini, one PPO iteration with today's net:

| Run | Lobbies | Play | Update |
| :--- | :--- | :--- | :--- |
| L3 (4 epochs) | 64 | 4.0 s | 15.5 s |
| `ppo_big` (1 epoch) | 256 | 15 s | 16 s |

Play and update run one after the other, so an iteration costs their sum. Play uses 4 CPU worker
processes. The update runs on the GPU (MPS) at about 13,000 rows a second. That is about 75 µs a
row, for a forward and backward pass of about 18 million floating-point operations. Most of that
is the forward and backward pass itself, run as many small GPU operations; preparing and copying
the data is 15% of it ([Mac Results](#mac-results-2026-12-05)).

## Mac Results (2026-12-05)

`run_mac.sh` at `ed17428`, on `ppo_big` (the real net), with the Mac otherwise idle. The raw files
are in [`results/speed/`](results/speed/).

**The update on the GPU (MPS)**, per row, one epoch:

| Net | Trainer today | Floor (data already on the GPU) | Float16 floor | CPU, 4 threads |
| :--- | :--- | :--- | :--- | :--- |
| 1x | 75 µs | 64 µs (1.18x) | 62 µs | 106 µs |
| 4x | 166 µs | 156 µs (1.07x) | 142 µs | 283 µs |
| 16x (minibatch 2048) | 548 µs | 523 µs (1.05x) | 496 µs | not run |

The data path costs 5 to 18%, not most of the time. The floor itself is slow on the small net: by
an operation count about 0.3 TFLOPS for 1x, 0.6 for 4x and 0.9 for 16x, against a peak of about 4.
So the small net is held back by the cost of many small GPU operations inside the forward and
backward pass (8 length buckets per minibatch, 3 layers each), not by copies.

**Self-play on one performance core**, a worker's share of a 64-lobby and a 256-lobby iteration:

| | 16 lobbies | 64 lobbies | 64, one opponent net |
| :--- | :--- | :--- | :--- |
| Lobbies per second | 3.52 | 4.45 | 5.15 |
| Network calls | 84% | 79% | 76% |
| Rust encoder | 7% | 10% | 11% |
| Engine | 2% | 2% | 2.5% |
| Decisions a lobby (learner's 4 seats) | 941 | 922 | 895 |

A Mac core runs the forward 2.7 times (1x) to 4.8 times (16x) as fast as a container core. At 64
lobbies the forward is within 1.23 times of its large-batch floor of 83 µs a row. So batching it
better would save about 15% there, and about 30% at 16 lobbies. Lobbies in lockstep took 974 steps
where the longest lobby alone needs 702.

**Forward per row**, one performance core against the GPU:

| Net | CPU, batch 256 | GPU, batch 1024 |
| :--- | :--- | :--- |
| 1x | 84 µs | 21 µs |
| 4x | 135 µs | 43 µs |
| 16x | 437 µs | 140 µs |

The GPU is worth about 3 to 4 performance cores for inference. It is already busy with the update,
so moving self-play's forward passes onto it would not pay on this Mac.

## Verification Run (2026-12-06)

`rl/scripts/speed/run_mac_verify.sh` at `d357950`, in its own clone and venv on the Mac mini (the
Season 14 engine, since `ppo_big` does not load on Patch 37.2), 5:02 to 6:07 PM Pacific, the Mac
otherwise idle. Each arm is `train_lobby` from `ppo_big` with `ppo_big`'s settings (lr 5e-5
annealed, 256 lobbies, one epoch, 5 workers, 2 threads, MPS) and the same seed. Raw results:
[`results/speed/verify-20261206.txt`](results/speed/verify-20261206.txt).

| Arm | Iterations | s an iteration | Play | Update | KL | Learner place, last 10 |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| off | 60 | 31.7 | 14.4 | 17.3 | 0.0015 | 4.22 |
| `--overlap` | 60 | 22.1 | 18.2 | 21.9 | 0.0069 | 4.19 |
| `--overlap --amp fp16` | 15 | 20.7 | 16.6 | 20.7 | 0.0038 | 4.19 |

- **Speed.** `--overlap` is 1.43 times as fast (60 iterations in 1,336 s against 1,905 s).
  Iterations never waited for games (0.2 s on average), so the update is the wall. Running side by
  side, each slows the other by about a quarter; on this Mac the CPU work of the update (packing,
  dispatch) shares the 4 performance cores with 5 self-play workers.
- **Learning.** On against off: 4.50 against 4.50 ± 0.05 over 1,000 lobbies. Each against
  `ppo_big`: on 4.52, off 4.49, ± 0.07. At this rate 60 iterations move neither arm from its start,
  so this rules out a large cost from the one-update lag, not a small one over a long run.
  `train_search` has run with the same lag since 2026-12-02.
- **KL.** The update's KL to the acting policy is 4.6 times as large with `--overlap` (0.0069
  against 0.0015), because the games come from the policy one update back; the clip fraction is
  about 0.05. It is far under the early stop (1.5 × `--target-kl` 0.03 = 0.045). At higher rates
  (3e-4 for runs from scratch) watch the first iterations' KL, so the early stop does not cut the
  epoch short.
- **Float16** on MPS runs cleanly (loss scaler, no overflow in 15 iterations) and saves about 6%.
- **Step 2b.** Today's 8 length buckets are the fastest tried: 1, 2 and 4 buckets are 1.2 to 1.7
  times slower, 16 are 3 to 16% slower. `torch.compile` makes the 1x update 1.47 times slower and
  fails on the 4x net inside torch's MPS code generator (a symbolic size it cannot print); it also
  breaks the graph at `transformer.py`'s `if bool(has_tgt.any())`. Nothing to gain on MPS.

## Measured Breakdown (Cloud, 4 Cores, CPU Only)

The real nets are on the Mac, so a stand-in was used: 9kgamerbot cloned into the 64x3 transformer.
It ran with L2's game flags (`--max-steps-per-turn 80 --no-reposition --p-bot 0.15`, the school
mix), with the learner in 4 seats and 8 snapshot nets as the league. A container core is about 2.4
times slower than a Mac core, so compare ratios, not absolute times.

### Self-Play

One worker process, as `Player` runs it:

| | 16 lobbies (a 64-lobby iteration's share) | 64 lobbies (a 256-lobby iteration's share) |
| :--- | :--- | :--- |
| Lobbies per second, one core | 1.66 | 2.50 |
| **Network calls** (forward pass and sampling) | **83%** | **74%** |
| of which the snapshot opponents' nets | 54% | 44% |
| Rust encoder | 6% | 10% |
| Engine steps | 2% | 3% |
| Rule bots | 1.4% | 2.5% |
| Mask, record, the rest of the Python loop | 7% | 11% |
| Rows per learner forward, mean / median | 15 / 6 | 49 / 10 |
| Rows per opponent forward, mean / median | 3 / 2 | 8 / 4 |

The network calls are the cost. They run on batches far too small to be efficient, for three
reasons:

1. **Each snapshot net gets its own forward pass.** Up to 8 opponent nets each see only a few rows
   per step. With one net in every opponent seat, play is 1.46 times faster at 16 lobbies and 1.24
   times faster at 64.
2. **Every lobby waits for the slowest lobby at every turn.** The worker plays all its lobbies in
   lockstep, and a turn ends only when every seat in every lobby has ended it. The tail of each
   turn is a few seats still rolling. Over 64 lobbies this lockstep took 736 steps, while the
   longest lobby alone needs 406. If each lobby played its own turns, batches would be about 2.7
   times larger (`lockstep_sim.py`).
3. **A forward call has a fixed cost of about 1.2 ms on the container**, whatever its size. That
   is about 700 small torch operations.

The forward cost per row, on one thread:

| Rows per call | 1x (0.18M) | 4x (0.70M) | 16x (3.6M) |
| :--- | :--- | :--- | :--- |
| 1 | 1,200 µs | 2,110 µs | 5,190 µs |
| 16 | 322 µs | 737 µs | 2,960 µs |
| 256 | 228 µs | 511 µs | 2,080 µs |
| 1,024 | 194 µs | 481 µs | 1,950 µs |

Large batches bring today's net down to its arithmetic floor, about 200 µs a row on one container
core. For bigger nets that floor rises: about 2.3 times for 4x and about 9 times for 16x. Above 4x,
self-play's forward passes belong on the GPU, or on many more cores.

Running a fresh 4x net through the same rollout costs 1.4 times as much per decision as today's
net. The network calls' share rises from 83% to 88%.

### The Update

One epoch of `ppo_update` on 4 CPU threads, minibatch 4096:

| Net | µs per row | Rows per second | Peak memory, one 4096-row minibatch |
| :--- | :--- | :--- | :--- |
| 1x (0.18M) | 276 | 3,600 | 3 GB (the process) |
| 4x (0.70M) | 637 | 1,570 | 4.9 GB |
| 16x (3.6M) | 2,580 | 390 | 10.7 GB |

On the CPU the update is compute-bound: the trainer's update and a version with every minibatch
already in memory take the same time. On the Mac's GPU it is not. Three things probably cost the
most there, and the Mac benchmark will show which:

- **Each minibatch is rebuilt on the CPU and copied.** The packed batch is expanded to 101 slots of
  99 features: 164 MB of float32 per 4,096 rows, then copied to the GPU. The net uses only about
  25 of those 101 slots.
- **About a dozen host syncs per minibatch.** These are `.item()`, `.tolist()` and `bool(...)`
  calls in the forward pass and the loss.
- **Shapes change in every minibatch.** The bucket lengths and the count of legal actions vary,
  and Metal compiles kernels per shape.

**Mixed precision does not run yet.** Two lines in `transformer.py` break it: an `index_add` of a
half-precision source into a float32 tensor, and a `-1e9` fill that float16 cannot hold. Both
fixes are small.

## The Plan, Ranked

The steps are ordered by what they buy for bigger nets against what they cost to build. Steps 1 to 3
are small.

| # | Step | Expected gain | Cost | Changes learning? |
| :--- | :--- | :--- | :--- | :--- |
| 0 | **Measure the Mac** (`run_mac.sh`): chip, cores, the GPU update against its floor, float16, GPU inference | Replaces the estimates here | 10 minutes with the Mac idle | No |
| 1 | **Play the next games while the update runs** in `train_lobby`, as `train_search` already does | 1.6 to 1.9 times on today's iterations (31 s → about 17 s). For big nets this lets the CPU and the GPU work at once. | Small | Slightly: games are played by the weights from one update earlier. Confirm with one A/B run. |
| 2 | **Fix the update's data path**: the batch goes to the GPU once, minibatches are cut there, no host syncs, fixed shapes | Whatever the GPU's trainer-to-floor ratio is. Estimate 1.3 to 2 times on today's net, less on big nets. | Medium | No (same numbers) |
| 3 | **Mixed precision** (bfloat16 on CUDA; float16 on MPS if step 0 shows a gain) | CUDA: about 2 times on big nets. MPS: step 0 decides. | Small | Rounding only |
| 4 | **Bigger rollout batches**: (a) each lobby plays its own turns without waiting for the others; (b) one forward for all the snapshot nets | 1.3 times (64 lobbies per worker) to 1.8 times (16 per worker) on self-play | Medium | No |
| 5 | **More self-play workers while the update runs** | Up to the free cores (today half the cores play) | Tiny | No |
| 6 | **A GPU inference server for self-play** | Large on a CUDA box with few cores. Small on the Mac mini, whose GPU is already the limit for big nets. | Medium to large | No |
| 7 | **Step and encode lobbies in Rust, in batches** (EnvPool-style) | Removes most of the CPU work left once the network calls are batched or moved: the encoder, the masks and the per-decision Python loop, 17 to 26% of self-play today | Large: `play_games` has many options to carry over | No |

After steps 1 to 5, the estimate per 256-lobby, 1-epoch iteration on the Mac mini is as follows.
The GPU rows assume it reaches 0.7 to 1.2 TFLOPS on these shapes.

| Net | Today | After steps 1 to 5 | Bound by |
| :--- | :--- | :--- | :--- |
| 1x (0.18M) | 31 s | 10 to 12 s | Self-play on the CPU, and the update's overheads |
| 4x (0.70M) | 50 to 90 s | 20 to 30 s | The GPU update, with self-play alongside it |
| 16x (3.6M) | 3 to 6 min | 1.5 to 2.5 min | The GPU's arithmetic. A minibatch of 2048, or activation checkpointing, may be needed for memory. |

On a CUDA card such as Max's RTX, bfloat16 and `torch.compile` would cut the 16x update to seconds.
Self-play would then be the limit, and steps 6 and 7 come first.

### The Plan After the Mac Results

| # | Step | Measured or expected gain on the Mac mini | Status |
| :--- | :--- | :--- | :--- |
| 1 | Play during the update (`--overlap`) | 1.43 times measured on 1x (31.7 → 22.1 s); about 1.3 to 1.4 expected on 4x | Built and verified: on against off level (± 0.05) |
| 2 | The update's data path on the GPU | 5 to 18% of the update | Small, so later |
| 2b | Fewer GPU operations in the update: fewer, larger length buckets; `torch.compile` on MPS | None. Fewer buckets are 1.2 to 1.7 times slower, 16 buckets 3 to 16% slower than today's 8; compile is slower on 1x and fails on 4x (a torch MPS bug) | Closed on MPS. Compile may still pay on CUDA. |
| 3 | Float16 (`--amp fp16`) | About 6% per iteration in a real run on MPS (22.1 → 20.7 s) | Built, off by default. It is for CUDA (bf16). |
| 4 | Bigger self-play batches | 15 to 30% of self-play, which is hidden under the update | Later |
| 5 | More self-play workers (the 6 efficiency cores) | Only matters once self-play is longer than the update | Later |
| 6 | GPU inference server | None on this Mac (the GPU is the update's) | For a CUDA box |
| 7 | Rust batch env | Self-play only | Later |

## Open Questions for the Mac

Answered on 2026-12-05 (above): an M4 with 4 performance and 6 efficiency cores and 16 GB. The
update's trainer-to-floor ratio is 1.05 to 1.18. Float16 barely helps. GPU inference equals 3 to 4
performance cores. Answered on 2026-12-06: the A/B for step 1 (level) and step 2b (no gain). Still
open: how much self-play the efficiency cores add next to a GPU update, and whether fewer self-play
workers make `--overlap` faster by slowing the update less (a 10-minute test; not run).

## Status

- **2026-12-04: measured and planned.** The breakdown was measured in the cloud and the plan
  written. The Mac benchmark (`rl/scripts/speed/run_mac.sh`, at commit `ed17428`) is queued as stage
  B of the Amber Eye thread's queue 4: it runs first, on an idle Mac, once queue 3 ends and James
  starts queue 4.
- **2026-12-04: step 1 built, `train_lobby --overlap`.**
  - The next iteration's games play during this iteration's update, as in `train_search`.
  - No play is pending while a check uses the worker pool.
  - New log keys: `wait_s` and `iter_s`. Without the flag nothing changes.
  - In the cloud (4 cores, 2 workers, 2 threads, 32 lobbies, 2 epochs), iterations 2 to 5 took
    13.4 s with it against 19.8 s without. Play was always shorter than the update, so no iteration
    waited.
  - Still to do: a matched A/B on the Mac, because of the one-update policy lag.
- **2026-12-04: step 3 built, `train_lobby --amp off|bf16|fp16`** (default off, or
  `$SEAGLASS_AMP`).
  - Only the forward of the PPO update runs under autocast. The losses are float32, and fp16 adds a
    loss scaler.
  - The nets now return float32 logits, values and aux outputs. Without autocast that is a no-op:
    outputs are bit-identical.
  - `train_search` refuses `--amp` for now.
  - On the cloud CPU bf16 is slower, as expected. Its worth on MPS and CUDA is for the Mac benchmark
    and Max's machine to show.
- **Step 2 waits for the Mac numbers.** The rl tests pass: 475 passed, 5 skipped.
- **2026-12-05: the Mac benchmark ran** (queue 4, stage B, 10:16 to 10:19 AM Pacific). Results are
  above and in `results/speed/`. Step 2 drops in rank. Next: the A/B for `--overlap`, and a short
  Mac test of step 2b, when the Mac is free (queue 4 runs until about 4 AM Pacific Sunday).
- **2026-12-06: verified on the Mac** ([Verification Run](#verification-run-2026-12-06)).
  `--overlap` is 1.43 times as fast on today's net and level with the trainer without it; float16
  saves about 6%; step 2b gains nothing on MPS and is closed. The branch now has Patch 37.2
  (jpfeiff-updates `6674737` merged in); the rl tests pass there (496 passed, 63 skipped, 1 known
  failure: the text embeddings' coverage on the new pool, as on jpfeiff-updates). Recommended:
  `--overlap` on for every `train_lobby` run on the Mac.
