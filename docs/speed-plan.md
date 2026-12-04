# Speed Plan: Bigger Networks in Reasonable Time

James's question (2026-12-04): how far can self-play and the training update be sped up, so that
larger networks (4 times the size and beyond) train in reasonable time? This is an engineering
question only. The learning rules and the architecture stay as they are.

This document has the measured breakdown, a ranked plan with the gain expected from each step, and
what remains unknown until the Mac mini is measured. The scripts are in
[`rl/scripts/speed/`](../rl/scripts/speed/README.md).

## Short Answer

- **Today's net (0.18M parameters) can go about 2.5 to 3 times faster per iteration.** Two changes
  give about 2 times of that: play the next games while the update runs, and stop the update from
  preparing its data on the CPU.
- **A 4x net (0.70M) can then train at about today's speed per iteration.** Without these changes
  it is about 2 to 3 times slower.
- **A 16x net (3.6M) is limited by the Mac mini's GPU.** Even with a perfect pipeline the
  estimate is 1.5 to 2.5 minutes per 256-lobby iteration, against 31 seconds today for the small
  net and 3 to 6 minutes for a 16x net on today's code. At that size
  Max's RTX, or a rented GPU, is where the engineering pays.

The Mac numbers in this section are estimates. They come from cloud measurements, the known Mac
timings, and arithmetic counts. A 10-minute benchmark on the Mac (step 0) replaces them.

## What an Iteration Costs Today

On the Mac mini, one PPO iteration with today's net:

| Run | Lobbies | Play | Update |
| :--- | :--- | :--- | :--- |
| L3 (4 epochs) | 64 | 4.0 s | 15.5 s |
| `ppo_big` (1 epoch) | 256 | 15 s | 16 s |

Play and update run one after the other, so an iteration costs their sum. Play uses 4 CPU worker
processes. The update runs on the GPU (MPS) at about 13,000 rows a second. That is about 75 µs a
row, for a forward and backward pass of about 18 million floating-point operations. By that
count, the GPU's arithmetic would take about a fifth of the time; the rest is waiting.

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

## Open Questions for the Mac

- Which chip, how many performance and efficiency cores, and how much memory?
- The GPU update's ratio to its floor, for 1x, 4x and 16x. This sets the size of step 2.
- Whether float16 helps on MPS.
- GPU inference per row at batches of 256 to 4096. This decides whether step 6 pays on the Mac.
- How many worker processes the CPU can carry next to a GPU update.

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
