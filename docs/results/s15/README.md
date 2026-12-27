# Season 15: the first training runs (2026-12-06/07)

The question: on Patch 37.2, does a Season 14 net carried over by `seaglass_rl.migrate` (PR #21) beat a net trained
from scratch for the same hours? Run on the Mac mini by `rl/scripts/s15/queue_s15.sh`, code 85cfc1a (jpfeiff-updates
with PRs #18 and #21), from 2026-12-06 6:51 PM to 2026-12-07 2:56 AM Pacific. The files here are copies of
`runs/s15/` on the Mac.

## The two runs

Both trained side by side for 8 hours with `--overlap`, 256 lobbies an iteration, one epoch, 4 learner seats in 8,
lr annealed over the hours, the same transformer size (64 wide, 3 layers, 4 heads, ff 128; 0.18M parameters).

| | Start | Flags | Iterations | Seconds an iteration at the end |
|---|---|---|---|---|
| warm | `runs/amber/size_small` migrated (w0) | ppo_big's: L2's league and schools, rule bots 0.15, lr 5e-5 | 734 | 39 |
| scratch | fresh | `--pure`, lr 3e-4 | 883 | 33 |

## Results

Races of 4 seats against 4, 2,000 lobbies, seed 7950000, ± 2σ.

| Race | a | b | a − 4.5 |
|---|---|---|---|
| warm against w0 | 3.63 | 5.37 | −0.87 ± 0.03 |
| warm against scratch | 3.92 | 5.08 | −0.58 ± 0.04 |
| scratch against w0 | 4.16 | 4.84 | −0.34 ± 0.04 |
| warm against its iteration 360 (halfway) | 4.26 | 4.74 | −0.24 ± 0.04 |
| warm against its iteration 120 | 3.95 | 5.05 | −0.55 ± 0.04 |
| scratch against its iteration 440 (halfway) | 3.98 | 5.02 | −0.52 ± 0.04 |

The last three were run after the queue (`runs/s15/check_*.txt`).

Fast ladder (500 lobbies, 2 net seats against 9kgamerbot, 9kgamerbot-tempo and the heuristic bot): w0 1.66, warm
1.55, scratch 1.66. **On 37.2 the rule-bot ladder is saturated**: an untrained migrated net already takes 47% of
first places, so it no longer tells nets apart. Races between nets are the measure until the ladder has stronger
seats (9kgamerbot directions for 37.2, the human yardstick for Season 15).

How they play (fast-ladder lobbies, `rate_*.txt`):

| | w0 | warm | scratch |
|---|---|---|---|
| Tier on turn 7 / 10 / 13 | 3.4 / 3.9 / 4.9 | 3.3 / 3.6 / 4.5 | 3.1 / 3.3 / 3.9 |
| Median board stats, turn 10 / 16+ | 350 / 1,352 | 496 / 1,893 | 408 / 1,466 |
| Tier 5-6 minions on the board, turn 9 | 1.4 | 1.5 | 1.6 |
| Hero Power a turn (training) | | 0.00 | 0.28 to 0.39 |
| Last boards | mech 33%, dragon 29%, pirate 18% | mech 33%, dragon 32%, pirate 13% | none 31%, mech 29%, dragon 24% |

## Readings

- **The migration carries strength.** After the same 8 hours the warm net leads the scratch net by 0.58 places.
- **37.2 still had a lot to teach the migrated net**: 8 hours added 0.87 places, and the scratch net, from nothing,
  passed w0 by 0.34 in the same hours.
- **Both were still improving at the end, the scratch net faster**: 0.52 over its second half against the warm
  net's 0.24. Whether the scratch net closes the gap is the open question; `continue_s15.sh` runs both on (below).
- **The warm net levels less as it trains** (Tier 3.9 to 3.6 on turn 10), the drift toward tempo seen all through
  Season 14, but its late boards are 40% larger than w0's.
- **The warm net never presses the Hero Power**, L2's blind spot carried over (`docs/amber-eye-plan.md`); the scratch
  net does, 0.3 a turn.
- Every net takes about 1.5 Tier 5-6 minions on turn 9 on Tier 3.3 to 3.7: the Timewarped Tavern.

## Continuing to 24 hours (`continue_s15.sh`)

Both runs resumed from their `latest.pt` (weights, Adam state, iteration count, snapshot pool) for 16 more hours,
side by side, warm at lr 5e-5 and scratch at 1.5e-4, each annealed over the 16 hours, seed 16; the 8-hour nets kept
as `runs/s15/warm_8h.pt` and `scratch_8h.pt`. 2026-12-09 6:04 AM to 10:11 PM Pacific. Warm went from iteration 735
to 1,997 (46 s an iteration), scratch from 884 to 2,385 (38 s).

| Race (2,000 lobbies, 4 seats against 4) | a | b | a − 4.5 |
|---|---|---|---|
| warm at 24 h against warm at 8 h | 4.15 | 4.85 | −0.35 ± 0.04 |
| scratch at 24 h against scratch at 8 h | 3.89 | 5.11 | −0.61 ± 0.04 |
| warm at 24 h against scratch at 24 h | 4.20 | 4.80 | −0.30 ± 0.04 |
| warm at 24 h against w0 | 3.39 | 5.61 | −1.11 ± 0.03 |

| Fast-ladder lobbies | warm 8 h | warm 24 h | scratch 8 h | scratch 24 h |
|---|---|---|---|---|
| Tier on turn 7 / 10 / 13 | 3.3 / 3.6 / 4.5 | 3.3 / 3.4 / 4.3 | 3.1 / 3.3 / 3.9 | 3.3 / 3.4 / 4.0 |
| Median board stats, turn 10 / 16+ | 496 / 1,893 | 542 / 2,280 | 408 / 1,466 | 496 / 1,997 |
| Hero Power a turn (training) | 0.00 | 0.00 | 0.28 to 0.39 | 0.30 to 0.39 |
| Fast ladder | 1.55 | 1.55 | 1.66 | 1.55 |

- **The gap halved**: warm leads by 0.30 after 24 hours each, from 0.58 after 8. Scratch gained 0.61 on its 8-hour
  self in the 16 hours, warm 0.35.
- **Both still gain**, and the warm net gained more in these 16 hours than over the second half of its first 8
  (0.35 against 0.24): raising the rate again on resume did no harm.
- **The two now play alike**: Tier 3.4 on turn 10 for both, mech and dragon boards; the warm net's late boards are
  about 15% larger, and only the scratch net presses the Hero Power.
- The best Season 15 net is now `runs/s15/warm/latest.pt` (24 hours, iteration 1,997): 1.11 places ahead of the
  Season 14 net it started from.

A further round: `ROUND=2 FROM_TAG=24h HOURS=24 SEED=17 continue_s15.sh` keeps the 24-hour nets as `warm_24h.pt` and
`scratch_24h.pt` and writes `cont2_*` races and `summary_cont2.txt`.

## A second round, to 48 hours

`ROUND=2 FROM_TAG=24h HOURS=24 SEED=17`, 2026-12-11 6:47 PM to 2026-12-12 6:54 PM Pacific, side by side, same rates
(warm 5e-5, scratch 1.5e-4, annealed over the 24 hours). Warm went from iteration 1,998 to 3,785 (48 s an
iteration), scratch from 2,386 to 4,624 (39 s).

| Race (2,000 lobbies, 4 seats against 4) | a | b | a − 4.5 |
|---|---|---|---|
| warm at 48 h against warm at 24 h | 4.24 | 4.76 | −0.26 ± 0.04 |
| scratch at 48 h against scratch at 24 h | 4.08 | 4.92 | −0.42 ± 0.04 |
| warm at 48 h against scratch at 48 h | 4.28 | 4.72 | −0.22 ± 0.04 |
| warm at 48 h against w0 | 3.22 | 5.78 | −1.28 ± 0.03 |

| Fast-ladder lobbies | warm 24 h | warm 48 h | scratch 24 h | scratch 48 h |
|---|---|---|---|---|
| Tier on turn 7 / 10 / 13 | 3.3 / 3.4 / 4.3 | 3.2 / 3.4 / 4.1 | 3.3 / 3.4 / 4.0 | 3.5 / 3.5 / 4.2 |
| Median board stats, turn 10 / 16+ | 542 / 2,280 | 580 / 2,594 | 496 / 1,997 | 547 / 2,082 |
| Tier 5-6 minions on the board, turn 16+ | 1.7 | 1.5 | 1.7 | 2.0 |
| Hero Power a turn (training) | 0.00 | 0.00 | 0.30 to 0.39 | 0.30 to 0.36 |
| Mech share of last boards | 33% | 39% | 32% | 41% |

- **The gap closes slowly now**: 0.58 at 8 hours, 0.30 at 24, 0.22 at 48. At this rate the scratch net would need
  several more days to draw level, so the migration's head start is worth more than two days of Mac time at this size.
- **Both gain less per hour**: warm 0.26 in these 24 hours (0.35 in the 16 before), scratch 0.42 (0.61 before). At
  0.18M parameters both may be nearing what the size holds.
- **The warm net keeps the larger boards** (25% larger after turn 16) on more Mech; the scratch net levels a little
  faster and still presses the Hero Power, the warm net never.
- The best Season 15 net is `runs/s15/warm/latest.pt` (48 hours, iteration 3,785): 1.28 places ahead of the Season 14
  net it started from.

## The 4x net beside the warm net (`big_s15.sh`)

Season 14's `size_big` (128 wide, 4 layers, 4 heads, ff 256; 0.71M parameters), migrated, trained on 37.2 with
the warm net's flags (lr 5e-5 annealed, seed 18, `--overlap`) for 24 hours beside the warm net (resumed), 2026-12-12
9:17 PM to 2026-12-13 9:27 PM Pacific. The 4x net ran 1,132 iterations (76 s an iteration), the warm net 3,786 to
5,162 (63 s). The warm net had the same half of the Mac for its first 24 hours, so the 4x net at 24 hours against
`warm_24h.pt` is a race at equal hours.

| Race (2,000 lobbies, 4 seats against 4) | a | b | a − 4.5 |
|---|---|---|---|
| 4x at 24 h against warm at 24 h (equal hours) | 4.46 | 4.54 | −0.04 ± 0.04 |
| 4x at 24 h against warm at 72 h | 4.75 | 4.25 | +0.25 ± 0.04 |
| 4x at 24 h against its start (migrated size_big) | 3.41 | 5.59 | −1.09 ± 0.03 |
| warm at 72 h against warm at 48 h | 4.41 | 4.59 | −0.09 ± 0.04 |

| Fast-ladder lobbies | warm 72 h | 4x 24 h |
|---|---|---|
| Tier on turn 7 / 10 / 13 | 3.3 / 3.5 / 4.2 | 3.5 / 3.6 / 4.5 |
| Median board stats, turn 10 / 16+ | 606 / 2,546 | 554 / 2,117 |
| Hero Power a turn (training) | 0.00 | 0.00 |
| Mech share of last boards | 35% | 42% |

- **At equal hours the 4x net is level with the small one** (0.04, at the edge of the noise), on 57% of its
  iterations: it learns more from each update and costs more for each, as in Season 14's size test.
- **The small net has nearly stopped gaining**: 0.09 places in its last 24 hours (0.87, 0.35 and 0.26 before). It was
  1.28 places past its start at 48 hours; more hours at this size buy little now.
- The 4x net levels a little faster (Tier 3.6 on turn 10, 4.5 on 13) with smaller late boards, and it also never
  presses the Hero Power: the blind spot came over from Season 14 with both migrated nets.
- The best Season 15 net is still `runs/s15/warm/latest.pt` (72 hours, iteration 5,162), 0.25 ahead of the 4x net.

## The 4x net alone for 48 more hours (`big_s15.sh`, round 2)

`ROUND=2 FROM_TAG=24h HOURS=48 SEED=19 BIG_ONLY=1`: the 4x net resumed alone on the Mac, lr 5e-5 annealed over the 48
hours, 2026-12-14 2:32 PM to 2026-12-16 2:38 PM Pacific, iterations 1,133 to 4,776 (47 s an iteration with the
whole Mac, against 76 s beside the warm net).

| Race (2,000 lobbies, 4 seats against 4) | a | b | a − 4.5 |
|---|---|---|---|
| 4x at 72 h against 4x at 24 h | 3.76 | 5.24 | −0.74 ± 0.04 |
| 4x at 72 h against warm at 72 h | 4.03 | 4.97 | −0.47 ± 0.04 |

| Fast-ladder lobbies | warm 72 h | 4x 24 h | 4x 72 h |
|---|---|---|---|
| Tier on turn 7 / 10 / 13 | 3.3 / 3.5 / 4.2 | 3.5 / 3.6 / 4.5 | 3.6 / 3.7 / 4.5 |
| Median board stats, turn 10 / 16+ | 606 / 2,546 | 554 / 2,117 | 622 / 2,739 |
| Hero Power a turn (training) | 0.00 | 0.00 | 0.17 to 0.26 |
| Mech share of last boards | 35% | 42% | 48% |

- **The 4x net is now the best Season 15 net**, 0.47 places ahead of the warm net, and it gained 0.74 in these 48
  hours while the small net gained 0.09 in its last 24. The small net's slowdown was its size.
- The comparison is not at equal machine time: the 4x net had about 60 hours of the whole Mac (24 at half, 48
  alone), the warm net about 36 (72 at half). Hour for hour of the Mac it is at least level, and it is still
  climbing.
- **It took up the Hero Power on its own** (0.17 to 0.26 a turn by the end, from none), so the blind spot carried
  over from Season 14 is not fixed for a net with room to learn it.
- It levels slightly faster, keeps the largest late boards so far, and leans further into Mech (48% of last boards).
- The best Season 15 net is `runs/s15/big/latest.pt` (0.71M parameters, iteration 4,776).

## The 4x net alone for 48 more hours (round 3, to 120 hours)

`ROUND=3 FROM_TAG=72h HOURS=48 SEED=20 BIG_ONLY=1`, 2026-12-17 8:49 PM to 2026-12-19 8:56 PM Pacific, iterations
4,777 to 8,250 (50 s an iteration).

| Race (2,000 lobbies, 4 seats against 4) | a | b | a − 4.5 |
|---|---|---|---|
| 4x at 120 h against 4x at 72 h | 4.29 | 4.71 | −0.21 ± 0.04 |
| 4x at 120 h against warm at 72 h | 3.89 | 5.11 | −0.61 ± 0.04 |

| Fast-ladder lobbies | 4x 72 h | 4x 120 h |
|---|---|---|
| Tier on turn 7 / 10 / 13 | 3.6 / 3.7 / 4.5 | 3.5 / 3.7 / 4.5 |
| Median board stats, turn 10 / 16+ | 622 / 2,739 | 605 / 2,415 |
| Tier 5-6 minions on the board, turn 16+ | 1.7 | 1.9 |
| Hero Power a turn (training) | 0.17 to 0.26 | 0.23 to 0.34 |
| Mech share of last boards | 48% | 48% |

- **The 4x net is flattening too**: 0.21 places in these 48 hours against 0.74 in the 48 before, much as the small
  net went from 0.35 to 0.09. It now leads the warm net by 0.61.
- Its play changed little: the same Tiers, Mech on half its last boards, a little more Hero Power, more Tier 5-6
  minions late but a smaller median late board.
- The best Season 15 net is `runs/s15/big/latest.pt` (0.71M parameters, iteration 8,250, 120 hours).
- Both sizes now show the same shape: fast gains, then a slowdown at a level that rises with size. More hours of
  this recipe buy little at either size.

## Measurements: search with the 4x net, and a 16x net's speed (`measure_s15.sh`)

2026-12-20 7:30 to 8:05 AM Pacific on the Mac mini, the 4x net at 120 hours (`runs/s15/big/latest.pt`) against
itself, 2,000 lobbies an arm, 4 seats each, seed 7950000. The search is step 1 of `docs/amber-eye-plan.md` (no
lines: the critic scores the state right after each candidate). Side b plays as in training, sampling its policy.

| Arm (side a) | a | b | a − 4.5 | Time (plain race: 137 to 179 s) |
|---|---|---|---|---|
| Search, 4 candidates, 8 samples | 4.30 | 4.70 | −0.20 ± 0.04 | 658 s (about 3.8 times) |
| Search, 8 candidates, 16 samples | 4.30 | 4.70 | −0.20 ± 0.04 | 1,017 s (about 5.8 times) |
| No search, its most likely action (the control) | 4.40 | 4.60 | −0.10 ± 0.04 | 174 s |

- **The search is worth 0.20 places, and half of that is the first choice alone.** On Season 14 the same search
  gave 0.23 to 0.27 on L2 and the first choice 0.06, so the 4x net's sampling costs it more than L2's did.
- Doubling the search adds nothing: what limits it is the critic's one-step judgement, not the samples.
- For an opponent people play against, taking the most likely action is a free 0.10.

A fresh 16x net (256 wide, 6 layers, 8 heads, ff 512: 3.63M parameters), the 4x net's settings, minibatch 2048,
8 iterations on MPS with `--overlap`:

| Iterations 3 to 7 | 16x, fresh | 4x at 120 h (round 3, last 5) |
|---|---|---|
| Decisions an iteration | 52k to 59k | 266k to 284k |
| Update, µs a decision | about 400 | about 190 |
| Play, µs a decision | about 230 | about 175 |
| Seconds an iteration | 20 to 25 | 47 to 53 |

- It runs within the Mac's 16 GB. A fresh net makes a fifth of the 4x net's decisions, so its iterations are short
  now. At the 4x net's game length the update would take about 110 s, so **about 2 minutes an iteration, 2.2
  times the 4x net**, as `docs/speed-plan.md` estimated (2 to 2.5 minutes): about 1,500 iterations in 48 hours.

## Growing a 16x net from the 4x net (`grow_s15.sh`)

2026-12-20 to 12-22 on the Mac mini. The 4x net at 120 hours (`runs/s15/big_120h.pt`) was copied into a fresh 16x
net (256 wide, 6 layers, 8 heads, ff 512: 3.63M parameters) by distillation, as the 4x net was grown from ppo_big
on Season 14 (`docs/amber-eye-plan.md`, "The 4x student"), then trained with PPO. Races are 4 seats against 4,
seed 7950000: the student's over 2,000 lobbies on the Mac, the snapshots' over 200 or 400 in the cloud.

**The copy works.** `distill generate`: 2,000 lobbies of the 4x net with the search on four seats, 1.88M decisions
in 17 minutes. `distill train --student 256,6,8,512 --value-target teacher`, 6 epochs at 1e-3 (16 minutes each):
89.5% agreement with the 4x net's first choice on held-out decisions (the 4x net's own: 94.3%). Against the 4x net:
4.52 against 4.48, +0.02 ± 0.04, level.

**PPO makes it worse, three times.** Each run starts from the copy, the 4x net's flags, minibatch 2048 (for memory),
about 145 seconds an iteration:

| Run | Learning rate | League at the start | Iter 30 | 60 | 90 to 100 | 120 to 150 | Later |
|---|---|---|---|---|---|---|---|
| big16 | 5e-5 | empty (rule bots for 10 iterations) | +0.21 | +0.67 | +1.05 | +1.37 | +1.09 at 279 |
| big16b | 5e-5 | the copy and the 4x net | +0.34 | +1.01 | +1.25 | | stopped at 106 |
| big16c | 2.5e-5 | the copy and the 4x net | +0.04 | +0.10 | +0.47 | +0.86 | +0.95 at 240, +0.87 at 400 |

(a − 4.5 against the 4x net at 120 hours; positive: the 16x net is worse; ± 0.08 to 0.13.)

- All three slide the same way: the policy's entropy rises, the critic's explained variance falls (0.50 to 0.10 to
  0.40), the KL of an update rises (0.003 to 0.009 at 2.5e-5; 0.012 to 0.018 at 5e-5), and it levels less (Tier on
  turn 7 on the fast ladder 3.6 down to 2.0 to 2.8) and rolls more. Its place against its own league rises.
- Putting the copy and the 4x net in the league from the start did not stop it. Halving the rate slowed it by about
  half.
- The same recipe kept a distilled 4x student healthy on Season 14 (`runs/amber/size_big`, lr 5e-5, minibatch
  4096: KL 0.002 falling to 0, explained variance 0.52 to 0.54, 248 iterations), and the 4x net's own Season 15
  rounds too (KL about 0.004, explained variance 0.41 rising to 0.50). The 16x runs differ only in width and in
  the half-size minibatch, which doubles the optimizer's steps an iteration.
- Leading explanation: the steps are too large for the wider net. A transformer twice as wide usually wants about
  half the rate, and the minibatch doubles the steps, so the match for the 4x recipe is about 1.25e-5 at minibatch
  2048. Tested next (big16d, below): it holds.
- Runs kept on the Mac: `runs/s15/big16`, `big16b`, `big16c` (snapshots every 10 iterations), the copy
  `runs/s15/grow/student.pt` and its data `runs/s15/grow/data`.

### At a quarter of the rate it holds, and after 48 hours the 16x net is the best Season 15 net (big16d)

2026-12-23 10:36 AM to 12-25 10:55 AM on the Mac mini: the copy, lr 1.25e-5 annealed over 48 hours, seed 25, the
copy and the 4x net in the league from the start (`RUN16=big16d LR=1.25e-5 SEED=25 POOL_SEED=...`), 1,046
iterations. Snapshots raced in the cloud against the 4x net at 120 hours (a − 4.5; negative: the 16x net is better):

| Iteration | 30 | 60 | 90 | 110 | 300 | 500 | 750 | 1,046 (end, 2,000 lobbies on the Mac) |
|---|---|---|---|---|---|---|---|---|
| a − 4.5 | +0.08 ± 0.13 | −0.01 ± 0.09 | +0.03 ± 0.13 | −0.05 ± 0.09 | −0.07 ± 0.11 | −0.05 ± 0.09 | −0.08 ± 0.08 | **−0.09 ± 0.04** |

- The slide is gone: the KL of an update stayed at 0.001 (0.000 at the end of the anneal), the critic's explained
  variance at 0.48 to 0.55, the policy's entropy at 0.50 to 0.53, Tier on turn 7 on the fast ladder at 3.4 to 3.5,
  over the whole run. So the step size was the cause.
- The last net beats its start (the copy) by 0.13 ± 0.04 (4.37 against 4.63, 2,000 lobbies) and the 4x net by
  0.09 ± 0.04 (4.41 against 4.59): **`runs/s15/big16d/latest.pt` is the best Season 15 net.** For comparison the 4x
  net gained 0.21 over its last 48 hours, so the 16x net is still learning slowly at this rate.
- Fast ladder (saturated on 37.2): its median board on turns 16+ is 2,639 (the 4x net's 2,415); last boards 48%
  Mechs, then Dragons and none at 16% each, Pirates 12%. The same style, played slightly better.
- Round 2 (`big16e`, James 2026-12-24: more 16x rounds until the engine work needs the Mac) started by itself at
  10:56 AM on 12-25 from this net, same rate and flags, seed 26, this net and the 4x net as league seeds
  (`grow_s15.sh` with `INIT16`, `WAIT_FOR`, `YIELD_TO`/`YIELD_DONE`; it would have waited for the engine run had
  that been queued). Raw: `summary_grow_big16d.txt`, `rate_big16d.txt`.

### Round 2 from it (big16e): flat

2026-12-25 10:56 AM to 12-27 10:57 AM on the Mac mini: from big16d's last net, the same flags and rate (1.25e-5
annealed over 48 hours, fresh optimizer), seed 26, big16d's net and the 4x net as league seeds, 1,034 iterations.
KL 0.001 to 0.002, explained variance 0.52 to 0.54, entropy 0.50 to 0.54 throughout.

| Race (a − 4.5) | Iter 60 | 120 | 480 | 1,034 (end, 2,000 lobbies on the Mac) |
|---|---|---|---|---|
| against its start (big16d's last net) | −0.06 ± 0.08 | +0.00 ± 0.08 | +0.00 ± 0.09 | −0.03 ± 0.04 |
| against the 4x net at 120 hours | | −0.11 ± 0.09 | −0.07 ± 0.08 | **−0.12 ± 0.04** |

- The second 48 hours at this rate gained 0.03 ± 0.04 over the first: within the noise. Its net
  (`runs/s15/big16e/latest.pt`) is the best Season 15 net by that hair, 0.12 ahead of the 4x net.
- Fast ladder: median board on turns 16+ 2,257 (big16d's 2,639; noisy), last boards 46% Mechs, 20% none,
  14% Pirates, 12% Dragons. The same style.
- So at 1.25e-5 the 16x net has flattened. The 4x net moved about 3.2e-3 an iteration (5e-5 × 64 steps of 4,096);
  this one moves about 1.6e-3 (1.25e-5 × 128 steps of 2,048), which matched its width and stopped the slide. A next
  16x round would change the batch, not repeat this: twice the samples per update (minibatch 4,096 by gradient
  accumulation at 2.5e-5, the same movement in less noisy steps, or 512 lobbies an iteration).
- After round 2 the Mac went to the engine run (engine1, `docs/results/engines/README.md`), which started at
  11:15 AM on 12-27 after rebuilding the engine at 41e2540. Raw: `summary_grow_big16e.txt`, `rate_big16e.txt`.

