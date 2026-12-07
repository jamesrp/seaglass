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
  net's 0.24. Whether the scratch net closes the gap is the open question; `continue_s15.sh` runs both on.
- **The warm net levels less as it trains** (Tier 3.9 to 3.6 on turn 10), the drift toward tempo seen all through
  Season 14, but its late boards are 40% larger than w0's.
- **The warm net never presses the Hero Power**, L2's blind spot carried over (`docs/amber-eye-plan.md`); the scratch
  net does, 0.3 a turn.
- Every net takes about 1.5 Tier 5-6 minions on turn 9 on Tier 3.3 to 3.7: the Timewarped Tavern.

## Continuing (`continue_s15.sh`)

Both runs resumed from their `latest.pt` (weights, Adam state, iteration count, snapshot pool) for 16 more hours,
warm at lr 5e-5 and scratch at 1.5e-4, annealed; the 8-hour nets kept as `runs/s15/warm_8h.pt` and `scratch_8h.pt`;
then each against its 8-hour self, warm against scratch, warm against w0. Results go here when they are in.
