# Engines: What a Build Finder's Warband Is Worth Against Our Best Net

*Measured 2026-12-25 on Patch 37.2 (Season 15), in a 4-core Linux container. The net is the 4x net after 120 hours (`big_120h.pt`, 0.71M parameters), the best Season 15 net. The builds are ranks 1 to 10 of Zak Nelson's build finder ([`top_20_builds.md`](../../../tools/src/build_finder/top_20_builds.md)).*

The review of 2026-12-24 ranked "teach piloting first" as the top lead: start training from boards that already hold a working engine, because the net never builds one and so never learns to play one. This is the lead's first test. It asks whether such a board, played well, beats our net at all, and from which turn. The review's rule was: if an engine that is online by turn 10 still loses to seven of our nets, drop the lead.

**It does not lose, so the lead goes on.** Handed over on turn 10 and played by the finder's own planner, an engine places 3.10 against seven of our nets, where the same seats place 4.13 with their own boards. Handed over on turn 8 it places 1.26. Our net, given the same engines and no training, places 5.15 and 4.24. The gap between the planner and the net is what training on these positions can win.

Two findings shape what follows:

- **It has to be early.** From turn 12 on, the seat's own board is worth more than a fresh engine.
- **An early engine is worth a high price, a later one is not.** A seat whose board stands still for the three turns before a turn-8 engine still finishes 1.64. The same three turns before a turn-10 engine leave it at 6.57, where a seat that never tries places 4.63.

## How It Was Measured

`rl/scripts/review/prize.py` runs everything here. The engine's core (5 to 8 minions, none Golden) comes from the finder's table. `build_boards` plays it out with the finder's planner for the minion types of each lobby, one Tavern a turn.

| Arm | What the seat does | Command |
| :--- | :--- | :--- |
| Own board | One seat of eight nets, nothing handed over | `--mode plain` |
| Planner | From the handover turn the seat fights with the boards the finder's planner makes | `--mode lobbies --turn T` |
| Planner, with a cost | The same, but its board stands still for the K turns before the handover | `--mode lobbies --turn T --stall K` |
| Net, untrained | The seat gets the core on Tavern Tier 6 and the net plays it from there | `--mode pilot --turn T` |

Every arm is the same 400 lobbies and seats (seed 9400000, five random minion types, a build whose types are in the lobby, which 88% of lobbies have). The other seven seats are the net.

The planner's boards are a ceiling. It buys what the shop odds give on average instead of what a shop shows, and nobody else takes its cards.

## An Engine for Free

Average place of the seats still in when the engine arrives (lower is better, 4.5 is level).

| Engine arrives on turn | Seats still in | Own board | Planner | Net, untrained |
| ---: | ---: | ---: | ---: | ---: |
| 8 | 100% | 4.62 ± 0.12 | 1.26 ± 0.06 | 4.24 ± 0.13 |
| 10 | 86% | 4.13 ± 0.12 | 3.10 ± 0.14 | 5.15 ± 0.11 |
| 12 | 58% | 3.06 ± 0.11 | 3.70 ± 0.11 | 4.16 ± 0.08 |
| 14 | 35% | 2.02 ± 0.09 | 2.97 ± 0.08 | 3.05 ± 0.08 |

The planner's seat finishes first in 93% of the lobbies from turn 8 and 52% from turn 10, against 16% and 18% with its own board.

The untrained net grows the same core far slower. From turn 8 its median board is 1,234 total stats on turn 10 and 2,426 on turn 12, against the planner's 3,810 and 6,530. It is not lost with every engine. It plays the two Desert Duelist builds (ranks 7 and 8) nearly as well as the planner from turn 8 (1.52 and 1.77 against 1.29 and 1.07). With others it is no better than a seat with nothing (the end-of-turn build of rank 2: 6.29 against 1.00).

## An Engine at a Cost

Average place over all 400 lobbies. The seat's board stands still for the turns before the engine arrives, as if it spent them on getting there. With its own board the seat places 4.63 ± 0.12.

| Engine arrives on turn | At no cost | 1 turn | 2 turns | 3 turns | 5 turns |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 8 | 1.28 ± 0.06 |  | 1.51 ± 0.08 | 1.64 ± 0.09 | 3.95 ± 0.17 |
| 10 | 3.71 ± 0.14 | 4.36 ± 0.15 | 5.51 ± 0.14 | 6.57 ± 0.12 | 7.86 ± 0.02 |
| 12 | 4.87 ± 0.11 |  |  | 6.55 ± 0.06 | 7.48 ± 0.04 |

Early turns are cheap to give up, because damage is small and few seats fall before turn 8. The turns after it are not: an engine on turn 10 pays for one turn of standstill and no more.

A standstill is a crude price, and the handover says nothing about whether a seat could pay for these cards and a Tier 6 Tavern by turn 8. That is the question for the last step of the lead, when the start moves back and the net has to find the engine itself. The table says what to aim for: the turns to spend are the early ones.

## Turn by Turn

The finder's boards against the boards the net's seats hold on the same turn (200 lobbies, four fights a pair). Rows are game turns, columns are the turn the engine arrived.

| Turn | Seats in | Net's median stats, Tier | From 8 | From 9 | From 10 | From 11 | From 12 |
| ---: | ---: | :--- | ---: | ---: | ---: | ---: | ---: |
| 8 | 8.0 | 227, 3.5 | 93% |  |  |  |  |
| 9 | 7.7 | 448, 3.5 | 95% | 58% |  |  |  |
| 10 | 7.1 | 696, 3.5 | 97% | 87% | 26% |  |  |
| 11 | 6.1 | 1,021, 3.6 | 98% | 91% | 72% | 9% |  |
| 12 | 5.0 | 1,409, 3.8 | 98% | 92% | 77% | 51% | 3% |
| 13 | 3.9 | 1,910, 4.0 | 97% | 94% | 82% | 58% | 30% |
| 14 | 2.9 | 2,456, 4.3 | 97% | 94% | 86% | 67% | 39% |
| 15 | 1.9 | 3,275, 4.5 | 98% | 96% | 91% | 77% | 52% |
| 16 | 1.2 | 4,222, 4.7 | 98% | 95% | 93% | 85% | 69% |

An engine from turn 8 wins from its first fight on. One from turn 10 loses its first and wins from its second on. One from turn 12 wins half of its fights only on turn 15, when two seats are left.

## What Comes Next

The learner plays from turn 8 with an engine on most of its seats (`train_lobby --late-from 8 --early-net ... --engine-cores ... --engine-turn 8-10`, `rl/scripts/s15/engine_s15.sh`). It trains on 34 cores (`rl/seaglass_rl/data/engine_cores/train.json`): the rest of the published table, the published golden table, and five smaller searches of the finder on random five-type lobbies. None shares more than half of its cards with a build of the test (`rl/scripts/review/engine_cores.py`).

The gate, fixed before the run, is on builds the training never showed, ranks 1 to 10 of the table above:

- from turn 8, place 2.75 or better, half of the way from the untrained net to the planner;
- from turn 10, place 4.13 or better, so that an engine in the net's hands is worth at least its own board.

If it passes, the start moves back: a piece missing, a lower Tier, an earlier turn, until the seat gets there by itself. The cost table is the measure for that step.

## Files

- `prize_*.txt`: the report of each arm.
