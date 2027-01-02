# Engines: What a Build Finder's Warband Is Worth Against Our Best Net

*Measured 2026-12-25 on Patch 37.2 (Season 15), in a 4-core Linux container. The net is the 4x net after 120 hours (`big_120h.pt`, 0.71M parameters), the best Season 15 net. The builds are ranks 1 to 10 of Zak Nelson's build finder ([`top_20_builds.md`](../../../tools/src/build_finder/top_20_builds.md)).*

The review of 2026-12-24 ranked "teach piloting first" as the top lead: start training from boards that already hold a working engine, because the net never builds one and so never learns to play one. This is the lead's first test. It asks whether such a board, played well, beats our net at all, and from which turn. The review's rule was: if an engine that is online by turn 10 still loses to seven of our nets, drop the lead.

**It does not lose, so the lead goes on.** Handed over on turn 10 and played by the finder's own planner, an engine places 3.10 against seven of our nets, where the same seats place 4.13 with their own boards. Handed over on turn 8 it places 1.26. Our net, given the same engines and no training, places 5.15 and 4.24. The gap between the planner and the net is what training on these positions can win.

**How it ended (2026-12-30):** three 24-hour runs taught the net to play most engines it is handed, unfinished ones included, on new engines a little better than the finder's planner. It still does not go for them in the ordinary game, because the shops do not show enough of one engine before turn 10, and by then it is too late (see "Why It Does Not Go for Engines").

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

## The First Training Run (engine1)

*2026-12-27 to 12-28, 24 hours on the Mac mini, 2,225 iterations of 256 lobbies, commit 41e2540.*

The learner started as the 4x net and played from turn 8, with an engine on most of its seats (`train_lobby --late-from 8 --early-net ... --engine-cores ... --engine-turn 8-10`, `rl/scripts/s15/engine_s15.sh`). It trained on 34 cores (`rl/seaglass_rl/data/engine_cores/train.json`): the rest of the published table, the published golden table, and five smaller searches of the finder on random five-type lobbies. None shares more than half of its cards with a build of the test (`rl/scripts/review/engine_cores.py`).

**It missed its gate.** The gate was fixed before the run, on builds the training never showed (ranks 1 to 10 of the published table). 1,000 lobbies an arm:

| Engine arrives on turn | Gate | Untrained | Trained | Planner | Own board |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 8 | 2.75 | 4.19 ± 0.08 | **3.26 ± 0.08** | 1.16 ± 0.03 |  |
| 10 | 4.13 | 5.15 ± 0.07 | **4.68 ± 0.08** | 2.93 ± 0.08 | 4.06 ± 0.07 |

A repeat of the turn-8 arm gave 3.14 trained and 4.13 untrained. In the ordinary game, with nothing handed over, the trained net places 4.58 against 4.42 for the net it started from (2,000 lobbies, four seats each, ± 0.04), so it lost 0.08 places there. All of that comes from turns 8 and later, because the frozen net plays the turns before.

### What It Learned

**It can pilot the engines it trained on.** From turn 8 those place 2.11 ± 0.06 in its hands, against 3.60 ± 0.08 before the training and 2.45 ± 0.07 with the planner's boards. (The two sides do not meet quite the same opponents: the pilot's seven are the same net as the pilot, the planner's seven are the 4x net.)

**Before, it took the engine apart.** The untrained net sells the small minions that make an engine work, most of them on the turn it gets them. The trained net keeps far more. Share of the copies the seat still has at the end of the handover turn and four turns later, held-out builds (`core_cards.py`, 600 lobbies):

| Card | Untrained | Trained |
| :--- | ---: | ---: |
| All cards of the core | 70%, 40% | 86%, 70% |
| Drakkari Enchanter | 20%, 2% | 96%, 58% |
| Brann Bronzebeard | 7%, 0% | 85%, 30% |
| Titus Rivendare | 27%, 0% | 60%, 36% |
| Scaretaker | 26%, 6% | 92%, 86% |
| Temple Keeper | 46%, 3% | 97%, 66% |
| Dream Inquisitor (in no training core) | 59%, 13% | 74%, 14% |
| Soul Rewinder (in no training core) | 20%, 21% | 7%, 12% |

**It fails on engines made of cards it never trained with.** Here are the held-out builds by how many of their cards are in none of the 34 training cores. This split was made after the results were in, and the middle row is few seats:

| Held-out builds, turn 8 | Seats | Untrained | Trained | Planner |
| :--- | ---: | ---: | ---: | ---: |
| None or one of 6 to 8 cards is new (#1, 2, 3, 5, 7, 8, 9) | 558 | 3.27 | **1.78** | 1.25 |
| Two or three of 7 (#6, 10) | 53 | 5.87 | **4.74** | 1.20 |
| Five of 7 (#4: Dream Inquisitor, Soul Rewinder, Tichondrius) | 385 | 5.13 | **4.88** | 1.02 |

The demon build #4 alone is 39% of the seats, because it needs only one minion type. It decides the gate.

**More of the same would not help.** The net from the middle of the run (iteration 1,100) places 2.88 on the held-out builds, 0.25 ± 0.09 better than the last one, again because of build #4. The second half of the run went into the 34 cores.

## The Second Training Run (engine2)

*2026-12-28 to 12-29, 24 hours on the Mac mini, 2,198 iterations of 256 lobbies, commit 41e2540.*

Round 2 is the same run on a wider set of engines. `rl/scripts/review/widen_cores.py` searched for width in place of the one best build: 23,000 cores played out with the finder's planner, a shelf of the best few for every minion.

| | Round 1 | Round 2 |
| :--- | :--- | :--- |
| Training cores | 34, 51 minions | 400, 184 minions (`wide_train.json`) |
| Held-out cores | the published ten | the same ten, and 40 new ones (`wide_test.json`), none of which shares more than half of its cards with a training core |
| Seats given an engine | 75% | 50%, to hold the ordinary game |
| The late net starts as | the 4x net | round 1's net at iteration 1,100, the better one on held-out builds |

**It met two of its three conditions, so it missed the gate as a whole.** The gate was fixed before the run. 1,000 lobbies an arm, 2,000 for the race:

| Condition | Needed | Untrained | Round 1 | Round 2 | Planner |
| :--- | ---: | ---: | ---: | ---: | ---: |
| 40 new engines, from turn 8 | 3.17 | 3.90 ± 0.08 |  | **2.16 ± 0.06** | 2.43 ± 0.06 |
| Published ten, from turn 8 | 2.75 | 4.11 ± 0.08 | 3.26 | **3.27 ± 0.08** | 1.11 ± 0.02 |
| Ordinary game against the 4x net | 4.54 |  | 4.58 | **4.51 ± 0.04** |  |

What it says:

- **Piloting carries over to new engines.** On engines it had never seen the net does about as well as the finder's planner. The net it started from places 2.80 on them, the middle of the run 2.27. (As before, the pilot's seven opponents are the same net as the pilot, the planner's seven are the 4x net.)
- **It does not carry over to engines unlike anything in the training.** The two builds of the published ten that it still plays badly are the two that are furthest from the 400 cores. The closest training core shares 18% of its cards with build #4 (place 4.95) and 27% with #10 (4.70). For the other eight that is 36% to 50%, and seven of them place 1.05 to 3.00 (#6 has six seats). For the 40 new engines the median is 44%.
- **Build #4 decides the published ten again**, with 39% of the seats. The other nine go from 3.50 to 2.21 (planner 1.17). Its Soul Rewinder is in no training core, Tichondrius in 4 and Dream Inquisitor in 5, because the rule that keeps training cores away from the test cores also kept the good demon cores out. Desert Duelist is in 227 of the 400. A next set needs a limit for each card.
- **The ordinary game is level again.** Half of the seats on their own board was enough to hold it.
- **An engine on turn 10 is too late for the net**: 4.68 on both sets, against 4.01 with its own board. The planner itself gets 4.64 from the 40 new engines there, so this is mostly the engines and not the piloting.

## Taking the Gift Away

The net can now play most engines it is handed, but nobody hands it one in a game. The next step of the lead is to take the gift away piece by piece: a card or two missing, a lower Tier, an earlier turn, until the seat gets there by itself. The cost table is the measure for that step: an engine has to be online by about turn 8, and the turns to spend are the early ones.

The gate for that step was the published ten at 2.75, which round 2 missed because of one build. James decided to go on (2026-12-30).

**How far round 2's net carries an unfinished engine.** 600 lobbies an arm on the 40 new engines from turn 8, in places. Its own board from the same turn finishes 4.58.

| Cards missing | Tier 6 | Tier 5 | Tier 4 |
| ---: | ---: | ---: | ---: |
| 0 | 2.31 | | |
| 1 | 2.67 | | |
| 2 | 3.34 | 3.83 | 4.38 |
| 3 | 4.05 | | |
| 4 | 5.04 | 5.57 | 6.01 |

The 4x net it is compared with finishes 4.49 with two cards missing on Tier 6 (its own board: 4.48), so round 2 did teach something about engines in part. But it plays what it has. The number of engine cards it holds does not go up, and the seat stays on the Tier it was given. With four missing it starts on a nearly empty board, which no seat in a game ever does.

**Round 3 (`rl/scripts/s15/start_engine3.sh`)** makes the net finish the engine. Half of the learner's seats are handed one on turn 6, 7 or 8 with none to five cards missing, on Tier 4, 5 or 6, beside their strongest own minions (`--engine-keep`). The other half play on from their own turn 5. It starts from round 2's net, trains turns 6 and later for 24 hours, and turns 1 to 5 stay with the 4x net. At one end of that range the seat has a won game, at the other an ordinary board with one or two pieces, so the value of a piece can spread from one to the other.

The gate, fixed before the run:

- **Ordinary game: 4.46 or better** against the 4x net over 2,000 lobbies (round 2: 4.51). From turn 6 on the net can now change how it gets to the late game, so this is where the lead has to pay.
- **Unfinished engines: better than round 2's net** with three cards missing on Tier 5 on turn 8, beside its own minions, by more than the noise.

A pass on the first alone would not show that engines did it, because the 4x net was still improving slowly when its own training ended. So its Tier and the engine cards on its own board on turns 8 to 12 of the ordinary game are read as well (the checks `own_*`: the most cards of any one of the 400 training engines).

## The Third Training Run (engine3)

24 hours on the Mac mini, 2,073 iterations, ended 2026-12-30 4:06 PM Pacific. **The net carries unfinished engines further, but it goes for them in the ordinary game no more than before.** So the condition that counts was missed.

| Condition | Needed | Round 2's net | Round 3's net | |
| :--- | ---: | ---: | ---: | :--- |
| Ordinary game against the 4x net, 2,000 lobbies | 4.46 | 4.51 | 4.50 ± 0.04 | missed |
| Three cards missing, Tier 5, turn 8, beside its own minions | better than round 2 | 3.12 | 2.70 | passed, 0.42 ± 0.08 better |

(The race is ± 2 standard errors, everything else ± 1, paired by lobby where two nets are compared.)

**In the ordinary game nothing moved.** The most cards of any one of the 400 training engines on the seat's own board, 1,000 lobbies an arm:

| Net | Turn 8 | Turn 10 | Turn 12 | Tier on turn 8 | Tier on turn 12 |
| :--- | ---: | ---: | ---: | ---: | ---: |
| 4x net | 1.02 | 1.11 | 1.16 | 3.5 | 3.8 |
| Round 2 | 1.00 | 1.08 | 1.12 | 3.5 | 3.8 |
| Round 3 | 0.99 | 1.09 | 1.15 | 3.3 | 3.9 |

**What it did learn:**

- It keeps more of what it is given (2.3 engine cards after four turns, round 2: 2.0), but it still does not complete an engine: the number goes down, not up.
- It levels on from a Tier it was given: Tier 5.7 on turn 14 from Tier 5, round 2 5.4.
- Whole engines on turn 8 came along: 3.05 on the published ten (3.27 before), 2.05 on the 40 new ones (2.16 before, planner 2.36). Demon build #4 is still weak at 4.60.
- Whole engines on turn 10 did not: 4.86 on the published ten (4.68 before) and 4.52 on the new ones (4.68 before). Its own board does better there, 4.02 for the 4x net.

## Why It Does Not Go for Engines

Engines pay if they are there by turn 8. The shops do not show enough of one by then, and what they show by turn 10 comes too late.

**What a few engine cards pay.** Round 3's net is given a Tavern Tier and some cards of an engine beside its own minions, 1,000 lobbies an arm, ± 0.07. With nothing given it finishes 4.55 from turn 8. On turn 10 only the seats still in count, which finish about 4.0 with nothing given. The engines have 6 or 7 cards.

| Given | Turn 8, Tier 4 | Turn 8, Tier 5 | Turn 10, Tier 5 |
| :--- | ---: | ---: | ---: |
| The Tier alone | 4.19 | 3.76 | 3.78 |
| 1 or 2 cards | | 3.42 | |
| 2 or 3 cards | 3.40 | 3.04 | |
| 3 or 4 cards | 3.11 | 2.70 | 3.96 |

- On turn 8 the first two or three cards are worth 0.7 to 0.8 places, so there is a slope from nothing to a whole engine. The training did its part: for the 4x net, 3 or 4 cards add 0.14 ± 0.09 to the Tier.
- On turn 10 the same cards are worth nothing (0.15 ± 0.10 worse than the Tier alone).

**What the Tier costs.** One seat is made to level on a curve and pays for it itself. Places lost against the same seat levelling as it likes, paired, ± 0.10:

| Curve | Round 3's net | 4x net |
| :--- | ---: | ---: |
| Tier 4 on turn 8 | 0.02 | 0.14 |
| Tier 4 on turn 7, Tier 5 on turn 8 | 0.35 | 0.73 |
| Tier 4 on turn 7, Tier 5 on turn 9 | 0.46 | 0.58 |
| Tier 4 on turn 6, Tier 5 on turn 8 | 0.38 | 0.68 |
| Tier 4 on turn 8, Tier 5 on turn 10 | 0.15 | |

Round 3 made early levels cheaper, but Tier 5 by turn 8 or 9 still costs more than a third of a place.

**What the shops show** (`rl/scripts/review/reach.py`, 64 lobbies of the 4x net). The most cards of any one of the 400 engines that a seat was shown by the end of the turn, its Discovers included. This is a ceiling, because the engine is picked with hindsight and nobody asks whether the seat could pay for it.

| Levelling | Turn 6 | Turn 8 | Shown 3 by turn 8 | Turn 10 | Shown 3 by turn 10 |
| :--- | ---: | ---: | ---: | ---: | ---: |
| As it likes | 1.2 | 2.2 | 29% | 2.8 | 60% |
| Tier 4 on turn 8 | 1.2 | 2.2 | 30% | 3.1 | 75% |
| Tier 5 on turn 8 | 1.2 | 1.8 | 18% | 3.5 | 87% |

The seats hold 1.0 of them on turn 8 and 1.1 on turn 10. Two thirds of the cards of an engine are on Tier 5 and 6, and a seat that is there on turn 8 has paid for it with a third of a place.

So a seat that knew the right engine from the start could hold about one card more on turn 8 than it does now, and no seat knows it. That leaves little to gain from going for engines in these lobbies, which fits what the training found: nothing.

**Limits.** These are lobbies of eight nets that play for tempo and end around turn 15. Among slower opponents an engine on turn 10 could still pay. The 400 engines were searched for their growth from turn 8 to 15, so small engines of low Tiers, such as the magnetic Mechs the nets play already, are not among them.

## What This Means for the Lead

The lead was: teach piloting first, then take the gift away. The first half worked. The second half ends here, because the pieces are not in the shops in time, not because the net cannot use them. Another run with other handovers would meet the same gap of two turns.

## Files

- `prize_*.txt`: the report of each arm of the prize check.
- The files of engine1 are on the Mac mini: `runs/s15/engine1_check/` (the gate), `runs/s15/engine1_read/` (what it learned), `runs/s15/engine1_best.txt` (the race). Those of engine2 and engine3 have the same names with `engine2` and `engine3`. The arms on what the first steps cost and pay are in `runs/s15/price/`.
