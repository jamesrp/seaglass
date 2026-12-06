# The Amber Eye plan: search inside the training games

Started 2026-12-02 on James's word: "the maximally ambitious Amber Eye plan based on L2". It follows
`docs/neural-opponents-sprint.md`, whose Stage 6 ended with run L2's network (`runs/school/l2/latest.pt`
on the Mac mini) as the strongest we have. The plan comes from a review of the Amber Eye article
(https://8e9f.github.io/amber_eye/): an AlphaZero-style engine for Slay the Spire that reached 90 wins
in 100 after a month on one desktop.

This file is the plan, the design of each step, and the record of what each step measured. A step's
result is written under it when it is in.

## What the article does that we have not done

Our network learns by PPO from games the plain policy plays. Our search (`search.py`) has only ever
been a seat in a lobby or an offline teacher: Stage 4 and the solver work distilled a search with a
fixed judge into the network, at over 100 times the cost of a plain lobby, and the gain did not
train in. The article's loop is the other way round:

1. A small search plays the training games themselves. Most moves get a very small search and a
   quarter get a larger one, and only that quarter is learned from.
2. The policy learns the search's improved policy. The value learns from those same games, so each
   round's search is judged by a critic that has seen the last round's play. The loop is closed.
3. The value's target is the game's result mixed with the search's own later values, which takes
   out much of the luck of one game's ending.
4. Exploration works through the search: an item that is under its quota is kept among the search's
   candidates, so it is tried where the critic rates it best and not at random.
5. The network grows in steps, each new size taught by the last one's games.

Max ported the article on 2026-11-20 (`bots/seaglass_bots/architect/gumbel_az.py`), and it played
about 1,300 lobbies, so it was never a fair test. What follows builds the loop in `rl/`, on the engine,
encoder and league that made L2.

## The steps and their gates

| Step | What | Gate | State |
|---|---|---|---|
| 1 | A search with no lines: the critic scores the state right after each candidate action | L2 with it gains 0.15 places on plain L2 seats over 2,000 lobbies, at no more than 5 times a plain lobby's cost | met: 0.23 places at 4.4 times |
| 2 | The closed loop: a trainer in which the search plays a quarter of the learner's decisions, and the network learns from a sliding window of those games | With no search at play, the loop's network beats a PPO continuation of L2 at equal hours on the Mac mini | failed: the loop's network is 1.0 place behind L2 |
| 3 | Three PPO tests, one night each: auxiliary heads, a value target mixed with later predictions, more lobbies per update | Each against the same PPO continuation of L2, 2,000 lobbies | built, runs pending |
| 4 | Exploration by evaluation: Tier 5 and 6 minions under a quota are kept among the search's candidates | A minion the plain policy never buys is taken up and held, at no loss of places | built, no run yet |
| 5 | A ladder of network sizes (0.18M, about 0.5M, about 1.5M), each taught by the last | The larger network beats the smaller at equal hours | built, no run yet |
| 6 | A tier list from the critic: what each pick is worth next to the next best, with how often it is made | A table James and Max can read against their own judgment | built, first list from L2 below |

If step 1 fails its gate, the critic cannot yet rank neighbouring states, and the value work of step 3
comes before step 2.

Not taken from the article: a very large search at play time, transpositions and progressive widening,
reloading a state to try again (the open-shop solver's picks are no target), separate early and late
networks, and any promise of engines. The article's game has a fixed bar to clear; ours is won
against seven others, and among tempo players tempo may stay the right play.

## Step 1: a search with no lines

`SearchSpec.lines = False` (`ladder --search-no-lines`). At a shopping decision the search takes the top
`top_m` actions by policy logit (plus Gumbel noise in training), applies each to a copy of the seat's
Tavern as the seat knows it (`LobbyGame.belief_tavern`), and asks the critic for the value of the state
that leaves. That state is read as the shopping decision it is (`arranging=False`). End Turn is read as
the end-of-turn state, as a line's end always was. The pick and the improved policy come from the same
sequential halving and completed-Q formula as before.

Why this and not lines. The critic was trained on exactly these states, with the policy playing on
from them, so its value of the state after an action is the action's value under the current policy,
with the rest of the turn's luck already averaged out by training. A line samples one future of the
turn and scores its end; that sample's luck is what made half of the old search targets noise. The
only luck left here is the action's own (a refresh, a Discover), and the samples of the halving
average it. An action whose first two samples leave the same state has no luck in it and is not played
again, so a decision costs about one forward row per candidate.

What it cannot do: look more than one action ahead. It is the policy's one-step improvement, and it is
as good as the critic is at telling neighbouring states apart. That is what the gate measures.

Test: `ladder versus L2 L2 --search-a --search-no-lines`, 2,000 lobbies an arm, on the Mac mini. Arms:
every pick made, the picks other than card placement alone (`--search-accept other`), and both against
L2 taking its most likely action (`--greedy-b`), so that the search's gain is told apart from playing
the first choice. Also `scripts/review/target_noise.py --spec value=critic,lines=false,sims=16`: how
much of the search's policy is the same from one search of a decision to the next.

### Result (2026-12-02): the gate is met

L2 against itself in the cloud, 2,000 lobbies an arm, the same seed (7800000), four seats a side.
Places are the side's mean over 8,000 seat-games, ± 0.04 (two standard errors). A side level with the
other places 4.50.

| Arm | Side a | Side b | a's gain on 4.5 | Cost of the lobby |
|---|---|---|---|---|
| Search, 8 candidates, 16 samples, against plain L2 | 4.23 | 4.77 | 0.27 | 6.1 times plain |
| Search, 4 candidates, 8 samples, against plain L2 | 4.27 | 4.73 | 0.23 | 4.4 times plain |
| No search, the first choice, against plain L2 | 4.44 | 4.56 | 0.06 | 1 |
| Search, 8 candidates, 16 samples, against L2's first choice | 4.34 | 4.66 | 0.16 | 6.1 times plain |
| Search, 8 candidates, 16 samples, card placement left to the network, against plain L2 | 4.36 | 4.64 | 0.14 | 6.1 times plain |
| Search, 8 candidates, 16 samples, only its Hero Power picks made, against plain L2 | 4.45 | 4.55 | 0.05 | 6.1 times plain |

- **The search with no lines is worth a quarter of a place at four to six times a plain lobby's
  cost.** The searching seats take 15% of the firsts and the plain seats 10%. The gate asked for 0.15
  places at no more than 5 times: the smaller search meets both, the larger one is 0.04 better and
  over the cost. The old search with lines was worth more a seat (0.76 places in Stage 4, on an older
  network) at over 100 times the cost.
- **It is the search and not the first choice.** Taking the network's most likely action with no
  search is worth 0.06, and against seats that take it the search still gains 0.16.
- **Where the gain is.** A seat whose search picks are not made plays the network's first choice, so
  the last two arms stand on the first choice's 0.06. The picks that are not the play of a card
  (purchases, sales, refreshes, the Hero Power, the turn's end; `--search-accept other`) add 0.08 to
  it, and which card is played and where adds the last 0.13 (each ± 0.06). The search with lines had
  its places from its purchases; this one sees one action ahead, where a play's effect is in the state
  at once.
- **The Hero Power is a blind spot of the critic, not a find.** L2 does not press it: 0 times at 1,565
  decisions where it was legal, over six lobbies of sampled play. The critic rates the state after
  pressing it above the network's usual play (step 6), and the search picks it at a third of its
  chances. Made alone (`--search-accept power`), those picks are worth nothing: 0.05, the first
  choice's own gain. The critic has never been trained on a state that follows the button, so its
  value there is a guess. PPO cannot correct that, because the policy never goes there; the loop can,
  because the search's games are the critic's training data.
- **Cost** (80 lobbies, 4 workers, 4 cores): a plain lobby takes 0.15 s, and with four seats searching
  every decision 0.91 s at 8 candidates and 0.66 s at 4. A searched decision asks the network for
  about 10 rows; the rows are the cost, not the engine.
- **Its policy is a small target and a clean one** (`target_noise.py`, the same decision searched four
  times with Gumbel noise at the root, 40 lobbies, two seats' first ten decisions of the turn):

  | Turn | Decisions | KL from one search to the network | Noise between searches | Left to learn | The searches' mean has the network's first choice on top |
  |---|---|---|---|---|---|
  | 10 | 788 | 0.037 | 0.006 (17%) | 0.031 | 92% |
  | 5 | 582 | 0.062 | 0.008 (14%) | 0.053 | 91% |

  The search with lines measured the same way on turn 10 (Stage 6, another network and the learned
  judge): 0.223 nats from the network, of which 0.122 (55%) was noise. The new search asks for a
  sixth of the change, and five sixths of what it asks for is the same from search to search. Where the
  first choice is a purchase the noise is 5%; where it is a refresh 23% (the refresh is sampled).

## Step 2: the closed loop

`python -m seaglass_rl.train_search`. It takes `train_lobby`'s flags for the game, the league and the
network, so a run is L2's command with the module changed and the loop's flags added.

**Play.** Each iteration plays `--games` lobbies as `train_lobby` does: the learner in half the seats,
the league (the latest snapshots, some older ones, a share of rule bots) in the rest, the same lobby
mix. At each of the learner's shopping decisions the search of step 1 runs with chance
`--search-share` (0.25), with Gumbel noise at the root, and its pick is played. At the others the policy
is sampled as now. League seats never search.

**Window.** The learner's decisions of the last `--window` iterations (16) are kept, packed as the
trainer already packs them. A searched decision also keeps the search's improved policy.

**Targets.**
- Policy: cross-entropy to the search's improved policy, on the searched decisions.
- Value: the placement critic's cross-entropy to a mix of the final place and the network's own later
  predictions. For a decision on turn t the target is
  `(1 - L) * p(t+1) + L * target(t+1)`, where `p(t+1)` is the mean place distribution the network
  gives the seat's decisions of the next turn and the last turn's target is the final place. `L` is
  `--value-lam` (0.9); 1 is the final place alone, the PPO critic's target. The predictions are made
  once, by the network as it stands when the games enter the window.

**Update.** Each iteration takes `--reuse` (3) times the new decisions in minibatch steps drawn from the
whole window, Adam on the loss `policy + vf_coef * value`. No PPO term, no entropy bonus: Gumbel noise
at the root is the exploration.

**Pipeline.** The next iteration's games are started before the update, so the workers play while the
update runs. Games are one update behind the weights, which these targets allow and PPO would not.

**Checks.** The ladder check of `train_lobby` every `--eval-every` iterations, with no search at play.
Each iteration logs the share of decisions searched, how far the search's policy is from the network's
(KL, and how often they agree on the first choice), the losses and the time of each part.

**The race.** A PPO continuation of L2 with L2's own command (run L3) is the rival and the control for
step 3. Both start from L2 and run the same hours on the Mac mini, one after the other. Then
`ladder versus` between the two last networks and each against L2, 4,000 lobbies, no search.

**What the search does not cover.** The search runs at shopping decisions. The hero pick and the
end-of-turn step (freeze or not, with `--no-reposition`) are played by the policy and have no search
target. Left alone, the policy's outputs there would drift as the trunk moves under them. On those rows
the loss adds `--anchor-coef` (1) times the negative log-probability of the action that was played: in
expectation that is the KL from the policy that played to the policy now, so those choices stay as L2
makes them. They do not improve in the loop; PPO's do.

**Trial (cloud, 4 cores, CPU update, 2026-12-02).** Five iterations from L2 with L2's game flags, 64
lobbies, 4 workers: 23% of the learner's decisions searched (about 12,400 of 53,000 an iteration), the
search's policy 0.035 nats from the network's and the same first choice 93% of the time, play 26 to 37 s
an iteration against about 10 s for plain lobbies (2.7 times when nothing else runs).

### Result (2026-12-03): the gate is failed, by a full place

Run `runs/amber/loop_a` on the Mac mini: from L2, L2's game and league flags, 64 lobbies, 4 workers,
1,523 iterations in 6.8 hours (L3 took 7.4), 23% of the learner's decisions searched. Then `ladder
versus`, 4,000 lobbies, seed 7900000, four seats a side, plain play (± 0.02 to 0.03):

| Race | Side a | Side b |
|---|---|---|
| loop_a against L3 | 5.49 | 3.51 |
| loop_a against L2 | 5.51 | 3.49 |
| L3 against L2 | 4.55 | 4.45 |

- **The loop's network is a place behind the network it started from.** It takes 8% of the firsts
  against 17%. L3, PPO's continuation for the same hours, is 0.05 behind L2: PPO from L2 has stopped
  gaining too.
- **It gained at first, then got worse and never turned** (the snapshot races below). Its ladder check
  against the rule bots went from 1.64 at iteration 35 to 2.37 at the end; its Tier on turn 13 from 4.9 to 2.9; its probe score on
  turn 7 from 0.83 to 0.41. In its own lobbies at the end no seat was past Tier 1 on turn 3 (L2: 1.25).
- **The steps were small; their direction was wrong.** The search's policy stayed 0.035 to 0.06 nats
  from the network's and had the same first choice 89 to 93% of the time over the whole run. The
  policy's entropy rose from 0.50 to 0.81 in the first 300 iterations and settled at 0.65.
- **It learned what the critic's one-step values prefer.** The tier list from L2 (step 6) has the first
  upgrade, Tier 1 to 2, as the best candidate at 6% of its offers, where L2 takes it at 35%, and every
  upgrade 0.05 to 0.06 places under the network's usual play. The loop's network stopped levelling
  early. It also took up the Hero Power (0.13 to 0.16 a turn, from L2's none), which the critic rates
  and which was worth nothing in play (step 1).
- **Why the critic cannot see it.** Its target is the same for every decision of a turn (the final
  place, or the mix of the later turns' predictions), so it learns the difference between the state
  before an upgrade and the state after it only through what goes with each across games. After an
  upgrade the gold is gone and the board is the same; the Tier pays turns later. Step 1 could not see
  the cost: one seat searching for one game does not compound. The loop's league could not punish it
  either: its lobbies were full of its own recent snapshots, all levelling late, and only the fixed
  rule bots of the ladder check showed the loss.

**Checks (cloud, 2026-12-03 evening).**

- *At play the search hardly levels later.* L2 in all eight seats, sampled, 24 lobbies each way on the
  same seeds, with and without the search at every shopping decision (no Gumbel noise):

  | | Tier on turn 3 | 5 | 7 | 9 | 11 | 13 | Upgrades a seat-turn | Hero Power a seat-turn |
  |---|---|---|---|---|---|---|---|---|
  | L2 | 1.34 | 1.99 | 2.52 | 3.17 | 3.37 | 3.66 | 0.254 | 0 |
  | L2 with the search | 1.35 | 2.03 | 2.58 | 3.05 | 3.27 | 3.59 | 0.235 | 0 |

  The policy's prior holds the pick: with no noise at the root an upgrade the network wants is still
  among the candidates and usually still chosen, and the Hero Power, ten nats down, is never a
  candidate at all.
- *The search's target moves upgrades down at every decision.* On the decisions of step 1's
  repeatability test (Gumbel noise at the root, as in training), the share of the policy on each kind
  of action, network against the mean of four searches:

  | Kind | Turn 5 | Turn 10 |
  |---|---|---|
  | Upgrade | 0.162 to 0.134 (0.83 times) | 0.0056 to 0.0053 (0.95) |
  | Dark Discovery | 0.116 to 0.085 (0.73) | 0.225 to 0.277 (1.23) |
  | Refresh | 0.019 to 0.023 (1.20) | 0.287 to 0.281 (0.98) |
  | Buy | 0.315 to 0.335 (1.06) | 0.251 to 0.248 (0.99) |
  | Hero Power | 0.000003 to 0.00006 (22 times) | 0.81 times |

  The gain at play and the loss in the loop are the same search. At play one round of improvement is
  taken once, and the pick mostly follows the prior. In the loop the target asks for 17% less of the
  turn-5 upgrade at every decision of every iteration, and nothing answers back: the critic's target
  does not tell the state after an upgrade from the state before it, so its view of the upgrade never
  changes. Gumbel noise brings the Hero Power into the candidates now and then; the critic rates it,
  the target lifts it, and it is a candidate more often next time.

**The loop's snapshots against L2 (cloud, 2026-12-04).** `ladder versus` of each saved snapshot against
L2, plain play, 600 lobbies on seed 7900000 (± 0.07), and 2,000 on seed 7910000 (± 0.04) where shown:

| Iteration | 20 | 50 | 80 | 100 | 120 | 140 | 160 | 180 | 200 | 500 | 1,523 |
|---|---|---|---|---|---|---|---|---|---|---|---|
| loop_a's seats | 4.46 | 4.45 (4.45) | 4.45 | 4.45 (4.49) | 4.51 | 4.51 | 4.67 | 4.66 | 4.87 | 5.22 | 5.51 |

The loop gained 0.05 on L2 in its first 50 iterations, a quarter of an hour on the Mac, where L3's 1,200
iterations of PPO lost 0.05. The gain was gone by about iteration 120 and the loss grew from there. The
policy's entropy rose from the start (0.47 to 0.66 by iteration 110; L3's stayed at 0.50). So the
search's target does carry an improvement, and the loop's trouble is that the network that learns is
also the one that plays and searches: its drift feeds the next targets and nothing checks it against
the games.

**What the loop needs before it runs again.** The search's values have to be grounded where they are
used: inside the turn. A value target at each decision (the network's prediction at the seat's next
decision, mixed down the trajectory to the final place) teaches the critic the difference an upgrade
makes from the states that follow it in the same game, with far less noise than the final place gives.
The test of it is cheap and comes first: train L2's critic so on L2's own games, then measure again how
the search's target moves upgrades on turn 5. If the push is gone, a second loop run, with L2 kept in
every training lobby so that drift costs places. If it is not, the search judges only the play of
cards, where the effect is in the state at once and where 0.13 of step 1's 0.27 came from.

The snapshot races point to two repairs that keep the gain and need no new critic, both built:

- *PPO plus the search* (`train_lobby --search-share S --search-coef B`, `0ff52d0`): PPO as L2 and L3
  trained, from the real game results, with the clipped surrogate and the `target_kl` stop; on the
  decisions the search played, which were not sampled from the policy, the surrogate is replaced by the
  cross-entropy to the search's policy, weighted by B. The trust region and the advantages answer back
  where the search's target costs places.
- *The loop with a gate* (`train_search --gate-every K --gate-games G --gate-margin M`, `e9d6e9c`):
  AlphaGo Zero's evaluator. The games are played, and searched, by a generator, the best network so
  far; the network trains on them as before; every K iterations it races the generator in G plain
  lobbies and takes its place only when its seats average at most 4.5 - M. The league is the
  generators. A drifting network is never promoted, and its data do not come from itself.

**A second push in the target: onto the rare actions (cloud, 2026-12-04).** On the decisions the search
plays in training (L2 in eight seats, four lobbies a setting, sampled), the probability the search's target
gives the network's first choice, and the actions the network gives under 5%, against the network's own:

| `c_scale` | Gumbel noise | KL to the network | Same first choice | First choice | Rare actions |
|---|---|---|---|---|---|
| 1.0 | yes (training) | 0.038 | 93% | 0.793 to 0.781 | 0.026 to 0.031 (1.18 times) |
| 1.0 | no | 0.034 | 94% | 0.791 to 0.784 | 0.029 to 0.032 (1.10) |
| 0.5 | yes | 0.008 | 96% | 0.791 to 0.790 | 0.030 to 0.031 (1.03) |
| 0.3 | yes | 0.006 | 96% | 0.776 to 0.776 | 0.030 to 0.031 (1.02) |

The improved policy adds `sigma(q)`, about 0.3 to 0.5 logits for a twentieth of a place at `c_scale` 1, to
the logits of the candidates. The critic's errors in `q` are as often up as down, but a rare action
multiplied by e^0.4 gains more than it loses when multiplied by e^-0.4, so on average the target moves
mass from the first choice to the tail, more so when Gumbel noise brings rare actions into the
candidates. Trained on at every decision, that is a steady rise in the policy's entropy, which is what
loop_a showed. Halving `c_scale` keeps two thirds of the changed first choices (4% of the rows against
7%) and cuts the push onto the tail about seven times. Two short cloud trials of PPO plus the search
from L2 on the same seed agree:

| PPO plus the search | Entropy, iterations 1 to 4 | 9 to 12 | Search KL, 1 to 4 | 9 to 12 | Ladder check at 10 |
|---|---|---|---|---|---|
| `c_scale` 1.0 | 0.535 | 0.558 | 0.037 | 0.045 | 1.64 |
| `c_scale` 0.5 | 0.526 | 0.524 | 0.011 | 0.011 | 1.65 |

So the run of PPO plus the search on the Mac uses `--search-c-scale 0.5`. The gated loop keeps 1.0, as
loop_a: its targets come from the fixed generator, so the push does not compound, and the gate judges
the result.

### PPO plus the search on the Mac (queue 3, 2026-12-04): 0.25 places behind L2

`runs/amber/ppo_search`: PPO from L2 with `ppo_big`'s batch (`--games 256 --epochs 1`) and the search
on a quarter of the learner's decisions (`--search-share 0.25 --search-coef 1.0 --search-c-scale 0.5`),
for 6.5 hours: 340 iterations at 60 s (`ppo_big` made 740 at 33 s in the same hours). Races on seed
7900000, plain play; the snapshots over 600 lobbies (± 0.07), the last network over 2,000 (± 0.04):

| Network | Against L2 | Against L3 |
|---|---|---|
| Iteration 100 | 4.50 against 4.50 | |
| Iteration 200 | 4.60 against 4.40 | |
| Iteration 300 | 4.70 against 4.30 | |
| Last (340) | 4.75 against 4.25 | 4.70 against 4.30 |

| | Entropy, iteration 1 | 121 | 211 | 340 | Tier on turn 7, last check | Turn 13 |
|---|---|---|---|---|---|---|
| `ppo_search` | 0.53 | 0.63 | 0.68 | 0.70 | 2.51 | 4.13 |
| `ppo_big` (same settings, no search) | 0.54 | 0.49 | 0.55 | 0.52 | 2.75 | 4.34 |

- **The search cost about 0.44 places**: the same PPO without it ends 0.19 ahead of L2, with it 0.25
  behind. The snapshots fall steadily from iteration 100.
- The search's target stayed close to the network the whole run (KL 0.011 to 0.014, the same first
  choice on 95% of the searched decisions), yet the policy's entropy rose from 0.53 to 0.70 while
  `ppo_big`'s held near 0.52, and the network levels later. The push onto rare actions is seven times
  smaller at `c_scale` 0.5, not gone, and a small push in the same direction at every iteration adds
  up: the 12-iteration trial was too short to see it. PPO's trust region does not pull it back, since
  the searched rows have no surrogate and the KL stop measures each update, not the sum.
- The fast ladder checks against the rule bots did not see it (1.62 to 1.69 all run): they are too
  easy to separate networks this close.
- loop_a's iteration-50 network, raced against L3 over 2,000 lobbies: 4.44 against 4.56, 0.06 ahead
  (0.05 ahead of L2). The loop's early gain is real; its later drift and this run's are the same
  flattening.

So the critic's search, used as a target at every iteration, makes the network worse here, whether it
plays its own games (loop_a) or is mixed into PPO (this run). The gated loop is the remaining form of
it: its targets come from a fixed generator, so the flattening cannot compound, and a flatter network
is never promoted; the gate shows whether the search's target is ever better than the network that
made it.

## Step 3: three PPO tests

Each is run L3's command with one change, from L2, for the same hours, and is rated against L3's last
network over 2,000 lobbies with no search.

**(a) Auxiliary heads.** `--aux-coef 0.1 --aux-horizons 0,2,4 --aux-own 1,3`. The first three heads are
the ones built in the sprint and never tested: the board's probe score now and 2 and 4 turns on (the
probe's fights are played in the rollouts). `--aux-own` is new and costs no fights: the share of its
Health and Armor a seat still has 1 and 3 turns on (0 once it is knocked out), read from the trajectory.
An `--init` network without the heads gains them (`checkpoint.with_aux_heads`); the policy and the critic
are unchanged by that.

**(b) A mixed value target.** `--value-lam 0.9`: the placement critic's target is step 2's, the final
place mixed with the network's own predictions for the seat's later turns, made by one pass over the
iteration's decisions before the update. The advantages are GAE's as before.

**(c) More lobbies per update.** `--games 256 --epochs 1`: four times the lobbies, each decision used
once. L3's update is 15.5 s of 19.5 s an iteration, so at equal hours this plays about 2.5 times the
lobbies for the same number of gradient steps.

### Results (2026-12-04): more lobbies per update is the best PPO yet

Queue 2 on the Mac, each run from L2 for about L3's hours, then `ladder versus` over 2,000 lobbies on
seed 7900000, four seats a side, plain play (± 0.04):

| Run | Against L3 | Against L2 |
|---|---|---|
| (b) `ppo_vlam`, `--value-lam 0.9` | 4.39 against 4.61 | 4.41 against 4.59 |
| (c) `ppo_big`, `--games 256 --epochs 1` | 4.24 against 4.76 | 4.31 against 4.69 |
| (a) `ppo_aux`, the auxiliary heads | 4.47 against 4.53 | 4.47 against 4.53 |

- **Four times the lobbies, each decision used once, is 0.19 ahead of L2** and 0.26 ahead of L3, the
  largest step since L2 itself. PPO from L2 had stopped gaining with L2's settings (L3 is 0.05 behind
  L2); with a larger, fresher batch it gains again. The noise of the advantages in 64 lobbies, reused
  over four epochs, was holding it.
- **The mixed value target is 0.09 ahead of L2** and 0.11 ahead of L3: a smaller gain from the same
  hours, from the critic's target alone.
- **The auxiliary heads are 0.03 ahead of both**, inside the noise: no gain worth their cost.
- `ppo_big`'s last network is the strongest network so far. The two changes do not exclude each other;
  they have not been tried together.

## Step 4: exploration by evaluation

`train_search --explore-quota Q` (with `--explore-tier`, 5). The loop counts, over its window, the
decisions at which each minion of that Tier or higher could be bought and those at which it was. A
card bought at fewer than Q of them (or never) is under its quota. The next games are played with those
cards in `SearchSpec.keep_cards`:

- A decision at which a kept card can be bought is always searched, whatever `--search-share` drew.
- At the root the card's Buy is rated with the policy's first choice: it is among the candidates, it
  goes through the halving on its value alone, and the improved policy gives it the share its value
  earns next to the first choice. The policy's own logit for such a card is ten nats down, so with
  the plain rule the search would never try it and a target built on that logit would never lift it.
- The critic decides. A card whose state the critic values below the others' is not picked and gets
  little of the target; a card it values as high is bought, and the games it is bought in are what the
  critic learns the card from.

A card over its quota is the policy's own business again. A bad card costs its quota: it is bought at
about Q of its offers for as long as the critic does not learn better. No card is named.

What this cannot do by itself: L2 is on Tier 3.4 on turn 10, so Tier 5 and 6 minions are rarely on
offer. The first run uses `--explore-tier 4`.

## Step 5: a ladder of sizes

L2 is 64 wide with 3 layers (0.18M parameters). The next sizes are 96 wide with 4 layers (0.42M) and
160 wide with 5 layers (1.26M); on one core a forward pass costs 1.7 and 3.8 times L2's.

`train_search --teacher CKPT --teach K`: for the first K iterations the teacher plays the learner's
seats, with the search, and the new network learns from those games: the search's policy on the
searched decisions, the teacher's own action on the others, and the value target built on the
teacher's predictions. Then the new network plays its own games and the loop goes on as in step 2. The
league holds no snapshot of the new network until then.

### The size test (queue 4, from 2026-12-04 evening)

James's call (2026-12-04): a network four times the size now, against today's size at equal training
time. The sprint's test of a 0.70M network (Stage 4, 2026-11-24) came out level, but with 64 lobbies an
update and four epochs, the setting step 3 has since shown to be what held PPO back, so it does not
settle the question.

- *The 4x network.* `distill generate` from `ppo_big`, 2,500 lobbies with the search (no lines) on
  four seats, about 2.2M decisions; `distill train --student 128,4,4,256 --value-target teacher
  --anchor-coef 1.0 --epochs 6 --lr 1e-3`: a fresh 0.70M network fitted to `ppo_big`'s policy on every
  decision, the search's policy on the searched ones, and `ppo_big`'s place distribution as its
  critic's target. In a cloud test on 171k decisions, three epochs at 1e-3 reached 73% agreement with
  the search and a KL to the teacher of 0.32 (0.52 at 3e-4). Then a race of the student against
  `ppo_big`.
- *Both sizes side by side.* The gated loop (`--gate-every 20 --gate-games 800 --gate-margin 0.025`)
  from `ppo_big` (`runs/amber/gate_small`) and from the student (`runs/amber/gate_big`), the same flags,
  seeds and hours (6.5), on the Mac at once, so each has the same share of it.
- *What is compared.* The training curves (losses, the search's distance, entropy, the gates and
  promotions), the two last generators head to head, each against `ppo_big` and L2, the ladder checks
  against the rule bots, levelling (Tier by turn), the types and high-Tier minions the boards end
  with, and the board's stats by turn.
- The search-in-PPO run (queue 3, F) runs first; queue 3's own gated loop from L2 is dropped.
- After F's result (0.25 behind L2, above), `queue4.sh` takes `P_MODE`: `gate` (the gated loop at both
  sizes, as above), `ppo` (PPO with `ppo_big`'s settings at both sizes: `runs/amber/size_small`,
  `size_big`), or `ppo_then_gate` (PPO at both sizes, then the gated loop from `ppo_big` alone).
- James chose `ppo_then_gate` (2026-12-05), with `--anneal-time` on every run (the rate falls over the 6.5
  hours, not over `--iterations`, so the slower network anneals alike). Queue 4 started 10:16 AM Pacific.

**The 4x student (2026-12-05).** 2,500 lobbies of `ppo_big` with the search on four seats gave 2.17M
decisions in 14 minutes. Six epochs on MPS (7 minutes each) reached 87.6% agreement with the search's
first choice on held-out decisions (`ppo_big` itself: 93.2%), value cross-entropy 1.52. Raced against
`ppo_big` over 2,000 lobbies: 4.49 against 4.51 (± 0.04), level. A fresh network four times the size
takes `ppo_big`'s strength from imitation alone, so the size test starts from two networks of equal
strength. Side by side on the Mac, the small one's PPO iteration takes about 55 s and the big one's
about 90 s (play 35 s, update 54 s), so in 6.5 hours the big one makes about 0.6 times the updates.

**PPO at both sizes (2026-12-05, 11:18 AM to 5:50 PM Pacific).** `size_small` (from `ppo_big`) made 407
iterations, `size_big` (from the student) 248, each with the rate annealed over the hours. Races on seed
7900000, plain play, 2,000 lobbies (± 0.04); snapshots against `ppo_big` over 600 (± 0.07):

| Network | Against L2 | Against `ppo_big` | Snapshots against `ppo_big` (100, 200, 300, 400) |
|---|---|---|---|
| `size_small` last | 4.26 against 4.74 | 4.46 against 4.54 | 4.52, 4.51, 4.48, 4.45 |
| `size_big` last | 4.26 against 4.74 | 4.41 against 4.59 | 4.58, 4.43 |
| Head to head | `size_big` 4.49 against `size_small` 4.51 | | |

- **Level at equal hours.** The 4x network, with six tenths of the updates, ends level with the small
  one (0.01, inside the noise), and both are 0.24 ahead of L2: 0.05 more than `ppo_big`.
- The big one gained more per update: 0.09 on `ppo_big` in 248 iterations against the small one's 0.04
  in 407. Its 100th snapshot is behind (0.08), its 200th ahead (0.07): it lost a little at first, as a
  fresh distilled network meeting PPO's own data, then climbed faster.
- So at today's speed the larger network neither wins nor loses at equal time; per update it learns
  faster. Each step of the speed plan (playing during the update, the update's data on the GPU) helps
  the big network more, since its iteration is longer.

**The gated loop from `ppo_big` (stage G, 2026-12-05 6 PM to 2026-12-06 12:31 AM).** 1,032 iterations,
51 gates, 11 promotions (iterations 20, 60, 80, 160, 180, 220, 320, 360, 400, 460, 580; none in the last
450). Races (± 0.04; snapshots ± 0.07):

| Network | Against `ppo_big` | Against L2 |
|---|---|---|
| Last generator (iteration 580) | 4.51 against 4.49 | 4.30 against 4.70 |
| Last trainee (1,032) | 4.52 against 4.48 | 4.33 against 4.67 |
| Trainee snapshots 100 to 1,000 | 4.51, 4.40, 4.47, 4.48, 4.56, 4.55, 4.52, 4.49, 4.47, 4.46 | |

- **Safe, and no gain.** The gate did what it was built for: no collapse (loop_a lost a full place in the
  same hours), every snapshot within 0.1 of `ppo_big`. But the last generator is level with the network
  it started from. The gate's race has σ 0.03 and the bar is 0.025 below level, so an equal trainee
  passes about one gate in five; 11 of 51 is that rate. The promotions were noise, not progress.
- The trainee's entropy still rose (0.56 to 0.65, search KL 0.032 to 0.037, same first choice 92%), and
  its play moved: it levels latest of all four networks and keeps the largest late board (below), at
  no cost and no gain in places.
- So the critic's one-step search, as a training target, has now been tried three ways (its own games,
  inside PPO, and from a gated generator) and never beats the network that made it. Step 1's 0.27 is a
  gain at play time, from the search itself; it does not distil into the network with this critic.

### The size test's report (2026-12-06)

The question (James, 2026-12-04): a network four times the size against today's size at equal training
time, by the training curves, head to head, against the bots, levelling, direction in the midgame, and
board size by turn.

**Head to head and the ladder of networks** (2,000 lobbies, seed 7900000, four seats a side, ± 0.04):

| | Against L2 | Against `ppo_big` | Against each other |
|---|---|---|---|
| 4x student (distilled, before PPO) | | 4.49 against 4.51 | |
| `size_small`, PPO 6.5 h (407 updates) | 4.26 against 4.74 | 4.46 against 4.54 | |
| `size_big`, PPO 6.5 h (248 updates) | 4.26 against 4.74 | 4.41 against 4.59 | 4.49 against 4.51 |
| `gate_small` generator, 6.5 h | 4.30 against 4.70 | 4.51 against 4.49 | |

**Training curves** (means over fifths of each run; `ppo_big` for reference, 740 updates alone on the Mac):

| Run | Fifth | Entropy | Value loss | Explained variance | KL per update | Place in its training lobbies | s per iteration |
|---|---|---|---|---|---|---|---|
| `ppo_big` | 1st / last | 0.515 / 0.540 | 1.526 / 1.513 | 0.525 / 0.537 | 0.0027 / 0.0004 | 4.22 / 4.16 | 31 / 34 |
| `size_small` | 1st / last | 0.505 / 0.499 | 1.506 / 1.499 | 0.538 / 0.542 | 0.0026 / 0.0004 | 4.23 / 4.19 | 55 / 56 |
| `size_big` | 1st / last | 0.562 / 0.541 | 1.516 / 1.505 | 0.519 / 0.536 | 0.0017 / 0.0002 | 4.22 / 4.18 | 90 / 95 |
| `gate_small` | 1st / last | 0.558 / 0.646 | 1.476 / 1.504 | | 0.029 / 0.033 | 4.18 / 4.22 | 29 / 31 |

- The objective (place in the training lobbies, whose opponents are the run's own league) moves little
  in every run, as expected against a league that improves with the learner; the races above are the
  measure. Both PPO runs annealed to a KL near zero by the end (`--anneal-time` worked).
- The big network's critic started a little behind the small one's (explained variance 0.519 against
  0.538: it was fitted to `ppo_big`'s predictions, not to results) and caught up by the fourth fifth
  (0.541). Its policy started flatter (entropy 0.56, the distillation's softness) and sharpened steadily;
  the small one's held. Nothing in the curves says the big network was near its limit.

**Against the rule bots** (the fast ladder: two seats of the network against 9kgamerbot, its tempo
variant and HeuristicBot, 500 lobbies): every network places 1.56 to 1.60 and wins 48 to 49% of
lobbies, at the first check and the last. The ladder has been saturated since L2 and does not separate
these networks.

**Levelling** (average Tavern Tier by turn, last check of each run):

| Turn | 5 | 7 | 9 | 11 | 13 | 15 | 17 |
|---|---|---|---|---|---|---|---|
| `ppo_big` | 2.25 | 2.75 | 3.10 | 3.48 | 4.34 | 5.38 | 5.83 |
| `size_small` | 2.23 | 2.63 | 2.95 | 3.39 | 4.17 | 5.08 | 5.74 |
| `size_big` | 2.19 | 2.59 | 2.91 | 3.31 | 4.11 | 5.03 | 5.62 |
| `gate_small` | 2.03 | 2.38 | 2.60 | 3.15 | 3.93 | 4.75 | 5.48 |

All three runs level a little later than `ppo_big` by turn 15 (0.3 of a Tier), the two sizes alike;
the gated loop latest of all, the critic's search's known lean. None is the forced human curve, and none
levels earlier than its start.

**Direction in the midgame.** No new direction at either size. The types the last boards are built
around are the same in every network, within 0.03: Mech 34 to 39%, Dragon 23 to 26%, Pirate 20 to 24%,
no clear type 9 to 14%, Undead 2 to 3%. The big network holds a little more Mech (39%). The actions per
turn on turn 9, the midgame, are alike (about 3.7 buys, 2.5 sells, 3.3 refreshes, 9 plays); the big one
plays and sells a little more. High-Tier minions on board (Tier 5 and 6): turn 13, 1.56 for the small
one and 1.67 for the big; turn 17, 1.81 and 1.97; the gated loop 1.95 and 2.23.

**Board size by turn** (total stats on board, last check; not to be over-read):

| Turn | 9 | 11 | 13 | 15 | 17 |
|---|---|---|---|---|---|
| `ppo_big` | 447 | 1,035 | 1,752 | 2,526 | 3,653 |
| `size_small` | 451 | 1,016 | 1,742 | 2,551 | 3,557 |
| `size_big` | 464 | 1,053 | 1,775 | 2,646 | 3,660 |
| `gate_small` | 434 | 1,063 | 1,888 | 2,883 | 4,118 |

The big network's board is 2 to 4% larger than the small one's from turn 9 on; the gated loop's is 8 to
16% larger from turn 13, with later levelling and the same places, the trade the board schools showed.

**What it says.**
- At today's speed, four times the parameters for the same hours is level: the big network makes 0.6
  times the updates and gains more from each (0.09 on `ppo_big` against 0.04), which evens out. Size is
  not the limit at 6.5 hours, and it is not a loss either. The speed plan's steps (playing during the
  update, the update's data on the GPU, mixed precision) shorten the big network's iteration more than
  the small one's, so they decide whether the bigger network pulls ahead; longer runs would too.
- Distillation is a cheap way to start a bigger network: a fresh 0.70M network reached `ppo_big`'s
  strength in an hour (14 minutes of data, 41 minutes of training), so no size test has to start from
  nothing.
- Neither size found a new comp or an earlier curve; the game the networks play is the same one,
  slightly better. The late game remains the open question, as in Stage 6.
- The critic's search does not improve the network as a training target, gated or not (above).

## Step 6: a tier list from the critic

`scripts/review/tierlist.py`. Eight seats of a network play lobbies; at every shopping decision the
search with no lines values every card on offer and the policy's other first choices, and the
network's own first choice is played (`accept="none"`), so the games are the network's. A card's
**worth** is the critic's value of the state after buying it less its value of the decision itself
(the game as the network goes on to play it), in places, averaged over the decisions at which the card
could be bought. Next to it: the gap to the best other candidate ("To best", which leans negative for
every action because it is taken against the best of a dozen), how often the card is the best
candidate, how often the network buys it, and the mean turn of the offers.

    NET=runs/school/l2/latest.pt python scripts/review/tierlist.py 7820000 120 out.json
    python scripts/review/tierlist.py --table out.json [--min 30] [--tier T]

### First list: L2 (2026-12-02)

120 lobbies, 173,000 searched decisions, 16 minutes on 4 cores. The whole table is
`docs/results/amber/tierlist_l2.txt`.

| Card | Tier | Offers | Worth (places) | Best candidate | Bought |
|---|---|---|---|---|---|
| Crimson Vindicator | 6 | 60 | +0.17 ± 0.09 | 35% | 90% |
| Utility Drone | 6 | 93 | +0.16 ± 0.04 | 42% | 24% |
| Falling Sky Golem | 6 | 57 | +0.11 ± 0.04 | 32% | 46% |
| Auto Reveille | 6 | 122 | +0.10 ± 0.03 | 25% | 12% |
| Ravaging Scorpid | 6 | 174 | +0.10 ± 0.02 | 31% | 1% |
| Runic Arcanist | 4 | 294 | +0.06 ± 0.02 | 40% | 18% |
| Brann Bronzebeard | 5 | 219 | +0.00 ± 0.00 | 5% | 0% |
| Drakkari Enchanter | 5 | 240 | +0.00 ± 0.01 | 3% | 0% |
| Harmless Bonehead (last) | 1 | 5,031 | -0.11 ± 0.00 | 0% | 0% |

- **The critic and the policy disagree on a few cards, and those are the loop's first material.**
  Ravaging Scorpid is the best candidate at 31% of its offers and is bought at 1%; Auto Reveille 25%
  and 12%; Utility Drone 42% and 24%. The search buys them where the critic rates them best, the
  policy target follows, and the games they are bought in tell the critic whether it was right.
- **The critic sees nothing in the engine pieces.** Brann and Drakkari are worth 0.00 and never
  bought, which agrees with the forced-purchase test of Stage 6. The quota of step 4 is what puts them
  in games; the critic alone will not.
- **Only Tier 6 and one Tier 4 card stand out.** The offers are few (L2 reaches Tier 6 late, mean turn
  13), so the Tier 5 and 6 rows carry errors of 0.01 to 0.09.
- **Other actions, and a warning for the whole table.** The Hero Power is rated +0.15 over 32,000
  offers and is the best candidate at 34% of them; L2 never uses it. In play that rating is worth
  nothing (step 1's last arm): the critic was never trained on what follows the button. The same may
  hold for any row the network almost never takes, Ravaging Scorpid first among them. A high worth
  next to a purchase rate near zero is a question for the loop to answer in play, not a find.
- **The critic is not level across kinds of decision.** Every option of a trinket choice averages 0.51
  places under the critic's value of the choice itself, a Discover's 0.12, a sale 0.21. The order
  inside a decision is not touched by that, and it is the order the search uses; but a critic that
  rates the state before a choice over every state after it is one the loop's value target should
  pull level, and the figure is worth reading again after a loop run.

## Runs on the Mac mini

Queue 3 (`runs/amber/queue3.sh`, written 2026-12-04) waits for queue 2, pulls this branch, and runs the
second loop run's two repairs one after the other, each from L2 for 6.5 hours: F, PPO plus the search
(`runs/amber/ppo_search`, `train_lobby` with L3's command and `--search-share 0.25 --search-coef 1.0
--search-c-scale 0.5`), and G, the loop with a gate (`runs/amber/loop_g`, `train_search` with loop_a's
command and `--gate-every 20 --gate-games 800 --gate-margin 0.025`). Then races: each run's snapshots
every 100 iterations against L2 (600 lobbies), its end (for G its generator too) against L2 and L3
(2,000 lobbies), and loop_a's iteration-50 network against L3. A file `runs/amber/queue3_env`, read when
queue 2 has ended, can set the order (`ORDER="G F"`) and extra flags (`F_EXTRA`, `G_EXTRA`).

Started 2026-12-04 9:19 AM Pacific on James's word, F first as he chose. Since step 3 put `ppo_big` 0.19
ahead of L2, `queue3_env` gives F that run's settings (`--games 256 --epochs 1 --iterations 340
--eval-every 15`, at most 32 lobbies at once in a worker): F is `ppo_big` plus the search, and `ppo_big`
is its control, at about 70 s an iteration against its 31.


Queue 2 (`runs/amber/queue2.sh`, written 2026-12-02) waits for L3 to end, pulls this branch, and runs,
one after the other: two 12-iteration pilots of the loop to time an iteration and choose 4 or 6
workers; the loop run `runs/amber/loop_a` for L3's wall hours; the race (`race_loopa_l3`,
`race_loopa_l2`, `race_l3_l2`, 4,000 lobbies each, no search); then step 3's three PPO runs
(`ppo_vlam`, `ppo_big`, `ppo_aux`), each for L3's hours and each rated against L3 and L2 over 2,000
lobbies. Progress is in `runs/amber/queue2_progress.txt`, failures in `queue2_failures.txt`; a file
`runs/amber/queue2_stop` stops it between stages.

## Results log

- 2026-12-02. Step 1: the search with no lines is worth 0.23 to 0.27 places on L2 at 4.4 to 6.1 times
  a plain lobby; the gate is met.
- 2026-12-02. Steps 2 to 6 are built and tested (427 tests pass). The loop and the three PPO options
  each ran clean from L2 at real size in the cloud.
- 2026-12-02. Step 6: the first tier list from L2.
- 2026-12-03. Step 2: the loop's first run (`loop_a`, 6.8 hours from L2) is 1.0 place behind L2 and
  L3; it stopped levelling early. L3 is 0.05 behind L2.
- 2026-12-04. Step 2: loop_a's snapshots against L2: 0.05 ahead at iteration 50, level by 120, then
  falling. Two repairs built: PPO plus the search, and the loop with a gate.
- 2026-12-04. The search's target also moves probability onto the rare actions (1.18 times at
  `c_scale` 1); at 0.5 the push is seven times smaller and the policy's entropy stays flat in a trial.
- 2026-12-04. Step 3: `ppo_big` (256 lobbies an update, one epoch) is 0.19 ahead of L2 and the
  strongest network so far; `ppo_vlam` (mixed value target) 0.09 ahead.
- 2026-12-04. Step 3's last run: `ppo_aux` (auxiliary heads) 0.03 ahead of L2 and L3, within the noise.
- 2026-12-04. Queue 3: PPO plus the search (`c_scale` 0.5) ends 0.25 behind L2 and 0.20 behind L3;
  the same PPO without the search is 0.19 ahead of L2. Entropy 0.53 to 0.70. loop_a's iteration 50 is
  0.06 ahead of L3.
- 2026-12-05. Size test, PPO at both sizes for 6.5 hours: the 4x network (distilled from `ppo_big`,
  level with it) ends level with the small one head to head, both 0.24 ahead of L2.
- 2026-12-06. The gated loop from `ppo_big`: 11 promotions in 51 gates (the rate noise gives), last
  generator level with `ppo_big`; safe, no gain. The size test's report is written (step 5, "The size
  test's report"): the 4x network is level with today's size at equal hours, learns more per update,
  and plays the same game.
