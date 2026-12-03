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
| 1 | A search with no lines: the critic scores the state right after each candidate action | L2 with it gains 0.15 places on plain L2 seats over 2,000 lobbies, at no more than 5 times a plain lobby's cost | built, test pending |
| 2 | The closed loop: a trainer in which the search plays a quarter of the learner's decisions, and the network learns from a sliding window of those games | With no search at play, the loop's network beats a PPO continuation of L2 at equal hours on the Mac mini | design below |
| 3 | Three PPO tests, one night each: auxiliary heads, a value target mixed with later predictions, more lobbies per update | Each against the same PPO continuation of L2, 2,000 lobbies | not started |
| 4 | Exploration by evaluation: Tier 5 and 6 minions under a quota are kept among the search's candidates | A minion the plain policy never buys is taken up and held, at no loss of places | not started |
| 5 | A ladder of network sizes (0.18M, about 0.5M, about 1.5M), each taught by the last | The larger network beats the smaller at equal hours | not started |
| 6 | A tier list from the critic: what each pick is worth next to the next best, with how often it is made | A table James and Max can read against their own judgment | not started |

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

Result: pending.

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

Result: pending.

## Results log

Nothing measured yet.
