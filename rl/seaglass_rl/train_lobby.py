"""Train a policy with PPO in full Battlegrounds lobbies: 8 Solo players, or Duos (4 teams of 2).

    python -m seaglass_rl.train_lobby --run-dir runs/solo --iterations 500
    python -m seaglass_rl.train_lobby --run-dir runs/duos --duos --iterations 500
    python -m seaglass_rl.train_lobby --run-dir runs/solo --resume runs/solo/latest.pt
    python -m seaglass_rl.train_lobby --run-dir runs/solo --device mps  # updates on the GPU (auto: CUDA, MPS, CPU)
    python -m seaglass_rl.train_lobby --run-dir runs/solo-tf --model transformer  # `transformer.py`

Each iteration:
1. **Play** `--games` lobbies across `--workers` processes. In each one, the learner controls
   `--learner-units` units (Solo players, or whole Duos teams: both teammates share the policy).
   The league fills the rest: rule bots (`--bots`, each opponent seat with chance `--p-bot`) and
   frozen snapshots of the learner, taken every `--snapshot-every` iterations. Every snapshot is
   kept on disk; each iteration's opponents are the latest `--pool-recent` plus `--pool-history`
   drawn at random from the older ones.
2. **Update**: PPO on the learner's decisions (`ppo.py`). The reward is the unit's placement
   (`play.placement_reward`), plus optional potential-based shaping (`--shaping`, off by default).
   Discounting and GAE's lambda both apply per turn (`--gamma` 1, `--lam-per turn`). The critic is
   a distribution over the final place (`--value-head placement`), trained with cross-entropy;
   its expectation is the value. That equals the return only with gamma 1 and no shaping, so
   the trainer refuses a placement critic with either.
3. **Every `--eval-every` iterations**: rate the learner on a ladder of rule bots (`--eval-ladder`,
   default `fast`: `ladder.py`, 500 lobbies, with the per-turn probe and the human yardstick,
   `yardstick.py`), and save `latest.pt`. `--eval-ladder heuristic` keeps the older, weaker check:
   alone against HeuristicBots (`evaluate.py`).

`--force-curve` is the "endgame school" scaffold (`curriculum.py`): the environment levels every
model seat on a fixed curve, so the learner plays the late game it otherwise never visits.
`--force-share` below 1 leaves some seats to level by themselves, to take the scaffold away again.
`--school-tribes` is the "type school" scaffold: a share of the training lobbies has fewer minion
types (`1:0.5`: half of them have one), so the learner has to make every type's cards work. With
`--school-buys own` a model seat of such a lobby can buy only minions of the lobby's types, and
`--school-buys-share` below 1 leaves some units off that limit, to take it away again. The
evaluation keeps `--tribes` and has no buy limit.
`--school-boards T` is the "board school" scaffold: a share of the training lobbies
(`--school-boards-share`) ends with turn T's combats and places its units by their boards, a round
robin of fights between them, with a flat damage cap (`--school-boards-cap`, default 1) so that
nobody is knocked out on the way. With a range (`12-16`) each school lobby draws its last turn, so
no seat knows which turn its board is judged on. The reward is the place as in any lobby. The
evaluation is the game as it is.
`--late-from T --early-net PATH` is the "late school" (`phases.py`): the frozen network of PATH plays
every turn before T for the learner's seats, and the learner plays, and learns, only from turn T.
The run's network is the two as one player (`PhaseNets`): that is what plays, is rated and is saved.
A board school teaches a network to give up its early board for a late one; here the early board is
not the learner's to give up.
`--engine-cores FILE` is "engine starts" (`engine_starts.py`): as a late turn starts, a learner seat is
given a finished warband from the file in place of its own, and plays and learns from it.

The run directory holds `args.json`, `log.jsonl` (one line per iteration), `latest.pt`,
`snapshots/iter_XXXXX.pt` and `evals/iter_XXXXX.json` (the full ladder results).
"""

from __future__ import annotations

import argparse
import json
import random
import time
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import replace
from pathlib import Path
from typing import Any

import numpy as np
import torch

from . import checkpoint, engine_starts, explore, phases
from .behavior import behavior_stats, format_behavior
from .curriculum import CURVES, TypeMix, draw_types, parse_curve, parse_type_mix
from .device import (
    add_amp_arg,
    add_device_arg,
    cpu_state_dict,
    default_threads,
    default_workers,
    empty_cache,
    pick_amp,
    pick_device,
)
from .engine_starts import EngineStarts
from . import ladder
from .evaluate import evaluate, format_result
from .model import BattlegroundsMLP
from .play import BOTS, LobbyConfig, LEARNER, SCHOOL_BUYS, GameSpec, LostPlay, Player, PlayOptions
from .positioning import PositionSpec
from .probe import ProbeSpec
from .search import SearchSpec
from .ppo import build_batch, place_predictions, ppo_update, value_targets
from .transformer import EntityTransformer
from .yardstick import YardstickSpec


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--run-dir", required=True)
    p.add_argument("--resume", default=None, help="continue from a checkpoint (weights, optimizer, iteration)")
    p.add_argument("--init", default=None, help="start from a checkpoint's weights")
    # The game
    p.add_argument("--duos", action="store_true")
    p.add_argument("--players", type=int, default=8)
    p.add_argument("--max-turns", type=int, default=30)
    p.add_argument("--no-heroes", action="store_true")
    p.add_argument(
        "--max-steps-per-turn",
        type=int,
        default=None,
        help="cap a model's decisions per phase, on top of the engine's turn timer (default: none, the timer "
        "only). Set one with --no-positioning-phase, where a model can Reposition back and forth",
    )
    p.add_argument("--no-reposition", action="store_true")
    p.add_argument(
        "--shop-reorder",
        action="store_true",
        help="allow Reposition while shopping while the seat holds a card that reads board order (the engine "
        "tags them), at most board size - 1 times a turn; works with --no-reposition",
    )
    p.add_argument(
        "--auto-position",
        action="store_true",
        help="order the board at the end of each turn by search with the combat simulator (positioning.py); "
        "meant for --no-reposition",
    )
    p.add_argument(
        "--no-positioning-phase",
        action="store_true",
        help="let the model reposition and freeze at any time, not only in the end-of-turn step",
    )
    p.add_argument("--no-damage-caps", action="store_true", help="apply combat damage in full")
    p.add_argument("--tribes", type=int, default=5, help="minion types per lobby (0: every type)")
    p.add_argument("--no-freeze", action="store_true")
    p.add_argument("--prune", action="store_true", help="mask the sells and refreshes `prune_dominated` rules out")
    # Collection
    p.add_argument("--iterations", type=int, default=500)
    p.add_argument(
        "--time-limit",
        type=float,
        default=None,
        metavar="HOURS",
        help="stop after the first iteration that ends past this many hours, with a final save and evaluation",
    )
    p.add_argument(
        "--max-lost-plays",
        type=int,
        default=3,
        help="how many plays the run may lose to a crash (an engine panic, a dead worker) before it stops: "
        "a lost iteration is played again on other seeds, a lost check is skipped (0: stop at the first)",
    )
    p.add_argument("--games", type=int, default=64, help="lobbies per iteration")
    p.add_argument(
        "--workers",
        type=int,
        default=default_workers(),
        help="self-play worker processes (default: $SEAGLASS_WORKERS, else half the cores)",
    )
    p.add_argument("--learner-units", type=int, default=None, help="default: half the units")
    p.add_argument(
        "--bots",
        default="9kgamerbot,9kgamerbot-tempo",
        help="comma-separated rule bots (from `play.BOTS`) that fill the league's bot seats",
    )
    p.add_argument(
        "--p-bot", type=float, default=None, help="chance an opponent seat is a rule bot from --bots (default 0.3; 0 with --pure)"
    )
    p.add_argument("--p-heuristic", type=float, default=None, help="deprecated: --p-bot with --bots heuristic")
    p.add_argument(
        "--pure",
        action="store_true",
        help="pure self-play: no rule bots in training; the learner fills every seat until the first "
        "snapshot, then plays against its snapshots (evaluation still uses the rule bots)",
    )
    p.add_argument(
        "--force-curve",
        default=None,
        metavar="CURVE",
        help="endgame school (curriculum.py): the environment takes the Tavern upgrade for every model seat that "
        f"is below this leveling curve ({', '.join(CURVES)}, or turn:tier,turn:tier,...). The forced upgrades are "
        "not the policy's decisions and are not trained on. A scaffold: not with --pure",
    )
    p.add_argument(
        "--force-share",
        type=float,
        default=1.0,
        help="with --force-curve: the chance that a model seat of a training game is on the curve (default 1: "
        "every seat). Below 1, the evaluation plays with no curve",
    )
    p.add_argument(
        "--school-tribes",
        default=None,
        metavar="TYPES:SHARE,...",
        help="type school (curriculum.py): play this share of the training lobbies with this many minion types in "
        "place of --tribes, for example 1:0.5 or 1:0.4,2:0.2. The evaluation keeps --tribes",
    )
    p.add_argument(
        "--school-buys",
        choices=("any", *SCHOOL_BUYS),
        default="any",
        help="with --school-tribes: what a model seat of a school lobby can buy. own: only minions of the lobby's "
        "types (no Tavern spell, no typeless minion); minions: only minions; any (default): no limit",
    )
    p.add_argument(
        "--school-buys-share",
        type=float,
        default=1.0,
        help="with --school-buys: the chance that a unit of a school lobby is under the buy limit. The rest buy "
        "freely, next to limited seats, which is how the limit is taken away again (default 1: every unit)",
    )
    p.add_argument(
        "--school-boards",
        default=None,
        metavar="TURN|FIRST-LAST",
        help="board school (curriculum.py): a training lobby of the school ends with this turn's combats, and the "
        "units alive when its shopping ended are placed by their boards (a round robin of fights between them), "
        "not by Health and Armor. With a range, for example 12-16, each school lobby draws its last turn from it. "
        "The evaluation is the game as it is",
    )
    p.add_argument(
        "--school-boards-cap",
        default="1",
        metavar="N|N,N,...",
        help="with --school-boards: the flat damage cap of a school lobby (default 1: nobody is knocked out before "
        "the last turn). Raised, it brings the game's own pressure back: a seat has to live to the turn its board is "
        "judged on. With several, for example 1,3,5,game, each school lobby draws its cap from them; `game` is the "
        "game's own damage",
    )
    p.add_argument(
        "--school-boards-share",
        type=float,
        default=1.0,
        help="with --school-boards: the share of the training lobbies that are school lobbies (default 1)",
    )
    p.add_argument(
        "--late-from",
        type=int,
        default=None,
        metavar="TURN",
        help="the late school: the learner plays and learns only from this turn on, and the frozen network "
        "of --early-net plays the turns before it. The learner starts from --init, or from the early "
        "network itself with no --init. The run's network is the two as one player (`phases.py`)",
    )
    p.add_argument("--early-net", default=None, help="with --late-from: the checkpoint that plays the turns before it")
    p.add_argument(
        "--engine-cores",
        default=None,
        metavar="FILE",
        help="engine starts (engine_starts.py): a learner seat of a training game is given a warband of this JSON "
        "file (as `scripts/review/prize.py cores` writes it) as a turn starts, one whose minion types are all in "
        "the lobby. A scaffold: Solo only, not with --pure",
    )
    p.add_argument(
        "--engine-turn",
        default=None,
        metavar="TURN|FIRST-LAST",
        help="with --engine-cores: the turn a seat is given its core, drawn for each seat from the range "
        "(default: --late-from)",
    )
    p.add_argument(
        "--engine-share",
        type=float,
        default=None,
        help="with --engine-cores: the chance that a learner unit starts with a core; the others play their own "
        "warband on (default 1)",
    )
    p.add_argument(
        "--engine-missing",
        default=None,
        metavar="CARDS|FEWEST-MOST",
        help="with --engine-cores: how many cards of its core a seat is not given, drawn for each seat from the "
        "range, so that it has to find them, or others, itself (default 0)",
    )
    p.add_argument(
        "--engine-tier",
        default=None,
        metavar="TIER|LOWEST-HIGHEST",
        help="with --engine-cores: the Tavern Tier a seat stands on with its core, drawn for each seat from the "
        "range (default 6)",
    )
    p.add_argument(
        "--engine-keep",
        action="store_true",
        help="with --engine-cores: a seat keeps its own strongest minions in the places its core leaves free on the "
        "board, and its hand, in place of giving up all it has",
    )
    p.add_argument(
        "--explore-cards",
        type=float,
        default=0.0,
        metavar="RATE",
        help="an exploration bonus for the minions the policy has stopped buying (`explore.py`): each "
        "high-Tier minion gets a bonus on buying and playing it, and against selling it, that moves so the "
        "learner buys it at about RATE of the decisions at which it is on offer and affordable, and falls "
        "to zero once the network buys it that often itself. The target holds for the first 0.6 of the run "
        "and is zero from 0.9 on. What the purchases were worth is learned by one weight a card "
        "(--explore-lr), which the run keeps; a card whose weight has risen is tried up to ten times as "
        "often. Transformer only (0: off)",
    )
    p.add_argument(
        "--overlap",
        action="store_true",
        help="plays the next iteration's games during this iteration's update, on the weights from before it "
        "(one update of policy lag); not with --explore-cards",
    )
    p.add_argument("--explore-tier", type=int, default=5, help="with --explore-cards: minions of this Tavern Tier or higher")
    p.add_argument(
        "--explore-keep",
        type=float,
        default=0.0,
        metavar="NATS",
        help="with --explore-cards: this much more is taken from the logit of selling a card that has had a bonus, while "
        "the target rate is on, so a card that is tried stays on the board (0: none, as run J; a trial used 20)",
    )
    p.add_argument(
        "--explore-lr",
        type=float,
        default=5e-3,
        help="with --explore-cards: the learning rate of the cards' learned bias (annealed with --lr under --anneal-lr)",
    )
    p.add_argument("--snapshot-every", type=int, default=10)
    p.add_argument("--pool-recent", type=int, default=4, help="the latest snapshots that are opponents every iteration")
    p.add_argument(
        "--pool-history", type=int, default=4, help="older snapshots drawn at random each iteration (without replacement)"
    )
    p.add_argument("--pool-size", type=int, default=None, help="deprecated: --pool-recent N --pool-history 0")
    # PPO
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--anneal-lr", action="store_true")
    p.add_argument(
        "--anneal-time",
        action="store_true",
        help="with --anneal-lr and --time-limit: lower the rate with the share of the time limit used, not the share "
        "of --iterations done, so runs of different speeds anneal alike in the same hours",
    )
    p.add_argument("--epochs", type=int, default=4)
    p.add_argument("--minibatch", type=int, default=4096)
    p.add_argument(
        "--micro-batch",
        type=int,
        default=None,
        help="split each minibatch into chunks of this many rows whose gradients add up before the one step, so a "
        "minibatch larger than the device's memory holds trains as one (off by default: the plain path)",
    )
    p.add_argument("--gamma", type=float, default=1.0, help="discount per turn")
    p.add_argument("--lam", type=float, default=0.95, help="GAE lambda (per turn, or per action with --lam-per action)")
    p.add_argument(
        "--lam-per", choices=("turn", "action"), default="turn", help="apply lambda once per turn, or at every action"
    )
    p.add_argument("--clip", type=float, default=0.2)
    p.add_argument("--ent-coef", type=float, default=0.003)
    p.add_argument("--vf-coef", type=float, default=0.5)
    p.add_argument("--target-kl", type=float, default=0.03)
    p.add_argument("--shaping", type=float, default=0.0, help="coefficient of the board-power potential (0: off)")
    p.add_argument("--health-shaping", type=float, default=0.0, help="coefficient of the Health potential (0: off)")
    # Model
    add_model_args(p)
    # The search's target as an extra loss
    p.add_argument(
        "--search-share",
        type=float,
        default=0.0,
        help="chance that a shopping decision of the learner is searched (`search.py`; Solo only). 0: no search. "
        "A searched decision is played by the search and left out of the PPO surrogate; the policy is pulled "
        "toward the search's improved policy there (--search-coef)",
    )
    p.add_argument("--search-m", type=int, default=8, help="the search's root actions tried (`SearchSpec.top_m`)")
    p.add_argument("--search-sims", type=int, default=16, help="the search's evaluations per decision (`SearchSpec.sims`)")
    p.add_argument("--search-c-scale", type=float, default=1.0, help="the search's value scale (`SearchSpec.c_scale`)")
    p.add_argument(
        "--search-coef",
        type=float,
        default=1.0,
        help="weight of the cross-entropy of the policy to the search's improved policy, on the searched decisions",
    )
    p.add_argument("--no-kind-prior", action="store_true", help="spread the untrained policy over actions, not kinds")
    p.add_argument(
        "--threads",
        type=int,
        default=default_threads(),
        help="torch threads for the update (default: $SEAGLASS_THREADS, else half the cores, at most 8)",
    )
    add_device_arg(p)
    add_amp_arg(p)
    # Evaluation
    p.add_argument("--eval-every", type=int, default=20)
    p.add_argument(
        "--eval-ladder",
        choices=("fast", "slow", "heuristic"),
        default=None,
        help="what the evaluation plays: a ladder of rule bots (`ladder.py`), or `heuristic`: alone against "
        "HeuristicBots (default: fast in 8-player Solo, heuristic otherwise)",
    )
    p.add_argument(
        "--eval-games",
        type=int,
        default=None,
        help="lobbies per evaluation (default: the ladder's own size, 500 fast / 100 slow; 96 for heuristic)",
    )
    p.add_argument(
        "--aux-coef",
        type=float,
        default=0.0,
        help="weight of the auxiliary loss: predict the board's probe score (`probe.py`) at the turn horizons "
        "of --aux-horizons ahead, from the trunk. 0: off. A fresh model gets one aux head per horizon",
    )
    p.add_argument(
        "--aux-horizons",
        default="0,2,4",
        help="turns ahead the auxiliary head predicts the board probe at (comma-separated; 0 is this turn's board; "
        "none: no probe targets, with --aux-own)",
    )
    p.add_argument(
        "--aux-own",
        default="",
        help="with --aux-coef: turns ahead (comma-separated, from 1) at which an auxiliary head predicts the share "
        "of its Health and Armor the seat still has, from the trajectory itself (no fights). A head each, after "
        "the probe's. An --init network without aux heads gains them",
    )
    p.add_argument(
        "--value-lam",
        type=float,
        default=1.0,
        help="at 1 the placement critic's target is the final place alone; below 1 the target of a decision on "
        "turn t is (1 - L) * p(t+1) + L * target(t+1), where p(t+1) is the mean place distribution the network "
        "gives the seat's decisions of the next turn and the last turn's target is the final place; the "
        "predictions are made by the network as it stands before the update",
    )
    p.add_argument("--no-eval-probe", action="store_true", help="skip the per-turn board probe in ladder evaluations")
    p.add_argument(
        "--no-eval-yardstick", action="store_true", help="skip the fights against human winner boards in ladder evaluations"
    )
    p.add_argument("--replays", action="store_true", help="save a few eval games as replays in RUN_DIR/replays/iter_XXXXX")
    p.add_argument("--seed", type=int, default=0)
    return p


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    return build_parser().parse_args(argv)


def add_model_args(p: argparse.ArgumentParser) -> None:
    """The model's architecture flags (shared with `pretrain.py`; `build_model`)."""
    p.add_argument("--model", choices=("mlp", "transformer"), default="mlp")
    p.add_argument("--hidden", type=int, default=256, help="MLP: hidden width")
    p.add_argument("--embed", type=int, default=16, help="the card embedding's size")
    p.add_argument(
        "--no-static-features", action="store_true", help="leave out the static card features (`card_features.py`)"
    )
    p.add_argument("--d-model", type=int, default=64, help="transformer: token width")
    p.add_argument("--layers", type=int, default=3, help="transformer: encoder layers")
    p.add_argument("--heads", type=int, default=4, help="transformer: attention heads")
    p.add_argument("--ff", type=int, default=128, help="transformer: feed-forward width")
    p.add_argument(
        "--value-head",
        choices=("placement", "scalar"),
        default="placement",
        help="the critic: a distribution over the final place (default), or a scalar return",
    )


def aux_horizons(args: argparse.Namespace) -> tuple[int, ...]:
    """`--aux-horizons` as a tuple when the auxiliary loss is on (`--aux-coef > 0`), else ()."""
    if getattr(args, "aux_coef", 0.0) <= 0:
        return ()
    try:
        text = args.aux_horizons.strip()
        hs = () if text.lower() == "none" else tuple(int(x) for x in text.split(",") if x.strip())
    except ValueError:
        raise SystemExit(f"--aux-horizons: not a comma-separated list of integers: {args.aux_horizons!r}")
    if not hs and not aux_own(args):
        raise SystemExit("--aux-horizons needs at least one non-negative integer")
    if any(h < 0 for h in hs):
        raise SystemExit("--aux-horizons needs at least one non-negative integer")
    return hs


def aux_own(args: argparse.Namespace) -> tuple[int, ...]:
    """`--aux-own` as a tuple when the auxiliary loss is on (`--aux-coef > 0`), else ()."""
    if getattr(args, "aux_coef", 0.0) <= 0:
        return ()
    try:
        hs = tuple(int(x) for x in args.aux_own.split(",") if x.strip())
    except ValueError:
        raise SystemExit(f"--aux-own: not a comma-separated list of integers: {args.aux_own!r}")
    if any(h < 1 for h in hs):
        raise SystemExit("--aux-own: horizons are whole turns from 1")
    return hs


def build_model(args: argparse.Namespace, kind_prior: bool, units: int) -> torch.nn.Module:
    """A fresh model of the architecture `args` name (`add_model_args`), for a lobby of `units` units."""
    value_places = units if args.value_head == "placement" else 0
    if args.model == "transformer":
        return EntityTransformer(
            card_embed_dim=args.embed,
            d_model=args.d_model,
            layers=args.layers,
            heads=args.heads,
            ff=args.ff,
            head_dim=args.d_model,
            seed=args.seed,
            kind_prior=kind_prior,
            static_features=not args.no_static_features,
            value_places=value_places,
            aux_heads=len(aux_horizons(args)) + len(aux_own(args)),
        )
    return BattlegroundsMLP(
        hidden_dim=args.hidden,
        card_embed_dim=args.embed,
        seed=args.seed,
        kind_prior=kind_prior,
        static_features=not args.no_static_features,
        value_places=value_places,
        aux_heads=len(aux_horizons(args)) + len(aux_own(args)),
    )


def lobby_config(args: argparse.Namespace) -> LobbyConfig:
    return LobbyConfig(
        duos=args.duos,
        players=args.players,
        max_turns=args.max_turns,
        heroes=not args.no_heroes,
        damage_caps=not args.no_damage_caps,
        tribes=args.tribes,
    )


def lose_play(lost: int, limit: int, what: str, error: Exception) -> int:
    """Count a play lost to a crash (`play.LostPlay`) and say so; past `limit` of them the run stops."""
    lost += 1
    print(f"lost play {lost} (the run stops past {limit}): {what}: {error}", flush=True)
    if lost > limit:
        raise SystemExit(f"{lost} plays were lost to crashes (--max-lost-plays {limit}): the run stops")
    return lost


def type_mix(args: argparse.Namespace) -> TypeMix:
    """`--school-tribes` as a mix (`curriculum.parse_type_mix`)."""
    try:
        return parse_type_mix(getattr(args, "school_tribes", None))
    except ValueError as e:
        raise SystemExit(f"--school-tribes: {e}")


def forced_curve(args: argparse.Namespace, training: bool) -> tuple[tuple[int, int], ...] | None:
    """`--force-curve` as steps. In an evaluation (`training` False) the curve applies only when every
    training seat is on it (`--force-share` 1): a learner that has to level by itself in training is
    rated with no curve (`ladder.saved_curve` reads a checkpoint the same way)."""
    share = getattr(args, "force_share", 1.0)
    if getattr(args, "force_curve", None) is None or share <= 0 or (not training and share < 1.0):
        return None
    try:
        return parse_curve(args.force_curve)
    except ValueError as e:
        raise SystemExit(f"--force-curve: {e}")


def play_options(args: argparse.Namespace, deterministic: bool = False, aux: bool = False) -> PlayOptions:
    """The rollout rules of `args`. With `aux` (training rollouts only) and `--aux-coef > 0`, the
    recorded seats also get the probe targets (if `--aux-horizons` has any); the forced curve of a
    training rollout is the one of `--force-curve`, and an evaluation's is
    `forced_curve(args, training=False)`."""
    horizons = aux_horizons(args) if aux else ()
    share = getattr(args, "search_share", 0.0)
    # Only the training rollouts search: the checks rate the network as it plays alone.
    search = (
        dict(
            search=SearchSpec(
                top_m=args.search_m, sims=args.search_sims, c_scale=args.search_c_scale, gumbel_noise=True, lines=False
            ),
            search_controllers=(LEARNER,),
            search_share=share,
        )
        if aux and share > 0
        else {}
    )
    return PlayOptions(
        forced_curve=forced_curve(args, training=aux),
        # Inert outside the school lobbies (`GameSpec.tribes`), so also in every evaluation.
        school_buys=None if getattr(args, "school_buys", "any") == "any" else args.school_buys,
        # Its own reference boards (another seed), so the ladder's probe stays an independent check.
        aux_probe=ProbeSpec(seed=32_000_000) if horizons else None,
        aux_horizons=horizons or (0, 2, 4),
        max_steps_per_turn=args.max_steps_per_turn,
        positioning_phase=not args.no_positioning_phase,
        allow_reposition=not args.no_reposition,
        shop_reorder=args.shop_reorder,
        allow_freeze=not args.no_freeze,
        prune_dominated=args.prune,
        auto_position=PositionSpec() if args.auto_position else None,
        deterministic=deterministic,
        gamma=args.gamma,
        shaping=args.shaping,
        health_shaping=args.health_shaping,
        pack=True,
        **search,
    )


def opponent_set(pool: list[str], recent: int, history: int, rng: random.Random) -> list[str]:
    """This iteration's snapshot opponents: the latest `recent` of `pool` (oldest first), plus
    `history` drawn uniformly without replacement from the older ones."""
    latest = pool[len(pool) - recent :] if recent > 0 else []
    older = pool[: len(pool) - len(latest)]
    return rng.sample(older, min(history, len(older))) + latest


def make_specs(
    config: LobbyConfig,
    games: int,
    learner_units: int,
    opponents: list[str],
    bots: list[str],
    p_bot: float,
    rng: random.Random,
    seed: int,
    force_share: float = 1.0,
    type_mix: TypeMix = (),
    buys_share: float = 1.0,
    board_school: tuple[int, int, int | tuple[int | None, ...], float] | None = None,
    engines: EngineStarts | None = None,
) -> list[GameSpec]:
    """The iteration's games: the learner in `learner_units` random units, the league in the rest.
    Each opponent seat is a rule bot from `bots` (uniformly) with chance `p_bot`, or a snapshot from
    `opponents`; with no snapshot yet it is always a bot. With no snapshot and no bots (`p_bot` 0
    or `bots` empty), the learner fills every unit. With `force_share` below 1, each unit is left
    off the forced curve (`GameSpec.unforced_units`) with chance `1 - force_share`. With a
    `type_mix`, each game's lobby has the minion types the mix draws for it (`GameSpec.tribes`), and
    with `buys_share` below 1 each unit of such a lobby is left off the buy limit
    (`GameSpec.free_units`) with chance `1 - buys_share`. With a `board_school` (the first and the
    last of its last turns, flat damage cap, share), that share of the games ends on a turn drawn
    from that range under that cap and is placed by its boards (`GameSpec.final_turn`,
    `GameSpec.damage_cap`). The cap may be several caps, one drawn for each school game, and None
    among them is the game's own damage. With `engines`, learner units are given a core on a late
    turn (`GameSpec.handovers`, `engine_starts.py`)."""
    specs = []
    # Their own streams, so the seating is the same with and without a curve, a mix, a buy limit,
    # a board school or engine starts.
    force_rng = random.Random(seed * 31 + 7)
    type_rng = random.Random(seed * 37 + 11)
    buys_rng = random.Random(seed * 41 + 13)
    board_rng = random.Random(seed * 43 + 17)
    engine_rng = random.Random(seed * 47 + 19)
    for g in range(games):
        controllers = []
        everyone = not opponents and (p_bot <= 0 or not bots)
        mine = set(range(config.units)) if everyone else set(rng.sample(range(config.units), learner_units))
        for u in range(config.units):
            if u in mine:
                controllers.append(LEARNER)
            elif bots and (not opponents or rng.random() < p_bot):
                controllers.append(rng.choice(bots))
            else:
                controllers.append(rng.choice(opponents))
        unforced = () if force_share >= 1.0 else tuple(u for u in range(config.units) if force_rng.random() >= force_share)
        tribes = draw_types(type_mix, type_rng.random()) if type_mix else None
        free = (
            ()
            if tribes is None or buys_share >= 1.0
            else tuple(u for u in range(config.units) if buys_rng.random() >= buys_share)
        )
        boards = board_school is not None and board_rng.random() < board_school[3]
        final_turn = board_rng.randint(board_school[0], board_school[1]) if boards else None
        caps = board_school[2] if boards else None
        # One cap is not drawn, so a run with one cap has the lobbies it had before there were several.
        cap = board_rng.choice(caps) if isinstance(caps, tuple) and len(caps) > 1 else caps[0] if isinstance(caps, tuple) else caps
        specs.append(
            GameSpec(
                seed=seed + g,
                controllers=controllers,
                unforced_units=unforced,
                tribes=tribes,
                free_units=free,
                final_turn=final_turn,
                damage_cap=cap,
            )
        )
        if engines is not None:
            specs[-1] = replace(specs[-1], handovers=engines.handovers(config, specs[-1], engine_rng))
    return specs


def board_caps(text: Any) -> tuple[int | None, ...]:
    """`--school-boards-cap`: one flat damage cap or several, `game` for the game's own damage."""
    try:
        caps = tuple(None if part.strip() == "game" else int(part) for part in str(text).split(","))
    except ValueError:
        raise SystemExit(f"--school-boards-cap: not a damage cap or a list of them: {text!r} (1, or 1,3,5,game)")
    if any(cap is not None and cap < 1 for cap in caps):
        raise SystemExit("--school-boards-cap is a flat damage cap: at least 1")
    return caps


def board_school(args: argparse.Namespace) -> tuple[int, int, tuple[int | None, ...], float] | None:
    """`--school-boards` (a last turn, or `first-last`) and its caps and share, as `make_specs`
    takes them."""
    text = getattr(args, "school_boards", None)
    if text is None:
        return None
    try:
        first, _, last = str(text).partition("-")
        turns = (int(first), int(last or first))
    except ValueError:
        raise SystemExit(f"--school-boards: not a turn or a range of turns: {text!r} (16, or 12-16)")
    return (*turns, board_caps(args.school_boards_cap), args.school_boards_share)


def engine_starts_of(args: argparse.Namespace) -> EngineStarts | None:
    """`--engine-cores` with its turns (a turn, or `first-last`; default `--late-from`) and share, as
    `make_specs` takes them."""
    path = getattr(args, "engine_cores", None)
    if path is None:
        return None
    text = args.engine_turn if args.engine_turn is not None else args.late_from
    if text is None:
        raise SystemExit("--engine-cores needs the turn of the cores: --engine-turn, or --late-from")

    def ends(option: str, text: object, what: str, example: str) -> tuple[int, int]:
        try:
            first, dash, last = str(text).partition("-")
            return int(first), int(last if dash else first)
        except ValueError:
            raise SystemExit(f"{option}: not {what}: {text!r} ({example})")

    turns = ends("--engine-turn", text, "a turn or a range of turns", "10, or 10-12")
    missing = getattr(args, "engine_missing", None)
    tier = getattr(args, "engine_tier", None)
    try:
        cores = engine_starts.load_cores(path)
    except ValueError as e:
        raise SystemExit(f"--engine-cores: {e}")
    return EngineStarts(
        cores,
        *turns,
        share=1.0 if args.engine_share is None else args.engine_share,
        missing=(0, 0) if missing is None else ends("--engine-missing", missing, "a number of cards or a range", "2, or 1-3"),
        tier=(6, 6) if tier is None else ends("--engine-tier", tier, "a Tavern Tier or a range", "5, or 4-6"),
        keep=getattr(args, "engine_keep", False),
    )


def anneal_frac(args: argparse.Namespace, it: int, start: int, t_start: float) -> float:
    """The share of each starting learning rate for iteration `it` under --anneal-lr: one minus the share of
    --iterations done before it, or with --anneal-time one minus the share of --time-limit used."""
    if args.anneal_time:
        return max(0.0, 1.0 - (time.time() - t_start) / (args.time_limit * 3600))
    return 1.0 - (it - start - 1) / args.iterations


def settings(args: argparse.Namespace) -> tuple[LobbyConfig, int, list[str], TypeMix]:
    """The lobby, the learner's units, the rule bots and the type mix that `args` name. Fills in the
    defaults that depend on the lobby (`eval_ladder`) and on the deprecated aliases (`p_bot`, `bots`, the
    pool sizes), and stops with a `SystemExit` on a combination of flags that does not work."""
    config = lobby_config(args)
    if args.eval_ladder is None:
        args.eval_ladder = "heuristic" if config.duos or config.players != 8 else "fast"
    if args.eval_ladder != "heuristic" and (config.duos or config.players != 8):
        raise SystemExit("the ladders are 8-player Solo lobbies: use --eval-ladder heuristic here")
    learner_units = args.learner_units or max(1, config.units // 2)
    if args.p_heuristic is not None:  # deprecated alias
        args.p_bot, args.bots = args.p_heuristic, "heuristic"
    if args.p_bot is None:
        args.p_bot = 0.0 if args.pure else 0.3
    if args.pool_size is not None:  # deprecated alias
        args.pool_recent, args.pool_history = args.pool_size, 0
    bots = [b for b in args.bots.split(",") if b]
    unknown = [b for b in bots if b not in BOTS]
    if unknown:
        raise SystemExit(f"--bots: unknown bots {unknown} (choose from {', '.join(BOTS)})")
    if args.anneal_time and not (args.anneal_lr and args.time_limit):
        raise SystemExit("--anneal-time anneals over the time limit: it needs --anneal-lr and --time-limit")
    if args.pure and (args.init or args.p_bot > 0):
        raise SystemExit("--pure learns from scratch: no --init and no rule bots in training")
    if args.pure and (args.auto_position or args.aux_coef > 0):
        # Both score boards against a probe library of the rule bots' boards: hand-written play.
        raise SystemExit("--pure trains on no rule bots' play: no --auto-position and no --aux-coef")
    if not 0.0 <= args.value_lam <= 1.0:
        raise SystemExit("--value-lam is a weight: 0..1")
    if args.value_lam < 1.0 and args.value_head != "placement":
        raise SystemExit("--value-lam below 1 mixes place distributions: it needs --value-head placement")
    if args.value_lam < 1.0 and args.late_from is not None:
        raise SystemExit("--value-lam below 1 is not for the late school (--late-from)")
    if not 0.0 <= args.search_share <= 1.0:
        raise SystemExit("--search-share is a chance: 0..1")
    if args.search_share > 0:
        if config.duos:
            raise SystemExit("--search-share: the search is Solo-only")
        if args.late_from is not None:
            raise SystemExit("--search-share is not for the late school (--late-from)")
        if args.school_boards is not None:
            raise SystemExit("--search-share is not for the board school (--school-boards)")
        if args.search_m < 1 or args.search_sims < 1:
            raise SystemExit("--search-m and --search-sims are counts: at least 1")
        if args.search_coef < 0:
            raise SystemExit("--search-coef is a weight: 0 or more")
    if args.pure and args.force_curve is not None:
        # The curve is a hand-written leveling rule (`curriculum.py`).
        raise SystemExit("--pure trains with no hand-written play rule: no --force-curve")
    if not 0.0 <= args.force_share <= 1.0:
        raise SystemExit("--force-share is a chance: 0..1")
    forced_curve(args, training=True)  # a bad --force-curve stops here, before the workers start
    mix = type_mix(args)  # and a bad --school-tribes
    if args.school_buys != "any" and not mix:
        raise SystemExit("--school-buys limits the buys in school lobbies: it needs --school-tribes")
    if not 0.0 <= args.school_buys_share <= 1.0:
        raise SystemExit("--school-buys-share is a chance: 0..1")
    if args.school_buys_share < 1.0 and args.school_buys == "any":
        raise SystemExit("--school-buys-share leaves units off the buy limit: it needs --school-buys")
    if args.pure and args.school_buys != "any":
        # The limit is a hand-written rule on what a seat buys.
        raise SystemExit("--pure trains with no hand-written play rule: no --school-buys")
    if args.school_boards is not None:
        if config.duos:
            raise SystemExit("--school-boards is Solo-only")
        first, last = board_school(args)[:2]
        if not 1 <= first <= last <= config.max_turns:
            raise SystemExit(
                f"--school-boards is the school lobby's last turn, or the range it is drawn from: 1..{config.max_turns} "
                "(--max-turns), the first no later than the last"
            )
        if not 0.0 < args.school_boards_share <= 1.0:
            raise SystemExit("--school-boards-share is a share of the training lobbies: above 0, 1 at most")
        if args.pure:
            # A school lobby is not the game: it ends early and is placed by another rule.
            raise SystemExit("--pure trains on the game as it is: no --school-boards")

    if args.overlap and args.explore_cards > 0:
        raise SystemExit(
            "--overlap plays the next games before the update: not with --explore-cards "
            "(it moves the bonus after each update, for the next play)"
        )
    if (args.late_from is None) != (args.early_net is None):
        raise SystemExit("the late school needs both: --late-from TURN and --early-net PATH")
    if args.late_from is not None:
        if not 2 <= args.late_from <= config.max_turns:
            raise SystemExit(f"--late-from is the learner's first turn: 2..{config.max_turns} (--max-turns)")
        if args.pure:
            # The early turns are another network's, and that network is not this run's.
            raise SystemExit("--pure learns the whole game from scratch: no --late-from")
        if args.explore_cards > 0:
            raise SystemExit("--explore-cards counts every turn's offers: not with --late-from")
    if args.engine_cores is None:
        options = (args.engine_turn, args.engine_share, args.engine_missing, args.engine_tier)
        if args.engine_keep or any(x is not None for x in options):
            raise SystemExit("the other --engine options (turn, share, missing, tier, keep) are for engine starts: they need --engine-cores")
    else:
        if config.duos:
            raise SystemExit("--engine-cores is Solo-only")
        if args.pure:
            # The cores are a search's, not the network's own play.
            raise SystemExit("--pure learns from its own play: no --engine-cores")
        engines = engine_starts_of(args)  # and a bad core file stops here, before the workers start
        if not 1 <= engines.first <= engines.last <= config.max_turns:
            raise SystemExit(
                f"--engine-turn is the turn of the cores, or the range it is drawn from: 1..{config.max_turns} "
                "(--max-turns), the first no later than the last"
            )
        if not 0.0 < engines.share <= 1.0:
            raise SystemExit("--engine-share is a chance: above 0, 1 at most")
        if not 0 <= engines.missing[0] <= engines.missing[1]:
            raise SystemExit("--engine-missing is a number of cards, or the range it is drawn from: 0 or more, the fewest first")
        if not 1 <= engines.tier[0] <= engines.tier[1] <= 6:
            raise SystemExit("--engine-tier is a Tavern Tier, or the range it is drawn from: 1..6, the lowest first")
    return config, learner_units, bots, mix


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    run = Path(args.run_dir)
    (run / "snapshots").mkdir(parents=True, exist_ok=True)
    device = pick_device(args.device)
    args.device = str(device)
    try:
        args.amp = pick_amp(args.amp, device)
    except ValueError as e:
        raise SystemExit(f"--amp: {e}") from None
    torch.manual_seed(args.seed)
    torch.set_num_threads(args.threads)
    rng = random.Random(args.seed)
    config, learner_units, bots, mix = settings(args)
    engines = engine_starts_of(args)

    start = 0
    if args.resume:
        model, ckpt = checkpoint.load(args.resume)
        start = int(ckpt["iteration"])
    elif args.init:
        model, _ = checkpoint.load(args.init)
    elif args.late_from is None:
        model = build_model(args, kind_prior=not args.no_kind_prior, units=config.units)
    # The network the update trains: the run's own, or the late one of the two.
    learner = model if args.late_from is None else None
    if args.late_from is not None:
        if args.resume:
            if not isinstance(model, phases.PhaseNets) or model.turn != args.late_from:
                raise SystemExit(f"--resume with --late-from {args.late_from}: the checkpoint is not that run's network")
        else:
            early, _ = checkpoint.load(args.early_net)
            # From another late school's network (an earlier turn handed over, say), its late half.
            late = early if not args.init else model.late if isinstance(model, phases.PhaseNets) else model
            model = phases.join(early, late, args.late_from)
        learner = model.late
        for param in model.early.parameters():
            param.requires_grad_(False)
    aux_n = len(aux_horizons(args)) + len(aux_own(args))
    have = learner.config.get("aux_heads", 0)
    if args.aux_coef > 0 and have == 0 and args.init and not args.resume and args.late_from is None:
        # The network gains the heads (an `--init` one): its other weights are kept.
        model = learner = checkpoint.with_aux_heads(model, aux_n)
        print(f"--init network has no aux heads: added {aux_n}", flush=True)
    elif args.aux_coef > 0 and have != aux_n:
        raise SystemExit(
            f"--aux-coef with --aux-horizons {args.aux_horizons} and --aux-own {args.aux_own!r} needs {aux_n} aux "
            f"heads, but the {'--resume' if args.resume else '--init'} checkpoint has {have}. A network with "
            "heads keeps them: use the same horizons (only an --init network with none gains them)."
        )
    if args.value_lam < 1.0 and learner.config.get("value_places", 0) == 0:
        raise SystemExit("--value-lam below 1 needs a placement critic: the network's critic is a scalar")
    if learner.config.get("value_places", 0) > 0 and (args.gamma != 1.0 or args.shaping != 0.0 or args.health_shaping != 0.0):
        raise SystemExit(
            "a placement critic needs --gamma 1 and no shaping (--shaping 0 --health-shaping 0): the "
            "expectation of the placement reward is the return only then. Use --value-head scalar "
            "otherwise."
        )
    explorer = None
    if args.explore_cards > 0:
        if not isinstance(model, EntityTransformer):
            raise SystemExit("--explore-cards needs a transformer: the bonus is read from each action's card slot")
        try:
            explorer = explore.CardExplorer(args.explore_cards, min_tier=args.explore_tier, keep=args.explore_keep)
        except ValueError as e:
            raise SystemExit(f"--explore-cards: {e}") from None
        model = learner = explore.with_card_bonus(model)
    model.to(device).eval()
    if explorer is not None:
        optimizer = torch.optim.Adam(explore.param_groups(model, args.lr, args.explore_lr), eps=1e-5)
    else:
        optimizer = torch.optim.Adam(learner.parameters(), lr=args.lr, eps=1e-5)
    # Each parameter group's rate, for --anneal-lr (read before a resumed optimizer's own).
    rates = [g["lr"] for g in optimizer.param_groups]
    if args.resume and "optimizer_state" in ckpt:
        optimizer.load_state_dict(ckpt["optimizer_state"])
    (run / "args.json").write_text(json.dumps(vars(args), indent=2))
    pool = sorted(str(p) for p in (run / "snapshots").glob("iter_*.pt"))

    n_params = sum(p.numel() for p in learner.parameters())
    print(
        f"[{'Duos' if config.duos else 'Solo'}] {config.players} players, learner in {learner_units}/"
        f"{config.units} units{' (pure self-play: every unit until the first snapshot)' if args.pure else ''}, "
        f"{args.games} games/iter, {n_params / 1e6:.2f}M params, device {device}"
        + (f", learning from turn {args.late_from} ({args.early_net} plays to turn {args.late_from - 1})" if args.late_from else "")
        + (
            f", engine starts ({len(engines.cores)} cores, {engines.share:.0%} of learner units, turn "
            + (f"{engines.first})" if engines.first == engines.last else f"{engines.first}-{engines.last})")
            if engines
            else ""
        )
        + (
            f", search {args.search_share:.0%} of decisions (top {args.search_m}, {args.search_sims} sims, coef {args.search_coef})"
            if args.search_share > 0
            else ""
        ),
        flush=True,
    )
    player = Player(args.workers)
    log = open(run / "log.jsonl", "a", encoding="utf-8")
    # What the HeuristicBots do, to read the learner's behavior against.
    reference = player.play(
        config,
        [GameSpec(seed=7_000_000 + g, controllers=["heuristic"] * config.units) for g in range(16)],
        {},
        play_options(args),
        record=("heuristic",),
    )
    print("  HeuristicBot behavior (reference):\n" + format_behavior(
        behavior_stats([t for r in reference for t in r.trajectories])), flush=True)
    t_start = time.time()
    lost_plays = 0
    last_it = start + args.iterations

    def lobby(it: int, attempt: int, opponents: list[str]) -> tuple[list[GameSpec], dict[str, Any]]:
        """Iteration `it`'s lobbies (the same ones for the same seed) and where each controller's weights come from."""
        source = (dict(model.config), cpu_state_dict(model))
        specs = make_specs(
            config,
            args.games,
            learner_units,
            opponents,
            bots,
            args.p_bot,
            rng,
            # A play lost to a crash is played again on other seeds.
            seed=args.seed * 10_000_019 + it * 1000 + 500 * attempt,
            force_share=args.force_share if args.force_curve is not None else 1.0,
            type_mix=mix,
            buys_share=args.school_buys_share,
            board_school=board_school(args),
            engines=engines,
        )
        sources: dict[str, Any] = {LEARNER: source}
        used = {c for spec in specs for c in spec.controllers}
        sources.update({p: p for p in opponents if p in used})
        return specs, sources

    executor = ThreadPoolExecutor(max_workers=1) if args.overlap else None

    def play_job(specs: list[GameSpec], sources: dict[str, Any], it: int) -> tuple[list[Any], float]:
        t = time.time()
        results = player.play(config, specs, sources, play_options(args, aux=True), seed=it)
        return results, time.time() - t

    def submit(it: int, attempt: int) -> tuple[Future, list[GameSpec]]:
        """Draws iteration `it`'s opponents and lobbies and starts its games on the weights as they are now.
        Only ever called with no play pending and no update running."""
        # The opponents are drawn from the pool as it is now: when this is the next iteration's, before this
        # iteration's snapshot joins it (a lag of one snapshot, accepted).
        opponents = opponent_set(pool, args.pool_recent, args.pool_history, rng)
        specs, sources = lobby(it, attempt, opponents)
        assert executor is not None
        return executor.submit(play_job, specs, sources, it), specs

    pending: Future | None = None
    pending_specs: list[GameSpec] = []
    specs: list[GameSpec] = []
    try:
        if args.overlap and args.iterations > 0:
            pending, pending_specs = submit(start + 1, 0)
        for it in range(start + 1, last_it + 1):
            t0 = time.time()
            if args.anneal_lr:
                frac = anneal_frac(args, it, start, t_start)
                for g, rate in zip(optimizer.param_groups, rates):
                    g["lr"] = rate * frac
            attempt = 0
            if args.overlap:
                while True:
                    try:
                        assert pending is not None
                        results, t_play = pending.result()
                        break
                    except LostPlay as e:
                        lost_plays = lose_play(lost_plays, args.max_lost_plays, f"iteration {it}", e)
                        attempt += 1
                        pending, pending_specs = submit(it, attempt)
                pending, specs = None, pending_specs
                wait_s = time.time() - t0
                t_upd = time.time()
                # The next games play while this iteration's update runs, unless a check comes first.
                if it < last_it and it % args.eval_every != 0:
                    pending, pending_specs = submit(it + 1, 0)
            else:
                opponents = opponent_set(pool, args.pool_recent, args.pool_history, rng)
                while True:
                    specs, sources = lobby(it, attempt, opponents)
                    try:
                        results = player.play(config, specs, sources, play_options(args, aux=True), seed=it)
                        break
                    except LostPlay as e:
                        lost_plays = lose_play(lost_plays, args.max_lost_plays, f"iteration {it}", e)
                        attempt += 1
                t_play = time.time() - t0
            trajs = [t for r in results for t in r.trajectories]
            # In the late school only the learner's own turns are its to learn from.
            place_targets = None
            if args.value_lam < 1.0:
                # The network's reading of each seat's later turns, before the update (it ends in eval mode).
                probs, _ = place_predictions(learner, trajs, device)
                place_targets = [
                    value_targets(probs[i], t["turn_end"], int(t["place"]), args.value_lam) for i, t in enumerate(trajs)
                ]
            batch = build_batch(
                trajs,
                args.gamma,
                args.lam,
                args.lam_per,
                first_turn=args.late_from,
                place_targets=place_targets,
                own_horizons=aux_own(args),
                last_turn=config.max_turns,
            )
            metrics = ppo_update(
                learner,
                optimizer,
                batch,
                epochs=args.epochs,
                minibatch_size=args.minibatch,
                clip_eps=args.clip,
                vf_coef=args.vf_coef,
                ent_coef=args.ent_coef,
                target_kl=args.target_kl,
                aux_coef=args.aux_coef,
                search_coef=args.search_coef if args.search_share > 0 else 0.0,
                amp=args.amp,
                micro_batch=args.micro_batch,
            )
            empty_cache(device)
            places = [r.placements[u] for r in results for u in range(config.units) if r.controllers[u] == LEARNER]
            row: dict[str, Any] = {
                "iter": it,
                "steps": int(batch["actions"].shape[0]),
                "learner_place": float(np.mean(places)),
                "turns": float(np.mean([r.turns for r in results])),
                "play_s": round(t_play, 1),
                "update_s": round(time.time() - (t_upd if args.overlap else t0 + t_play), 1),
                **{k: round(v, 4) for k, v in metrics.items()},
            }
            if args.overlap:
                row["wait_s"] = round(wait_s, 1)
            if "searched" in batch:
                share = float(batch["searched"].float().mean())
                if share > 0:
                    row["searched"] = round(share, 4)
            if mix:
                row["school_games"] = sum(spec.tribes is not None for spec in specs)
            if engines is not None:
                row.update(engine_starts.log_row(specs, results, engines.first))
            if args.school_boards is not None:
                # The school's own reading: the learner's boards as its lobbies end. Under a cap above 1
                # a seat can be knocked out before the last turn: its board is not one of them.
                final = [
                    r.final_stats[u]
                    for r in results
                    for u in range(config.units)
                    if r.final_stats and r.controllers[u] == LEARNER
                ]
                alive = [x for x in final if x is not None]
                row["board_games"] = sum(bool(r.final_stats) for r in results)
                row["board_stats"] = float(np.median(alive)) if alive else None
                row["board_alive"] = len(alive) / len(final) if final else None
                real = [
                    r.placements[u]
                    for r in results
                    for u in range(config.units)
                    if not r.final_stats and r.controllers[u] == LEARNER
                ]
                row["real_place"] = float(np.mean(real)) if real else None
            if explorer is not None:
                # The update above differentiated the policy that played, bonus included. The bonus
                # moves now, for the next iteration's play.
                row["explore"] = explorer.update(model, trajs, (it - start) / args.iterations)
            if it % args.snapshot_every == 0:
                snap = run / "snapshots" / f"iter_{it:05d}.pt"
                checkpoint.save(snap, model, iteration=it, args=vars(args))
                pool = pool + [str(snap)]
            out_of_time = args.time_limit is not None and time.time() - t_start >= args.time_limit * 3600
            if out_of_time and pending is not None:
                # Games for an iteration that will not be trained on: let them end and drop them, so that
                # no games run during the check.
                try:
                    pending.result()
                except Exception:
                    pass
                pending = None
            last = it == last_it or out_of_time
            if it % args.eval_every == 0 or last:
                # A run with a bonus ends as the network without it (the learned bias stays); until
                # then `latest.pt` keeps the bonus, for --resume. The checks rate the network without it.
                if explorer is not None:
                    rated = explore.settled_source(model)
                    (run / "explore.json").write_text(json.dumps({"iteration": it, "cards": explorer.report(model)}, indent=1))
                    checkpoint.save(
                        run / "latest.pt", explore.settled(model) if last else model, optimizer, iteration=it, args=vars(args)
                    )
                else:
                    rated = (dict(model.config), cpu_state_dict(model))
                    checkpoint.save(run / "latest.pt", model, optimizer, iteration=it, args=vars(args))
                replays = str(run / "replays" / f"iter_{it:05d}") if args.replays else None
                if args.eval_ladder == "heuristic":
                    res = evaluate(
                        rated,
                        ["heuristic"],
                        config,
                        games=args.eval_games or 96,
                        agent_units=1,
                        seed=999_000,
                        player=player,
                        options=play_options(args),
                        replay_dir=replays,
                    )
                    row["eval_vs_heuristic"] = res
                    print("  " + format_result(f"eval iter {it}", res), flush=True)
                else:
                    try:
                        res = ladder.rate(
                            rated,
                            ladder=args.eval_ladder,
                            games=args.eval_games,
                            config=config,
                            player=player,
                            options=play_options(args),
                            probe=None if args.no_eval_probe else ProbeSpec(),
                            yardstick=None if args.no_eval_yardstick else YardstickSpec(),
                            replay_dir=replays,
                        )
                    except BaseException as e:
                        # A crash in the check's lobbies, or an engine panic in the yardstick's fights
                        # (not an `Exception`). The check is skipped: its seeds would crash again.
                        if not isinstance(e, LostPlay) and type(e).__name__ != "PanicException":
                            raise
                        lost_plays = lose_play(lost_plays, args.max_lost_plays, f"the check of iteration {it}", e)
                        res = None
                if args.eval_ladder != "heuristic" and res is not None:
                    (run / "evals").mkdir(exist_ok=True)
                    (run / "evals" / f"iter_{it:05d}.json").write_text(json.dumps(res))
                    row["eval"] = {
                        "ladder": res["meta"]["ladder"],
                        "games": res["meta"]["games"],
                        "agent": res["agent"],
                        "tier": {t: e["tier"] for t, e in res["by_turn"]["agent"].items()},
                        "probe": {t: e["probe"] for t, e in res["by_turn"]["agent"].items() if "probe" in e},
                        "stats": {t: e["stats"] for t, e in res["by_turn"]["agent"].items()},
                        "high": {t: e["high"] for t, e in res["by_turn"]["agent"].items()},
                        "human": ladder.human_summary(res),
                        "final_types": res["behavior"]["agent"]["final_types"],
                    }
                    print("  " + ladder.format_summary(res), flush=True)
                row["behavior"] = behavior_stats(trajs)
                print(format_behavior(row["behavior"]), flush=True)
            print(
                f"iter {it:5d} | place {row['learner_place']:.2f} | steps {row['steps']:6d} | "
                f"turns {row['turns']:.1f} | pi {row['policy_loss']:+.3f} v {row['value_loss']:.3f} "
                f"ent {row['entropy']:.2f} kl {row['kl']:.3f} ev {row['explained_var']:.2f} | "
                + (f"aux {row['aux_loss']:.3f} | " if args.aux_coef > 0 else "")
                + (
                    f"searched {row['searched']:.0%} | search kl {row['search_kl']:.3f} agree {row['search_agree']:.2f} | "
                    f"search {row['search_loss']:.3f} | "
                    if "searched" in row
                    else ""
                )
                + (
                    f"boards {row['board_stats']:.0f} in {row['board_games']} school lobbies"
                    + (f" ({row['board_alive']:.0%} alive)" if row["board_alive"] < 1.0 else "")
                    + " | "
                    if row.get("board_stats") is not None
                    else ""
                )
                + (
                    f"explore {row['explore']['cards']} cards, bonus {row['explore']['bonus_mean']:.1f}, "
                    f"{row['explore']['buys']:.2f} buys a seat, bias {row['explore']['bias_min']:+.1f} to "
                    f"{row['explore']['bias_max']:+.1f}, {row['explore']['favored']} favored | "
                    if explorer is not None
                    else ""
                )
                + (
                    f"play {row['play_s']}s wait {row['wait_s']}s upd {row['update_s']}s"
                    if args.overlap
                    else f"play {row['play_s']}s upd {row['update_s']}s"
                )
                + f" | {time.time() - t_start:.0f}s",
                flush=True,
            )
            if args.overlap:
                row["iter_s"] = round(time.time() - t0, 1)
            log.write(json.dumps(row) + "\n")
            log.flush()
            if out_of_time:
                print(f"time limit of {args.time_limit} hours reached after iteration {it}", flush=True)
                break
            if args.overlap and it < last_it and pending is None:
                # After a check: no games ran during it.
                pending, pending_specs = submit(it + 1, 0)
    finally:
        if executor is not None:
            executor.shutdown(wait=True, cancel_futures=True)
        log.close()
        player.close()


if __name__ == "__main__":
    main()
