"""Train a policy with the search in the loop: the search plays and improves the policy it is made of.

    python -m seaglass_rl.train_search --run-dir runs/loop/a --init runs/school/l2/latest.pt
    python -m seaglass_rl.train_search --run-dir runs/loop/a --resume runs/loop/a/latest.pt

It takes `train_lobby`'s flags for the game, the league, the checks and the network, so a run is a PPO
run's command with the module changed and the loop's flags added. The game is the same: the learner in
half the seats (`--learner-units`), the league (the latest snapshots, some older ones, a share of rule
bots) in the rest, the same lobby mix and schools. League seats never search. The PPO-only flags
(`--epochs`, `--clip`, `--ent-coef`, `--target-kl`, `--lam`, `--lam-per`, `--gamma`) are read and ignored.

Each iteration:
1. **Play** `--games` lobbies. At each shopping decision of the learner, the search of `search.py`
   runs with chance `--search-share` (with Gumbel noise at the root, and no lines: a root action is
   scored by the placement critic's value of the state after it), and its pick is played. At the other
   decisions the policy is sampled as in `train_lobby`.
2. **Window**: the learner's decisions of the last `--window` iterations are kept, packed. A searched
   decision keeps the search's improved policy. The targets are these:
   - Policy: cross-entropy to the search's improved policy, on the searched decisions.
   - Value: the placement critic's cross-entropy to a mix of the final place and the network's own
     later predictions. A decision of turn t has the target `(1 - L) * p(t+1) + L * target(t+1)`, where
     `p(t+1)` is the mean place distribution the network gives the seat's decisions of the next turn,
     and the last turn's target is the final place. `L` is `--value-lam`; 1 is the final place alone,
     the PPO critic's target. The predictions are made once, by the network as it stands when the games
     enter the window.
   - Anchor: the search never takes the hero pick or the end-of-turn step (freeze or not), so those
     decisions have no search target and the policy's outputs there would drift as the trunk moves. On
     them the loss adds `--anchor-coef` times the negative log-probability of the action that was played,
     which holds the policy there to the one that played. Those choices do not improve in the loop.
3. **Update**: `--reuse` times the new decisions, in minibatch steps drawn from the whole window, Adam on
   `policy + vf_coef * value + anchor_coef * anchor`, once the window holds `--warmup` iterations. No PPO
   term and no entropy bonus: Gumbel noise at the root is the exploration.
4. **Pipeline**: the next iteration's games are started before the update, so the workers play while
   the update runs. The games are one update behind the weights, which these targets allow and PPO would
   not. An iteration with a check (`--eval-every`, the last one) is played out first: no games run
   during a check.
5. **Every `--eval-every` iterations**: the check of `train_lobby` (`--eval-ladder`), with no search at
   play, and `latest.pt` is saved.

`--teacher CKPT --teach K` has a larger new network learn from the last network's games before it plays
its own: in iterations 1 to K (absolute numbers, so a `--resume` goes on teaching) the learner's seats are
played by the teacher, with the search as usual, and the network being trained learns from those games.
On a taught iteration the decisions the search did not take but that had a choice are all anchor rows (the
network imitates the teacher's sampled action), the value targets are built from the teacher's place
predictions, and `search_kl` and `search_agree` are still the network's own. No snapshot is written or added
to the league while teaching, the log row has `"teaching": true` and the printed line says `teaching`. The
teacher never trains and is never saved.

`--gate-every K` puts a gate on the loop. The games are played by a *generator*, the best network so far
(the starting network at first), and not by the network being trained: its seats and their search use the
generator's weights, and the network trains on those games as usual (`search_kl` and `search_agree` are then
the distance from the generator's search to the network). Every K iterations the network races the generator
in `--gate-games` plain lobbies, 4 seats each and no search, as `ladder versus`; it becomes the generator only
when its average place is at most `4.5 - --gate-margin`. A network that drifts is never promoted, and its data
do not come from itself. The league is then made of generators only: the starting snapshot
(`snapshots/iter_00000.pt`) and each promoted network (`gates/gen_XXXXX.pt`); the snapshots written every
`--snapshot-every` iterations are kept for later races but are not in the league. No games run during a gate,
as during a check. The generator is saved as `generator.pt` and a `--resume` goes on with it. A gate lost to a
crash does not promote. Each row logs `generator` (its iteration, 0 for the starting network) and, on a gate
iteration, `gate` (`place`, `pm` its 2 sigma, `promoted`, `generator` after the gate) and `gate_s`. It does
not combine with `--teach`.

`--explore-quota Q` keeps a high-Tier minion among the search's candidates until it is bought at a small
rate. Over the last `--window` iterations' games, a minion of Tavern Tier `--explore-tier` or higher is
under its quota when it was bought fewer than `max(1, Q * offers)` times. The next games are played with
these minions as `SearchSpec.keep_cards`: wherever one can be bought the decision is searched and the
Buy is rated with the policy's first choice, so the critic decides. The counts start empty at a
`--resume`. Taught iterations keep none. Each row logs `explore`: `kept` (minions under quota for these
games), `offers` (decisions at which a kept minion could be bought) and `buys` (those at which one was);
each check writes `explore.json` in the run directory, one entry per eligible minion.

Each iteration logs the share of decisions searched, how far the search's policy is from the network's
(`search_kl`, and `search_agree`, how often they agree on the first choice), the losses and the time of
each part. The run directory is `train_lobby`'s: `args.json`, `log.jsonl`, `latest.pt`,
`snapshots/iter_XXXXX.pt` and `evals/iter_XXXXX.json`.

Refused: `--duos` (the search is Solo-only), `--late-from`, `--explore-cards`, `--aux-coef`, shaping, and a
network (or teacher) whose critic is not a placement critic (the search scores with it, and the value
target is a place distribution).
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import random
import time
from collections import deque
from concurrent.futures import Future, ThreadPoolExecutor
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F

from . import checkpoint, explore, ladder, packing, train_lobby
from .actions import ACTION_SPACE_SIZE
from .behavior import behavior_stats, format_behavior
from .device import cpu_state_dict, empty_cache, pick_device
from .evaluate import evaluate, format_result
from .features import PHASE_OFFSET
from .play import LEARNER, GameSpec, LostPlay, Player, PlayOptions
from .ppo import place_predictions, value_targets
from .probe import ProbeSpec
from .search import SearchSpec
from .yardstick import YardstickSpec

_PACKED = ("player_vec", "slot_card_ids", "mask_bits", "actions")


def build_parser() -> argparse.ArgumentParser:
    """`train_lobby`'s flags and the loop's."""
    p = train_lobby.build_parser()
    p.description = __doc__
    # `--search-share`, `--search-m`, `--search-sims` and `--search-c-scale` are `train_lobby`'s flags; the
    # loop searches a quarter of the decisions by default. (`--search-coef` is PPO's and unused here.)
    p.set_defaults(search_share=0.25)
    p.add_argument("--window", type=int, default=16, help="iterations of games kept")
    p.add_argument("--reuse", type=float, default=3.0, help="rows drawn for the update per new row")
    p.add_argument("--warmup", type=int, default=4, help="iterations in the window before the first update")
    # `--value-lam` is `train_lobby`'s flag; the loop's default is below 1.
    p.set_defaults(value_lam=0.9)
    p.add_argument("--policy-coef", type=float, default=1.0, help="weight of the policy loss")
    p.add_argument(
        "--anchor-coef",
        type=float,
        default=1.0,
        help="weight of the anchor: on the decisions the search never takes (the hero pick, the end-of-turn "
        "step), the negative log-probability of the action that was played, which holds the policy there to "
        "the one that played. 0: off",
    )
    p.add_argument("--teacher", default=None, help="checkpoint of the network that plays the learner's seats while teaching")
    p.add_argument(
        "--teach", type=int, default=0, help="iterations (numbered from 1, so a --resume goes on) played by --teacher, which the network learns from"
    )
    p.add_argument(
        "--explore-quota",
        type=float,
        default=0.0,
        help="a minion of --explore-tier or higher is a search candidate until it was bought at this share of its "
        "offers (at least once) over the last --window iterations. 0: off. The counts start empty at a --resume",
    )
    p.add_argument(
        "--gate-every",
        type=int,
        default=0,
        help="every this many iterations the network races the generator, the network that plays the learner's seats, "
        "and becomes the generator if it wins by --gate-margin. 0: no gate, the latest network plays",
    )
    p.add_argument("--gate-games", type=int, default=800, help="lobbies in a gate race (4 seats each, no search)")
    p.add_argument(
        "--gate-margin",
        type=float,
        default=0.025,
        help="the network becomes the generator when its average place in the race is at most 4.5 minus this",
    )
    return p


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    return build_parser().parse_args(argv)


def refuse(args: argparse.Namespace) -> None:
    """Stop with a sentence on a flag the loop does not take, or a value out of range."""
    if args.duos:
        raise SystemExit("--duos: the search is Solo-only")
    if args.late_from is not None:
        raise SystemExit("--late-from: the loop trains one network; it has no late school")
    if args.engine_cores is not None:
        raise SystemExit("--engine-cores: engine starts are train_lobby's; the loop has none")
    if args.explore_cards > 0:
        raise SystemExit("--explore-cards: the exploration bonus is PPO's; the loop's exploration is Gumbel noise at the root")
    if args.aux_coef > 0:
        raise SystemExit("--aux-coef: the loop has no auxiliary loss")
    if args.amp != "off":
        raise SystemExit("--amp: the loop's update has no mixed precision yet (train_lobby's PPO update has)")
    if args.micro_batch is not None:
        raise SystemExit("--micro-batch: the loop's update has no micro-batches yet (train_lobby's PPO update has)")
    if args.shaping != 0.0 or args.health_shaping != 0.0:
        raise SystemExit("--shaping and --health-shaping: the loop's value target is the final place, with no shaping")
    if not 0.0 < args.search_share <= 1.0:
        raise SystemExit("--search-share is a chance above 0, at most 1")
    if args.window < 1:
        raise SystemExit("--window is a number of iterations: at least 1")
    if args.reuse <= 0:
        raise SystemExit("--reuse is rows drawn per new row: above 0")
    if args.warmup < 1:
        raise SystemExit("--warmup is a number of iterations: at least 1")
    if not 0.0 <= args.value_lam <= 1.0:
        raise SystemExit("--value-lam is a weight: 0..1")
    if args.anchor_coef < 0:
        raise SystemExit("--anchor-coef is a weight: 0 or more")
    if args.teach < 0:
        raise SystemExit("--teach is a number of iterations: 0 or more")
    if args.teach > 0 and not args.teacher:
        raise SystemExit("--teach needs --teacher, the checkpoint of the network that plays")
    if not 0.0 <= args.explore_quota <= 1.0:
        raise SystemExit("--explore-quota is a share of offers: 0..1")
    if args.gate_every < 0:
        raise SystemExit("--gate-every is a number of iterations: 0 or more")
    if args.gate_every > 0 and args.gate_games < 1:
        raise SystemExit("--gate-games is a number of lobbies: at least 1")
    if args.gate_margin < 0:
        raise SystemExit("--gate-margin is a number of places: 0 or more")
    if args.gate_every > 0 and args.teach > 0:
        raise SystemExit("--gate-every and --teach do not combine: the teacher plays the learner's seats while teaching")


# -- Targets --------------------------------------------------------------------------------------


def anchor_rows(t: dict[str, np.ndarray]) -> np.ndarray:
    """Which decisions of a packed trajectory the search never takes, though the policy has a choice
    there (two legal actions or more): the hero phase (turn 0) and the end-of-turn step. They have no
    search target, so the update holds the policy at them to the action that was played."""
    pv = t["player_vec"]
    choice = np.unpackbits(t["mask_bits"], axis=1).sum(axis=1) >= 2
    return ((pv[:, 0] == 0) | (pv[:, PHASE_OFFSET] > 0.5)) & choice


def make_chunk(
    trajectories: list[dict[str, np.ndarray]], place_probs: list[np.ndarray], lam: float, imitate: bool = False
) -> dict[str, np.ndarray]:
    """One iteration's learner decisions, packed, with their value targets (`value_targets`) and the
    search's policy of the searched ones: `policy` holds those rows only, and `policy_row` maps a
    decision to its row in it (-1: not searched). `anchor` marks the decisions the search never takes
    (`anchor_rows`). With `imitate` (a taught iteration), `anchor` is every decision with a choice that
    was not searched, so the network also imitates the action the teacher sampled there."""
    parts: list[dict[str, np.ndarray]] = []
    packed: list[packing.Packed] = []
    policy: list[np.ndarray] = []
    taken = 0
    for t, probs in zip(trajectories, place_probs):
        n = len(t["actions"])
        if n == 0:
            continue
        part = {k: t[k] for k in _PACKED}
        part["value_target"] = value_targets(probs, t["turn_end"], int(t["place"]), lam).astype(np.float16)
        sp = t.get("search_policy")
        searched = np.zeros(n, dtype=np.bool_) if sp is None else sp.astype(np.float32).sum(axis=1) > 0.5
        rows = np.full(n, -1, dtype=np.int32)
        rows[searched] = taken + np.arange(int(searched.sum()), dtype=np.int32)
        taken += int(searched.sum())
        if sp is not None:
            policy.append(sp[searched].astype(np.float16))
        part["searched"], part["policy_row"] = searched, rows
        if imitate:
            part["anchor"] = (np.unpackbits(t["mask_bits"], axis=1).sum(axis=1) >= 2) & ~searched
        else:
            part["anchor"] = anchor_rows(t) & ~searched
        parts.append(part)
        packed.append((t["num_ptr"], t["num_idx"], t["num_val"]))
    if not parts:
        k = place_probs[0].shape[1] if place_probs else 0
        return {
            "player_vec": np.zeros((0, 0), np.float32),
            "slot_card_ids": np.zeros((0, 0), np.uint16),
            "mask_bits": np.zeros((0, packing.MASK_BYTES), np.uint8),
            "actions": np.zeros(0, np.int64),
            "num_ptr": np.zeros(1, np.int64),
            "num_idx": np.zeros(0, np.uint16),
            "num_val": np.zeros(0, np.float16),
            "value_target": np.zeros((0, k), np.float16),
            "searched": np.zeros(0, np.bool_),
            "anchor": np.zeros(0, np.bool_),
            "policy": np.zeros((0, ACTION_SPACE_SIZE), np.float16),
            "policy_row": np.zeros(0, np.int32),
        }
    out = {k: np.concatenate([p[k] for p in parts]) for k in parts[0]}
    out["num_ptr"], out["num_idx"], out["num_val"] = packing.concat_packed(packed)
    out["policy"] = np.concatenate(policy) if policy else np.zeros((0, ACTION_SPACE_SIZE), np.float16)
    return out


class Quota:
    """Which high-Tier minions the search should keep among its candidates (`--explore-quota`): the
    eligible ones (Tavern Tier `min_tier` or higher) bought fewer than `max(1, quota * offers)` times in
    the last `window` iterations' games."""

    def __init__(self, quota: float, min_tier: int, window: int) -> None:
        self.quota = quota
        self.eligible = explore.eligible(min_tier)
        self.counts: deque[tuple[np.ndarray, np.ndarray]] = deque(maxlen=window)

    def add(self, trajectories: list[dict[str, np.ndarray]]) -> None:
        """Count one iteration's games (`explore.shop_counts`); the oldest iteration beyond the window goes."""
        self.counts.append(explore.shop_counts(trajectories))

    def sums(self) -> tuple[np.ndarray, np.ndarray]:
        offers = sum((o for o, _ in self.counts), np.zeros(self.eligible.shape))
        buys = sum((b for _, b in self.counts), np.zeros(self.eligible.shape))
        return offers, buys

    def under(self) -> np.ndarray:
        """The card indices under their quota, ascending."""
        offers, buys = self.sums()
        return np.flatnonzero(self.eligible & (buys < np.maximum(1.0, self.quota * offers)))

    def report(self) -> list[dict[str, Any]]:
        """One entry per eligible card, by name: its counts over the window and whether it is under quota."""
        offers, buys = self.sums()
        under = set(self.under().tolist())
        names = explore.card_names()
        rows = [
            {"card": int(i), "name": names[int(i)][0], "tier": names[int(i)][1], "offers": int(offers[i]),
             "buys": int(buys[i]), "under": int(i) in under}
            for i in np.flatnonzero(self.eligible)
        ]  # fmt: skip
        return sorted(rows, key=lambda r: r["name"])


def kept_counts(trajectories: list[dict[str, np.ndarray]], keep: np.ndarray) -> tuple[int, int]:
    """`(offers, buys)` of the cards in `keep`: the decisions at which one could be bought (`kept_buys`
    is not empty) and those at which one was bought."""
    flag = np.zeros(explore.VOCAB_SIZE, dtype=np.bool_)
    flag[keep] = True
    offers = buys = 0
    for tr in trajectories:
        n = len(tr["actions"])
        if n == 0:
            continue
        if "mask_bits" in tr:
            mask = packing.unpack_mask(tr["mask_bits"], np.arange(n))
        else:
            mask = np.asarray(tr["action_mask"], dtype=np.bool_)
        ids = np.asarray(tr["slot_card_ids"]).astype(np.int64)
        actions = np.asarray(tr["actions"])
        can = np.zeros(n, dtype=np.bool_)
        bought = np.zeros(n, dtype=np.bool_)
        for s, a in enumerate(explore.BUY):
            kept = flag[ids[:, explore.SHOP_OFFSET + s]]
            can |= mask[:, a] & kept
            bought |= (actions == a) & kept
        offers += int(can.sum())
        buys += int(bought.sum())
    return offers, buys


class Window:
    """The chunks (`make_chunk`) of the last `size` iterations."""

    def __init__(self, size: int) -> None:
        self.size = size
        self.chunks: list[dict[str, np.ndarray]] = []

    def add(self, chunk: dict[str, np.ndarray]) -> None:
        self.chunks.append(chunk)
        del self.chunks[: max(0, len(self.chunks) - self.size)]

    def __len__(self) -> int:
        return len(self.chunks)

    @property
    def rows(self) -> int:
        return sum(len(c["actions"]) for c in self.chunks)

    def sample(self, n: int, rng: np.random.Generator) -> dict[str, torch.Tensor]:
        """`n` rows drawn uniformly from all the rows of the window, with replacement, dense and on the
        CPU. The rows are grouped by chunk, so their order is not the draw's."""
        sizes = np.array([len(c["actions"]) for c in self.chunks], dtype=np.int64)
        if sizes.sum() == 0:
            raise ValueError("the window has no rows to sample")
        ends = np.cumsum(sizes)
        drawn = np.sort(rng.integers(0, int(ends[-1]), size=n))
        owner = np.searchsorted(ends, drawn, side="right")
        parts: list[dict[str, np.ndarray]] = []
        for k in np.unique(owner):
            c = self.chunks[int(k)]
            rows = drawn[owner == k] - (int(ends[k] - sizes[k]))
            searched = c["searched"][rows]
            target = np.zeros((len(rows), ACTION_SPACE_SIZE), dtype=np.float32)
            target[searched] = c["policy"][c["policy_row"][rows[searched]]].astype(np.float32)
            parts.append(
                {
                    "player_vec": c["player_vec"][rows],
                    "card_ids": c["slot_card_ids"][rows].astype(np.int64),
                    "num_feats": packing.unpack_rows(c["num_ptr"], c["num_idx"], c["num_val"], rows),
                    "mask": packing.unpack_mask(c["mask_bits"], rows),
                    "value_target": c["value_target"][rows].astype(np.float32),
                    "searched": searched,
                    "target": target,
                    "actions": c["actions"][rows],
                    "anchor": c["anchor"][rows],
                }
            )
        return {k: torch.from_numpy(np.concatenate([p[k] for p in parts])) for k in parts[0]}


def update(
    model: torch.nn.Module,
    optimizer: torch.optim.Optimizer,
    window: Window,
    steps: int,
    minibatch: int,
    vf_coef: float,
    policy_coef: float,
    rng: np.random.Generator,
    max_grad_norm: float = 0.5,
    anchor_coef: float = 0.0,
) -> dict[str, float]:
    """`steps` minibatch steps on rows drawn from `window`: cross-entropy to the search's policy on the
    searched rows, and the placement critic's cross-entropy to the value targets on the rows that have
    one. With `anchor_coef`, that times the mean negative log-probability of the action played on the
    anchor rows (`anchor_rows`): the action was sampled from the policy that played, so in expectation
    the term's gradient is that of the KL from that policy to the network's, and it is zero while the
    network has not moved there. Returns the means of `policy_loss`, `value_loss`, `anchor_loss`,
    `entropy` and `kl` (the policy loss less the targets' own entropy: KL from the search's policy to
    the network's)."""
    device = next(model.parameters()).device
    stats: dict[str, list[float]] = {"policy_loss": [], "value_loss": [], "anchor_loss": [], "entropy": [], "kl": []}
    model.train()
    try:
        for _ in range(steps):
            b = {k: v.to(device) for k, v in window.sample(minibatch, rng).items()}
            logits, _, value_logits = model(
                b["player_vec"], b["card_ids"], b["num_feats"], b["mask"], return_value_logits=True
            )
            logp = F.log_softmax(logits, dim=-1)
            s = b["searched"]
            if bool(s.any()):
                target = b["target"][s]
                zero = torch.zeros_like(target)
                policy = -torch.where(target > 0, target * logp[s], zero).sum(-1).mean()
                own = -torch.where(target > 0, target * target.clamp_min(1e-30).log(), zero).sum(-1).mean()
            else:
                policy, own = logits.sum() * 0.0, torch.zeros((), device=device)
            vt = b["value_target"]
            has = vt.sum(-1) > 0.5
            if bool(has.any()):
                value = -(vt[has] * F.log_softmax(value_logits, dim=-1)[has]).sum(-1).mean()
            else:
                value = value_logits.sum() * 0.0
            held = b["anchor"]
            if anchor_coef > 0 and bool(held.any()):
                anchor = -logp[held].gather(1, b["actions"][held].unsqueeze(-1)).mean()
            else:
                anchor = logits.sum() * 0.0
            loss = policy_coef * policy + vf_coef * value + anchor_coef * anchor
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_grad_norm)
            optimizer.step()
            with torch.no_grad():
                entropy = -(logp.exp() * logp.clamp(min=-20.0)).sum(-1).mean()
            stats["policy_loss"].append(policy.item())
            stats["value_loss"].append(value.item())
            stats["anchor_loss"].append(anchor.item())
            stats["entropy"].append(entropy.item())
            stats["kl"].append(policy.item() - own.item())
    finally:
        model.eval()
    return {k: float(np.mean(v)) if v else 0.0 for k, v in stats.items()}


# -- The run --------------------------------------------------------------------------------------


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    config, learner_units, bots, mix = train_lobby.settings(args)
    refuse(args)
    run = Path(args.run_dir)
    (run / "snapshots").mkdir(parents=True, exist_ok=True)
    device = pick_device(args.device)
    args.device = str(device)
    torch.manual_seed(args.seed)
    torch.set_num_threads(args.threads)
    rng = random.Random(args.seed)
    np_rng = np.random.default_rng(args.seed)

    start = 0
    ckpt: dict[str, Any] = {}
    if args.resume:
        model, ckpt = checkpoint.load(args.resume)
        start = int(ckpt["iteration"])
    elif args.init:
        model, _ = checkpoint.load(args.init)
    else:
        model = train_lobby.build_model(args, kind_prior=not args.no_kind_prior, units=config.units)
    if model.config.get("value_places", 0) <= 0:
        raise SystemExit("the loop needs a placement critic (--value-head placement): the search scores with it")
    model.to(device).eval()
    teacher = None
    if args.teach > start:
        teacher, _ = checkpoint.load(args.teacher)
        if teacher.config.get("value_places", 0) <= 0:
            raise SystemExit("the teacher needs a placement critic (--value-head placement): its predictions are the value targets")
        teacher.to(device).eval().requires_grad_(False)
        teacher_source = (dict(teacher.config), cpu_state_dict(teacher))
    quota = Quota(args.explore_quota, args.explore_tier, args.window) if args.explore_quota > 0 else None
    kept_for: dict[int, np.ndarray] = {}
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr, eps=1e-5)
    rates = [g["lr"] for g in optimizer.param_groups]
    if args.resume and "optimizer_state" in ckpt:
        optimizer.load_state_dict(ckpt["optimizer_state"])
    (run / "args.json").write_text(json.dumps(vars(args), indent=2))
    gating = args.gate_every > 0
    gen_source = (dict(model.config), cpu_state_dict(model))
    gen_iter = 0
    if gating:
        (run / "gates").mkdir(exist_ok=True)
        if args.resume and (run / "generator.pt").exists():
            gen, gen_ckpt = checkpoint.load(run / "generator.pt")
            gen_source, gen_iter = (dict(gen.config), cpu_state_dict(gen)), int(gen_ckpt["iteration"])
        # The league is the generators: the starting net and each promoted network.
        first = run / "snapshots" / "iter_00000.pt"
        pool = ([str(first)] if first.exists() else []) + sorted(str(p) for p in (run / "gates").glob("gen_*.pt"))
    else:
        pool = sorted(str(p) for p in (run / "snapshots").glob("iter_*.pt"))

    train_options = dataclasses.replace(
        train_lobby.play_options(args, aux=True),
        search=SearchSpec(
            top_m=args.search_m, sims=args.search_sims, c_scale=args.search_c_scale, gumbel_noise=True, lines=False
        ),
        search_controllers=(LEARNER,),
        search_share=args.search_share,
    )
    eval_options = train_lobby.play_options(args)

    n_params = sum(p.numel() for p in model.parameters())
    print(
        f"[Solo] {config.players} players, learner in {learner_units}/{config.units} units, {args.games} games/iter, "
        f"{n_params / 1e6:.2f}M params, device {device}, search {args.search_share:.0%} of decisions "
        f"(top {args.search_m}, {args.search_sims} sims), window {args.window} iterations, reuse {args.reuse}"
        + (f", gate every {args.gate_every} iterations ({args.gate_games} lobbies, margin {args.gate_margin})" if gating else ""),
        flush=True,
    )
    player = Player(args.workers)
    log = open(run / "log.jsonl", "a", encoding="utf-8")
    executor = ThreadPoolExecutor(max_workers=1)
    reference = player.play(
        config,
        [GameSpec(seed=7_000_000 + g, controllers=["heuristic"] * config.units) for g in range(16)],
        {},
        eval_options,
        record=("heuristic",),
    )
    print("  HeuristicBot behavior (reference):\n" + format_behavior(
        behavior_stats([t for r in reference for t in r.trajectories])), flush=True)

    def play_job(
        specs: list[GameSpec], sources: dict[str, Any], it: int, options: PlayOptions
    ) -> tuple[list[Any], float]:
        t = time.time()
        results = player.play(config, specs, sources, options, seed=it)
        return results, time.time() - t

    def submit(it: int, attempt: int) -> tuple[Future, list[GameSpec]]:
        """Draw iteration `it`'s opponents and lobbies and start its games on the weights as they are."""
        opponents = train_lobby.opponent_set(pool, args.pool_recent, args.pool_history, rng)
        if it <= args.teach:
            source = teacher_source
        else:
            source = gen_source if gating else (dict(model.config), cpu_state_dict(model))
        # The minions under quota are kept among the search's candidates, but not while teaching.
        kept = quota.under() if quota is not None and it > args.teach else np.zeros(0, dtype=np.int64)
        kept_for[it] = kept
        options = train_options
        if len(kept):
            options = dataclasses.replace(
                train_options, search=dataclasses.replace(train_options.search, keep_cards=tuple(int(c) for c in kept))
            )
        specs = train_lobby.make_specs(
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
            board_school=train_lobby.board_school(args),
        )
        sources: dict[str, Any] = {LEARNER: source}
        used = {c for spec in specs for c in spec.controllers}
        sources.update({p: p for p in opponents if p in used})
        return executor.submit(play_job, specs, sources, it, options), specs

    window = Window(args.window)
    t_start = time.time()
    lost_plays = 0
    final = start + args.iterations
    try:
        pending, specs = submit(start + 1, 0) if args.iterations > 0 else (None, [])
        attempt = 0
        for it in range(start + 1, final + 1):
            t_wait = time.time()
            while True:
                try:
                    results, play_s = pending.result()
                    break
                except LostPlay as e:
                    lost_plays = train_lobby.lose_play(lost_plays, args.max_lost_plays, f"iteration {it}", e)
                    attempt += 1
                    pending, specs = submit(it, attempt)
            wait_s = time.time() - t_wait
            pending, attempt = None, 0
            trajs = [t for r in results for t in r.trajectories]
            if quota is not None:
                quota.add(trajs)
            # The next games play while this iteration's update runs, unless a check or a gate is due first.
            gate_due = gating and it % args.gate_every == 0
            check_due = it % args.eval_every == 0 or it == final or gate_due
            if it < final and not check_due:
                pending, specs_next = submit(it + 1, 0)
            else:
                specs_next = []

            teaching = it <= args.teach
            t0 = time.time()
            if teaching:
                # The teacher's predictions are the value targets; the network's give the search's distance from it.
                probs, _ = place_predictions(teacher, trajs, device)
                _, search_metrics = place_predictions(model, trajs, device)
            else:
                probs, search_metrics = place_predictions(model, trajs, device)
            chunk = make_chunk(trajs, probs, args.value_lam, imitate=teaching)
            window.add(chunk)
            ingest_s = time.time() - t0
            new_rows = len(chunk["actions"])
            if args.anneal_lr:
                frac = train_lobby.anneal_frac(args, it, start, t_start)
                for g, rate in zip(optimizer.param_groups, rates):
                    g["lr"] = rate * frac
            t0 = time.time()
            steps = 0
            metrics = {"policy_loss": 0.0, "value_loss": 0.0, "anchor_loss": 0.0, "entropy": 0.0, "kl": 0.0}
            if (len(window) >= args.warmup or len(window) >= args.window) and window.rows > 0:
                steps = max(1, round(args.reuse * new_rows / args.minibatch))
                metrics = update(
                    model,
                    optimizer,
                    window,
                    steps,
                    args.minibatch,
                    args.vf_coef,
                    args.policy_coef,
                    np_rng,
                    anchor_coef=args.anchor_coef,
                )
            empty_cache(device)
            update_s = time.time() - t0
            places = [r.placements[u] for r in results for u in range(config.units) if r.controllers[u] == LEARNER]
            row: dict[str, Any] = {
                "iter": it,
                "steps": new_rows,
                "searched": int(chunk["searched"].sum()),
                "learner_place": float(np.mean(places)),
                "turns": float(np.mean([r.turns for r in results])),
                "play_s": round(play_s, 1),
                "wait_s": round(wait_s, 1),
                "ingest_s": round(ingest_s, 1),
                "update_s": round(update_s, 1),
                "window_rows": window.rows,
                "grad_steps": steps,
                **{k: round(v, 4) for k, v in {**metrics, **search_metrics}.items()},
            }
            if mix:
                row["school_games"] = sum(spec.tribes is not None for spec in specs)
            if teaching:
                row["teaching"] = True
            if quota is not None:
                kept = kept_for.pop(it)
                offers, buys = kept_counts(trajs, kept)
                row["explore"] = {"kept": len(kept), "offers": offers, "buys": buys}
            if it % args.snapshot_every == 0 and not teaching:
                snap = run / "snapshots" / f"iter_{it:05d}.pt"
                checkpoint.save(snap, model, iteration=it, args=vars(args))
                if not gating:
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
            gate_line = ""
            if gate_due:
                # No games run now: the next iteration's are submitted after the gate, on the generator it leaves.
                t0 = time.time()
                cand = (dict(model.config), cpu_state_dict(model))
                lost_gate: LostPlay | None = None
                place = pm = None
                try:
                    res = ladder.versus(
                        cand,
                        gen_source,
                        games=args.gate_games,
                        seed=7_950_000 + it * 1000,
                        config=config,
                        player=player,
                        options_a=eval_options,
                        options_b=eval_options,
                    )
                    place, pm = float(res["a"]["avg_place"]), 2 * float(res["a"]["stderr"])
                except LostPlay as e:
                    lost_gate = e
                promoted = place is not None and place <= 4.5 - args.gate_margin
                if promoted:
                    gen_source, gen_iter = cand, it
                    checkpoint.save(run / "generator.pt", model, iteration=it, args=vars(args))
                    gen_path = run / "gates" / f"gen_{it:05d}.pt"
                    checkpoint.save(gen_path, model, iteration=it, args=vars(args))
                    pool = pool + [str(gen_path)]
                row["gate"] = {"place": place, "pm": pm, "promoted": promoted, "generator": gen_iter}
                row["gate_s"] = round(time.time() - t0, 1)
                if lost_gate is not None:
                    lost_plays = train_lobby.lose_play(
                        lost_plays, args.max_lost_plays, f"the gate of iteration {it}", lost_gate
                    )
                    gate_line = " | gate lost"
                else:
                    verdict = "promoted" if promoted else f"kept {gen_iter}"
                    gate_line = f" | gate {place:.2f} ± {pm:.2f} {verdict}"
            if gating:
                row["generator"] = gen_iter
            if check_due or out_of_time:
                checkpoint.save(run / "latest.pt", model, optimizer, iteration=it, args=vars(args))
                if quota is not None:
                    (run / "explore.json").write_text(json.dumps(quota.report(), indent=1))
                row.update(check(args, config, player, eval_options, run, it, model, trajs))
                if row.pop("lost_check", False):
                    lost_plays = train_lobby.lose_play(
                        lost_plays, args.max_lost_plays, f"the check of iteration {it}", row.pop("lost_error")
                    )
            tag = " teaching" if teaching else ""
            hunt = f" | explore {row['explore']['kept']} kept, bought {row['explore']['buys']}/{row['explore']['offers']}" if quota is not None else ""
            print(
                f"iter {it:5d}{tag} | place {row['learner_place']:.2f} | steps {row['steps']:6d} "
                f"searched {row['searched']:5d} | turns {row['turns']:.1f} | pi {row['policy_loss']:.3f} "
                f"v {row['value_loss']:.3f} anchor {row['anchor_loss']:.3f} ent {row['entropy']:.2f} kl {row['kl']:.3f} | "
                f"search kl {row['search_kl']:.3f} agree {row['search_agree']:.2f} | window {row['window_rows']} "
                f"grad {steps} | play {row['play_s']}s wait {row['wait_s']}s ingest {row['ingest_s']}s "
                f"upd {row['update_s']}s{hunt}{gate_line} | {time.time() - t_start:.0f}s",
                flush=True,
            )
            log.write(json.dumps(row) + "\n")
            log.flush()
            if out_of_time:
                print(f"time limit of {args.time_limit} hours reached after iteration {it}", flush=True)
                break
            if it < final:
                if pending is None:
                    pending, specs_next = submit(it + 1, 0)
                specs = specs_next
    finally:
        executor.shutdown(wait=True, cancel_futures=True)
        log.close()
        player.close()


def check(
    args: argparse.Namespace,
    config: Any,
    player: Any,
    options: PlayOptions,
    run: Path,
    it: int,
    model: torch.nn.Module,
    trajs: list[dict[str, np.ndarray]],
) -> dict[str, Any]:
    """`train_lobby`'s check of iteration `it`: the `heuristic` evaluation or the ladder, with no search
    at play. Returns the log row's additions; a check lost to a crash has `lost_check` and `lost_error`."""
    rated = (dict(model.config), cpu_state_dict(model))
    replays = str(run / "replays" / f"iter_{it:05d}") if args.replays else None
    out: dict[str, Any] = {}
    if args.eval_ladder == "heuristic":
        res = evaluate(
            rated,
            ["heuristic"],
            config,
            games=args.eval_games or 96,
            agent_units=1,
            seed=999_000,
            player=player,
            options=options,
            replay_dir=replays,
        )
        out["eval_vs_heuristic"] = res
        print("  " + format_result(f"eval iter {it}", res), flush=True)
    else:
        try:
            res = ladder.rate(
                rated,
                ladder=args.eval_ladder,
                games=args.eval_games,
                config=config,
                player=player,
                options=options,
                probe=None if args.no_eval_probe else ProbeSpec(),
                yardstick=None if args.no_eval_yardstick else YardstickSpec(),
                replay_dir=replays,
            )
        except BaseException as e:
            # A crash in the check's lobbies, or an engine panic in the yardstick's fights (not an
            # `Exception`). The check is skipped: its seeds would crash again.
            if not isinstance(e, LostPlay) and type(e).__name__ != "PanicException":
                raise
            out.update(lost_check=True, lost_error=e)
            res = None
        if res is not None:
            (run / "evals").mkdir(exist_ok=True)
            (run / "evals" / f"iter_{it:05d}.json").write_text(json.dumps(res))
            out["eval"] = {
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
    out["behavior"] = behavior_stats(trajs)
    print(format_behavior(out["behavior"]), flush=True)
    return out


if __name__ == "__main__":
    main()
