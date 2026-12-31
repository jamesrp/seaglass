"""PPO for trajectories with per-turn discounting (`play.py`): GAE and a minibatched update."""

from __future__ import annotations

from contextlib import nullcontext
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from . import packing
from .actions import ACTION_SPACE_SIZE


def gae(
    rewards: np.ndarray,
    values: np.ndarray,
    turn_end: np.ndarray,
    done: bool,
    gamma: float,
    lam: float,
    lam_per: str = "turn",
) -> tuple[np.ndarray, np.ndarray]:
    """Generalized advantage estimation for one trajectory. Returns `(advantages, returns)`.

    Discounting happens only between turns: step `t` discounts the next value by `gamma` if its
    action ended a turn, and by 1 otherwise.
    - `lam_per="turn"` (default): `lam` also applies only at a turn end, so a turn's actions are one
      step of the estimator (the next advantage is scaled by `gamma * lam` at a turn end and by 1
      within a turn). Credit then decays per turn, not per action.
    - `lam_per="action"`: `lam` applies at every step (the next advantage is scaled by `g * lam`).
    A trajectory that is not `done` was cut short and bootstraps from its last value.
    """
    if lam_per not in ("turn", "action"):
        raise ValueError(f"lam_per must be 'turn' or 'action', not {lam_per!r}")
    T = len(rewards)
    adv = np.zeros(T, dtype=np.float32)
    last = 0.0
    for t in reversed(range(T)):
        g = gamma if turn_end[t] else 1.0
        if t == T - 1:
            next_value = 0.0 if done else values[t]
        else:
            next_value = values[t + 1]
        delta = rewards[t] + g * next_value - values[t]
        l = (lam if turn_end[t] else 1.0) if lam_per == "turn" else lam
        last = delta + g * l * last
        adv[t] = last
    return adv, adv + values


# `features.encode`: the first player feature is the turn over this (as `phases.TURN_SCALE`).
TURN_SCALE = 20.0


def late_rows(player_vec: np.ndarray, first_turn: int) -> np.ndarray:
    """Which decisions are on turn `first_turn` or later: the rule `phases.PhaseNets` hands rows over by."""
    return player_vec[:, 0] * TURN_SCALE >= first_turn - 0.5


def own_targets(
    tr: dict[str, np.ndarray], horizons: tuple[int, ...], last_turn: int | None = None
) -> tuple[np.ndarray, np.ndarray]:
    """The seat's own Health as auxiliary targets, from one trajectory's arrays: `(target, mask)`,
    float32 and bool `[T, H]`, one column per horizon `k` (a positive number of turns).

    A turn's effective Health is its Health plus Armor at its first decision. For a decision on turn
    `t >= 1`, the target is the share of that the seat still has on turn `t + k` (clipped to 0..1),
    if the trajectory has a decision then; 0 if it has none and the seat was knocked out (`done`, a
    place above 1, and with `last_turn`, a last turn before it: a lobby cut off there places the
    seats still alive); else the entry is masked. The hero phase (turn 0) is masked."""
    if any(k < 1 for k in horizons):
        raise ValueError(f"own-Health horizons are positive numbers of turns: {horizons}")
    pv = tr["player_vec"]
    T, H = len(pv), len(horizons)
    target = np.zeros((T, H), dtype=np.float32)
    mask = np.zeros((T, H), dtype=np.bool_)
    if T == 0:
        return target, mask
    turn = np.rint(pv[:, 0] * TURN_SCALE).astype(np.int64)
    eff = 30.0 * pv[:, 1] + 10.0 * pv[:, 2]
    first: dict[int, int] = {}
    for i in range(T):
        first.setdefault(int(turn[i]), i)
    last = int(turn.max())
    out = bool(tr["done"]) and int(tr["place"]) > 1 and (last_turn is None or last < last_turn)
    for j, k in enumerate(horizons):
        for t, i in first.items():
            if t < 1:
                continue
            rows = turn == t
            if t + k in first:
                target[rows, j] = min(max(eff[first[t + k]] / max(eff[i], 1.0), 0.0), 1.0)
                mask[rows, j] = True
            elif out:
                mask[rows, j] = True
    return target, mask


def value_targets(place_probs: np.ndarray, turn_end: np.ndarray, place: int, lam: float) -> np.ndarray:
    """The place distribution each decision of one trajectory is trained towards, float32 `[T, K]`.

    The decisions up to and including each `turn_end` are one segment (a turn, or the hero phase), and
    the decisions after the last one, if any, are a last segment. With `m[k]` the mean of `place_probs`
    over segment `k`, the last segment's target is the one-hot of the final `place` (1-based), and going
    backward `G[k] = (1 - lam) * m[k + 1] + lam * G[k + 1]`; every decision's target is its segment's.
    With `lam` 1 that is the final place on every row, with 0 the next segment's own prediction. A seat
    whose place is unknown (0) gets zeros, which the loss skips."""
    T, K = place_probs.shape
    out = np.zeros((T, K), dtype=np.float32)
    if T == 0 or place <= 0:
        return out
    ends = np.asarray(turn_end, dtype=np.bool_)
    segment = np.cumsum(ends) - ends  # the number of turn ends before each decision
    n = int(segment[-1]) + 1
    counts = np.bincount(segment, minlength=n).astype(np.float32)
    mean = np.zeros((n, K), dtype=np.float32)
    np.add.at(mean, segment, place_probs)
    mean /= counts[:, None]
    goal = np.zeros((n, K), dtype=np.float32)
    goal[n - 1, min(place, K) - 1] = 1.0
    for k in range(n - 2, -1, -1):
        goal[k] = (1.0 - lam) * mean[k + 1] + lam * goal[k + 1]
    return goal[segment]


def place_predictions(
    model: torch.nn.Module, trajectories: list[dict[str, np.ndarray]], device: torch.device, minibatch: int = 8192
) -> tuple[list[np.ndarray], dict[str, float]]:
    """The network's place distribution (softmax of the value logits, float32 `[T, K]`) at every
    decision of each trajectory, and over the searched rows `search_kl` (the mean KL from the search's
    policy to the network's) and `search_agree` (the share where both pick the same first action)."""
    model.eval()
    k = int(model.config.get("value_places", 0))
    preds = [np.zeros((len(t["actions"]), k), np.float32) for t in trajectories]
    # Whole trajectories to a block, up to `minibatch` rows (a longer trajectory is a block of its own).
    blocks: list[list[int]] = []
    size = 0
    for i, t in enumerate(trajectories):
        n = len(t["actions"])
        if n == 0:
            continue
        if not blocks or size + n > minibatch:
            blocks.append([])
            size = 0
        blocks[-1].append(i)
        size += n
    kl_sum, agree_sum, n_searched = 0.0, 0, 0
    with torch.inference_mode():
        for block in blocks:
            ts = [trajectories[i] for i in block]
            every = [np.arange(len(t["actions"])) for t in ts]
            pv = np.concatenate([t["player_vec"] for t in ts]).astype(np.float32)
            ci = np.concatenate([t["slot_card_ids"] for t in ts]).astype(np.int64)
            # Dense float32: float16 is not supported on every device (MPS).
            nf = np.concatenate([packing.unpack_rows(t["num_ptr"], t["num_idx"], t["num_val"], r) for t, r in zip(ts, every)])
            mk = np.concatenate([packing.unpack_mask(t["mask_bits"], r) for t, r in zip(ts, every)])
            logits, _, value_logits = model(
                *(torch.from_numpy(x).to(device) for x in (pv, ci, nf, mk)), return_value_logits=True
            )
            probs = F.softmax(value_logits.float(), dim=-1).cpu().numpy()
            at = 0
            for i, r in zip(block, every):
                preds[i] = probs[at : at + len(r)]
                at += len(r)
            if not any("search_policy" in t for t in ts):
                continue
            target = torch.from_numpy(
                np.concatenate(
                    [
                        t["search_policy"].astype(np.float32)
                        if "search_policy" in t
                        else np.zeros((len(r), ACTION_SPACE_SIZE), np.float32)
                        for t, r in zip(ts, every)
                    ]
                )
            ).to(device)
            s = target.sum(-1) > 0.5
            if bool(s.any()):
                logp = F.log_softmax(logits.float()[s], dim=-1)
                tg = target[s]
                kl = torch.where(tg > 0, tg * (tg.clamp_min(1e-30).log() - logp), torch.zeros_like(tg)).sum(-1)
                kl_sum += float(kl.sum())
                agree_sum += int((logp.argmax(-1) == tg.argmax(-1)).sum())
                n_searched += int(s.sum())
    metrics = {
        "search_kl": kl_sum / n_searched if n_searched else 0.0,
        "search_agree": agree_sum / n_searched if n_searched else 0.0,
    }
    return preds, metrics


def build_batch(
    trajectories: list[dict[str, np.ndarray]],
    gamma: float,
    lam: float,
    lam_per: str = "turn",
    first_turn: int | None = None,
    place_targets: list[np.ndarray] | None = None,
    own_horizons: tuple[int, ...] = (),
    last_turn: int | None = None,
) -> dict[str, Any]:
    """Concatenate trajectories (`Trajectory.arrays`) into one training batch, with advantages and
    returns. `slot_num_feats` stays float16 (`ppo_update` casts each minibatch). Packed trajectories
    (`PlayOptions.pack`) stay packed (`num_ptr`, `num_idx`, `num_val`, `mask_bits`, as numpy arrays;
    `ppo_update` densifies each minibatch); packed and dense ones cannot be mixed. `places` is each
    decision's trajectory's final place, 0-based (-1 if unknown): the placement critic's target.
    When every trajectory has `search_policy` (`PlayOptions.search`; float `[T, A]`, zeros where the
    decision was not searched), the batch carries `search_policy` (float16 `[N, A]`) and `searched`
    (bool `[N]`, true where the row's policy sums to more than 0.5); a mix of trajectories with and
    without it is an error.
    When every trajectory has `aux_target` and `aux_mask` (`PlayOptions.aux_probe`), they are carried
    too (float32 `[N, H]` and bool `[N, H]`). With `own_horizons`, the columns of `own_targets` (with
    `last_turn`) follow them, or are the only ones if the trajectories have none.

    With `place_targets` (one float `[T, K]` array per trajectory, in order), the batch carries
    `place_target`, float32 `[N, K]`: the placement critic's soft target (`value_targets`), which
    `ppo_update` uses in place of `places`.

    With `first_turn`, the batch holds only the decisions of that turn and later (`late_rows`), for a
    learner that plays from there (`train_lobby --late-from`). Their advantages and returns are those
    of the whole trajectory: a decision's depend only on what came after it."""
    packed = [bool(tr["packed"]) if "packed" in tr else False for tr in trajectories]
    if any(packed) and not all(packed):
        raise ValueError("cannot batch packed and dense trajectories together")
    packed = bool(packed) and packed[0]
    keys = ["player_vec", "slot_card_ids", "actions", "log_probs"]
    keys += ["mask_bits"] if packed else ["slot_num_feats", "action_mask"]
    cols: dict[str, list[np.ndarray]] = {k: [] for k in keys}
    if packed:
        csr = []
    advs, rets, values, places = [], [], [], []
    with_search = ["search_policy" in tr for tr in trajectories]
    if any(with_search) and not all(with_search):
        raise ValueError("cannot batch trajectories with and without `search_policy` together")
    search = bool(trajectories) and all(with_search)
    targets: list[np.ndarray] = []
    probe = bool(trajectories) and all("aux_target" in tr for tr in trajectories)
    aux = probe or (bool(trajectories) and bool(own_horizons))
    if place_targets is not None and len(place_targets) != len(trajectories):
        raise ValueError("place_targets: one array per trajectory")
    soft: list[np.ndarray] = []
    aux_cols: dict[str, list[np.ndarray]] = {"aux_target": [], "aux_mask": []}
    for n, tr in enumerate(trajectories):
        a, r = gae(tr["rewards"], tr["values"], tr["turn_end"], bool(tr["done"]), gamma, lam, lam_per)
        # Every decision, or those of `first_turn` and later.
        keep = slice(None) if first_turn is None else np.flatnonzero(late_rows(tr["player_vec"], first_turn))
        advs.append(a[keep])
        rets.append(r[keep])
        values.append(tr["values"][keep])
        place = int(tr["place"]) - 1 if "place" in tr and int(tr["place"]) > 0 else -1
        places.append(np.full(len(advs[-1]), place, dtype=np.int64))
        for k in cols:
            cols[k].append(tr[k][keep])
        if packed:
            csr.append(
                (tr["num_ptr"], tr["num_idx"], tr["num_val"])
                if first_turn is None
                else packing.select_rows(tr["num_ptr"], tr["num_idx"], tr["num_val"], keep)
            )
        if search:
            targets.append(np.asarray(tr["search_policy"], dtype=np.float16).reshape(-1, ACTION_SPACE_SIZE)[keep])
        if place_targets is not None:
            soft.append(np.asarray(place_targets[n], dtype=np.float32)[keep])
        if aux:
            parts = [(tr["aux_target"], tr["aux_mask"])] if probe else []
            if own_horizons:
                parts.append(own_targets(tr, own_horizons, last_turn))
            aux_cols["aux_target"].append(np.concatenate([p[0][keep] for p in parts], axis=1).astype(np.float32))
            aux_cols["aux_mask"].append(np.concatenate([p[1][keep] for p in parts], axis=1).astype(np.bool_))
    if packed:
        num_ptr, num_idx, num_val = packing.concat_packed(csr)
        feats: dict[str, Any] = {
            "packed": True,
            "num_ptr": num_ptr,
            "num_idx": num_idx,
            "num_val": num_val,
            "mask_bits": np.concatenate(cols["mask_bits"]),
        }
    else:
        feats = {
            "slot_num_feats": torch.from_numpy(np.concatenate(cols["slot_num_feats"])),
            "action_mask": torch.from_numpy(np.concatenate(cols["action_mask"])),
        }
    if aux:
        feats["aux_target"] = torch.from_numpy(np.concatenate(aux_cols["aux_target"]))
        feats["aux_mask"] = torch.from_numpy(np.concatenate(aux_cols["aux_mask"]))
    extra: dict[str, Any] = {}
    if place_targets is not None:
        extra["place_target"] = torch.from_numpy(np.concatenate(soft).astype(np.float32))
    if search:
        extra["search_policy"] = torch.from_numpy(np.concatenate(targets))
        extra["searched"] = extra["search_policy"].float().sum(-1) > 0.5
    return {
        **feats,
        **extra,
        "player_vec": torch.from_numpy(np.concatenate(cols["player_vec"])),
        "slot_card_ids": torch.from_numpy(np.concatenate(cols["slot_card_ids"]).astype(np.int64)),
        "actions": torch.from_numpy(np.concatenate(cols["actions"])),
        "old_log_probs": torch.from_numpy(np.concatenate(cols["log_probs"])),
        "old_values": torch.from_numpy(np.concatenate(values)),
        "advantages": torch.from_numpy(np.concatenate(advs)),
        "returns": torch.from_numpy(np.concatenate(rets)),
        "places": torch.from_numpy(np.concatenate(places)),
    }


def ppo_update(
    model: nn.Module,
    optimizer: torch.optim.Optimizer,
    batch: dict[str, Any],
    epochs: int = 4,
    minibatch_size: int = 4096,
    clip_eps: float = 0.2,
    vf_coef: float = 0.5,
    ent_coef: float = 0.01,
    max_grad_norm: float = 0.5,
    target_kl: float | None = 0.03,
    aux_coef: float = 0.0,
    search_coef: float = 0.0,
    amp: str = "off",
    micro_batch: int | None = None,
) -> dict[str, float]:
    """Clipped PPO over shuffled minibatches, with the advantages normalized over the batch.

    Stops early once the approximate KL to the rollout policy passes `target_kl`. The batch stays
    on the CPU; each minibatch moves to the model's device.

    With `aux_coef > 0`, a model with aux heads and a batch with `aux_target`/`aux_mask`, the loss
    adds `aux_coef` times the binary cross-entropy of the aux logits against the probe targets,
    averaged over the unmasked entries (0 if there are none). Reported as `aux_loss`.

    With a placement critic and a batch with `place_target` (`build_batch`), the value loss is the soft
    cross-entropy to it, averaged over the rows whose target sums to more than 0.5 (0 if none: an
    all-zero target is a place not known).

    With a batch that has `searched` (`build_batch`), the searched rows' actions were taken by the
    search and not sampled from the policy, so they are left out of the clipped surrogate, of
    `clip_frac`, of the entropy bonus and of the advantages' normalization. With `search_coef > 0` the
    loss adds that times the cross-entropy of the policy to `search_policy` on the searched rows of
    the minibatch (0 if it has none), reported as `search_loss` (the mean over the minibatches that
    had searched rows). The value loss, the approximate KL and the `target_kl` stop are over every row:
    a searched row's old log-probability is the network's own for the action the search played, so
    the KL still measures how far the policy moved there. Over the searched rows of the first
    epoch, before each step, `search_kl` (the mean KL from the search's policy to the policy) and
    `search_agree` (the share of rows where both pick the same first action) are reported. A batch
    with no searched rows reports none of these three. Without `searched` nothing of this applies.

    `amp` is the update's mixed precision: "off" (float32, the plain path), "bf16" or "fp16". With
    either of the others only the model's forward runs under `torch.autocast` on the model's device;
    the log-softmax, entropy, ratio and every loss are float32. "fp16" also scales the loss with a
    `torch.amp.GradScaler`; a device that can't raises `ValueError` (use bf16).

    `micro_batch` (smaller than `minibatch_size`) splits each minibatch into chunks of that many rows that
    go through the model one at a time, their gradients added up (each chunk's loss weighted by its share
    of the minibatch's rows) before the one clipped step: a minibatch larger than the device's memory
    holds. The losses and the KL are the minibatch's to within the weighting of the chunks' means (rows
    left out of a mean, such as searched rows or unknown places, are counted per chunk); the stats and
    the `target_kl` stop use the chunks' KL averaged by their rows. None (or not smaller) is the plain path.
    """
    if amp not in ("off", "bf16", "fp16"):
        raise ValueError(f"unknown amp mode {amp!r} (off, bf16 or fp16)")
    device = next(model.parameters()).device
    n = batch["actions"].shape[0]
    adv = batch["advantages"]
    searched = batch.get("searched")
    if searched is None:
        adv = (adv - adv.mean()) / (adv.std() + 1e-8) if n > 1 else adv
    elif int((~searched).sum()) > 1:
        played = adv[~searched]
        adv = (adv - played.mean()) / (played.std() + 1e-8)
    searching = searched is not None and bool(searched.any())
    stat_keys = ["search_loss"] if searching else []
    search_kl_sum, search_agree_sum, search_rows = 0.0, 0, 0
    stats: dict[str, list[float]] = {"policy_loss": [], "value_loss": [], "entropy": [], "kl": [], "clip_frac": [], "aux_loss": []}
    stats.update({k: [] for k in stat_keys})
    aux_on = aux_coef > 0 and model.config.get("aux_heads", 0) > 0 and "aux_target" in batch
    placement = model.config.get("value_places", 0) > 0
    soft = placement and "place_target" in batch
    scaler = None
    if amp == "fp16":
        try:
            scaler = torch.amp.GradScaler(device.type)
        except Exception as e:
            raise ValueError(f"fp16 is not supported on device {device.type!r}: use bf16") from e
    amp_dtype = {"bf16": torch.bfloat16, "fp16": torch.float16}.get(amp)
    model.train()
    stop = False
    epochs_run = 0
    for epoch in range(epochs):
        perm = torch.randperm(n)
        for start in range(0, n, minibatch_size):
            mb = perm[start : start + minibatch_size]
            # With micro_batch, the minibatch is split into chunks whose gradients add up before the one step
            # (each chunk's loss weighted by its share of the rows); without it, one chunk, the plain path.
            chunks = mb.split(micro_batch) if micro_batch and micro_batch < len(mb) else (mb,)
            optimizer.zero_grad(set_to_none=True)
            kl = 0.0
            for idx in chunks:
                share = len(idx) / len(mb)
                if batch.get("packed"):
                    rows = idx.numpy()
                    feats = torch.from_numpy(
                        packing.unpack_rows(batch["num_ptr"], batch["num_idx"], batch["num_val"], rows)
                    )
                    mask = torch.from_numpy(packing.unpack_mask(batch["mask_bits"], rows))
                else:
                    feats, mask = batch["slot_num_feats"][idx].float(), batch["action_mask"][idx]
                args = (
                    batch["player_vec"][idx].to(device),
                    batch["slot_card_ids"][idx].to(device),
                    feats.to(device),
                    mask.to(device),
                )
                aux_logits = None
                value_logits = None
                # Off: no autocast context at all, so the plain path is exactly what it was.
                autocast = torch.autocast(device_type=device.type, dtype=amp_dtype) if amp_dtype is not None else None
                with autocast if autocast is not None else nullcontext():
                    if aux_on:
                        logits, values, value_logits, aux_logits = model(*args, return_aux=True)
                    elif placement:
                        logits, values, value_logits = model(*args, return_value_logits=True)
                    else:
                        logits, values = model(*args)
                if amp_dtype is not None:
                    logits, values = logits.float(), values.float()
                    value_logits = value_logits.float() if value_logits is not None else None
                    aux_logits = aux_logits.float() if aux_logits is not None else None
                log_probs = torch.log_softmax(logits, dim=-1)
                new_lp = log_probs.gather(1, batch["actions"][idx].to(device).unsqueeze(-1)).squeeze(-1)
                probs = log_probs.exp()
                row_entropy = -(probs * log_probs.clamp(min=-20.0)).sum(-1)
                log_ratio = new_lp - batch["old_log_probs"][idx].to(device)
                ratio = log_ratio.exp()
                a = adv[idx].to(device)
                surrogate = -torch.min(ratio * a, ratio.clamp(1 - clip_eps, 1 + clip_eps) * a)
                if searched is None:
                    entropy = row_entropy.mean()
                    policy_loss = surrogate.mean()
                else:
                    s_rows = searched[idx].to(device)
                    played = ~s_rows
                    # No rows of the policy's own in the minibatch: nothing for the surrogate to say.
                    entropy = row_entropy[played].mean() if bool(played.any()) else logits.sum() * 0.0
                    policy_loss = surrogate[played].mean() if bool(played.any()) else logits.sum() * 0.0
                if soft:
                    target = batch["place_target"][idx].to(device)
                    known = target.sum(-1) > 0.5
                    ce = -(target * torch.log_softmax(value_logits, dim=-1)).sum(-1)
                    value_loss = (ce * known).sum() / known.sum() if bool(known.any()) else value_logits.sum() * 0.0
                elif placement:
                    value_loss = nn.functional.cross_entropy(
                        value_logits, batch["places"][idx].to(device), ignore_index=-1
                    )
                else:
                    value_loss = 0.5 * (values - batch["returns"][idx].to(device)).pow(2).mean()
                loss = policy_loss + vf_coef * value_loss - ent_coef * entropy
                aux_loss = torch.zeros(())
                if aux_on:
                    w = batch["aux_mask"][idx].to(device).float()
                    bce = nn.functional.binary_cross_entropy_with_logits(
                        aux_logits, batch["aux_target"][idx].to(device), weight=w, reduction="sum"
                    )
                    aux_loss = bce / w.sum() if w.sum() > 0 else bce * 0.0
                    loss = loss + aux_coef * aux_loss
                search_loss = None
                if searching and bool(s_rows.any()):
                    target = batch["search_policy"][idx].to(device)[s_rows].float()
                    logp = log_probs[s_rows]
                    search_loss = -torch.where(target > 0, target * logp, torch.zeros_like(target)).sum(-1).mean()
                    loss = loss + search_coef * search_loss
                    if epoch == 0:
                        with torch.no_grad():
                            kl_rows = torch.where(
                                target > 0, target * (target.clamp_min(1e-30).log() - logp), torch.zeros_like(target)
                            ).sum(-1)
                            search_kl_sum += kl_rows.sum().item()
                            search_agree_sum += int((logp.argmax(-1) == target.argmax(-1)).sum())
                            search_rows += int(s_rows.sum())
                chunk_loss = loss if len(chunks) == 1 else loss * share
                if scaler is not None:
                    scaler.scale(chunk_loss).backward()
                else:
                    chunk_loss.backward()
                with torch.no_grad():
                    chunk_kl = ((ratio - 1) - log_ratio).mean().item()
                    kl = chunk_kl if len(chunks) == 1 else kl + chunk_kl * share
                    stats["kl"].append(chunk_kl)
                    outside = ((ratio - 1).abs() > clip_eps).float()
                    if searched is not None:
                        outside = outside[played]
                    stats["clip_frac"].append(outside.mean().item() if outside.numel() else 0.0)
                stats["policy_loss"].append(policy_loss.item())
                stats["value_loss"].append(value_loss.item())
                stats["entropy"].append(entropy.item())
                stats["aux_loss"].append(aux_loss.item())
                if search_loss is not None:
                    stats["search_loss"].append(search_loss.item())
            if scaler is not None:
                scaler.unscale_(optimizer)
                nn.utils.clip_grad_norm_(model.parameters(), max_grad_norm)
                scaler.step(optimizer)
                scaler.update()
            else:
                nn.utils.clip_grad_norm_(model.parameters(), max_grad_norm)
                optimizer.step()
            if target_kl is not None and kl > 1.5 * target_kl:
                stop = True
                break
        epochs_run += 1
        if stop:
            break
    model.eval()
    out = {k: float(np.mean(v)) if v else 0.0 for k, v in stats.items()}
    out["epochs"] = float(epochs_run)
    if searching:
        out["search_kl"] = search_kl_sum / search_rows if search_rows else 0.0
        out["search_agree"] = search_agree_sum / search_rows if search_rows else 0.0
    # How much of the returns' variance the value function explains (1 is perfect).
    with torch.no_grad():
        ret = batch["returns"]
        var = ret.var().item()
        out["explained_var"] = float(1 - (ret - batch["old_values"]).var().item() / var) if var > 0 else 0.0
    return out
