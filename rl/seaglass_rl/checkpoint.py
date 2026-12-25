"""Saving and loading trained models.

A checkpoint is one `torch.save` file holding:
- the model's class and constructor arguments, and its weights;
- the feature spec it was trained on (`FEATURE_SPEC`);
- optionally, the optimizer state, the iteration, the training arguments and any extras.

A checkpoint may carry a judge for the search in `extra["judge"]` (`judge.py`, `model.Judge`): a second
network that predicts how strong a board will be some turns on. `load` builds it and hangs it on the
model as `model.judge` (outside its parameters and its `state_dict`, so the model trains and saves as
it did without one).

`load` refuses a checkpoint whose feature spec doesn't match this code's, because its inputs or
actions would mean something else. The one exception: a transformer whose player vector is shorter
only by blocks appended to it since (`APPENDED_PLAYER_DIMS`) gets zero columns for them and scores as
it did.
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

import torch

from . import explore
from .actions import ACTION_SPACE_SIZE
from .card_features import STATIC_DIM
from .device import cpu_state_dict, to_cpu
from .features import NUM_SLOTS, PLAYER_DIM, SLOT_NUM_DIM, VOCAB_SIZE
from .model import BattlegroundsMLP, Judge
from .phases import PhaseNets
from .transformer import EntityTransformer

# What a model's inputs and outputs mean. A model only works with the code that encodes them.
FEATURE_SPEC: dict[str, int] = {
    "player_dim": PLAYER_DIM,
    "num_slots": NUM_SLOTS,
    "slot_num_dim": SLOT_NUM_DIM,
    "vocab_size": VOCAB_SIZE,
    "action_space": ACTION_SPACE_SIZE,
    # The static card features' width (`card_features.py`); checkpoints saved before it existed
    # don't have it and are only checked on the other keys.
    "static_dim": STATIC_DIM,
}

# Older `player_dim`s whose layout today's player vector extends by appending, so a transformer
# saved with one loads with zero columns for the new inputs. 203: before the late counters. Any
# other width is refused.
APPENDED_PLAYER_DIMS: tuple[int, ...] = (203,)

MODELS: dict[str, type[torch.nn.Module]] = {
    "BattlegroundsMLP": BattlegroundsMLP,
    "EntityTransformer": EntityTransformer,
    "PhaseNets": PhaseNets,
}
# The class each `model.config["arch"]` builds (a config without one is an MLP's).
ARCHS: dict[str, type[torch.nn.Module]] = {
    "mlp": BattlegroundsMLP,
    "transformer": EntityTransformer,
    # Two networks as one player, by turn (`phases.py`).
    "phases": PhaseNets,
}


def model_from_config(config: dict[str, Any]) -> torch.nn.Module:
    """A fresh model from its `model.config` (the `(config, state_dict)` sources of `play.py`)."""
    return ARCHS[config.get("arch", "mlp")](**config)


def with_aux_heads(model: torch.nn.Module, n: int) -> torch.nn.Module:
    """A copy of `model` with `n` auxiliary heads: every weight of `model`, and a fresh `aux` layer
    (as the constructor makes it). Raises `ValueError` for a model that has heads, or a `PhaseNets`."""
    if isinstance(model, PhaseNets):
        raise ValueError("a PhaseNets has no aux heads of its own")
    if model.config.get("aux_heads", 0) > 0:
        raise ValueError(f"the model already has {model.config['aux_heads']} aux heads")
    grown = model_from_config({**model.config, "aux_heads": n})
    grown.to(next(model.parameters()).device)
    missing, unexpected = grown.load_state_dict(model.state_dict(), strict=False)
    assert set(missing) == {"aux.weight", "aux.bias"} and not unexpected, (missing, unexpected)
    grown.eval()
    if hasattr(model, "judge"):
        object.__setattr__(grown, "judge", model.judge)
    return grown


def save(
    path: str | os.PathLike[str],
    model: BattlegroundsMLP,
    optimizer: torch.optim.Optimizer | None = None,
    iteration: int = 0,
    args: dict[str, Any] | None = None,
    extra: dict[str, Any] | None = None,
) -> None:
    """Save `model` (and the training state) to `path`, atomically."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    ckpt = {
        "model_class": type(model).__name__,
        "model_config": dict(model.config),
        "model_state": cpu_state_dict(model),
        "feature_spec": dict(FEATURE_SPEC),
        "iteration": iteration,
        "args": dict(args or {}),
        "extra": dict(extra or {}),
    }
    if optimizer is not None:
        ckpt["optimizer_state"] = to_cpu(optimizer.state_dict())
    tmp = path.with_suffix(path.suffix + ".tmp")
    torch.save(ckpt, tmp)
    os.replace(tmp, path)


def _pad_player_inputs(ckpt: dict[str, Any], model: EntityTransformer, old_dim: int) -> None:
    """Widen a checkpoint saved with `player_dim` `old_dim` to `PLAYER_DIM`, in place: zero columns in
    every `player_in.weight` (the network's and a saved judge's) and in the optimizer's moments for
    it, so the network scores as it did and training goes on. `model` is a fresh one of the
    checkpoint's config, for the order of its parameters."""

    def pad(t: torch.Tensor) -> torch.Tensor:
        if t.ndim != 2 or t.shape[1] != old_dim:
            raise ValueError(f"expected a player_in tensor of width {old_dim}, got shape {tuple(t.shape)}")
        return torch.cat([t, t.new_zeros(t.shape[0], PLAYER_DIM - old_dim)], dim=1)

    states = [ckpt["model_state"]]
    judge = (ckpt.get("extra") or {}).get("judge")
    if judge:
        states.append(judge["state"])
    for state in states:
        for key in [k for k in state if k.endswith("player_in.weight")]:
            state[key] = pad(state[key])
    optimizer = ckpt.get("optimizer_state")
    if optimizer:
        # The optimizer's state is keyed by each parameter's place in its groups. A trainer's one
        # group is `model.parameters()`; its two (`explore.param_groups`) put `card_bias`, which
        # `parameters()` lists first, last.
        groups = optimizer["param_groups"]
        params = list(model.parameters())
        if len(groups) > 1:
            params = [p for group in explore.param_groups(model, 0.0, 0.0) for p in group["params"]]
        ids = [i for group in groups for i in group["params"]]
        place = next(k for k, p in enumerate(params) if p is model.player_in.weight)
        moments = optimizer["state"].get(ids[place], {})
        for key in ("exp_avg", "exp_avg_sq", "max_exp_avg_sq"):
            if key in moments:
                moments[key] = pad(moments[key])
    ckpt["feature_spec"] = dict(FEATURE_SPEC)


def load(path: str | os.PathLike[str]) -> tuple[BattlegroundsMLP, dict[str, Any]]:
    """Load the model saved at `path`. Returns `(model, checkpoint)`; the model is in eval mode."""
    ckpt = torch.load(path, map_location="cpu", weights_only=False)
    spec = ckpt.get("feature_spec")
    expected = {k: v for k, v in FEATURE_SPEC.items() if k != "static_dim" or (spec and k in spec)}
    old_dim = spec.get("player_dim") if spec else None
    appended = (
        old_dim in APPENDED_PLAYER_DIMS
        and spec == {**expected, "player_dim": old_dim}
        and MODELS.get(ckpt["model_class"]) is EntityTransformer
    )
    if spec != expected and not appended:
        diff = {k: (spec.get(k) if spec else None, v) for k, v in expected.items()}
        diff = {k: d for k, d in diff.items() if d[0] != d[1]}
        raise ValueError(f"{path}: trained on other features (checkpoint, now): {diff}")
    cls = MODELS[ckpt["model_class"]]
    model = cls(**ckpt["model_config"])
    if appended:
        _pad_player_inputs(ckpt, model, old_dim)
    model.load_state_dict(ckpt["model_state"])
    model.eval()
    saved = (ckpt.get("extra") or {}).get("judge")
    if saved:
        judge = Judge(model_from_config(saved["config"]))
        state = dict(saved["state"])
        if any(k.startswith("far.") for k in state):
            judge.far = Judge(model_from_config(saved["config"]))
        # A judge saved before `Judge.tempo` and `Judge.far_share` has neither: the prediction alone.
        for name in ("tempo", "far_share"):
            state.setdefault(name, getattr(judge, name))
        judge.load_state_dict(state)
        judge.eval()
        # Not a submodule: `object.__setattr__` keeps it out of the model's parameters.
        object.__setattr__(model, "judge", judge)
    return model, ckpt
