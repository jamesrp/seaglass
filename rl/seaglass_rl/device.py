"""Where training runs (`--device`) and how much of the machine it takes (`--workers`, `--threads`).

Self-play always runs on the CPU, in worker processes (the models' NumPy fast paths). Only the
gradient updates move to an accelerator. `--device auto`, the default, picks CUDA, then Apple's
Metal GPU (MPS), then the CPU.

Each default can be set for the whole machine with an environment variable, for example while
another job shares it:

    export SEAGLASS_DEVICE=cpu      # auto, cpu, mps, cuda or cuda:N
    export SEAGLASS_WORKERS=4       # self-play worker processes
    export SEAGLASS_THREADS=2       # torch threads in the trainer process
    export SEAGLASS_MAX_LOBBIES=16  # lobbies one worker plays at once (default: its whole share)
    export SEAGLASS_AMP=bf16        # off, bf16 or fp16: mixed precision for the update (default: off)

Without them, workers and threads default to half the CPU cores (threads at most 8). A flag on the
command line wins over both.
"""

from __future__ import annotations

import argparse
import os
from typing import Any

import torch

DEVICE_ENV = "SEAGLASS_DEVICE"
WORKERS_ENV = "SEAGLASS_WORKERS"
THREADS_ENV = "SEAGLASS_THREADS"
MAX_LOBBIES_ENV = "SEAGLASS_MAX_LOBBIES"
AMP_ENV = "SEAGLASS_AMP"

DEVICE_HELP = (
    "where the updates run: auto (CUDA, then MPS, then CPU), cpu, mps, cuda or cuda:N "
    f"(default: ${DEVICE_ENV}, else auto)"
)


def mps_available() -> bool:
    """Whether Apple's Metal GPU backend can run here."""
    mps = getattr(torch.backends, "mps", None)
    return bool(mps is not None and mps.is_available())


def pick_device(name: str | None = None) -> torch.device:
    """The device `name` names: `auto`, `cpu`, `mps`, `cuda` or `cuda:N`. With `None`,
    `$SEAGLASS_DEVICE`, else `auto`. Raises `ValueError` for a device this machine doesn't have."""
    if name is None:
        name = os.environ.get(DEVICE_ENV) or "auto"
    name = name.strip().lower()
    if name == "auto":
        if torch.cuda.is_available():
            return torch.device("cuda")
        if mps_available():
            return torch.device("mps")
        return torch.device("cpu")
    try:
        device = torch.device(name)
    except RuntimeError as e:
        raise ValueError(f"unknown device {name!r} (auto, cpu, mps, cuda or cuda:N)") from e
    if device.type == "cuda" and not torch.cuda.is_available():
        raise ValueError(f"device {name!r}: CUDA is not available on this machine")
    if device.type == "mps" and not mps_available():
        raise ValueError(f"device {name!r}: MPS (Apple's Metal GPU) is not available on this machine")
    if device.type not in ("cpu", "cuda", "mps"):
        raise ValueError(f"unsupported device {name!r} (auto, cpu, mps, cuda or cuda:N)")
    return device


def add_device_arg(p: argparse.ArgumentParser) -> None:
    """`--device` (`pick_device(args.device)` resolves it)."""
    p.add_argument("--device", default=None, help=DEVICE_HELP)


AMP_MODES = ("off", "bf16", "fp16")

AMP_HELP = (
    "mixed precision (autocast) for the PPO update: off (float32, the default), bf16 (bfloat16; suits "
    "CUDA) or fp16 (float16 with a loss scaler; suits MPS). Only the update uses it: self-play stays "
    f"float32, and the losses are always computed in float32 (default: ${AMP_ENV}, else off)"
)


def add_amp_arg(p: argparse.ArgumentParser) -> None:
    """`--amp` (`pick_amp(args.amp, device)` validates it)."""
    p.add_argument("--amp", choices=AMP_MODES, default=os.environ.get(AMP_ENV) or "off", help=AMP_HELP)


def _cpu_autocast_ok(dtype: torch.dtype) -> bool:
    try:
        with torch.autocast("cpu", dtype=dtype, enabled=True):
            torch.zeros(2, 2) @ torch.zeros(2, 2)
        return True
    except Exception:
        return False


def pick_amp(name: str | None, device: torch.device) -> str:
    """The mixed-precision mode `name` names (`off`, `bf16` or `fp16`) for `device`. With `None`,
    `$SEAGLASS_AMP`, else `off`. Raises `ValueError` for an unknown name or one `device` can't run:
    bf16 runs on CUDA, MPS and CPU; fp16 on CUDA and MPS, and on the CPU only where autocast
    supports it."""
    if name is None:
        name = os.environ.get(AMP_ENV) or "off"
    name = name.strip().lower()
    if name not in AMP_MODES:
        raise ValueError(f"unknown amp mode {name!r} (off, bf16 or fp16)")
    if name == "fp16" and device.type == "cpu" and not _cpu_autocast_ok(torch.float16):
        raise ValueError("fp16 autocast is not supported on the CPU here: use bf16")
    return name


def _env_count(name: str) -> int | None:
    raw = os.environ.get(name, "").strip()
    if not raw:
        return None
    try:
        n = int(raw)
    except ValueError:
        raise ValueError(f"${name} must be a positive integer, not {raw!r}") from None
    if n < 1:
        raise ValueError(f"${name} must be a positive integer, not {raw!r}")
    return n


def cpu_count() -> int:
    return os.cpu_count() or 4


def default_workers(cap: int | None = None) -> int:
    """Self-play worker processes: `$SEAGLASS_WORKERS`, else half the CPU cores, at most `cap`
    (a trainer whose workers are heavy keeps its lower count)."""
    env = _env_count(WORKERS_ENV)
    if env is not None:
        return env
    n = max(1, cpu_count() // 2)
    return min(n, cap) if cap is not None else n


def default_threads() -> int:
    """Torch threads in the trainer process: `$SEAGLASS_THREADS`, else half the CPU cores, at
    most 8."""
    env = _env_count(THREADS_ENV)
    if env is not None:
        return env
    return max(1, min(8, cpu_count() // 2))


def max_lobbies() -> int | None:
    """The most lobbies one worker plays at once: `$SEAGLASS_MAX_LOBBIES`, else None (each worker
    plays its whole share of the games together). Memory grows with the lobbies in play, not with
    the workers: search games hold every line's Tavern, about 0.1 GB per lobby at peak, so 400
    search lobbies at once need 20 GB or more. A cap splits the games into more, smaller jobs."""
    return _env_count(MAX_LOBBIES_ENV)


def cpu_state_dict(model: torch.nn.Module) -> dict[str, torch.Tensor]:
    """A detached CPU copy of `model`'s weights, wherever it trains: what self-play workers,
    evaluation and checkpoints take."""
    return {k: v.detach().to("cpu", copy=True) for k, v in model.state_dict().items()}


def to_cpu(obj: Any) -> Any:
    """`obj` with every tensor in it moved to the CPU, through dicts, lists and tuples (e.g. an
    optimizer's `state_dict()`)."""
    if isinstance(obj, torch.Tensor):
        return obj.detach().to("cpu")
    if isinstance(obj, dict):
        return {k: to_cpu(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return type(obj)(to_cpu(v) for v in obj)
    return obj


def empty_cache(device: torch.device) -> None:
    """Give the accelerator's cached memory back (e.g. after an update, before self-play). A no-op
    on the CPU."""
    if device.type == "cuda":
        torch.cuda.empty_cache()
    elif device.type == "mps":
        torch.mps.empty_cache()
