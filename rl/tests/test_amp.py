"""Mixed precision (`--amp`): the models' forwards under autocast keep float32 logits and the masked
actions out, `ppo_update(amp=...)` trains, "off" is the plain path, and `pick_amp` validates."""

from __future__ import annotations

import numpy as np
import pytest
import torch

from seaglass_rl.device import AMP_ENV, add_amp_arg, pick_amp
from seaglass_rl.model import BattlegroundsMLP
from seaglass_rl.play import GameSpec, LobbyConfig, PlayOptions, play_games
from seaglass_rl.ppo import build_batch, ppo_update
from seaglass_rl.transformer import EntityTransformer

SMALL = dict(d_model=32, layers=2, heads=2, ff=64, head_dim=32, card_embed_dim=8)
CPU = torch.device("cpu")


@pytest.fixture(scope="module")
def trajs() -> list[dict]:
    config = LobbyConfig(players=4, max_turns=6)
    specs = [GameSpec(seed=s, controllers=["heuristic"] * 4) for s in range(2)]
    results = play_games(config, specs, {}, PlayOptions(pack=True), record=("heuristic",))
    return [t for r in results for t in r.trajectories]


@pytest.fixture(scope="module")
def obs(trajs) -> tuple[torch.Tensor, ...]:
    from seaglass_rl import packing

    b = build_batch(trajs, 0.97, 0.95)
    rows = np.arange(min(32, b["actions"].shape[0]))
    feats = torch.from_numpy(packing.unpack_rows(b["num_ptr"], b["num_idx"], b["num_val"], rows))
    mask = torch.from_numpy(packing.unpack_mask(b["mask_bits"], rows))
    return b["player_vec"][rows], b["slot_card_ids"][rows], feats, mask


def _models() -> dict[str, torch.nn.Module]:
    from seaglass_rl.transformer import with_play_target

    def tr(**kw) -> EntityTransformer:
        torch.manual_seed(0)
        m = EntityTransformer(seed=0, **SMALL, **kw)
        with torch.no_grad():
            m.actor_out.weight.normal_(std=1.0)
        return m.eval()

    torch.manual_seed(0)
    return {
        "plain": tr(),
        "play_target": with_play_target(tr()).eval(),
        "card_bonus": tr(card_bonus=True),
        "places8_prior": tr(value_places=8, kind_prior=True),
        "mlp": BattlegroundsMLP(hidden_dim=32, card_embed_dim=4, seed=0, kind_prior=True, value_places=8).eval(),
    }


@pytest.mark.parametrize("name", ["plain", "play_target", "card_bonus", "places8_prior", "mlp"])
def test_autocast_forward(name, obs) -> None:
    model = _models()[name]
    pv, ci, nf, mk = obs
    with torch.no_grad():
        ref, ref_v = model(pv, ci, nf, mk)
        with torch.autocast("cpu", dtype=torch.bfloat16):
            logits, value = model(pv, ci, nf, mk)
    assert logits.dtype == torch.float32 and value.dtype == torch.float32
    assert logits[~mk].max() <= -1e8
    assert torch.isfinite(logits[mk]).all()
    diff = (torch.softmax(logits, -1) - torch.softmax(ref, -1)).abs().max()
    assert diff < 0.05, float(diff)


@pytest.fixture
def small_batch(trajs) -> dict:
    return build_batch(trajs, 0.97, 0.95)


def _update(amp: str | None, batch: dict, seed: int = 0) -> tuple[dict, list[torch.Tensor]]:
    torch.manual_seed(seed)
    model = EntityTransformer(seed=seed, kind_prior=True, **SMALL)
    opt = torch.optim.Adam(model.parameters(), lr=1e-3)
    torch.manual_seed(seed + 1)
    kw = {} if amp is None else {"amp": amp}
    stats = ppo_update(model, opt, batch, epochs=1, minibatch_size=64, target_kl=None, **kw)
    return stats, [p.detach().clone() for p in model.parameters()]


def test_ppo_update_bf16_trains(small_batch) -> None:
    torch.manual_seed(0)
    start = [p.detach().clone() for p in EntityTransformer(seed=0, kind_prior=True, **SMALL).parameters()]
    stats, params = _update("bf16", small_batch)
    for k in ("policy_loss", "value_loss", "entropy", "kl"):
        assert np.isfinite(stats[k]), k
    assert any(not torch.equal(a, b) for a, b in zip(start, params))


def test_ppo_update_off_is_the_plain_path(small_batch) -> None:
    s0, p0 = _update(None, small_batch)
    s1, p1 = _update("off", small_batch)
    assert s0 == s1
    assert all(torch.equal(a, b) for a, b in zip(p0, p1))


def test_ppo_update_rejects_unknown_amp(small_batch) -> None:
    with pytest.raises(ValueError):
        _update("fp8", small_batch)


def test_pick_amp(monkeypatch) -> None:
    monkeypatch.delenv(AMP_ENV, raising=False)
    assert pick_amp(None, CPU) == "off"
    assert pick_amp("off", CPU) == "off"
    assert pick_amp("bf16", CPU) == "bf16"
    for dev in ("cuda", "mps"):
        d = torch.device(dev)
        assert [pick_amp(m, d) for m in ("off", "bf16", "fp16")] == ["off", "bf16", "fp16"]
    with pytest.raises(ValueError):
        pick_amp("bogus", CPU)
    monkeypatch.setenv(AMP_ENV, "bf16")
    assert pick_amp(None, CPU) == "bf16"
    try:
        with torch.autocast("cpu", dtype=torch.float16):
            torch.zeros(2, 2) @ torch.zeros(2, 2)
        assert pick_amp("fp16", CPU) == "fp16"
    except Exception:
        with pytest.raises(ValueError):
            pick_amp("fp16", CPU)


def test_add_amp_arg(monkeypatch) -> None:
    import argparse

    monkeypatch.delenv(AMP_ENV, raising=False)
    p = argparse.ArgumentParser()
    add_amp_arg(p)
    assert p.parse_args([]).amp == "off"
    assert p.parse_args(["--amp", "fp16"]).amp == "fp16"
    with pytest.raises(SystemExit):
        p.parse_args(["--amp", "x"])


def test_train_lobby_amp_flag(tmp_path) -> None:
    """`train_lobby --amp bf16` trains on the CPU; `train_search` refuses it; a bad mode stops."""
    import json

    from seaglass_rl import train_lobby, train_search

    fast = ["--players", "8", "--games", "2", "--workers", "0", "--threads", "1", "--eval-ladder", "heuristic",
            "--eval-games", "2", "--max-turns", "6", "--device", "cpu", "--minibatch", "256",
            "--model", "transformer", "--iterations", "1"]  # fmt: skip
    run = tmp_path / "run"
    train_lobby.main(["--run-dir", str(run), "--amp", "bf16", *fast])
    rows = [json.loads(line) for line in (run / "log.jsonl").read_text().splitlines()]
    assert len(rows) == 1 and np.isfinite(rows[0]["policy_loss"]) and np.isfinite(rows[0]["value_loss"])
    with pytest.raises(SystemExit):
        train_search.main(["--run-dir", str(tmp_path / "s"), "--amp", "bf16", *fast])
    with pytest.raises(SystemExit):
        train_lobby.main(["--run-dir", str(tmp_path / "bad"), "--amp", "fp8", *fast])
