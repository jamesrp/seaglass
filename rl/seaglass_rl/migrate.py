"""Carry a network across a change of the game's layout: Season 14's nets to Season 15 (Patch 37.2).

    python -m seaglass_rl.migrate OLD.pt NEW.pt [--from data/season14_spec.json]

The old layout is a spec file (`data/season14_spec.json`, exported from the Season 14 build): its
feature spec, card vocabulary, card tag names, action kinds and zones. Season 15's inputs and
actions grew by appending, so a checkpoint's weights are mapped by name and the rest is padded:

- `card_embed`: rows by card id (Patch 37.2's cards were added to the vocabulary before the heroes,
  so every hero row moved). A card new to the vocabulary starts at the mean of the old cards'
  rows, a new hero at the old heroes' mean: its static features (tags and text) tell it apart.
- `card_in`: the static features' tag columns by tag name and occurrence (Patch 37.2 inserted new
  hook and flag tags among them); a new tag's column starts at 0. The text columns are unchanged.
- `player_in`, `num_in`: the appended inputs (the Timewarp block, the late counters, the Resilient
  flag) get zero columns, so they change nothing until trained.
- `zone_embed`: rows by zone name; a new zone starts as a copy of an old one (`NEW_ZONES`: the
  Timewarp options look like shop minions).
- `type_embed`: rows by action kind; a new kind starts as a copy of an old one (`NEW_KINDS`: buying
  a Timewarp option as a Buy, leaving the Timewarp as End Turn).
- The card bonus state (`with_card_bonus`), if any: by card id, new cards at 0.

Everything else (the encoder, the critic, the action head) is copied. The optimizer state, a judge
and anything else tied to the old layout are dropped. On a decision with no new input set and only
cards whose tags and text did not change, the migrated net scores every old action as the old net
did.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import torch

from . import checkpoint
from .actions import ACTION_KINDS, ACTION_SPACE_SIZE
from .card_features import TAG_DIM, TAG_NAMES, TEXT_DIM
from .features import CARD_ID_TO_IDX, HERO_IDS, VOCAB_SIZE
from .transformer import CARD_BONUS_STATE, ZONE_NAMES

SEASON14_SPEC = Path(__file__).resolve().parent / "data" / "season14_spec.json"

# A zone or action kind the old layout lacks starts as a copy of this old one.
NEW_ZONES: dict[str, str] = {"timewarp_options": "shop"}
NEW_KINDS: dict[str, str] = {"buy_timewarp": "buy", "exit_timewarp": "end_turn"}


def load_spec(path: str | Path = SEASON14_SPEC) -> dict[str, Any]:
    return json.loads(Path(path).read_text())


def _tag_keys(names: list[str]) -> list[tuple[str, int]]:
    """Each tag as (name, occurrence): a name can appear twice (`activate` is a hook and a flag)."""
    seen: dict[str, int] = {}
    keys = []
    for name in names:
        keys.append((name, seen.get(name, 0)))
        seen[name] = seen.get(name, 0) + 1
    return keys


def _grown(name: str, old: int, new: int) -> None:
    if new < old:
        raise ValueError(f"{name} shrank from {old} to {new}: only appended layouts migrate")


def migrate_state(state: dict[str, torch.Tensor], config: dict[str, Any], spec: dict[str, Any]) -> dict[str, torch.Tensor]:
    """An `EntityTransformer`'s state dict in the old layout `spec` -> in this code's layout."""
    old_fs = spec["feature_spec"]
    old_vocab: list[int] = spec["vocab"]  # card ids in index order, from index 1
    old_tags: list[str] = spec["tag_names"]
    old_kinds: list[str] = spec["action_kinds"]
    old_zones: list[str] = spec["zone_names"]
    new_fs = checkpoint.FEATURE_SPEC
    for key in ("player_dim", "slot_num_dim", "vocab_size", "action_space", "num_slots"):
        _grown(key, old_fs[key], new_fs[key])
    if old_fs["static_dim"] != len(old_tags) + TEXT_DIM:
        raise ValueError(f"the spec's static_dim {old_fs['static_dim']} is not its tags plus {TEXT_DIM} text")

    out = dict(state)
    d = config["card_embed_dim"]

    # Cards: rows by id; new cards and heroes from the old means.
    old_idx = {cid: i + 1 for i, cid in enumerate(old_vocab)}
    emb = state["card_embed.weight"]
    if emb.shape[0] != old_fs["vocab_size"]:
        raise ValueError(f"card_embed has {emb.shape[0]} rows, the spec's vocabulary {old_fs['vocab_size']}")
    heroes = set(HERO_IDS)
    old_hero_rows = [i for cid, i in old_idx.items() if cid in heroes]
    old_card_rows = [i for cid, i in old_idx.items() if cid not in heroes]
    card_mean = emb[old_card_rows].mean(0)
    hero_mean = emb[old_hero_rows].mean(0) if old_hero_rows else card_mean
    new_emb = torch.zeros(VOCAB_SIZE, emb.shape[1], dtype=emb.dtype)
    for cid, i in CARD_ID_TO_IDX.items():
        j = old_idx.get(cid)
        new_emb[i] = emb[j] if j is not None else (hero_mean if cid in heroes else card_mean)
    out["card_embed.weight"] = new_emb

    def by_card(t: torch.Tensor) -> torch.Tensor:
        new = torch.zeros(VOCAB_SIZE, *t.shape[1:], dtype=t.dtype)
        for cid, i in CARD_ID_TO_IDX.items():
            j = old_idx.get(cid)
            if j is not None:
                new[i] = t[j]
        return new

    for name in CARD_BONUS_STATE:
        if name in state:
            out[name] = by_card(state[name])

    # The card input layer: [embedding | tags | text] columns, tags by name.
    w = state["card_in.weight"]
    if config.get("static_features", True):
        if w.shape[1] != d + old_fs["static_dim"]:
            raise ValueError(f"card_in is {w.shape[1]} wide, expected {d} + {old_fs['static_dim']}")
        new_w = torch.zeros(w.shape[0], d + TAG_DIM + TEXT_DIM, dtype=w.dtype)
        new_w[:, :d] = w[:, :d]
        old_tag_col = {key: d + k for k, key in enumerate(_tag_keys(old_tags))}
        for k, key in enumerate(_tag_keys(TAG_NAMES)):
            if key in old_tag_col:
                new_w[:, d + k] = w[:, old_tag_col[key]]
        new_w[:, d + TAG_DIM :] = w[:, d + len(old_tags) :]
        out["card_in.weight"] = new_w

    # Appended inputs: zero columns.
    for name, key in (("player_in.weight", "player_dim"), ("num_in.weight", "slot_num_dim")):
        w = state[name]
        if w.shape[1] != old_fs[key]:
            raise ValueError(f"{name} is {w.shape[1]} wide, the spec's {key} {old_fs[key]}")
        out[name] = torch.cat([w, torch.zeros(w.shape[0], new_fs[key] - w.shape[1], dtype=w.dtype)], 1)

    def by_name(t: torch.Tensor, old: list[str], new: list[str], seed: dict[str, str], what: str) -> torch.Tensor:
        if t.shape[0] != len(old):
            raise ValueError(f"{what}: {t.shape[0]} rows, the spec names {len(old)}")
        rows = []
        for name in new:
            src = name if name in old else seed.get(name)
            if src is None or src not in old:
                raise ValueError(f"{what}: no row for the new {name!r} (add it to the migration's table)")
            rows.append(t[old.index(src)])
        return torch.stack(rows)

    out["zone_embed.weight"] = by_name(state["zone_embed.weight"], old_zones, ZONE_NAMES, NEW_ZONES, "zones")
    out["type_embed.weight"] = by_name(state["type_embed.weight"], old_kinds, ACTION_KINDS, NEW_KINDS, "action kinds")
    return out


def migrate(src: str | Path, dst: str | Path, spec_path: str | Path = SEASON14_SPEC) -> dict[str, Any]:
    """Migrate the checkpoint at `src` (saved in the layout of `spec_path`) to this code's layout
    and save it at `dst`. Returns a summary."""
    spec = load_spec(spec_path)
    ckpt = torch.load(src, map_location="cpu", weights_only=False)
    if ckpt.get("model_class") != "EntityTransformer":
        raise ValueError(f"{src}: only an EntityTransformer migrates, not a {ckpt.get('model_class')}")
    if ckpt.get("feature_spec") != spec["feature_spec"]:
        raise ValueError(f"{src}: its feature spec {ckpt.get('feature_spec')} is not the spec file's {spec['feature_spec']}")
    config = dict(ckpt["model_config"])
    state = migrate_state(ckpt["model_state"], config, spec)
    config["vocab_size"] = VOCAB_SIZE
    config["num_actions"] = ACTION_SPACE_SIZE
    model = checkpoint.model_from_config(config)
    model.load_state_dict(state)  # strict: every weight accounted for
    extra = {k: v for k, v in (ckpt.get("extra") or {}).items() if k != "judge"}
    dropped = [k for k in ("optimizer_state",) if k in ckpt] + (["judge"] if (ckpt.get("extra") or {}).get("judge") else [])
    extra["migrated"] = {
        "from": str(src),
        "season": spec.get("season"),
        "feature_spec": spec["feature_spec"],
        "new_cards": sum(cid not in set(spec["vocab"]) for cid in CARD_ID_TO_IDX),
        "dropped": dropped,
    }
    checkpoint.save(dst, model, iteration=ckpt.get("iteration", 0), args=ckpt.get("args"), extra=extra)
    return extra["migrated"]


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("src", help="a checkpoint in the old layout")
    p.add_argument("dst", help="where to save it in this code's layout")
    p.add_argument("--from", dest="spec", default=str(SEASON14_SPEC), help="the old layout's spec file")
    args = p.parse_args()
    print(json.dumps(migrate(args.src, args.dst, args.spec)))


if __name__ == "__main__":
    main()
