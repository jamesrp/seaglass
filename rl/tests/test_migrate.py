"""Migrating a Season 14 checkpoint to Season 15's layout (`seaglass_rl.migrate`).

A Season 14 net is made here from a Season 15 one by cutting it to `data/season14_spec.json`'s
layout; migrating it back must put every old weight where it was, and fill the new rows as the
module says. (The check against the real Season 14 build, which can't run in this suite: on 414
decisions with only cards whose tags and text did not change, the migrated L2 and 0.68M nets score
every legal action as the old nets did, to 2e-5.)"""

from __future__ import annotations

import pytest
import torch

from seaglass_rl import checkpoint, migrate
from seaglass_rl.actions import ACTION_KINDS
from seaglass_rl.card_features import TAG_DIM, TAG_NAMES, TEXT_DIM
from seaglass_rl.features import CARD_ID_TO_IDX, HERO_IDS
from seaglass_rl.transformer import ZONE_NAMES, EntityTransformer

SPEC = migrate.load_spec()
SMALL = dict(d_model=32, layers=1, heads=2, ff=32, head_dim=16, card_embed_dim=8)


def _season14_checkpoint(tmp_path, model: EntityTransformer):
    """`model` cut to Season 14's layout, saved as a Season 14 checkpoint."""
    sd = {k: v.clone() for k, v in model.state_dict().items()}
    old_fs, d = SPEC["feature_spec"], model.config["card_embed_dim"]
    sd["card_embed.weight"] = torch.cat(
        [torch.zeros(1, d), torch.stack([sd["card_embed.weight"][CARD_ID_TO_IDX[c]] for c in SPEC["vocab"]])]
    )
    new_col = {key: d + k for k, key in enumerate(migrate._tag_keys(TAG_NAMES))}
    w = sd["card_in.weight"]
    tag_cols = [new_col[key] for key in migrate._tag_keys(SPEC["tag_names"])]
    sd["card_in.weight"] = torch.cat([w[:, :d], w[:, tag_cols], w[:, d + TAG_DIM :]], 1)
    sd["player_in.weight"] = sd["player_in.weight"][:, : old_fs["player_dim"]]
    sd["num_in.weight"] = sd["num_in.weight"][:, : old_fs["slot_num_dim"]]
    sd["zone_embed.weight"] = sd["zone_embed.weight"][[ZONE_NAMES.index(z) for z in SPEC["zone_names"]]]
    sd["type_embed.weight"] = sd["type_embed.weight"][[ACTION_KINDS.index(k) for k in SPEC["action_kinds"]]]
    path = tmp_path / "s14.pt"
    torch.save(
        {
            "model_class": "EntityTransformer",
            "model_config": {**model.config, "vocab_size": old_fs["vocab_size"], "num_actions": old_fs["action_space"]},
            "model_state": sd,
            "feature_spec": dict(old_fs),
            "iteration": 7,
            "args": {},
            "extra": {},
            "optimizer_state": {"state": {}},
        },
        path,
    )
    return path, sd


def test_a_season14_net_migrates_back_to_its_weights(tmp_path) -> None:
    torch.manual_seed(0)
    model = EntityTransformer(seed=0, kind_prior=True, value_places=8, **SMALL)
    path, old = _season14_checkpoint(tmp_path, model)
    summary = migrate.migrate(path, tmp_path / "s15.pt")
    assert summary["dropped"] == ["optimizer_state"] and summary["new_cards"] > 300
    new, ckpt = checkpoint.load(tmp_path / "s15.pt")  # this code's feature spec
    assert ckpt["iteration"] == 7 and ckpt["extra"]["migrated"]["season"] == 14
    orig, got = model.state_dict(), new.state_dict()

    # Old cards and heroes: their rows; new ones: the old cards' (heroes') mean.
    old_ids = set(SPEC["vocab"])
    for cid, i in CARD_ID_TO_IDX.items():
        if cid in old_ids:
            assert torch.equal(got["card_embed.weight"][i], orig["card_embed.weight"][i])
    heroes = set(HERO_IDS)
    card_rows = [1 + k for k, c in enumerate(SPEC["vocab"]) if c not in heroes]
    new_card = next(i for c, i in CARD_ID_TO_IDX.items() if c not in old_ids and c not in heroes)
    assert torch.allclose(got["card_embed.weight"][new_card], old["card_embed.weight"][card_rows].mean(0))

    # Tags by name and occurrence (both `activate` columns), new tags at 0, text unchanged.
    d = SMALL["card_embed_dim"]
    old_keys = set(migrate._tag_keys(SPEC["tag_names"]))
    for k, key in enumerate(migrate._tag_keys(TAG_NAMES)):
        want = orig["card_in.weight"][:, d + k] if key in old_keys else torch.zeros_like(orig["card_in.weight"][:, 0])
        assert torch.equal(got["card_in.weight"][:, d + k], want), key
    assert torch.equal(got["card_in.weight"][:, : d], orig["card_in.weight"][:, :d])
    assert torch.equal(got["card_in.weight"][:, d + TAG_DIM :], orig["card_in.weight"][:, d + TAG_DIM :])
    assert got["card_in.weight"].shape[1] == d + TAG_DIM + TEXT_DIM

    # Appended inputs: the old columns, then zeros.
    for name, key in (("player_in.weight", "player_dim"), ("num_in.weight", "slot_num_dim")):
        n = SPEC["feature_spec"][key]
        assert torch.equal(got[name][:, :n], orig[name][:, :n])
        assert not got[name][:, n:].any()

    # Zones and kinds by name; the new ones as copies.
    for name in SPEC["zone_names"]:
        assert torch.equal(got["zone_embed.weight"][ZONE_NAMES.index(name)], orig["zone_embed.weight"][ZONE_NAMES.index(name)])
    for name, src in migrate.NEW_ZONES.items():
        assert torch.equal(got["zone_embed.weight"][ZONE_NAMES.index(name)], orig["zone_embed.weight"][ZONE_NAMES.index(src)])
    for name, src in migrate.NEW_KINDS.items():
        assert torch.equal(got["type_embed.weight"][ACTION_KINDS.index(name)], orig["type_embed.weight"][ACTION_KINDS.index(src)])
    for name in SPEC["action_kinds"]:
        assert torch.equal(got["type_embed.weight"][ACTION_KINDS.index(name)], orig["type_embed.weight"][ACTION_KINDS.index(name)])

    # Everything else as it was.
    special = {"card_embed.weight", "card_in.weight", "player_in.weight", "num_in.weight", "zone_embed.weight", "type_embed.weight"}
    for k in orig:
        if k not in special:
            assert torch.equal(got[k], orig[k]), k


def test_only_a_checkpoint_of_the_spec_migrates(tmp_path) -> None:
    model = EntityTransformer(seed=1, **SMALL)
    checkpoint.save(tmp_path / "now.pt", model)  # already Season 15
    with pytest.raises(ValueError, match="feature spec"):
        migrate.migrate(tmp_path / "now.pt", tmp_path / "out.pt")
