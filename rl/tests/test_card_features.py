"""The static per-card features (`seaglass_rl.card_features`) and the MLP that uses them."""

from __future__ import annotations

import numpy as np
import torch

from seaglass_rl.card_features import STATIC_DIM, TAG_DIM, TAG_NAMES, TEXT_DIM, static_card_table
from seaglass_rl.features import CARD_ID_TO_IDX, NUM_SLOTS, PLAYER_DIM, SLOT_NUM_DIM, VOCAB_SIZE
from seaglass_rl.actions import ACTION_SPACE_SIZE
from seaglass_rl.model import BattlegroundsMLP


def _tag(name: str) -> np.ndarray:
    return static_card_table()[:, TAG_NAMES.index(name)]


def test_table_shape_and_empty_row():
    table = static_card_table()
    assert table.shape == (VOCAB_SIZE, STATIC_DIM) == (VOCAB_SIZE, TAG_DIM + TEXT_DIM)
    assert table.dtype == np.float32
    assert not table[0].any(), "row 0 is 'no card'"


def test_tags_tell_effects_apart():
    battlecry, deathrattle = _tag("battlecry"), _tag("deathrattle")
    assert battlecry.sum() > 10 and deathrattle.sum() > 10
    only_bc = np.flatnonzero((battlecry == 1) & (deathrattle == 0))
    only_dr = np.flatnonzero((deathrattle == 1) & (battlecry == 0))
    assert len(only_bc) and len(only_dr)
    table = static_card_table()
    assert not np.array_equal(table[only_bc[0], :TAG_DIM], table[only_dr[0], :TAG_DIM])


def test_minion_template_tags():
    minion = _tag("minion")
    tiers = static_card_table()[:, [TAG_NAMES.index(f"tier_{t}") for t in range(1, 8)]]
    # Every minion has exactly one Tavern Tier, and only minions have one.
    np.testing.assert_array_equal(tiers.sum(1), minion)
    assert minion.sum() > 200
    assert (_tag("health")[minion == 1] > 0).all()
    assert _tag("taunt").sum() > 5 and _tag("divine_shield").sum() > 5
    assert _tag("tribe_beast").sum() > 10


def test_most_cards_have_a_text_embedding():
    text = static_card_table()[1:, TAG_DIM:]
    has_text = np.abs(text).sum(1) > 0
    assert has_text.mean() > 0.9, f"only {has_text.mean():.0%} of the vocabulary has a text embedding"


def test_cards_without_any_tag_are_rare():
    tags = static_card_table()[list(CARD_ID_TO_IDX.values()), :TAG_DIM]
    assert (tags.sum(1) == 0).mean() < 0.1


def _batch(rng: np.random.Generator, b: int):
    p = rng.normal(size=(b, PLAYER_DIM)).astype(np.float32)
    c = rng.integers(0, VOCAB_SIZE, size=(b, NUM_SLOTS)).astype(np.int64)
    n = rng.normal(size=(b, NUM_SLOTS, SLOT_NUM_DIM)).astype(np.float32)
    m = rng.random((b, ACTION_SPACE_SIZE)) < 0.3
    m[:, 0] = True
    return p, c, n, m


def test_mlp_static_features_forward_matches_act_batch():
    torch.manual_seed(0)
    model = BattlegroundsMLP(card_embed_dim=8, hidden_dim=32, static_features=True)
    assert model.static_features
    p, c, n, m = _batch(np.random.default_rng(0), 5)
    acts, lps, vals = model.act_batch(p, c, n, m, deterministic=True)
    with torch.no_grad():
        logits, value = model(torch.from_numpy(p), torch.from_numpy(c), torch.from_numpy(n), torch.from_numpy(m))
    log_probs = torch.log_softmax(logits, dim=-1).numpy()
    np.testing.assert_array_equal(acts, logits.argmax(-1).numpy())
    np.testing.assert_allclose(lps, log_probs[np.arange(5), acts], atol=1e-4)
    np.testing.assert_allclose(vals, value.numpy(), atol=1e-4)


def test_mlp_static_table_is_not_saved_and_reloads():
    model = BattlegroundsMLP(card_embed_dim=8, hidden_dim=32, static_features=True)
    state = model.state_dict()
    assert "static_table" not in state and "static_proj.weight" in state
    clone = BattlegroundsMLP(**model.config)
    clone.load_state_dict(state)
    p, c, n, m = _batch(np.random.default_rng(1), 3)
    args = [torch.from_numpy(x) for x in (p, c, n, m)]
    with torch.no_grad():
        torch.testing.assert_close(model(*args), clone(*args))


def test_static_features_make_similar_cards_start_similar():
    """With the embeddings zeroed, two cards' vectors differ only through their static rows."""
    model = BattlegroundsMLP(card_embed_dim=8, hidden_dim=32, static_features=True)
    with torch.no_grad():
        model.card_embed.weight.zero_()
        table = model.card_table()
    static = torch.from_numpy(static_card_table())
    same = [i for i in range(1, VOCAB_SIZE) if torch.equal(static[i], static[1])]
    for i in same:
        torch.testing.assert_close(table[i], table[1])
    assert not table[0].any()


def test_sampling_never_picks_a_masked_action():
    """Float32 cumulative sums can fall short of 1: the sampler must still stay on legal actions
    (the last action index, `dark_discovery`, was once picked when illegal)."""
    from seaglass_rl.model import sample_categorical

    rng = np.random.default_rng(0)
    probs = np.zeros((20000, ACTION_SPACE_SIZE), dtype=np.float32)
    probs[:, :3] = np.float32(1 / 3)  # sums to slightly less than 1 in float32
    acts = sample_categorical(probs, rng)
    assert acts.max() < 3
    assert set(np.unique(acts)) == {0, 1, 2}
    # A row whose only legal action is the first one.
    one = np.zeros((1000, ACTION_SPACE_SIZE), dtype=np.float32)
    one[:, 0] = 1.0
    assert (sample_categorical(one, rng) == 0).all()


def _embed_script():
    import importlib.util
    from pathlib import Path

    path = Path(__file__).resolve().parents[1] / "scripts" / "embed_card_text.py"
    spec = importlib.util.spec_from_file_location("embed_card_text", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_the_embedding_script_reads_every_timewarp_card():
    script = _embed_script()
    ids, texts = script.collect()
    text = dict(zip(ids, texts))
    from pathlib import Path

    table = (Path(__file__).resolve().parents[2] / "engine" / "src" / "timewarp" / "table.rs").read_text()
    timewarp = script.timewarp_texts(table)
    assert len(timewarp) == table.count("TimewarpData {") - table.count("pub struct TimewarpData {")
    assert all(text[cid].startswith(t.split(".")[0]) for cid, t in timewarp)
    # An escaped quote inside a text stays whole.
    assert any('"Deathrattle: Summon a Timewarped Nightmare."' in t for _, t in timewarp)


def test_regenerating_keeps_the_old_rows():
    """A card whose text is unchanged keeps its row; a new or changed one is mapped through the old
    rows' linear map (here exact: the old rows are a PCA of the same embedding)."""
    script = _embed_script()
    rng = np.random.default_rng(0)
    words = {}

    def fake_embed(texts):  # a fixed linear embedding of the words
        out = np.zeros((len(texts), 24))
        for r, t in enumerate(texts):
            for w in t.split():
                out[r] += words.setdefault(w, rng.normal(size=24))
        return out

    old_texts = [f"card {i} with {'buff ' * (i % 5)}and {i % 7} more words {i % 3}" for i in range(60)]
    old_ids = list(range(100, 160))
    old_emb = script.pca(fake_embed(old_texts), 8)
    now_ids = old_ids[1:] + [500, 501]  # card 100 left the engine; two new cards
    now = dict(zip(old_ids, old_texts))
    now[105] = old_texts[7]  # card 105's text changed to card 107's
    now[500], now[501] = old_texts[9], "a brand new card with buff and 2 more words 1"
    ids, emb, texts, summary = script.keep_old_rows(
        old_ids, old_emb, old_texts, now_ids, [now[c] for c in now_ids], fake_embed
    )
    row = dict(zip(ids, emb))
    assert summary["kept"] == 58 and summary["new"] == 2 and summary["changed"] == 1 and summary["gone_kept"] == 1
    assert summary["fit_rms"] < 1e-4 * summary["row_rms"]
    for i, cid in enumerate(old_ids):
        if cid != 105:
            assert np.array_equal(row[cid], old_emb[i])  # kept, card 100 included
    assert np.allclose(row[105], old_emb[7], atol=1e-4) and np.allclose(row[500], old_emb[9], atol=1e-4)
    assert dict(zip(ids, texts))[105] == old_texts[7]
