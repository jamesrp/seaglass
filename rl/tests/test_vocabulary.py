"""The RL card vocabulary is append-only (`engine/docs/trinkets.md` §8.2, `engine/src/vocab.rs`)."""

from __future__ import annotations

from pathlib import Path

import pytest
import seaglass

DATA = Path(__file__).parent / "data"


def _ids(name: str) -> list[int]:
    lines = (DATA / name).read_text().splitlines()
    return [int(line) for line in lines if line and not line.startswith("#")]


@pytest.mark.parametrize(
    "name",
    [
        # The trinkets' and Dark Gifts' first vocabulary.
        "card_ids_v1.txt",
        # Season 14's last (Patch 37.0.2): every net trained before the Patch 37.2 merge.
        "card_ids_v2.txt",
    ],
)
def test_the_card_vocabulary_only_grows_at_the_end(name: str) -> None:
    first = _ids(name)
    ids = seaglass.all_card_ids()
    assert ids[: len(first)] == first
    assert len(set(ids)) == len(ids)


def test_every_card_in_the_vocabulary_is_frozen() -> None:
    """A card the frozen order (`engine/src/vocab_order.txt`) does not list yet gets an index that
    depends on which other cards exist: append it to the file."""
    frozen = _ids("../../../engine/src/vocab_order.txt")
    ids = seaglass.all_card_ids()
    assert ids[: len(frozen)] == frozen
    missing = ids[len(frozen) :]
    assert not missing, f"append these ids to engine/src/vocab_order.txt: {missing}"
