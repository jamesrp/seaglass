"""Live card texts (`seaglass_rl.humanplay.livecards`): the real texts of `match_replay texts`, fake
units."""

from __future__ import annotations

import types

import pytest

from seaglass_rl.humanplay import livecards, texts as texts_mod

BINARY = texts_mod.find_binary()
pytestmark = pytest.mark.skipif(BINARY is None, reason="match_replay is not built")

FIELDS = dict(
    card_id=0, name="", is_golden=False, is_spell=False, attack=0, health=0, stacks=0, charges=0,
    counter=0, avenge_counter=0, locked_turns=0, perm_stats=(0, 0), blood_gems_played=0,
    extra_deathrattles=0, end_of_turn_stats=0,
)


def unit(**kw):
    return types.SimpleNamespace(**{**FIELDS, **kw})


@pytest.fixture(scope="module")
def texts():
    return texts_mod.load()


def printed(texts, cid):
    text = texts.text(cid)
    assert text, cid
    return text


def run(texts, cid, u, pc=None):
    return livecards.RULES[cid](u, printed(texts, cid), pc or {})


def test_hopebringer_exact(texts):
    assert run(texts, 526, unit(stacks=2)) == (
        "Start of Combat: Give your minions +12/+9. (Permanently improves after a friendly minion loses Divine Shield!)"
    )
    assert run(texts, 526, unit(stacks=2, is_golden=True)) == (
        "Start of Combat: Give your minions +24/+18. (Permanently improves after a friendly minion loses Divine Shield!)"
    )


def test_spark_snapper_exact(texts):
    assert run(texts, 549, unit(stacks=1)) == (
        "Whenever you play a Mech, Magnetize a 4/4 Satellite to it and improve this."
    )
    assert run(texts, 549, unit(stacks=2, is_golden=True)) == (
        "Whenever you play a Mech, Magnetize a 12/12 Satellite to it and improve this."
    )


def test_wrathguard_exact(texts):
    # Deathrattle gives golden_mult + stacks.
    assert run(texts, 450, unit(stacks=2)) == (
        "Deathrattle: Give minions in the Tavern +6/+3 this game. Activate (1): Improve this."
    )
    assert run(texts, 450, unit(stacks=2, is_golden=True)) == (
        "Deathrattle: Give minions in the Tavern +8/+4 this game. Activate (1): Improve this."
    )


def test_counting_exact(texts):
    assert run(texts, 501, unit(counter=3)) == (
        "After you spend 4 more Gold, cast Easterly Winds (twice if Golden)."
    )
    assert run(texts, 10801, unit(counter=1)) == (
        "Whenever you get 4 Pirates, increase your maximum Gold by 1 (2 if Golden). (3 left!)"
    )


def test_stormer_scout_exact(texts):
    assert run(texts, 10203, unit(counter=2)) == (
        "When you sell this, your teammate gains 3 Gold. (Improves each turn!)"
    )
    assert run(texts, 10203, unit(counter=2, is_golden=True)).startswith("When you sell this, your teammate gains 6 Gold.")
    assert run(texts, 221, unit(counter=2)) == "When you sell this, Discover a Tier 3 minion. (Improves each turn!)"
    assert run(texts, 221, unit(counter=9, is_golden=True)).startswith("When you sell this, Discover two Tier 6 minions.")


def test_last_one_standing(texts):
    out = run(texts, 712, unit(stacks=1))
    assert out.startswith("Rally: Give a friendly minion of each type +20/+20 permanently and improve this. The minions")
    gold = run(texts, 712, unit(stacks=1, is_golden=True))
    assert "+20/+20 permanently and improve this, then again +30/+30." in gold


def test_pc_rules(texts):
    # Patch 37.2: Hooktusk starts at +2/+2, so two Golden minions make it +4/+4.
    assert run(texts, 615, unit(), {"golden_minions_played": 2}).count("+4/+4") == 1
    assert "+8/+8" in run(texts, 615, unit(is_golden=True), {"golden_minions_played": 2})
    assert "+5/+5." in run(texts, 444, unit(), {"cards_discarded": 3})
    assert "+10/+10." in run(texts, 444, unit(is_golden=True), {"cards_discarded": 3})
    assert "+8/+4." in run(texts, 518, unit(is_golden=True), {"tavern_spells_cast": 1})


def test_leviathan(texts):
    # Patch 37.2: +2 (+4 if Golden) Attack, +3 before.
    assert "+6 Attack" in run(texts, 532, unit(stacks=2))
    assert "+12 Attack" in run(texts, 532, unit(stacks=2, is_golden=True))


# Every rule: unchanged at the printed state, changed (and mentioning its number) otherwise.
CHANGED = {
    526: (unit(stacks=1), {}),
    549: (unit(stacks=1), {}),
    627: (unit(stacks=1), {}),
    613: (unit(stacks=1), {}),
    532: (unit(stacks=1), {}),
    450: (unit(stacks=1), {}),
    712: (unit(stacks=1), {}),
    10203: (unit(counter=1), {}),
    221: (unit(counter=1), {}),
    615: (unit(), {"golden_minions_played": 1}),
    444: (unit(), {"cards_discarded": 1}),
    518: (unit(), {"tavern_spells_cast": 1}),
    501: (unit(counter=1), {}),
    601: (unit(counter=1), {}),
    515: (unit(counter=1), {}),
    609: (unit(counter=1), {}),
    519: (unit(counter=1), {}),
    426: (unit(counter=1), {}),
    621: (unit(counter=1), {}),
    628: (unit(counter=1), {}),
    10801: (unit(counter=1), {}),
    337: (unit(counter=1), {}),
}


def test_every_rule_is_covered():
    assert set(CHANGED) == set(livecards.RULES)


@pytest.mark.parametrize("cid", sorted(livecards.RULES))
def test_unchanged_at_printed_state(texts, cid):
    for golden in (False, True):
        assert run(texts, cid, unit(is_golden=golden)) == printed(texts, cid)


@pytest.mark.parametrize("cid", sorted(livecards.RULES))
def test_changed_when_not_printed(texts, cid):
    u, pc = CHANGED[cid]
    assert run(texts, cid, u, pc) != printed(texts, cid)


def test_counter_edges(texts):
    # A finished threshold (Treasure Parrot) or a count past it keeps the printed text.
    assert run(texts, 337, unit(counter=35)) == printed(texts, 337)
    assert run(texts, 337, unit(counter=20)) == printed(texts, 337).replace("35 damage", "15 more damage")
    assert run(texts, 10801, unit(counter=4)) == printed(texts, 10801)


def test_unexpected_text_is_left_alone():
    for cid, rule in livecards.RULES.items():
        assert rule(unit(stacks=3, counter=2), "Something else.", {"cards_discarded": 2}) == "Something else."
