"""Card texts with the numbers of this copy of the card, as it acts NOW.

The printed rules text (`match_replay texts`) says "+4/+3 (+8/+6 if Golden)"; a Hopebringer that
improved twice gives +12/+9 (a Golden one +24/+18). A rule gets the engine's unit, the printed
text and the player's counters by name, and returns the text with the numbers replaced. At the
printed state (nothing improved, nothing counted) a rule returns the text unchanged, and so it does
when the text is not the one it expects: a wrong number is worse than the printed one.

Left out on purpose: the Tavern spell power and Blood Gem bonuses, Lockbox and locked countdowns,
effects kept on the player (`effect.stacks`: Goldrinn, Diremuck Forager), counters kept in the
player's effect table (`auras.counter`: Eternal Knight, Tasty Lobster) and everything whose stats
already show on the card ("for each ... wherever this is" auras).
"""

from __future__ import annotations

import re
from typing import Any, Callable, Mapping

Rule = Callable[[Any, str, Mapping[str, int]], str]


def _golden_mult(unit: Any) -> int:
    return 2 if getattr(unit, "is_golden", False) else 1


def _n(unit: Any, name: str) -> int:
    return int(getattr(unit, name, 0) or 0)


def _group(text: str, atk: int, hp: int, new_atk: int, new_hp: int, plus: bool = True) -> str:
    """Replace the first "+A/+H (+GA/+GH if Golden)" (no plus signs when `plus` is False)."""
    p = r"\+" if plus else ""
    pattern = rf"{p}{atk}/{p}{hp} \({p}{2 * atk}/{p}{2 * hp} if Golden\)"
    sign = "+" if plus else ""
    return re.sub(pattern, f"{sign}{new_atk}/{sign}{new_hp}", text, count=1)


def _scaled(atk: int, hp: int, plus: bool = True) -> Callable[[Any, str, Mapping[str, int]], str]:
    """A "+A/+H (+2A/+2H if Golden)" that multiplies by (1 + stacks)."""

    def rule(unit: Any, text: str, pc: Mapping[str, int]) -> str:
        stacks = _n(unit, "stacks")
        if stacks <= 0:
            return text
        mult = (1 + stacks) * _golden_mult(unit)
        return _group(text, atk, hp, atk * mult, hp * mult, plus)

    return rule


def _pc_scaled(atk: int, hp: int, counter: str, base: int) -> Rule:
    """A "+A/+H (+2A/+2H if Golden)" times `(base + player counter)` / `base`."""

    def rule(unit: Any, text: str, pc: Mapping[str, int]) -> str:
        n = int(pc.get(counter, 0) or 0)
        if n <= 0:
            return text
        mult = (base + n) * _golden_mult(unit)
        return _group(text, atk, hp, atk * mult // base, hp * mult // base)

    return rule


def _more(before: str, n: int, after: str) -> Rule:
    """"<before>N<after>" -> "<before>(N - counter) more<after>" while the count is under way."""

    def rule(unit: Any, text: str, pc: Mapping[str, int]) -> str:
        count = _n(unit, "counter")
        if not 0 < count < n:
            return text
        return text.replace(f"{before}{n}{after}", f"{before}{n - count} more{after}", 1)

    return rule


def wrathguard(unit: Any, text: str, pc: Mapping[str, int]) -> str:
    """Deathrattle gives (golden mult + stacks) times +2/+1."""
    stacks = _n(unit, "stacks")
    if stacks <= 0:
        return text
    mult = _golden_mult(unit) + stacks
    return _group(text, 2, 1, 2 * mult, mult)


def leviathan(unit: Any, text: str, pc: Mapping[str, int]) -> str:
    """+2 (+4 if Golden) Attack, times (1 + stacks) (Patch 37.2; +3 before)."""
    stacks = _n(unit, "stacks")
    if stacks <= 0:
        return text
    value = 2 * _golden_mult(unit) * (1 + stacks)
    return re.sub(r"\+2 \(\+4 if Golden\)", f"+{value}", text, count=1)


def last_one_standing(unit: Any, text: str, pc: Mapping[str, int]) -> str:
    """Rally buffs by 10 * (1 + stacks) and improves; a Golden one does it twice in a row."""
    stacks = _n(unit, "stacks")
    if stacks <= 0:
        return text
    first = 10 * (1 + stacks)
    out = text.replace("+10/+10", f"+{first}/+{first}", 1)
    if getattr(unit, "is_golden", False):
        second = 10 * (2 + stacks)
        return out.replace(" (twice if Golden)", f", then again +{second}/+{second}", 1)
    return out.replace(" (twice if Golden)", "", 1)


def gathering_stormer(unit: Any, text: str, pc: Mapping[str, int]) -> str:
    """Sold: the teammate gains (1 + counter) * golden mult Gold."""
    counter = _n(unit, "counter")
    if counter <= 0:
        return text
    gold = (1 + counter) * _golden_mult(unit)
    out = text.replace("your teammate gains 1 Gold.", f"your teammate gains {gold} Gold.", 1)
    return re.sub(r" \(Golden BGDUO31_201_G, 10/2: 2 Gold\.\)", "", out, count=1)


def patient_scout(unit: Any, text: str, pc: Mapping[str, int]) -> str:
    """Discovers Tier (1 + counter), at most 6; twice if Golden."""
    counter = _n(unit, "counter")
    if counter <= 0:
        return text
    tier = min(1 + counter, 6)
    if getattr(unit, "is_golden", False):
        new = f"two Tier {tier} minions"
    else:
        new = f"a Tier {tier} minion"
    return text.replace("a (two if Golden) Tier 1 minion(s)", new, 1)


def doubloon_grifter(unit: Any, text: str, pc: Mapping[str, int]) -> str:
    """"(4 left!)" counts the Pirates got."""
    count = _n(unit, "counter")
    if not 0 < count < 4:
        return text
    return text.replace("(4 left!)", f"({4 - count} left!)", 1)


def treasure_parrot(unit: Any, text: str, pc: Mapping[str, int]) -> str:
    """Damage dealt so far (past the threshold it has triggered: the text stays)."""
    count = _n(unit, "counter")
    if not 0 < count < 35:
        return text
    return text.replace("deals 35 damage", f"deals {35 - count} more damage", 1)


RULES: dict[int, Rule] = {
    # Improve with the unit's own stacks.
    526: _scaled(4, 3),  # Hopebringer
    549: _scaled(2, 2, plus=False),  # Spark Snapper
    627: _scaled(4, 4),  # Ultraviolet Ascendant
    613: _scaled(1, 1),  # Harbinger Aphlass (Patch 37.2: +1/+1, was +2/+1)
    532: leviathan,  # Lurking Leviathan
    450: wrathguard,  # Sacrificial Wrathguard
    712: last_one_standing,  # The Last One Standing
    10203: gathering_stormer,  # Gathering Stormer
    221: patient_scout,  # Patient Scout
    # Improve with a player counter.
    615: _pc_scaled(2, 2, "golden_minions_played", 2),  # Hooktusk, Master Marauder (Patch 37.2: +2/+2, was +1/+1)
    444: _pc_scaled(2, 2, "cards_discarded", 2),  # Parasitic Fleshling
    518: _pc_scaled(2, 1, "tavern_spells_cast", 1),  # Faceless Converter
    # Counting toward a trigger.
    501: _more("After you spend ", 7, " Gold"),  # Air Revenant
    601: _more("After you buy ", 3, " cards"),  # Auto Reveille
    515: _more("After you spend ", 5, " Gold"),  # Enterprising Escapee
    609: _more("After your hero takes ", 5, " damage"),  # Eredar Escapist
    519: _more("After you cast ", 3, " spells"),  # Felboar
    426: _more("Whenever you spend ", 5, " Gold"),  # Gunpowder Courier
    621: _more("After you spend ", 9, " Gold"),  # Sky Admiral Rogers
    628: _more("After you play ", 3, " Elementals"),  # Unbound Tempest
    10801: doubloon_grifter,  # Doubloon Grifter
    337: treasure_parrot,  # Treasure Parrot
}
