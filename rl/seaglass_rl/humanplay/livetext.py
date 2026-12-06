"""A card's rules text with the numbers it will use now, as the game's own cards show them.

The printed texts (`match_replay texts`) carry the base numbers. This module puts in:

- the Tavern spell bonus (`spell_bonus_atk/hp`, from Intrepid Botanist, Shoalfin Mystic, ...) on
  Tavern spells and their Choose One options: each `+A/+H` the spell's code passes to
  `spell_stat_buff` (`stat_buffs` in the texts) gets the bonus, in the text and in an option's name
  ("Alliance Flag (+1/+3)");
- the Blood Gem bonus on Blood Gems;
- a Lockbox's or locked card's countdown;
- the per-card rules of `livecards.RULES` (minions that improve or count toward something).

At the printed state every function returns the printed text.
"""

from __future__ import annotations

import re
from typing import Any, Mapping

import seaglass

from .livecards import RULES

PLAYER_COUNTERS = list(seaglass.player_counter_names())
BLOOD_GEM = 950


def player_counters(obs: Any) -> dict[str, int]:
    """The player's counters by name (`seaglass.player_counter_names()`)."""
    return dict(zip(PLAYER_COUNTERS, obs.player_counters))


def _plus(atk: int, hp: int) -> str:
    """`+A/+H`, or `+A Attack` / `+H Health` when the other one is 0."""
    if hp == 0:
        return f"+{atk} Attack"
    if atk == 0:
        return f"+{hp} Health"
    return f"+{atk}/+{hp}"


def with_spell_bonus(text: str, buffs: list[list[int]] | list[tuple[int, int]], bonus: tuple[int, int]) -> str:
    """`text` with each printed `+A/+H` of `buffs` (or `+A Attack`, `+H Health`) plus `bonus`."""
    if not text or not buffs or bonus == (0, 0):
        return text
    swaps: dict[str, str] = {}
    for atk, hp in buffs:
        swaps[_plus(atk, hp)] = _plus(atk + bonus[0], hp + bonus[1])
    # One pass, so a new number is never read again as a printed one.
    pattern = "|".join(rf"(?<![\d/+]){re.escape(old)}(?![\d/])" for old in sorted(swaps, key=len, reverse=True))
    return re.sub(pattern, lambda m: swaps[m.group(0)], text)


def _turns(n: int) -> str:
    return f"{n} turn" if n == 1 else f"{n} turns"


def live_text(u: Any, text: str | None, buffs: Any, pc: Mapping[str, int] | None) -> str | None:
    """The rules text of unit `u` (printed: `text`) with the numbers it will use now. `pc`: the
    owner's counters by name, None for another player's card (only its own state is used then)."""
    if not text:
        return text
    pc = pc or {}
    if buffs:
        text = with_spell_bonus(text, buffs, (pc.get("spell_bonus_atk", 0), pc.get("spell_bonus_hp", 0)))
    if u.card_id == BLOOD_GEM:
        atk, hp = 1 + pc.get("blood_gem_bonus_atk", 0), 1 + pc.get("blood_gem_bonus_hp", 0)
        if (atk, hp) != (1, 1):
            text = text.replace("+1/+1, plus your Blood Gem bonuses", f"+{atk}/+{hp} (your Blood Gem bonuses included)", 1)
    locked = getattr(u, "locked_turns", 0) or 0
    if locked > 0:
        new, n = re.subn(r"\bin \d+ turns?\b", f"in {_turns(locked)}", text, count=1)
        text = new if n else f"{text} (Locked: {_turns(locked)} left.)"
    rule = RULES.get(u.card_id)
    if rule is not None:
        try:
            text = rule(u, text, pc)
        except Exception:  # a rule must never break the page; the text stays as it was
            pass
    return text


def live_name(u: Any, buffs: Any, pc: Mapping[str, int] | None) -> str:
    """A Choose One option's name with its numbers ("Alliance Flag (+1/+4)")."""
    if not buffs or not pc:
        return u.name
    return with_spell_bonus(u.name, buffs, (pc.get("spell_bonus_atk", 0), pc.get("spell_bonus_hp", 0)))
