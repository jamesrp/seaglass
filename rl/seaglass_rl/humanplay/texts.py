"""The engine's rules texts and target kinds, from `match_replay texts` (optional).

The cards' text, what an Activate or a Hero Power targets, and the heroes', trinkets' and Dark Gifts'
texts live in the engine's data, and Python has no binding for them. Without the binary the game
still runs, with names only.
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
from pathlib import Path
from typing import Any

BUILD = "cargo build --release --manifest-path tools/Cargo.toml --bin match_replay"

# `ActivateTargetKind` (engine/src/cards/mod.rs) -> the zone of the target.
ZONES = {
    "None": "none",
    "BoardOther": "board",
    "BoardOtherUndead": "board",
    "BoardOtherMurloc": "board",
    "BoardAny": "board",
    "BoardBattlecry": "board",
    "BoardRally": "board",
    "HandCard": "hand",
    "ShopCard": "shop",
    "BoardOrShopMinion": "board_or_shop",
    "PairSide": "pair",
}


# Rules text of the tokens whose sources have no text paragraph (`match_replay texts` gives None),
# by name, written from their code in `engine/src/cards/tokens.rs` and the cards that make them.
TOKEN_TEXT = {
    "Blue Chromadrake": "Battlecry: Get a random 2-Cost Tavern spell (two if Golden).",
    "Black Chromadrake": "Battlecry: Your Tavern spells give an extra +1 (+2 if Golden) Health this game.",
    "Red Chromadrake": "Battlecry: Your Tavern spells give an extra +1 (+2 if Golden) Attack this game.",
    "Green Chromadrake": "Battlecry: Give your Dragons +1/+3 (+2/+6 if Golden).",
    "Bronze Chromadrake": "Battlecry: Give your Dragons +3/+1 (+6/+2 if Golden).",
    "Bananas": "Give a minion +1/+1.",
    "Big Banana": "Give a minion +2/+2.",
    "Consolation Coin": "Gain 1 Gold.",
    "Beetle": "No ability (Beetle buffs make new ones bigger).",
    "Microbot": "No ability.",
    "Skeleton": "No ability.",
    "Bat": "No ability.",
    "Water Droplet": "No ability.",
    "Aberrant Tentacle": "Taunt.",
    "Half-Shell": "Taunt.",
    "Helping Hand": "Reborn.",
    "Satellite": "Magnetic.",
    "Sewer Rat": "Deathrattle: Summon a 2/3 (4/6 if Golden) Half-Shell with Taunt.",
    "Fishbait": "Can't gain stats. Deathrattle: Give its killer +5/+5 (+10/+10 if Golden).",
    "Demon Fodder": "Feeds itself to a friendly Demon on Refresh.",
    "Magicfin Apprentice": "Battlecry: Cast the Tavern spell it was taught (twice if Golden). Can't be tripled.",
    "Blood Golem": "Summoned by Jailbird Juggernaut with its stats.",
    "Fish of N'Zoth": "Gains the Deathrattles of friendly minions that die in combat.",
    "Sneed's New Shredder": "Deathrattle: Summon the highest-Health minion from your hand with Divine Shield for this combat.",
    "Amalgam": "It has every minion type.",
    "Deserted Golem": "Summoned by the Dark Gift Golemancy with the dying minion's stats.",
    "C'Thun": "Deity. After this awakens, split its stats among your other minions.",
    "Y'Shaarj": "Deity. Deathrattle: Summon your first 2 Aberrations that died this combat with their highest stats.",
}


def repo_root() -> Path:
    return Path(__file__).resolve().parents[3]


def find_binary() -> str | None:
    """`$SEAGLASS_MATCH_REPLAY`, else `target/release/match_replay` of the repo, else the PATH's."""
    env = os.environ.get("SEAGLASS_MATCH_REPLAY")
    if env:
        return env if os.path.isfile(env) else None
    built = repo_root() / "target" / "release" / "match_replay"
    if built.is_file():
        return str(built)
    return shutil.which("match_replay")


class Texts:
    """The tables of `match_replay texts`; every lookup is None when they are missing."""

    def __init__(self, data: dict[str, Any] | None = None, note: str | None = None) -> None:
        self.data = data or {}
        # A line to show the player when the tables are missing or do not match the engine.
        self.note = note

    @property
    def available(self) -> bool:
        return bool(self.data)

    def _get(self, table: str, key: int) -> dict[str, Any] | None:
        return self.data.get(table, {}).get(str(key))

    def card(self, card_id: int) -> dict[str, Any] | None:
        return self._get("cards", card_id)

    def text(self, card_id: int, golden: bool = False) -> str | None:
        """A card's rules text; a Golden Timewarped minion has its own."""
        card = self.card(card_id)
        if not card:
            return None
        return (golden and card.get("golden_text")) or card.get("text")

    def stat_buffs(self, card_id: int) -> list[list[int]]:
        """The printed `[atk, hp]` of a Tavern spell's stat buffs, which the spell bonus adds to."""
        card = self.card(card_id)
        return card.get("stat_buffs", []) if card else []

    def activate_zone(self, card_id: int) -> str | None:
        """The zone a minion's Activate targets (`ZONES`), None if the table is missing."""
        card = self.card(card_id)
        return ZONES.get(card["activate"]) if card else None

    def board_target(self, card_id: int) -> bool | None:
        """Whether a spell needs a minion of the board as its target, None if unknown."""
        card = self.card(card_id)
        return card["board_target"] if card else None

    def hero(self, hero_id: int) -> dict[str, Any] | None:
        return self._get("heroes", hero_id)

    def power(self, power_id: int) -> dict[str, Any] | None:
        return self._get("powers", power_id)

    def power_zone(self, power_id: int) -> str | None:
        power = self.power(power_id)
        return ZONES.get(power["target"]) if power else None

    def trinket(self, trinket_id: int) -> dict[str, Any] | None:
        return self._get("trinkets", trinket_id)

    def gift(self, gift_id: int) -> dict[str, Any] | None:
        return self._get("gifts", gift_id)

    def dark_discovery_price(self) -> int | None:
        return self.data.get("dark_discovery", {}).get("price")


_CACHE: dict[str, Texts] = {}


def same_engine(a: str | None, b: str) -> bool:
    """Whether engine versions `a` and `b` (`0.1.0+<commit>`) have the same engine: the same
    string, or two commits of this checkout with no change under `engine/` between them (a
    `git pull` that changed only Python or the tools needs no `maturin develop`)."""
    if a == b:
        return True
    if not a or a.partition("+")[0] != b.partition("+")[0]:
        return False
    commits = [v.partition("+")[2] for v in (a, b)]
    if not all(commits) or "unknown" in commits:
        return False
    try:
        done = subprocess.run(
            ["git", "-C", str(repo_root()), "diff", "--quiet", *commits, "--", "engine"],
            capture_output=True,
            timeout=20,
        )
    except (OSError, subprocess.SubprocessError):
        return False
    return done.returncode == 0


def load(binary: str | None = None) -> Texts:
    """Run `match_replay texts` once (cached) and return its tables, or an empty `Texts` with a
    note saying what to build."""
    binary = binary or find_binary()
    key = binary or ""
    if key in _CACHE:
        return _CACHE[key]
    texts = Texts(note=f"No rules texts: build match_replay (`{BUILD}`).")
    if binary:
        try:
            done = subprocess.run([binary, "texts"], capture_output=True, text=True, timeout=60, check=True)
            data = json.loads(done.stdout)
            texts = Texts(data)
            import seaglass

            if not same_engine(data.get("engine"), seaglass.ENGINE_VERSION):
                texts.note = f"match_replay is from engine {data.get('engine')}, not {seaglass.ENGINE_VERSION}: rebuild it (`{BUILD}`)."
        except (OSError, ValueError, subprocess.SubprocessError) as e:
            texts = Texts(note=f"No rules texts: `{binary} texts` failed ({e}). Rebuild it with `{BUILD}`.")
    _CACHE[key] = texts
    return texts
