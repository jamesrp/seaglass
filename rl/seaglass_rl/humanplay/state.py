"""What the human may see, as plain dicts: their own Tavern (`LobbyGame.observe`), the lobby view
(`LobbyGame.context`) and their own last combat. Never another player's shop, hand, trinkets or
board, except the board an opponent had when the human last fought them (`seen_board`).

Every legal action comes from the engine (`LobbyGame.legal_actions`); this module only labels
them and says which card or slot each one starts from and lands on, for the page to draw. The
snapshot's shape is documented in `docs/play-against-the-nets.md`.
"""

from __future__ import annotations

import warnings
from typing import Any, Mapping

import seaglass

from ..actions import ACTION_TO_INDEX
from .livetext import live_name, live_text, player_counters
from .texts import TOKEN_TEXT, Texts

HEROES = {i: name for i, name, _ in seaglass.heroes_table()}
TRINKETS = {row[0]: row[1] for row in seaglass.trinkets_table()}
GIFTS = {row[0]: row[1] for row in seaglass.dark_gifts_table()}
KEYWORDS = ("taunt", "divine_shield", "reborn", "venomous", "windfury", "stealth", "magnetic", "resilient")
LOG_LINES = 14

_warned: set[tuple[str, Any, Any]] = set()


def hero_name(hero_id: int) -> str | None:
    return HEROES.get(hero_id, str(hero_id)) if hero_id else None


def card_view(u: Any, texts: Texts, pc: Mapping[str, int] | None = None) -> dict[str, Any]:
    """A shop, hand, board or Discover card. Its text has the numbers it will use now (`livetext`);
    `pc`, the owner's counters, only for the human's own cards."""
    printed = texts.text(u.card_id, u.is_golden) or TOKEN_TEXT.get(u.name)
    buffs = texts.stat_buffs(u.card_id)
    text = live_text(u, printed, buffs, pc)
    return {
        "card_id": u.card_id,
        "name": live_name(u, buffs, pc),
        "tier": u.tavern_tier,
        "attack": u.attack,
        "health": u.health,
        "golden": u.is_golden,
        "spell": u.is_spell,
        "spell_cost": u.spell_cost,
        "costs_health": u.costs_health,
        "tribes": ["all"] if u.tribe == "all" else list(u.tribes),
        "keywords": [k for k in KEYWORDS if getattr(u, k)],
        "frozen": u.frozen,
        "locked": getattr(u, "locked", False),
        "counter": u.counter,
        "gifts": [gift_view(g, texts) for g in u.dark_gifts],
        "text": text,
        # The text differs from the printed one (bonuses, improvements, countdowns).
        "live": text != printed,
    }


def gift_view(gift_id: int, texts: Texts) -> dict[str, Any]:
    """A Dark Gift on a card: its name and rules text."""
    data = texts.gift(gift_id)
    return {"name": GIFTS.get(gift_id, str(gift_id)), "text": data["text"] if data else None}


def hero_power_text(hero_id: int, texts: Texts) -> str | None:
    """`Power name (cost): text` of a hero's own Hero Power, for the leaderboard."""
    data = texts.hero(hero_id) if hero_id else None
    power = texts.power(data["power"]) if data else None
    return f"{power['name']} ({power['cost']}): {power['text']}" if power else None


def _label_name(u: Any) -> str:
    return ("Golden " if u.is_golden else "") + u.name


def _shares_type(a: Any, b: Any) -> bool:
    return a.tribe == "all" or b.tribe == "all" or bool(set(a.tribes) & set(b.tribes))


def _ref(zone: str, index: int) -> dict[str, Any]:
    return {"zone": zone, "index": index}


def _target(zone: str, t: int, obs: Any) -> tuple[dict[str, Any] | None, str]:
    """The `Ref` and name of target index `t` in a target `zone` (`texts.ZONES`). Without the texts
    the zone is a guess, so an index outside it gives no `Ref` (the action is a plain button)."""
    if zone == "pair":
        return _ref("pair", t), f"pair side {t}"
    if zone == "board_or_shop":
        zone, t = ("board", t) if t < 7 else ("shop", t - 7)
    units = {"board": obs.board, "shop": obs.shop, "hand": obs.hand}.get(zone, [])
    if t >= len(units):
        return None, str(t)
    return _ref(zone, t), units[t].name


def _price(u: Any, obs: Any) -> str:
    if u.is_spell:
        return f"{u.spell_cost} {'Health' if u.costs_health else 'Gold'}"
    return f"{max(0, obs.minion_cost - obs.next_minion_discount)} Gold"


def action_views(legal: list[Any], obs: Any, texts: Texts) -> list[dict[str, Any]]:
    """The legal actions, in action-space order, each as `{"id", "kind", "label", "src", "dst"}`.
    An action outside the action space is left out (the nets cannot take it either)."""
    plays: dict[int, set[int]] = {}
    for a in legal:
        if a.kind == "play":
            plays.setdefault(a.args[0], set()).add(a.args[1])
    out = []
    for a in legal:
        a0, a1 = a.args
        idx = ACTION_TO_INDEX.get((a.kind, a0, a1))
        if idx is None:
            if (a.kind, a0, a1) not in _warned:
                _warned.add((a.kind, a0, a1))
                warnings.warn(f"the engine allows {a.kind}{a.args}, which is not in the action space: left out")
            continue
        label, src, dst = _describe(a.kind, a0, a1, obs, texts, plays)
        out.append({"id": idx, "kind": a.kind, "label": label, "src": src, "dst": dst})
    out.sort(key=lambda v: v["id"])
    return out


def _describe(
    kind: str, a0: int | None, a1: int | None, obs: Any, texts: Texts, plays: dict[int, set[int]]
) -> tuple[str, dict | None, dict | None]:
    if kind == "buy":
        u = obs.shop[a0]
        return f"Buy {_label_name(u)} ({_price(u, obs)})", _ref("shop", a0), None
    if kind == "play":
        u = obs.hand[a0]
        name = _label_name(u)
        if u.is_spell:
            targeted = texts.board_target(u.card_id)
            if targeted is None:
                targeted = plays[a0] != {0}
            if not targeted:
                return f"Cast {name}", _ref("hand", a0), None
            on = obs.board[a1].name if a1 < len(obs.board) else str(a1)
            return f"Cast {name} on {on}", _ref("hand", a0), _ref("board", a1)
        if u.magnetic and a1 < len(obs.board) and _shares_type(u, obs.board[a1]):
            return f"Magnetize {name} onto {obs.board[a1].name}", _ref("hand", a0), _ref("board", a1)
        return f"Play {name} at position {a1 + 1}", _ref("hand", a0), _ref("gap", a1)
    if kind == "play_on_shop":
        return f"Cast {_label_name(obs.hand[a0])} on {obs.shop[a1].name}", _ref("hand", a0), _ref("shop", a1)
    if kind == "sell":
        return f"Sell {_label_name(obs.board[a0])}", _ref("board", a0), None
    if kind == "reposition":
        # A board position, not a card: "slot", so a click on a card is never read as a move (the page
        # moves with its arrows and by drag and drop), and a targeted Activate on that card is reached.
        return f"Move {_label_name(obs.board[a0])} to position {a1 + 1}", _ref("board", a0), _ref("slot", a1)
    if kind == "activate":
        name = _label_name(obs.board[a0])
        if a1 is None:
            return f"Activate {name}", _ref("board", a0), None
        dst, on = _target(texts.activate_zone(obs.board[a0].card_id) or "board", a1, obs)
        return f"Activate {name} (on {on})", _ref("board", a0), dst
    if kind in ("hero_power", "hero_power_2"):
        second = kind == "hero_power_2"
        power_id = obs.second_hero_power_id if second else obs.hero_power_id
        power = texts.power(power_id)
        name = power["name"] if power else "Hero Power"
        src = _ref("power", 2 if second else 1)
        if a0 is None:
            return name, src, None
        dst, on = _target(texts.power_zone(power_id) or "board", a0, obs)
        return f"{name} (on {on})", src, dst
    if kind == "choose_discover":
        return f"Choose {_label_name(obs.discover_pending[a0])}", _ref("discover", a0), None
    if kind == "choose_hero":
        return f"Choose {HEROES.get(obs.hero_options[a0], '?')}", _ref("hero", a0), None
    if kind == "choose_trinket":
        return f"Choose {TRINKETS.get(obs.trinket_options[a0], '?')}", _ref("trinket", a0), None
    if kind == "buy_timewarp":
        return f"Take {_label_name(obs.timewarp_options[a0])} ({obs.timewarp_option_costs[a0]} Chronum)", _ref("timewarp", a0), None
    if kind == "exit_timewarp":
        return f"Leave the Timewarped Tavern (keep {obs.chronum} Chronum)", None, None
    if kind == "refresh":
        return ("Refresh (free)" if obs.free_refreshes else f"Refresh ({obs.refresh_cost} Gold)"), None, None
    if kind == "upgrade_tavern":
        return f"Upgrade to Tier {obs.tavern_tier + 1} ({obs.upgrade_cost} Gold)", None, None
    if kind == "toggle_freeze":
        return ("Unfreeze" if obs.is_frozen else "Freeze"), None, None
    if kind == "dark_discovery":
        price = texts.dark_discovery_price()
        return ("Dark Discovery" if price is None else f"Dark Discovery ({price} Gold)"), None, None
    if kind == "end_turn":
        return "End Turn", None, None
    return kind.replace("_", " ").title(), None, None


def _power_views(obs: Any, texts: Texts, legal: list[Any]) -> list[dict[str, Any]]:
    out = []
    for which, power_id, cost, uses, usable, kind in (
        (1, obs.hero_power_id, obs.hero_power_cost, obs.hero_power_uses_left, obs.hero_power_usable, "hero_power"),
        (
            2,
            obs.second_hero_power_id,
            obs.second_hero_power_cost,
            obs.second_hero_power_uses_left,
            obs.second_hero_power_usable,
            "hero_power_2",
        ),
    ):
        if not power_id:
            continue
        power = texts.power(power_id)
        zone = texts.power_zone(power_id)
        if zone is None:
            # No texts: a power with a legal targeted action is assumed to target the board.
            zone = "board" if any(a.kind == kind and a.args[0] is not None for a in legal) else "none"
        out.append(
            {
                "which": which,
                "name": power["name"] if power else "Hero Power",
                "text": power["text"] if power else "",
                "cost": cost,
                "uses_left": uses,
                "usable": usable,
                "target": zone,
            }
        )
    return out


def _hero_view(hero_id: int, obs: Any, texts: Texts) -> dict[str, Any]:
    data = texts.hero(hero_id)
    power = texts.power(data["power"]) if data else None
    return {
        "id": hero_id,
        "name": hero_name(hero_id),
        "text": f"Hero Power: {power['text']}" if power else "",
        "health": data["health"] if data else obs.health,
        "armor": data["armor"] if data else obs.armor,
    }


def me_view(obs: Any, name: str, seat: int, texts: Texts, legal: list[Any]) -> dict[str, Any]:
    """The human's own Tavern."""
    pc = player_counters(obs)
    hero = None
    if obs.hero_id:
        hero = _hero_view(obs.hero_id, obs, texts)
        hero.update(health=obs.health, armor=obs.armor)
    trinkets = []
    for t in obs.trinkets:
        data = texts.trinket(t)
        trinkets.append({"id": t, "name": TRINKETS.get(t, str(t)), "text": data["text"] if data else ""})
    offers = []
    for i, (t, cost) in enumerate(zip(obs.trinket_options, obs.trinket_option_costs)):
        data = texts.trinket(t)
        offers.append({"index": i, "id": t, "name": TRINKETS.get(t, str(t)), "text": data["text"] if data else "", "cost": cost})
    return {
        "name": name,
        "seat": seat,
        "hero": hero,
        "powers": _power_views(obs, texts, legal),
        "health": obs.health,
        "armor": obs.armor,
        "tier": obs.tavern_tier,
        "gold": obs.gold,
        "max_gold": obs.max_gold,
        "upgrade_cost": None if obs.tavern_tier >= 6 else obs.upgrade_cost,
        "refresh_cost": obs.refresh_cost,
        "free_refreshes": obs.free_refreshes,
        "frozen": obs.is_frozen,
        "bonus_gold_next_turn": obs.bonus_gold_next_turn,
        "board": [card_view(u, texts, pc) for u in obs.board],
        "hand": [card_view(u, texts, pc) for u in obs.hand],
        "shop": [card_view(u, texts, pc) for u in obs.shop],
        "discover": None if obs.discover_pending is None else [card_view(u, texts, pc) for u in obs.discover_pending],
        "hero_options": [{"index": i, **_hero_view(h, obs, texts)} for i, h in enumerate(obs.hero_options)],
        "trinket_options": offers,
        "chronum": obs.chronum,
        # The Timewarped Tavern while the seat is in it (`engine/docs/timewarp.md`), else None.
        "timewarp": {
            "major": obs.timewarp_major,
            "options": [
                {"cost": cost, **card_view(u, texts, pc)} for u, cost in zip(obs.timewarp_options, obs.timewarp_option_costs)
            ],
        }
        if obs.timewarp_options
        else None,
        "trinkets": trinkets,
        "dark_gifts": {
            "enabled": obs.dark_gifts_enabled,
            "left": obs.dark_discoveries_left,
            "usable": obs.dark_discovery_usable,
        },
    }


def lobby_view(game: Any, human: int, obs: Any, ctx: Any, names: list[str], texts: Texts) -> dict[str, Any]:
    """The leaderboard: the human from their own Tavern, the others from `context` (what the
    game shows: Health, Armor, Tier, hero, streak, and the board last fought)."""
    places = game.placements
    players = [
        {
            "seat": human,
            "name": names[human],
            "hero": hero_name(obs.hero_id),
            "hero_text": hero_power_text(obs.hero_id, texts),
            "health": max(0, obs.health),
            "armor": max(0, obs.armor),
            "tier": obs.tavern_tier,
            "win_streak": 0,
            "alive": bool(game.alive[human]),
            "place": places[human],
            "is_me": True,
            "is_next": False,
            "is_last": False,
            "seen_turn": None,
            "seen_board": [],
        }
    ]
    for o in ctx.opponents:
        players.append(
            {
                "seat": o.player,
                "name": names[o.player],
                "hero": hero_name(o.hero_id),
                "hero_text": hero_power_text(o.hero_id, texts),
                "health": max(0, o.health),
                "armor": max(0, o.armor),
                "tier": o.tier,
                "win_streak": o.win_streak,
                "alive": o.alive,
                "place": None if o.alive else places[o.player],
                "is_me": False,
                "is_next": o.is_next,
                "is_last": o.is_last,
                "seen_turn": o.seen_turn,
                "seen_board": [card_view(u, texts) for u in o.seen_board],
            }
        )
    players.sort(key=lambda p: (not p["alive"], -(p["health"] + p["armor"]) if p["alive"] else p["place"] or 99, p["seat"]))
    return {
        "alive": ctx.alive_units,
        "damage_cap": ctx.damage_cap,
        "next_is_ghost": ctx.next_is_ghost,
        "health_rank": ctx.health_rank,
        "players": players,
    }


def combat_result(game: Any, seat: int, turn: int) -> str:
    """`"won"`, `"lost"` or `"tie"` for `seat` in `turn`'s combat, from the replay so far. (The engine clears
    its own `last_combat_won` as the next turn starts, before anyone can read it.)"""
    timeline = game.timeline()
    for i in range(len(timeline) - 1, -1, -1):
        frame = timeline[i]
        if frame.turn < turn:
            break
        if frame.turn == turn and frame.kind in ("combat", "ghost_combat") and frame.combatants is not None and seat in frame.combatants:
            win, lose = ("a_win", "b_win") if frame.combatants[0] == seat else ("b_win", "a_win")
            return {win: "won", lose: "lost"}.get(frame.outcome, "tie")
    return "tie"


class Tracker:
    """What the page shows beyond the Tavern, kept across one game's turns: the lobby log, the
    last combat, and the knockouts. Fed by `HumanSeat.act` and the `on_turn_end` hook."""

    def __init__(self, info: dict[str, Any], texts: Texts) -> None:
        self.info = info
        self.names: list[str] = info["names"]
        self.human: int = info["human_seat"]
        self.texts = texts
        self.log: list[str] = []
        self.last_combat: dict[str, Any] | None = None
        # The human's Health + Armor, and who they were to fight, as their last shopping ended.
        self.total_before: int | None = None
        self.ghost_before = False
        self.places: dict[int, int] = {}
        self.turn_seen = 0

    def add_log(self, line: str) -> None:
        self.log.append(line)
        del self.log[:-LOG_LINES]

    def turn_end(self, game: Any, p: int, obs: Any) -> None:
        """The human's shopping ended (before the combats)."""
        if p == self.human:
            self.total_before = obs.health + obs.armor
            self.ghost_before = game.context(p).next_is_ghost

    def knockouts(self, game: Any) -> None:
        """Log the seats placed since the last look (the combats of the turn before)."""
        for seat, place in enumerate(game.placements):
            if place is not None and seat not in self.places:
                self.places[seat] = place
                self.add_log(f"Turn {max(game.turn - 1, 1)}: {self.names[seat]} knocked out ({ordinal(place)})")

    def start_turn(self, game: Any, obs: Any, ctx: Any) -> None:
        """The human's first look at a turn: their last combat, from the counters and the lobby view."""
        if game.phase != "turn" or game.turn == self.turn_seen:
            return
        self.turn_seen = game.turn
        self.knockouts(game)
        last = next((o for o in ctx.opponents if o.is_last), None)
        if game.turn <= 1 or self.total_before is None:
            self.last_combat = None
            return
        result = combat_result(game, self.human, game.turn - 1)
        if last is None:
            result = "bye"
        damage = max(0, self.total_before - (obs.health + obs.armor)) if result == "lost" else 0
        turn = game.turn - 1
        opponent = None if last is None else last.player
        self.last_combat = {
            "turn": turn,
            "opponent": opponent,
            "opponent_name": None if opponent is None else self.names[opponent],
            "ghost": bool(self.ghost_before) and opponent is not None,
            "result": result,
            "damage_taken": damage,
            "their_board": [] if last is None else [card_view(u, self.texts) for u in last.seen_board],
        }
        who = "" if opponent is None else self.names[opponent] + (" (ghost)" if self.ghost_before else "")
        line = {
            "won": f"Turn {turn}: won against {who}",
            "lost": f"Turn {turn}: lost to {who}, took {damage}",
            "tie": f"Turn {turn}: tied with {who}",
            "bye": f"Turn {turn}: no opponent",
        }[result]
        self.add_log(line)

    def snapshot(
        self,
        game: Any,
        status: str,
        *,
        legal: list[Any] | None = None,
        clock: dict[str, Any] | None = None,
        message: str | None = None,
        result: dict[str, Any] | None = None,
        obs: Any = None,
        ctx: Any = None,
    ) -> dict[str, Any]:
        """The snapshot to publish (`Session.publish` adds its `version`). Only the human's own seat
        is ever read from the game."""
        p = self.human
        obs = obs if obs is not None else game.observe(p)
        ctx = ctx if ctx is not None else game.context(p)
        legal = legal if legal is not None else []
        return {
            "status": status,
            "message": message,
            "game": {**self.info, "tribes": list(game.tribes)},
            "turn": 0 if game.phase == "hero" else game.turn,
            "clock": clock,
            "me": me_view(obs, self.names[p], p, self.texts, legal),
            "actions": action_views(legal, obs, self.texts),
            "lobby": lobby_view(game, p, obs, ctx, self.names, self.texts),
            "last_combat": self.last_combat,
            "log": list(self.log),
            "result": result,
        }


def ordinal(n: int) -> str:
    suffix = "th" if 11 <= n % 100 <= 13 else {1: "st", 2: "nd", 3: "rd"}.get(n % 10, "th")
    return f"{n}{suffix}"


def plain_status(status: str, message: str | None = None, info: dict[str, Any] | None = None, **extra: Any) -> dict[str, Any]:
    """A snapshot with no game in it (`starting`, `done`, `error`)."""
    return {
        "status": status,
        "message": message,
        "game": info,
        "turn": 0,
        "clock": None,
        "me": None,
        "actions": [],
        "lobby": None,
        "last_combat": None,
        "log": [],
        "result": None,
        **extra,
    }
