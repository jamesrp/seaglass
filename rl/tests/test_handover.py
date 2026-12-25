"""Warbands set by hand (`engine/docs/lobby_game.md` §7): a seat that starts a turn with a warband it
was given (`GameSpec.handovers`), and a Tavern saved and read back (`TavernGame.save_state`)."""

from __future__ import annotations

import pytest
import seaglass

from seaglass_rl.play import GameSpec, Handover, LobbyConfig, play_games

CONFIG = LobbyConfig(players=4, max_turns=6)


def _core(seed: int) -> tuple[tuple[int, bool], ...]:
    """Three minions of the lobby `seed` deals."""
    shown = {u.card_id for p in range(4) for u in _first_shop(seed, p)}
    return tuple((card, i == 0) for i, card in enumerate(sorted(shown)[:3]))


def _first_shop(seed: int, p: int) -> list:
    game = CONFIG.make(seed)
    while game.phase != "turn" or game.turn < 1:
        game.begin_phase()
        if game.phase == "hero":
            game.end_phase()
    return [u for u in game.observe(p).shop if not u.is_spell]


def test_a_seat_starts_the_turn_with_the_warband_it_is_given() -> None:
    core = _core(3)
    seen: dict[tuple[int, int], tuple[int, list]] = {}

    def on_turn_end(g: int, p: int, game: seaglass.LobbyGame, obs) -> None:
        seen[game.turn, p] = (obs.tavern_tier, [(u.card_id, u.is_golden) for u in obs.board])

    spec = GameSpec(seed=3, controllers=["heuristic"] * 4, handovers=(Handover(unit=2, turn=4, board=core, tier=5),))
    (result,) = play_games(CONFIG, [spec], {}, record=(), on_turn_end=on_turn_end)
    assert sorted(result.placements) == [1, 2, 3, 4]
    assert seen[4, 2][0] >= 5 and seen[3, 2][0] < 5
    assert all(seen[4, p][0] < 5 for p in (0, 1, 3))
    assert core[0] in seen[4, 2][1]


def test_handovers_are_for_solo() -> None:
    spec = GameSpec(seed=1, controllers=["heuristic"] * 4, handovers=(Handover(unit=0, turn=2, board=_core(1)),))
    with pytest.raises(ValueError, match="Solo-only"):
        play_games(LobbyConfig(duos=True), [spec], {})


def test_a_saved_tavern_reads_back_the_same() -> None:
    game = CONFIG.make(5)
    game.begin_phase()
    game.end_phase()
    game.begin_phase()
    tavern = game.belief_tavern(1, 0)
    text = tavern.save_state()
    again = seaglass.TavernGame.from_state(text, seed=9)
    assert again.save_state() == text
    assert [u.card_id for u in again.observe().shop] == [u.card_id for u in game.observe(1).shop]
    with pytest.raises(ValueError, match="not a saved Tavern"):
        seaglass.TavernGame.from_state("turn: x")
