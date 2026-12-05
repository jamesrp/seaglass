"""The toy games (`games.py`): the game sets `LobbyConfig`'s defaults, and an explicit argument wins.

Tests with `engine` in the name play lobbies and need the engine's game options.
"""

from __future__ import annotations

import dataclasses
import json
import os

import pytest
import seaglass

from seaglass_rl import checkpoint, games, train_lobby
from seaglass_rl.play import LobbyConfig

# `LobbyConfig`'s defaults before the games: what `full` must keep.
TODAY = dict(
    duos=False, players=8, max_turns=30, heroes=True, hero_offers=2, trinkets=True, dark_gifts=True, catalog=None,
    first_fighter_switch_chance=0.75, avoid_recent=3, damage_caps=True, flat_damage_cap=None, turn_timer=True,
    action_ms=250, tribes=5, lobby_tribes=(), armor=5, hero=None, shop_spells=True, game="full",
)  # fmt: skip


@pytest.fixture(autouse=True)
def clean_game(monkeypatch) -> None:
    """Every test starts on the default game, and the environment is restored after it, even when the test
    or `games.use` sets it (a bare `delenv` of an unset variable records nothing to restore)."""
    monkeypatch.setenv(games.ENV, "full")
    monkeypatch.delenv(games.ENV)


def test_the_default_game_is_todays_rules() -> None:
    config = LobbyConfig()
    assert {f.name: getattr(config, f.name) for f in dataclasses.fields(config)} == TODAY
    assert games.current() == "full"
    assert config == LobbyConfig(**TODAY)


def test_the_default_game_adds_nothing_to_the_replay_meta(monkeypatch) -> None:
    made = {}
    monkeypatch.setattr(seaglass, "LobbyGame", lambda **kw: made.update(kw) or kw)
    LobbyConfig().make(3, meta={"source": "t"})
    assert made["meta"] == {"source": "t"} and made["lobby_tribes"] is None and made["armor"] == 5
    assert made["hero"] is None and made["shop_spells"] is True
    LobbyConfig().make(3)
    assert made["meta"] is None


def test_mech_sets_the_defaults_and_arguments_win(monkeypatch) -> None:
    monkeypatch.setenv(games.ENV, "mech")
    config = LobbyConfig()
    assert (config.heroes, config.trinkets, config.dark_gifts) == (False, False, False)
    assert config.armor == 15 and config.lobby_tribes == ("mech",) and config.game == "mech"
    assert config.shop_spells is True and config.hero is None
    assert LobbyConfig(heroes=True).heroes is True
    assert LobbyConfig(armor=7, lobby_tribes=()).armor == 7
    again = dataclasses.replace(config, tribes=1)
    assert again.armor == 15 and again.lobby_tribes == ("mech",) and again.heroes is False and again.game == "mech"
    made = {}
    monkeypatch.setattr(seaglass, "LobbyGame", lambda **kw: made.update(kw) or kw)
    config.make(1, meta={"source": "t"})
    assert made["lobby_tribes"] == ["mech"] and made["armor"] == 15 and made["meta"] == {"source": "t", "game": "mech"}


@pytest.mark.parametrize("name", ["vanilla", "five", "mech"])
def test_the_toys_have_no_heroes_trinkets_or_gifts(name: str, monkeypatch) -> None:
    monkeypatch.setenv(games.ENV, name)
    config = LobbyConfig()
    assert (config.heroes, config.trinkets, config.dark_gifts, config.armor) == (False, False, False, 15)
    assert config.game == name
    assert len(config.lobby_tribes) == {"vanilla": 0, "five": 5, "mech": 1}[name]


def test_an_unknown_game_is_refused(monkeypatch) -> None:
    monkeypatch.setenv(games.ENV, "bogus")
    with pytest.raises(ValueError, match="full, vanilla, five, mech"):
        games.current()
    with pytest.raises(ValueError, match="bogus"):
        LobbyConfig()
    monkeypatch.delenv(games.ENV)
    with pytest.raises(ValueError, match="full, vanilla, five, mech"):
        games.use("bogus")
    assert games.ENV not in os.environ


def test_use_sets_the_environment_for_the_workers(monkeypatch) -> None:
    assert games.use(None) == "full" and games.ENV not in os.environ
    assert games.use("five") == "five" and games.current() == "five"
    assert LobbyConfig().game == "five"


def test_a_checkpoint_of_another_game_is_noted_once(monkeypatch, capsys) -> None:
    monkeypatch.setattr(games, "_noted", set())
    games.note_checkpoint("a.pt", {})
    games.note_checkpoint("a.pt", {"game": "full"})
    assert capsys.readouterr().err == ""
    games.note_checkpoint("b.pt", {"game": "mech"})
    games.note_checkpoint("b.pt", {"game": "mech"})
    assert capsys.readouterr().err == "note: b.pt was trained on game 'mech'; this process plays 'full'\n"
    monkeypatch.setenv(games.ENV, "mech")
    games.note_checkpoint("b.pt", {"game": "mech"})
    games.note_checkpoint("c.pt", {"game": "mech"})
    assert capsys.readouterr().err == ""


def test_the_cli_options_only_override_what_is_given(monkeypatch) -> None:
    def config(*extra: str) -> LobbyConfig:
        return train_lobby.lobby_config(train_lobby.parse_args(["--run-dir", "x", *extra]))

    assert config() == LobbyConfig()
    monkeypatch.setenv(games.ENV, "mech")
    assert config() == LobbyConfig() and config().heroes is False
    given = config("--armor", "9", "--no-shop-spells", "--hero", "12")
    assert (given.armor, given.shop_spells, given.hero) == (9, False, 12)
    assert config("--hero", "Somebody").hero == "Somebody"


# -- Lobbies (need the engine's game options) -----------------------------------------------------


def _shop_tribes_over_turns(game: seaglass.LobbyGame, turns: int) -> list[list[str]]:
    """The minion types of every non-spell shop card of every player, over `turns` turns of ending phases."""
    seen = []
    for _ in range(turns):
        game.begin_phase()
        if game.phase == "turn":
            for p in game.active_players():
                seen += [list(u.tribes) for u in game.observe(p).shop if not u.is_spell]
        game.end_phase()
    return seen


def test_engine_mech_lobbies_have_only_mechs(monkeypatch) -> None:
    monkeypatch.setenv(games.ENV, "mech")
    game = LobbyConfig().make(5)
    assert game.phase == "turn"
    assert list(game.context(0).tribes) == ["mech"]
    seen = _shop_tribes_over_turns(game, 6)
    assert seen
    # A Mech, a dual type with Mech, a typeless minion, or an All-type.
    assert all(not t or "mech" in t or len(t) >= 10 for t in seen)
    assert any("mech" in t for t in seen)


def test_engine_five_lobbies_have_the_five_types(monkeypatch) -> None:
    monkeypatch.setenv(games.ENV, "five")
    game = LobbyConfig().make(6)
    game.begin_phase()
    assert sorted(game.context(0).tribes) == sorted(["dragon", "demon", "quilboar", "pirate", "murloc"])
    assert game.phase == "turn"


def test_engine_the_default_game_still_starts_with_the_hero_phase() -> None:
    game = LobbyConfig().make(5)
    assert game.phase == "hero"


def test_engine_a_given_hero_skips_the_hero_phase() -> None:
    game = LobbyConfig(hero="Nozdormu").make(5)
    assert game.phase == "turn"
    game.begin_phase()
    assert len({game.observe(p).hero_id for p in range(8)}) == 1


def test_engine_toy_armor_and_no_spells(monkeypatch) -> None:
    monkeypatch.setenv(games.ENV, "vanilla")
    game = LobbyConfig().make(2)
    game.begin_phase()
    assert all(game.observe(p).armor == 15 for p in game.active_players())
    off = LobbyConfig(shop_spells=False).make(2)
    assert any(u.is_spell for u in _shop_units(LobbyConfig().make(2), 6))
    assert not any(u.is_spell for u in _shop_units(off, 6))


def _shop_units(game: seaglass.LobbyGame, turns: int) -> list:
    out = []
    for _ in range(turns):
        game.begin_phase()
        for p in game.active_players():
            out += list(game.observe(p).shop)
        game.end_phase()
    return out


def test_engine_train_lobby_runs_a_toy_game(tmp_path, monkeypatch) -> None:
    monkeypatch.setenv(games.ENV, "full")  # restored after the test: `main` sets it
    run = tmp_path / "toy"
    train_lobby.main(
        [
            "--run-dir", str(run), "--game", "mech", "--iterations", "1", "--games", "2", "--workers", "0",
            "--device", "cpu", "--threads", "1", "--minibatch", "256", "--epochs", "1", "--max-steps-per-turn", "12",
            "--eval-games", "2", "--no-eval-probe", "--eval-ladder", "heuristic",
        ]
    )  # fmt: skip
    assert json.loads((run / "args.json").read_text())["game"] == "mech"
    _, ckpt = checkpoint.load(run / "latest.pt")
    assert ckpt["args"]["game"] == "mech"


def test_engine_the_toys_refuse_what_they_fix(tmp_path, monkeypatch) -> None:
    monkeypatch.setenv(games.ENV, "full")
    base = ["--run-dir", str(tmp_path / "run"), "--iterations", "1", "--workers", "0", "--device", "cpu"]
    with pytest.raises(SystemExit, match="fixes them"):
        train_lobby.main([*base, "--game", "mech", "--school-tribes", "1:0.5"])
    with pytest.raises(SystemExit, match="Solo"):
        train_lobby.main([*base, "--game", "mech", "--duos"])
