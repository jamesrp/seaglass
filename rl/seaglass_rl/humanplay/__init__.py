"""Play one seat of a Solo lobby against the nets, in a browser.

    python -m seaglass_rl.humanplay nets/l2.pt            # you against 7 copies of a checkpoint
    python -m seaglass_rl.humanplay l2=nets/l2.pt sovereign --games 2 --turn-seconds 60

The lobby is played by `play.play_games`, as the nets are rated: the human is one more controller
("human") whose `act` waits for a click. The engine owns every rule and every legal action. A small
local web server shows the human only what the game shows them (`state.py`). Each game is exported
as the engine replay, a per-turn JSON log and the one-player step-through page (`export.py`).
See `docs/play-against-the-nets.md`.
"""
