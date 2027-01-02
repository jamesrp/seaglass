# Play against the nets

`seaglass_rl.humanplay` lets one person play one seat of an 8-player Solo lobby in a browser, against seven seats of their choice: copies of a checkpoint, several checkpoints, rule bots. The lobby is played by `play.play_games`, the way the nets are rated (same masks, end-of-turn step, step cap, forced curve, sampling), at the engine's current rules. Every game is exported in the project's formats, so a few games make a human yardstick.

The engine owns every rule: the page only shows what the game shows you (your own Tavern, the leaderboard, the boards you last fought) and the actions the engine says are legal.

## Setup (a separate clone)

Use a clone of its own, with its own venv, next to any training checkout: `maturin develop` installs
the engine into the active venv, so running it in a training venv would swap the engine under the
training run.

```bash
git clone https://github.com/jamesrp/seaglass.git ~/seaglass-play && cd ~/seaglass-play
git checkout jpfeiff-updates
python3.12 -m venv .venv && source .venv/bin/activate
pip install torch numpy maturin
(cd rl && maturin develop --release --manifest-path ../engine/Cargo.toml --features python)
cargo build --release --manifest-path tools/Cargo.toml --bin match_replay
mkdir -p nets && cp /path/to/runs/s15/big16e/latest.pt nets/big16e.pt
```

`match_replay` is optional. Without it the game still runs, but the cards show no rules text and no
step-through page is written (the command to write it later is printed).

After a `git pull`, rebuild `match_replay` when `tools/` or `engine/` changed, and rerun `maturin
develop` only when `engine/` changed (the page warns when the two do not come from the same engine).

Card texts show the numbers the card will use now: your Tavern spell bonus on Tavern spells and
their Choose One options, your Blood Gem bonus, a Lockbox's countdown, and the progress of about
25 minions that improve or count toward something (`livetext.py`, `livecards.py`). The hover says
so when a number differs from the printed one.

## Playing

From the clone's root, with its venv active:

```bash
export PYTHONPATH=rl:bots
python -m seaglass_rl.humanplay nets/big16e.pt                              # you vs 7 copies of big16e
python -m seaglass_rl.humanplay big16e=nets/big16e.pt sovereign 9kgamerbot      # the list is cycled over the 7 seats
python -m seaglass_rl.humanplay nets/big16e.pt --games 2 --name James
```

It opens `http://127.0.0.1:8765/` (`--no-browser` to skip, `--port 0` for any free port). Ctrl-C,
or the page's Quit button, saves the game in progress and stops.

An opponent is a checkpoint path, `LABEL=PATH`, or a bot name (`heuristic`, `random`, `9kgamerbot`, `9kgamerbot-tempo`, `apex`, `sovereign`). A checkpoint's label is its file stem (`nets/big16e.pt` is `big16e`), or its folder's name for `latest.pt`. Options:

| Option | Meaning |
|---|---|
| `--games N` | Lobbies one after another; the page offers "Next game" between them. |
| `--seed S` | Game `i` uses seed `S + i` (default: from the clock, printed). |
| `--seat K` | Your seat, 0 to 7 (default 0). |
| `--name NAME` | Your name in the replay. |
| `--turn-seconds T` | A clock per turn, off by default; 90 is the engine's turn timer. |
| `--out DIR` | Where the exports go (default `human_games`, relative to where you run it; ignored by git). |
| `--greedy` | The nets take their most likely action; by default they sample, as on the ladder. |
| `--force-curve checkpoint\|off\|CURVE` | As `ladder rate`; by default each checkpoint's own curve. |
| `--search` | The checkpoint seats search inside their turns. Every action of yours then waits for their searches. |
| `--threads N` | torch threads (default 2). |

The move rules of the checkpoint seats (step cap, end-of-turn step, Reposition, Freeze) are the first checkpoint's, and every other checkpoint must agree. Your own seat plays the engine's rules, as the rule bots do: you can move minions and Freeze at any time in your turn.

The rules are Season 15's (Patch 37.2). On turns 6 and 9 the Timewarped Tavern opens over the page: click
a card to take it for its Chronum, or leave and keep what you have for the next visit.

## The clock

There is no clock by default: the page is slower to use than the game's, so a clock would measure
the page more than the play. `--turn-seconds 90` gives you the engine's turn timer as real time,
counted only while the game waits for you (not the nets' thinking). The engine's own timer is
simulated (each action costs 250 ms), so a person never hits it. The hero choice has no clock.
When your clock runs out the game acts for you: the pending trinket or Discover choice, out of the
Timewarped Tavern, else End Turn. Those turns are listed as `timeouts` in the JSON and as `human_timeouts` in the replay
header. With or without a clock, `human_clock` in the JSON has the seconds you took on each turn.

## What is exported

For each game, in `--out`, named `<YYYYmmdd-HHMMSS>_seed<seed>`:

- `.replay.pb`: the engine replay (`match_replay summary|verify|html|tui`). The nets' value and log-probability are in its notes.
- `.json`: the per-turn log, the format of the review's `watch.py` plus `human_seat`, `human_name`, `turn_seconds`, `timeouts`, `human_clock`, `faithful` (the replay re-simulates), `finished`, `engine`, `commit`. For each of the 8 seats and turn: Tier, Gold, Health + Armor, board, hand, trinkets, the actions taken and the combat.
- `.p<seat>.html`: the step-through page of your seat (`match_replay html --player`), also linked from the page's game-over screen.

A game stopped before its end is saved the same way, with `"finished": false`.

## Keys

`R` Refresh, `U` Upgrade, `F` Freeze, `Space` End Turn, `H` Hero Power, `D` Dark Discovery, `1`-`7` Buy that shop slot, `Esc` deselect. Click a card to act on it; if it has several actions, it is selected and its targets light up (a targeted Activate or Hero Power also gets a button for each target). Move a selected minion with ◀ ▶, or drag it onto another minion. "All actions" lists everything legal, as a fallback.

## Limits

- Solo only, 8 players.
- Click first (drag and drop also works for buying, playing, moving and selling); some odd targets (Lord Barov's pair) are reached through "All actions".
- The nets act one action per action of yours, so they have no time pressure of their own.
- Prices in the action labels are the Tavern's base prices; the engine decides what an action costs.

## For developers

`GET /api/state?since=V` long-polls the latest snapshot (`state.py`: `status`, `me`, `actions` with `src`/`dst` refs, `lobby`, `last_combat`, `log`, `result`), `POST /api/act {"id", "version"}` takes an action, `POST /api/next` and `POST /api/quit` end a game and the session, and `GET /files/NAME` serves the exports. The game thread publishes snapshots; the HTTP thread only reads them and queues commands (`session.py`).
