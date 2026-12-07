# Toy Battlegrounds: notes from the attempt (Season 14, December 5 to 6, 2026)

James's question: does a simpler game get more out of the same network size and training budget, measured by
levelling, direction in the midgame and finding a scaling engine? And, taken further: in a Mech-only game with
a bigger network and up to a week of training, does a network find the real Mech comp, not only the naive Tier 2
Volumizer line the full-game nets found? His caveat: the net may already cope with the incidental complexity
(mechanics) and struggle with the essential complexity (strategy).

The work stopped on December 6 with nothing conclusive about the Mech comp; the project moved to Patch 37.2.
The plan and every table are in the plan doc ("Toy Battlegrounds: plan", claude.ai artifact CD2s24Miuyp4YJJYVLNU9o).

## What was built (this branch, Season 14 engine and pool)

- Engine options on `LobbyConfig`: `lobby_tribes` (fixed minion types), `armor` (a heroless player's Armor),
  `hero` (one hero for everyone), `shop_spells`. Defaults keep today's game.
- Named games through `$SEAGLASS_GAME` / `--game` (`rl/seaglass_rl/games.py`): `full`, `vanilla` (no heroes,
  trinkets or Dark Gifts, 15 Armor), `five` (vanilla with Dragon, Demon, Quilboar, Pirate, Murloc), `mech`
  (vanilla with Mechs and neutrals only, 52 minions).
- `rl/scripts/review/toycheck.py`: a net in the current game, plain or with four seats pushed onto a levelling
  curve and a card bonus; Tier, boards, health, Tier 5+ buys, watched cards, comps and the yardstick by turn.
- `rl/scripts/toy/`: the Mac queue (`queue_toy.sh`), the clone setup (`setup_clone.sh`, a clone in
  `~/seaglass/runs/toyclone` with its own venv) and `start.sh`. `WEEK_CURVE_DAYS` adds a forced levelling curve
  on a share of the seats (built, never run for long).

Season 9 (Patch 31.2) was checked and not rebuilt: 155 of its 228 minions are not in the engine.

## Results

**Step 1 (cloud, ppo_big in the Mech toy).** ppo_big plays the naive line (Cord Puller, the three Volumizers,
Tier 2 to 3). Four seats forced onto the standard curve with a bonus on the Volumizer core lost at 15 Armor
(5.40 against 3.60) because half of them were dead by turn 12, although their boards were 3.4 times larger by
turn 18. More Armor turned it round: 4.82 against 4.18 at 30, 4.14 against 4.86 at 45.

**The four game runs (Mac, from scratch, 300 iterations of 256 lobbies, today's size, one seed each).**

| At iteration 300 | full | vanilla | five | mech |
|---|---|---|---|---|
| Tavern Tier on turn 10 / 14 | 2.8 / 3.6 | 3.8 / 4.1 | 4.1 / 4.4 | 2.0 / 2.0 |
| Turn-13 boards committed to one type | 62% | 31% | 50% | all Mech |
| Tier 5+ minions bought a seat | 0.07 | 0.16 | 0.51 | 0 |
| Median board, turn 14 / 16 | 1,567 / 2,329 | 612 / 884 | 1,358 / 2,652 | 1,126 / 1,603 |

- Removing Hero Powers, trinkets and Dark Gifts (full to vanilla) did not help on its own.
- Fixing the five types (vanilla to five) gave direction: fastest levelling, commitment (46% Demons), three
  times vanilla's Tier 5+ buys, and the largest turn-16 board, larger than the full game's with none of its
  extra stats. So the costly complexity looked like the variety between lobbies, not the mechanics.
- The Mech toy collapsed by iteration 20 to staying on Tier 2 all game; lobbies ran to the 30-turn limit.

**The Mech week (Mac, 4x net 0.70M, `--pure` from scratch, 45 Armor, 600 iterations in 9 hours at about 55 s each, then stopped on December 6).**
It settled on Tier 2 to 3 (2.1 to 2.5 on turn 10), with Patient Scout on 83% of turn-8 boards, sold to Discover
Tier 6 Mechs: Utility Drone and Auto Reveille were on 26 to 32% of its turn-12 boards with no Tier 5+ purchase.

**Why levelling gets no credit (cloud).** Against these low-Tier nets the forced levelling line (standard curve
and the Volumizer core, piloted by the same net) loses badly: 5.62 against 3.38 against the week net at
45 Armor, 6.02 against 2.98 against the 15-Armor Mech net. The low-Tier boards are twice as large up to turn 12;
the forced boards catch up only by turn 16 to 18. Against ppo_big, which levels slowly, the same line won at
45 Armor. So in self-play a net can only learn to play high Tiers by being there, and being there loses until it
can: an exploration problem, not a question of network size or budget at this scale.

## For the next attempt

- Fixed lobby types are the lever that showed an effect; it could be a curriculum step on the new patch.
- A scaffold that gives practice at high Tiers (the curve on part of the seats, `WEEK_CURVE_DAYS`) is built
  and untested; taking it away afterwards is the test.
- The Patient Scout route is a reminder that a net finds generation routes to high-Tier cards before levelling.

## Where things are

On the Mac mini: `~/seaglass/runs/toy` (the four game runs `hyp_*`, their checks in `checks/`, the week run in
`week/`, whose `latest.pt` and `iter600_pure.pt` are both the pure net at iteration 600; the curve restart ran
8 unsaved iterations before the stop) and the clone `~/seaglass/runs/toyclone`. These
are Season 14 networks: they load only in a Season 14 build, or after `seaglass_rl.migrate`.
