#!/bin/bash
# Make the toy clone on the Mac (plan doc "Toy Battlegrounds: plan"): ~/seaglass/runs/toyclone (inside the checkout's
# ignored runs/ folder) on branch claude/project-thread-dcxfao (the old patch plus the toy options), with its own venv
# and engine build. It only reads the ~/seaglass checkout (its git objects, its remote's URL, its venv's package list,
# ppo_big's checkpoint) and never changes its files or its venv, so the checkout can move to the new patch while the toy
# runs. Results of the toy queue go to ~/seaglass/runs/toy.
# Run it once, after queue 4 has ended (the engine build uses every core for a few minutes), from anywhere:
#   git -C ~/seaglass fetch origin claude/project-thread-dcxfao
#   git -C ~/seaglass show origin/claude/project-thread-dcxfao:rl/scripts/toy/setup_clone.sh > /tmp/setup_clone.sh && bash /tmp/setup_clone.sh
set -e
MAIN=${MAIN:-/Users/jamespfeiffer/seaglass}
TOY=${TOY:-$MAIN/runs/toyclone}
R=${R:-$MAIN/runs/toy}
BRANCH=claude/project-thread-dcxfao
PY=${PY:-/opt/homebrew/opt/python@3.12/bin/python3.12}
export PATH="/opt/homebrew/opt/rustup/bin:/opt/homebrew/bin:$PATH"
[ -e "$TOY" ] && { echo "$TOY already exists: nothing done"; exit 1; }

echo "== clone"
git clone --quiet "$MAIN" "$TOY"
git -C "$TOY" remote set-url origin "$(git -C "$MAIN" remote get-url origin)"
git -C "$TOY" fetch --quiet origin $BRANCH
git -C "$TOY" checkout --quiet -B $BRANCH --track origin/$BRANCH
echo "clone at $(git -C "$TOY" rev-parse --short HEAD) on $BRANCH"

echo "== venv (the main venv's packages, minus the engine)"
"$PY" -m venv "$TOY/.venv"
"$MAIN/.venv/bin/python" -m pip freeze --exclude-editable | grep -v -i -E '^seaglass|@ file:' > "$TOY/.venv/requirements-from-main.txt"
"$TOY/.venv/bin/python" -m pip install --quiet --upgrade pip
"$TOY/.venv/bin/python" -m pip install --quiet -r "$TOY/.venv/requirements-from-main.txt"
"$TOY/.venv/bin/python" -m pip install --quiet maturin pytest

echo "== engine build"
cd "$TOY/rl"
source "$TOY/.venv/bin/activate"
maturin develop --release --manifest-path ../engine/Cargo.toml --features python
cd "$TOY"
PYTHONPATH=rl:bots python -c "import seaglass; g = seaglass.LobbyGame(seed=1, lobby_tribes=['mech'], armor=45, heroes=False); assert g.tribes == ['mech'], g.tribes; print('toy options: ok')"
PYTHONPATH=rl:bots python -m pytest -q rl/tests/test_games.py

echo "== ppo_big for the week's checks"
mkdir -p "$R/nets"
cp "$MAIN/runs/amber/ppo_big/latest.pt" "$R/nets/ppo_big.pt"
echo "setup done: $TOY"
