#!/bin/bash
# Round 3 of the engine starts (engine_s15.sh): the net gets an unfinished engine and has to finish it.
# Half of the learner's seats are given an engine on turn 6 to 8 with none to five of its 6 or 7 cards missing, on Tavern
# Tier 4 to 6, beside their own strongest minions. The other half plays on from its own turn 5. The start is round 2's net.
# It trains and checks with code and an engine of its own, built here from COMMIT, so the checkout and the venv stay
# as they are. Launch from the checkout, the script copied out of COMMIT first:
#   nohup caffeinate -i bash runs/s15/engine3_files/start_engine3.sh COMMIT > runs/s15/engine3.log 2>&1 < /dev/null &
# The environment may set what engine_s15.sh reads. A restart builds nothing twice and resumes the run.
ROOT=${SEAGLASS_ROOT:-/Users/jamespfeiffer/seaglass}
cd "$ROOT" || exit 1
R=runs/s15
F=$R/engine3_files
CODE=$(git rev-parse --verify "$1^{commit}") || { echo "FAILED: no commit '$1'"; exit 1; }
export PATH="/opt/homebrew/opt/rustup/bin:/opt/homebrew/bin:$PATH"
. "${VENV:-.venv}/bin/activate" || exit 1
fail() { echo "$(date '+%Y-%m-%d %H:%M:%S %Z') start_engine3: $1" >> $R/failures.txt; echo "FAILED: $1"; exit 1; }

if [ "$(cat $F/ext/COMMIT 2>/dev/null)" != "$CODE" ]; then
  rm -rf $F/src $F/ext $F/wheel && mkdir -p $F/src $F/ext || fail "no room for the files"
  git archive "$CODE" | tar -x -C $F/src || fail "cannot read $CODE"
  # The checkout's own build directory stays out of it.
  CARGO_TARGET_DIR=$ROOT/$F/target maturin build --release --manifest-path $F/src/engine/Cargo.toml --features python -o $F/wheel \
    || fail "the engine does not build"
  python -m zipfile -e $F/wheel/*.whl $F/ext && echo "$CODE" > $F/ext/COMMIT || fail "the wheel does not unpack"
fi
W=$F/src/rl/seaglass_rl/data/engine_cores
PYTHONPATH=$ROOT/$F/ext:$F/src/rl:$F/src/bots python -c "
import inspect, seaglass
from seaglass_rl import engine_starts, checkpoint
assert '$F/ext' in seaglass.__file__, seaglass.__file__
assert 'keep' in inspect.signature(seaglass.LobbyGame.hand_over).parameters
engine_starts.load_cores('$W/wide_train.json')
checkpoint.load('${INIT:-$R/engine2/latest.pt}')" || fail "the new engine or code does not work"
export RUN=${RUN:-engine3} CODE EXT=$F/ext INIT=${INIT:-$R/engine2/latest.pt} SEED=${SEED:-33}
export TRAIN_CORES=${TRAIN_CORES:-$W/wide_train.json} TEST_CORES=${TEST_CORES:-$W/test.json} WIDE_TEST=${WIDE_TEST:-$W/wide_test.json}
export LATE_FROM=${LATE_FROM:-6} ENGINE_TURN=${ENGINE_TURN:-6-8} ENGINE_SHARE=${ENGINE_SHARE:-0.5}
export ENGINE_MISSING=${ENGINE_MISSING:-0-5} ENGINE_TIER=${ENGINE_TIER:-4-6} ENGINE_KEEP=1
exec bash $F/src/rl/scripts/s15/engine_s15.sh
