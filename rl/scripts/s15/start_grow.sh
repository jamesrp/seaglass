#!/bin/bash
# A 16x round (grow_s15.sh) on code and an engine of its own, built here from COMMIT, so the Mac's checkout and its
# venv stay as they are (as start_engine3.sh does for the engine runs). Files in runs/s15/<RUN16>_files: src (COMMIT's
# tree), ext (the engine built from it), target (cargo's build directory). Launch from the checkout, after
# `git fetch origin <branch>`, with the script copied out of COMMIT first:
#   git show COMMIT:rl/scripts/s15/start_grow.sh > runs/s15/start_grow_<RUN16>.sh
#   RUN16=... INIT16=... [the rest of grow_s15.sh's settings] \
#     nohup caffeinate -i bash runs/s15/start_grow_<RUN16>.sh COMMIT > runs/s15/<RUN16>.log 2>&1 < /dev/null &
# A third 16x round with the 4x recipe's batch (4,096 rows a step, in two chunks for memory) at half its rate:
#   RUN16=big16f INIT16=runs/s15/big16e/latest.pt LR=2.5e-5 MINIBATCH=4096 MICRO=2048 SEED=27 \
#     POOL_SEED="runs/s15/big16e/latest.pt runs/s15/big_120h.pt" ...
# A restart builds nothing twice, and grow_s15.sh resumes the run from its latest.pt.
ROOT=${SEAGLASS_ROOT:-/Users/jamespfeiffer/seaglass}
cd "$ROOT" || exit 1
R=runs/s15
: "${RUN16:?set RUN16}" "${INIT16:?set INIT16}"
F=$R/${RUN16}_files
CODE=$(git rev-parse --verify "$1^{commit}") || { echo "FAILED: no commit '$1'"; exit 1; }
export PATH="/opt/homebrew/opt/rustup/bin:/opt/homebrew/bin:$HOME/.cargo/bin:$PATH"
. "${VENV:-.venv}/bin/activate" || exit 1
fail() { echo "$(date '+%Y-%m-%d %H:%M:%S %Z') start_grow $RUN16: $1" >> $R/failures.txt; echo "FAILED: $1"; exit 1; }

if [ "$(cat $F/ext/COMMIT 2>/dev/null)" != "$CODE" ]; then
  rm -rf $F/src $F/ext $F/wheel && mkdir -p $F/src $F/ext || fail "no room for the files"
  git archive "$CODE" | tar -x -C $F/src || fail "cannot read $CODE"
  # The checkout's own build directory stays out of it.
  CARGO_TARGET_DIR=$ROOT/$F/target maturin build --release --manifest-path $F/src/engine/Cargo.toml --features python \
    -o $F/wheel || fail "the engine does not build"
  python -m zipfile -e $F/wheel/*.whl $F/ext && echo "$CODE" > $F/ext/COMMIT || fail "the wheel does not unpack"
fi
PYTHONPATH=$ROOT/$F/ext:$F/src/rl:$F/src/bots python -c "
import seaglass, seaglass_rl.actions as a
from seaglass_rl import checkpoint
assert '$F/ext' in seaglass.__file__, seaglass.__file__
assert a.ACTION_SPACE_SIZE == 336, a.ACTION_SPACE_SIZE
checkpoint.load('$INIT16')" || fail "the new engine or code does not work, or $INIT16 does not load"
export CODE EXT=$F/ext SRC=$F/src
exec bash $F/src/rl/scripts/s15/grow_s15.sh
