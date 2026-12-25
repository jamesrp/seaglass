#!/bin/bash
# Puts the engine run (engine_s15.sh) in line behind a run that is still training: waits for WAIT_FOR, brings the
# checkout and its installed engine to origin/jpfeiff-updates, then runs engine_s15.sh.
#
# While a run or its closing races use the checkout and the venv, nothing in either changes: this script only waits.
# If the update, the build or the check after it fails, the checkout and the engine go back to where they were, so that
# the next run in line can start as if this one had never been there.
#
#   runs/s15/engine1_queued     made as this script starts: a later run waits for the next file if this one exists
#   runs/s15/done_engine1.txt   made when it ends in any way (engine_s15.sh writes it on success, else this script)
#
# Launch from the checkout, from a copy (bash reads a script as it runs, and the update may change this file):
#   git fetch origin && git show origin/<branch>:rl/scripts/s15/start_engine1.sh > runs/s15/start_engine1.sh
#   nohup caffeinate -i bash runs/s15/start_engine1.sh > runs/s15/engine1.log 2>&1 &
# touch runs/s15/queue_stop to stop it while it waits. The environment passes through to engine_s15.sh.
ROOT=${SEAGLASS_ROOT:-/Users/jamespfeiffer/seaglass}
cd "$ROOT" || exit 1
R=runs/s15
WAIT=${WAIT_FOR:-$R/done_grow_big16d.txt}
unset WAIT_FOR  # engine_s15.sh would read it
export RUN=engine1
export PATH="/opt/homebrew/opt/rustup/bin:/opt/homebrew/bin:$PATH"
. "${VENV:-.venv}/bin/activate" || exit 1

now() { date '+%Y-%m-%d %H:%M:%S %Z'; }
log() { echo "$(now) $1" | tee -a $R/progress.txt; }
fail() { echo "$(now) $1" >> $R/failures.txt; echo "FAILED: $1"; }
ended() { [ -f $R/done_$RUN.txt ] || echo "$(now) ended without finishing, see $R/engine1.log" > $R/done_$RUN.txt; }
build() { (cd rl && maturin develop --release --manifest-path ../engine/Cargo.toml --features python); }

rm -f $R/done_$RUN.txt
date > $R/${RUN}_queued
trap ended EXIT
trap 'exit 1' INT TERM
log "start_engine1 waits for $WAIT, pid $$"
while [ ! -f "$WAIT" ]; do
  [ -f $R/queue_stop ] && { log "start_engine1 stopped by queue_stop"; exit 0; }
  sleep 60
done
while pgrep -f "seaglass_rl\.(train_lobby|train_search|ladder|distill)" >/dev/null; do sleep 60; done

OLD=$(git rev-parse HEAD)
back() {
  fail "start_engine1: $1; back to $OLD"
  git reset -q --keep "$OLD" && build || fail "start_engine1: could not go back to $OLD, the checkout needs a look"
  exit 1
}
[ "$(git rev-parse --abbrev-ref HEAD)" = jpfeiff-updates ] || { fail "start_engine1: the checkout is not on jpfeiff-updates"; exit 1; }
git fetch -q origin jpfeiff-updates || { fail "start_engine1: no fetch from GitHub"; exit 1; }
git merge -q --ff-only origin/jpfeiff-updates || { fail "start_engine1: the checkout does not fast-forward"; exit 1; }
build || back "the engine does not build"
PYTHONPATH=rl:bots python -c "
import seaglass
from seaglass_rl import checkpoint, engine_starts, features
assert hasattr(seaglass.LobbyGame, 'hand_over') and features.PLAYER_DIM == 212
checkpoint.load('$R/big_120h.pt')
assert engine_starts.load_cores('rl/seaglass_rl/data/engine_cores/train.json')" || back "the new engine or code does not work"
log "start_engine1: checkout and engine at $(git rev-parse --short HEAD) (were at ${OLD:0:7})"
cp rl/scripts/s15/engine_s15.sh $R/engine_s15.sh
bash $R/engine_s15.sh
