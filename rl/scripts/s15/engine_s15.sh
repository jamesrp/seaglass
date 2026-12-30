#!/bin/bash
# Season 15: teach the best net to pilot an engine it is handed (docs/results/engines/README.md, step 4 of the lead).
# A late school with engine starts: the best net plays the turns before LATE_FROM and is frozen; the learner, which
# starts as the same net, plays and learns from there. On a turn of ENGINE_TURN, ENGINE_SHARE of its seats are given a
# warband of the build finder in place of their own; the other seats play their own warband on, so that the learner
# does not forget the game it has.
#
#   T   train_lobby --late-from --early-net --engine-cores for HOURS (the 4x net's flags: lr 5e-5 annealed over the
#       hours, --overlap, 256 lobbies, one epoch), the league seeded with the best net: runs/s15/<RUN> with code
#       frozen at the commit CODE, log runs/s15/<RUN>.train.log
#   C   the prize check (rl/scripts/review/prize.py) of its last net and of the best net, on builds the training never
#       showed (TEST_CORES), handed over on turns 8 and 10: runs/s15/<RUN>_check/
#   R   a race of 4 seats against 4 in the game itself (VS_GAMES lobbies, no engine handed over) against the best net:
#       what the training did to the late turns of the game it already played
#
# The gate, fixed before the run: on the held-out builds the trained net's place closes at least half of the gap
# between the untrained net and the finder's planner on turn 8 (4.24 against 1.26: 2.75 or better), and on turn 10 it
# is no worse than the seat's own board (4.13, untrained 5.15, planner 3.10).
#
# Round 2 (start_engine2.sh, after round 1 learned its 34 cores and failed on builds of cards it had never seen): INIT
# is a network to start the late turns from in place of BEST, WIDE_TEST a second file of held-out builds, checked as
# the first. Its gate, fixed before the run:
#   - on WIDE_TEST from turn 8, and on the published builds from turn 8, the place closes at least half of the gap
#     between the untrained BEST and the planner (published: 2.75 or better, as before);
#   - in the race against BEST, a place of 4.54 or better (round 1: 4.58), so that the ordinary game holds.
#
# Round 3 (start_engine3.sh: the net has to finish the engine): ENGINE_MISSING, ENGINE_TIER and ENGINE_KEEP hand over
# engines with cards missing, on a lower Tier, beside the seat's own minions, from an earlier turn (LATE_FROM=6). It
# adds the checks `part_*`: engines with three cards missing on Tier 5 on turn 8, for the new net and for INIT,
# and `own_*`: the ordinary game from turn 8, with the engine cards on the seat's own board, for those two and BEST.
# Its gate, fixed before the run, is the ordinary game, because from turn 6 on the net can now change its own way
# there: 4.46 or better in the race against BEST (round 2: 4.51).
#
# CODE is the commit to train from (HEAD), EXT a directory with an engine of that commit, for a run that must not
# touch the checkout or its venv.
#
# Needs an engine built from a commit with `LobbyGame.hand_over` and the late counters (maturin develop --release).
# Launch from the checkout (jpfeiff-updates, the venv active) when nothing else trains:
#   cp rl/scripts/s15/engine_s15.sh runs/s15/ && nohup caffeinate -i bash runs/s15/engine_s15.sh > runs/s15/engine.log 2>&1 &
# The environment may set RUN, INIT, WIDE_TEST, CODE, EXT, ENGINE_MISSING, ENGINE_TIER, ENGINE_KEEP, HOURS, LATE_FROM, ENGINE_TURN, ENGINE_SHARE, TRAIN_CORES, TEST_CORES, BEST, LR, SEED,
# VS_GAMES, CHECK_GAMES, GAMES, WORKERS, MAX_LOBBIES, DEVICE, THREADS and WAIT_FOR (a file to wait for). Stage markers
# runs/s15/_<RUN><stage>_done; touch runs/s15/queue_stop to stop between stages. A restart skips finished stages and
# resumes the net from its latest.pt.
ROOT=${SEAGLASS_ROOT:-/Users/jamespfeiffer/seaglass}
cd "$ROOT" || exit 1
R=runs/s15
RUN=${RUN:-engine1}
D=$R/$RUN
BEST=${BEST:-$R/big_120h.pt}
HOURS=${HOURS:-24}
LATE_FROM=${LATE_FROM:-8}
ENGINE_TURN=${ENGINE_TURN:-8-10}
ENGINE_SHARE=${ENGINE_SHARE:-0.75}
TRAIN_CORES=${TRAIN_CORES:-rl/seaglass_rl/data/engine_cores/train.json}
TEST_CORES=${TEST_CORES:-rl/seaglass_rl/data/engine_cores/test.json}
INIT=${INIT:-}
WIDE_TEST=${WIDE_TEST:-}
CODE=${CODE:-HEAD}
EXT=${EXT:-}
ENGINE_MISSING=${ENGINE_MISSING:-}
ENGINE_TIER=${ENGINE_TIER:-}
ENGINE_KEEP=${ENGINE_KEEP:-}
# Every stage runs the run's own frozen code.
PYC=${EXT:+$ROOT/$EXT:}$ROOT/$D/code/rl:$ROOT/$D/code/bots
export BUILD_BOARDS=${BUILD_BOARDS:-$ROOT/target/release/build_boards}
VS_GAMES=${VS_GAMES:-2000}
CHECK_GAMES=${CHECK_GAMES:-1000}
GAMES=${GAMES:-256}
WORKERS=${WORKERS:-4}
MAX_LOBBIES=${MAX_LOBBIES:-32}
DEVICE=${DEVICE:-mps}
THREADS=${THREADS:-2}
LR=${LR:-5e-5}
SEED=${SEED:-31}
WAIT_FOR=${WAIT_FOR:-}
export PATH="/opt/homebrew/opt/rustup/bin:/opt/homebrew/bin:$PATH"
FLAGS=(--max-steps-per-turn 80 --no-reposition --max-lost-plays 10 --games $GAMES --epochs 1 --workers $WORKERS
  --iterations 1000000 --time-limit $HOURS --anneal-lr --anneal-time --overlap --eval-every 30 --threads $THREADS
  --device $DEVICE --p-bot 0.0 --lr $LR --seed $SEED --late-from $LATE_FROM --early-net $BEST
  --engine-cores $TRAIN_CORES --engine-turn $ENGINE_TURN --engine-share $ENGINE_SHARE)
[ -n "$ENGINE_MISSING" ] && FLAGS+=(--engine-missing $ENGINE_MISSING)
[ -n "$ENGINE_TIER" ] && FLAGS+=(--engine-tier $ENGINE_TIER)
[ -n "$ENGINE_KEEP" ] && FLAGS+=(--engine-keep)

now() { date '+%Y-%m-%d %H:%M:%S %Z'; }
log() { echo "$(now) $1" | tee -a $R/progress.txt; }
fail() { echo "$(now) $1" >> $R/failures.txt; echo "FAILED: $1"; }
stopped() { [ -f $R/queue_stop ] && { log "stopped by queue_stop before $1"; exit 0; }; }

log "engine_s15 $RUN started, pid $$"
if [ -n "$WAIT_FOR" ]; then
  log "waiting for $WAIT_FOR"
  while [ ! -f "$WAIT_FOR" ]; do stopped "the wait for $WAIT_FOR"; sleep 60; done
fi
for f in $BEST $TRAIN_CORES $TEST_CORES $INIT $WIDE_TEST; do [ -f $f ] || { fail "engine_s15: no file $f"; exit 1; }; done
while pgrep -f "seaglass_rl\.(train_lobby|train_search|ladder|distill)" >/dev/null; do sleep 60; done
COMMIT=$(git rev-parse --verify "$CODE^{commit}") || { fail "engine_s15: no commit $CODE"; exit 1; }
PYTHONPATH=${EXT:+$ROOT/$EXT} python -c "import seaglass; assert hasattr(seaglass.LobbyGame, 'hand_over') and seaglass.late_counter_names()" \
  || { fail "engine_s15: the installed engine is older than the engine starts: maturin develop --release"; exit 1; }
log "code $COMMIT; RUN=$RUN HOURS=$HOURS LATE_FROM=$LATE_FROM ENGINE_TURN=$ENGINE_TURN ENGINE_SHARE=$ENGINE_SHARE ENGINE_MISSING=$ENGINE_MISSING ENGINE_TIER=$ENGINE_TIER ENGINE_KEEP=$ENGINE_KEEP EXT=$EXT LR=$LR SEED=$SEED BEST=$BEST INIT=$INIT TRAIN_CORES=$TRAIN_CORES WIDE_TEST=$WIDE_TEST"

stage() {  # $1 name, $2 function
  [ -f $R/_$RUN$1_done ] && { log "stage $RUN$1 already done"; return 0; }
  stopped "$RUN$1"
  log "stage $RUN$1 started"
  if $2; then date > $R/_$RUN$1_done; log "stage $RUN$1 done"; return 0; fi
  fail "stage $RUN$1"; return 1
}
stage_t() {
  local from=()
  if [ -e $D/latest.pt ]; then  # a restart after a stop
    from=(--resume $D/latest.pt)
  else
    rm -rf $D && mkdir -p $D/code $D/snapshots && git archive $COMMIT rl bots | tar -x -C $D/code \
      && echo $COMMIT > $D/code/COMMIT && cp $BEST $D/snapshots/iter_00000_1.pt || return 1
    [ -n "$INIT" ] && from=(--init $INIT)
  fi
  SEAGLASS_MAX_LOBBIES=$MAX_LOBBIES PYTHONPATH=$PYC \
    python -m seaglass_rl.train_lobby --run-dir $D "${from[@]}" "${FLAGS[@]}" >> $D.train.log 2>&1
  local st=$?; [ $st -eq 0 ] || tail -30 $D.train.log; return $st
}
check() {  # $1 net, $2 name, $3 mode, $4 turn, $5 cores (TEST_CORES), then options of prize.py
  [ -s ${D}_check/$2.json ] && { echo "check $2: already done"; return 0; }
  PYTHONPATH=$PYC OMP_NUM_THREADS=1 python $D/code/rl/scripts/review/prize.py run $1 ${5:-$TEST_CORES} ${D}_check/$2.json \
    --mode $3 --turn $4 --games $CHECK_GAMES --ranks 1-999 --workers 8 "${@:6}" > ${D}_check/$2.txt 2>&1
  local st=$?; head -2 ${D}_check/$2.txt; return $st
}
stage_c() {
  local st=0 t
  [ -x "$BUILD_BOARDS" ] || cargo build --release -p seaglass_tools --bin build_boards || return 1
  mkdir -p ${D}_check
  for t in 8 10; do
    check $D/latest.pt pilot_$t pilot $t || st=1
    check $BEST pilot_${t}_before pilot $t || st=1
    check $BEST planner_$t lobbies $t || st=1
    [ -n "$WIDE_TEST" ] || continue
    check $D/latest.pt wide_$t pilot $t $WIDE_TEST || st=1
    check $BEST wide_${t}_before pilot $t $WIDE_TEST || st=1
    check $BEST wide_planner_$t lobbies $t $WIDE_TEST || st=1
  done
  check $BEST plain plain 10 || st=1
  if [ -n "$ENGINE_MISSING" ]; then
    check $D/latest.pt part_8 pilot 8 $WIDE_TEST --missing 3 --tier 5 --keep || st=1
    check ${INIT:-$BEST} part_8_before pilot 8 $WIDE_TEST --missing 3 --tier 5 --keep || st=1
    check $D/latest.pt own_8 plain 8 $TRAIN_CORES || st=1
    check ${INIT:-$BEST} own_8_before plain 8 $TRAIN_CORES || st=1
    check $BEST own_8_best plain 8 $TRAIN_CORES || st=1
  fi
  return $st
}
stage_r() {
  [ -f $R/${RUN}_best.json ] && return 0
  PYTHONPATH=$PYC python -m seaglass_rl.ladder versus $D/latest.pt $BEST --games $VS_GAMES --seed 7950000 --workers 8 \
    --no-yardstick --out $R/${RUN}_best.json > $R/${RUN}_best.txt 2>&1
  local st=$?; tail -4 $R/${RUN}_best.txt; return $st
}

stage T stage_t || exit 1
stage C stage_c
stage R stage_r
{
  echo "Season 15: engine starts, $HOURS h in $D from $BEST (lr $LR, seed $SEED), code $COMMIT, finished $(now)"
  for f in ${D}_check/*.txt $R/${RUN}_best.txt; do echo "== $f"; head -12 $f; done
} > $R/summary_$RUN.txt
date > $R/done_$RUN.txt
log "engine_s15 done"
