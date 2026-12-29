#!/bin/bash
# Season 15: two measurements to choose the next long run, about 1 to 2 hours on the Mac mini with nothing else running
# (a plain 2,000-lobby race of the 4x net takes 2 to 3 minutes there; the search costs 4 to 6 times a plain lobby).
#
#   S   the in-turn search with no lines (docs/amber-eye-plan.md, step 1) on the best Season 15 net, the 4x net at
#       120 hours, against itself, VS_GAMES lobbies an arm, 4 seats each, seed 7950000:
#         search4    a searches, 4 candidates and 8 samples
#         search8    a searches, 8 candidates and 16 samples
#         greedy     a takes its network's most likely action, no search (the control: how much is the first choice)
#   P   the speed of a 16x net (256 wide, 6 layers, 8 heads, ff 512; about 3.6M parameters) training with the 4x
#       net's settings on 37.2 (minibatch 2048 for memory, as in docs/speed-plan.md), fresh, alone, ITERS iterations
#       in runs/s15/speed16 (seconds an iteration from its log)
#   summary in runs/s15/summary_measure.txt
#
# Launch from the checkout (jpfeiff-updates, the venv active) when nothing else trains:
#   cp rl/scripts/s15/measure_s15.sh runs/s15/ && nohup caffeinate -i bash runs/s15/measure_s15.sh \
#     > runs/s15/measure.log 2>&1 &
# The environment may set NET, VS_GAMES, SEARCH_LOBBIES, ITERS, GAMES, WORKERS, MAX_LOBBIES, DEVICE, THREADS.
# Stage markers runs/s15/_meas<stage>_done; touch runs/s15/queue_stop to stop between stages.
ROOT=${SEAGLASS_ROOT:-/Users/jamespfeiffer/seaglass}
cd "$ROOT" || exit 1
R=runs/s15
NET=${NET:-$R/big/latest.pt}
VS_GAMES=${VS_GAMES:-2000}
SEARCH_LOBBIES=${SEARCH_LOBBIES:-20}
ITERS=${ITERS:-8}
GAMES=${GAMES:-256}
WORKERS=${WORKERS:-4}
MAX_LOBBIES=${MAX_LOBBIES:-32}
DEVICE=${DEVICE:-mps}
THREADS=${THREADS:-2}
export PATH="/opt/homebrew/opt/rustup/bin:/opt/homebrew/bin:$PATH"

now() { date '+%Y-%m-%d %H:%M:%S %Z'; }
log() { echo "$(now) $1" | tee -a $R/progress.txt; }
fail() { echo "$(now) $1" >> $R/failures.txt; echo "FAILED: $1"; }
stopped() { [ -f $R/queue_stop ] && { log "stopped by queue_stop before $1"; exit 0; }; }

log "measure_s15 started, pid $$"
[ -f $NET ] || { fail "measure_s15: no network at $NET"; exit 1; }
while pgrep -f "seaglass_rl\.(train_lobby|train_search|ladder|distill)" >/dev/null; do sleep 60; done
COMMIT=$(git rev-parse HEAD)
log "code $COMMIT; NET=$NET VS_GAMES=$VS_GAMES ITERS=$ITERS"

stage() {  # $1 name, $2 function
  [ -f $R/_meas$1_done ] && { log "stage meas$1 already done"; return 0; }
  stopped "meas$1"
  log "stage meas$1 started"
  if $2; then date > $R/_meas$1_done; log "stage meas$1 done"; else fail "stage meas$1"; fi
}
versus() {  # $1 name; the rest: ladder versus flags
  local name=$1; shift
  [ -f $R/$name.json ] && { echo "versus $name: already done"; return 0; }
  SEAGLASS_MAX_LOBBIES=$SEARCH_LOBBIES PYTHONPATH=rl:bots python -m seaglass_rl.ladder versus $NET $NET \
    --games $VS_GAMES --seed 7950000 --workers 8 --no-yardstick --out $R/$name.json "$@" > $R/$name.txt 2>&1
  local st=$?; tail -4 $R/$name.txt; return $st
}

stage_s() {
  local st=0
  versus meas_search4 --search-a --search-no-lines --search-m 4 --search-sims 8 || st=1
  versus meas_search8 --search-a --search-no-lines --search-m 8 --search-sims 16 || st=1
  versus meas_greedy --greedy-a || st=1
  return $st
}
stage_p() {
  local D=$R/speed16
  rm -rf $D
  SEAGLASS_MAX_LOBBIES=$MAX_LOBBIES PYTHONPATH=rl:bots python -m seaglass_rl.train_lobby --run-dir $D \
    --model transformer --d-model 256 --layers 6 --heads 8 --ff 512 --minibatch 2048 \
    --max-steps-per-turn 80 --no-reposition --max-lost-plays 10 --games $GAMES --epochs 1 --workers $WORKERS \
    --iterations $ITERS --overlap --eval-every 1000 --threads $THREADS --device $DEVICE \
    --p-bot 0.15 --force-curve standard --force-share 0.0 --school-tribes 1:0.3,2:0.2 --lr 5e-5 --seed 21 \
    > $R/speed16.train.log 2>&1
}

stage S stage_s
stage P stage_p
{
  echo "Season 15 measurements, code $COMMIT, net $NET, finished $(now)"
  for f in meas_search4 meas_search8 meas_greedy; do echo "== $f"; tail -4 $R/$f.txt 2>/dev/null; done
  echo "== 16x speed ($ITERS iterations, fresh)"
  head -1 $R/speed16.train.log 2>/dev/null
  grep "^iter" $R/speed16.train.log 2>/dev/null
} > $R/summary_measure.txt
date > $R/done_measure.txt
log "measure_s15 done"
