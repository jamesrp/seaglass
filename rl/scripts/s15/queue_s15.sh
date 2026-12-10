#!/bin/bash
# The first Season 15 (Patch 37.2) training runs, on the Mac mini: a Season 14 net carried over by
# `seaglass_rl.migrate` and trained on ("warm"), against the same transformer trained from scratch ("scratch"), side by
# side for HOURS each, then ratings and head-to-head races.
#
#   M   migrate the Season 14 nets in SRC_NETS to runs/s15/init/<name>.pt (the optimizer state is dropped)
#   B   the start line: fast-ladder rating of the migrated WARM_FROM net, untrained (runs/s15/rate_w0)
#   T   side by side, HOURS each, both with --overlap (PR #18):
#         warm     train_lobby --init init/$WARM_FROM.pt with ppo_big's settings (L2's flags, 256 lobbies an iteration,
#                  one epoch, lr 5e-5 annealed over the hours)
#         scratch  train_lobby --pure, a fresh transformer of today's size (64 wide, 3 layers, 4 heads, ff 128), 256
#                  lobbies an iteration, one epoch, lr 3e-4 annealed over the hours (the toy hypothesis runs' recipe)
#   R   races of 4 seats against 4 (VS_GAMES lobbies): warm against w0, warm against scratch, scratch against w0; then
#       fast-ladder ratings of warm and scratch (RATE_GAMES lobbies); a summary in runs/s15/summary.txt
#
# Launch from the checkout, on jpfeiff-updates after `maturin develop`, when nothing else trains:
#   mkdir -p runs/s15 && cp rl/scripts/s15/queue_s15.sh runs/s15/ && nohup caffeinate -i bash runs/s15/queue_s15.sh \
#     > runs/s15/queue.log 2>&1 &
# runs/s15/queue_env (optional, sourced) may set HOURS, VS_GAMES, RATE_GAMES, GAMES, WORKERS, MAX_LOBBIES, DEVICE,
# THREADS, WARM_FROM, SRC_NETS, WARM_EXTRA, SCRATCH_EXTRA. Each stage leaves runs/s15/_<stage>_done and a restart skips
# finished stages (a half-finished T is not resumed: move its run dirs away first). touch runs/s15/queue_stop to stop
# between stages. Files: runs/s15/progress.txt, failures.txt, done.txt, COMMIT.
ROOT=${SEAGLASS_ROOT:-/Users/jamespfeiffer/seaglass}
cd "$ROOT" || exit 1
R=runs/s15
mkdir -p $R
HOURS=8
VS_GAMES=2000
RATE_GAMES=500
GAMES=256
WORKERS=4
MAX_LOBBIES=32
DEVICE=mps
THREADS=2
WARM_FROM=size_small
SRC_NETS="l2=runs/school/l2/latest.pt ppo_big=runs/amber/ppo_big/latest.pt size_small=runs/amber/size_small/latest.pt size_big=runs/amber/size_big/latest.pt"
WARM_EXTRA=()
SCRATCH_EXTRA=()
[ -f $R/queue_env ] && source $R/queue_env
export PATH="/opt/homebrew/opt/rustup/bin:/opt/homebrew/bin:$PATH"
COMMON=(--max-steps-per-turn 80 --no-reposition --max-lost-plays 10 --games $GAMES --epochs 1 --workers $WORKERS
  --iterations 1000000 --time-limit $HOURS --anneal-lr --anneal-time --overlap --eval-every 15 --threads $THREADS
  --device $DEVICE)
# L2's and ppo_big's league and schools (amber-eye queue 4), its rate.
WARM_FLAGS=(--p-bot 0.15 --force-curve standard --force-share 0.0 --school-tribes 1:0.3,2:0.2 --lr 5e-5 --replays
  --seed 15)
SCRATCH_FLAGS=(--pure --model transformer --d-model 64 --layers 3 --heads 4 --ff 128 --lr 3e-4 --replays --seed 15)

now() { date '+%Y-%m-%d %H:%M:%S %Z'; }
log() { echo "$(now) $1" | tee -a $R/progress.txt; }
fail() { echo "$(now) $1" >> $R/failures.txt; echo "FAILED: $1"; }
stopped() { [ -f $R/queue_stop ] && { log "stopped by queue_stop before $1"; exit 0; }; }

log "queue_s15 started, pid $$"
# Wait until nothing else trains or races on this machine.
while pgrep -f "seaglass_rl\.(train_lobby|train_search|ladder|distill)" >/dev/null; do sleep 60; done
COMMIT=$(git rev-parse HEAD)
echo $COMMIT > $R/COMMIT
log "code $COMMIT ($(git rev-parse --abbrev-ref HEAD)); HOURS=$HOURS GAMES=$GAMES VS_GAMES=$VS_GAMES WARM_FROM=$WARM_FROM"
PYTHONPATH=rl:bots python -c "import seaglass_rl.actions as a; assert a.ACTION_SPACE_SIZE == 336, a.ACTION_SPACE_SIZE" \
  || { fail "the installed extension or code is not Season 15's (run maturin develop on jpfeiff-updates)"; date > $R/done.txt; exit 1; }

stage() {  # $1 name, $2 function
  [ -f $R/_$1_done ] && { log "stage $1 already done"; return 0; }
  stopped "$1"
  log "stage $1 started"
  if $2; then date > $R/_$1_done; log "stage $1 done"; else fail "stage $1"; fi
}
setup() {  # $1 run dir: frozen code; refuses an existing run dir
  [ -e "$1" ] && { echo "$1 already exists"; return 1; }
  mkdir -p $1/code && git archive $COMMIT rl bots | tar -x -C $1/code && echo $COMMIT > $1/code/COMMIT
}
versus() {  # $1 net a, $2 net b, $3 name
  [ -f $R/$3.json ] && { echo "versus $3: already done"; return 0; }
  PYTHONPATH=rl:bots python -m seaglass_rl.ladder versus $1 $2 --games $VS_GAMES --seed 7950000 --workers 8 \
    --no-yardstick --out $R/$3.json > $R/$3.txt 2>&1
  local st=$?; tail -4 $R/$3.txt; return $st
}
rate() {  # $1 net, $2 name
  [ -f $R/$2.json ] && { echo "rate $2: already done"; return 0; }
  PYTHONPATH=rl:bots python -m seaglass_rl.ladder rate $1 --games $RATE_GAMES --workers 8 --no-yardstick \
    --out $R/$2.json > $R/$2.txt 2>&1
  local st=$?; tail -6 $R/$2.txt; return $st
}

stage_m() {
  mkdir -p $R/init
  local st=0 pair name src
  for pair in $SRC_NETS; do
    name=${pair%%=*}; src=${pair#*=}
    [ -f $R/init/$name.pt ] && continue
    [ -f $src ] || { echo "no $src"; st=1; continue; }
    PYTHONPATH=rl:bots python -m seaglass_rl.migrate $src $R/init/$name.pt || st=1
  done
  [ -f $R/init/$WARM_FROM.pt ] || st=1
  return $st
}
stage_b() { rate $R/init/$WARM_FROM.pt rate_w0; }
run() {  # $1 run dir; the rest: train_lobby flags
  local D=$1; shift
  setup $D || return 1
  SEAGLASS_MAX_LOBBIES=$MAX_LOBBIES PYTHONPATH=$ROOT/$D/code/rl:$ROOT/$D/code/bots \
    python -m seaglass_rl.train_lobby --run-dir $D "${COMMON[@]}" "$@" > $D.train.log 2>&1
}
stage_t() {
  run $R/warm --init $R/init/$WARM_FROM.pt "${WARM_FLAGS[@]}" "${WARM_EXTRA[@]}" &
  local pw=$!
  sleep 30
  run $R/scratch "${SCRATCH_FLAGS[@]}" "${SCRATCH_EXTRA[@]}" &
  local ps=$!
  log "warm pid $pw, scratch pid $ps"
  local st=0
  wait $pw || { st=1; echo "warm failed"; tail -30 $R/warm.train.log; }
  wait $ps || { st=1; echo "scratch failed"; tail -30 $R/scratch.train.log; }
  return $st
}
stage_r() {
  local st=0 W=$R/warm/latest.pt S=$R/scratch/latest.pt W0=$R/init/$WARM_FROM.pt
  versus $W $W0 race_warm_w0 || st=1
  versus $W $S race_warm_scratch || st=1
  versus $S $W0 race_scratch_w0 || st=1
  rate $W rate_warm || st=1
  rate $S rate_scratch || st=1
  {
    echo "Season 15 runs, code $COMMIT, $HOURS h each, finished $(now)"
    for f in race_warm_w0 race_warm_scratch race_scratch_w0 rate_w0 rate_warm rate_scratch; do
      echo "== $f"; tail -6 $R/$f.txt 2>/dev/null
    done
  } > $R/summary.txt
  return $st
}

stage M stage_m
stage B stage_b
stage T stage_t
stage R stage_r
date > $R/done.txt
log "queue_s15 done"
