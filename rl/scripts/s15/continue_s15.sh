#!/bin/bash
# The first Season 15 runs, continued: queue_s15.sh's warm and scratch nets trained on for HOURS more each, side by
# side, each resumed in its own run dir (weights, Adam state, iteration count and snapshot pool) with the code frozen
# there. After 8 hours the warm net led by 0.58 places but gained 0.24 over its second half, the scratch net 0.52:
# this asks whether the scratch net closes the gap.
#
#   K   keep the 8-hour nets: runs/s15/warm_8h.pt and scratch_8h.pt (copies of each latest.pt)
#   C   side by side, HOURS each, the 8-hour flags with --resume <dir>/latest.pt and a new seed:
#         warm     lr WARM_LR (its own starting rate, 5e-5) annealed over the hours
#         scratch  lr SCRATCH_LR (half its starting rate, 1.5e-4) annealed over the hours
#       logs runs/s15/warm.cont.log and scratch.cont.log
#   R   races of 4 seats against 4 (VS_GAMES lobbies): each net against its 8-hour self, warm against scratch, warm
#       against w0 (the migrated net, untrained); fast-ladder ratings of both; a summary in runs/s15/summary_cont.txt
#
# Launch from the checkout (jpfeiff-updates, the venv active) when queue_s15.sh is done and nothing else trains:
#   cp rl/scripts/s15/continue_s15.sh runs/s15/ && nohup caffeinate -i bash runs/s15/continue_s15.sh \
#     > runs/s15/continue.log 2>&1 &
# A second round, 24 hours from the 24-hour nets:
#   ROUND=2 FROM_TAG=24h HOURS=24 SEED=17 nohup caffeinate -i bash runs/s15/continue_s15.sh > runs/s15/continue2.log 2>&1 &
# The environment, or runs/s15/continue_env (optional, sourced after it), may set HOURS, VS_GAMES, RATE_GAMES, WARM_LR, SCRATCH_LR, SEED,
# WARM_ONLY=1 (resume the warm net alone), and for a further round ROUND and FROM_TAG (say ROUND=2 FROM_TAG=24h: the
# nets kept as warm_24h.pt and scratch_24h.pt, logs <net>.cont2.log, races cont2_*, summary_cont2.txt; the first round
# is ROUND= FROM_TAG=8h). Stage markers runs/s15/_cont<ROUND><stage>_done; touch runs/s15/queue_stop to stop between
# stages; stopping one trainer early (SIGINT, then SIGTERM) leaves its latest.pt from the last 20 iterations.
ROOT=${SEAGLASS_ROOT:-/Users/jamespfeiffer/seaglass}
cd "$ROOT" || exit 1
R=runs/s15
HOURS=${HOURS:-16}
VS_GAMES=${VS_GAMES:-2000}
RATE_GAMES=${RATE_GAMES:-500}
GAMES=${GAMES:-256}
WORKERS=${WORKERS:-4}
MAX_LOBBIES=${MAX_LOBBIES:-32}
DEVICE=${DEVICE:-mps}
THREADS=${THREADS:-2}
WARM_FROM=${WARM_FROM:-size_small}
WARM_LR=${WARM_LR:-5e-5}
SCRATCH_LR=${SCRATCH_LR:-1.5e-4}
SEED=${SEED:-16}
WARM_ONLY=${WARM_ONLY:-0}
ROUND=${ROUND:-}
FROM_TAG=${FROM_TAG:-8h}
[ -f $R/continue_env ] && source $R/continue_env
export PATH="/opt/homebrew/opt/rustup/bin:/opt/homebrew/bin:$PATH"
COMMON=(--max-steps-per-turn 80 --no-reposition --max-lost-plays 10 --games $GAMES --epochs 1 --workers $WORKERS
  --iterations 1000000 --time-limit $HOURS --anneal-lr --anneal-time --overlap --eval-every 15 --threads $THREADS
  --device $DEVICE)
WARM_FLAGS=(--p-bot 0.15 --force-curve standard --force-share 0.0 --school-tribes 1:0.3,2:0.2 --lr $WARM_LR --replays
  --seed $SEED)
P=cont$ROUND
SCRATCH_FLAGS=(--pure --model transformer --d-model 64 --layers 3 --heads 4 --ff 128 --lr $SCRATCH_LR --replays
  --seed $SEED)

now() { date '+%Y-%m-%d %H:%M:%S %Z'; }
log() { echo "$(now) $1" | tee -a $R/progress.txt; }
fail() { echo "$(now) $1" >> $R/failures.txt; echo "FAILED: $1"; }
stopped() { [ -f $R/queue_stop ] && { log "stopped by queue_stop before $1"; exit 0; }; }

log "continue_s15 round '$ROUND' started, pid $$"
[ -f $R/done.txt ] && [ -f $R/warm/latest.pt ] && [ -f $R/scratch/latest.pt ] \
  || { fail "queue_s15.sh has not finished: no runs/s15/done.txt or latest.pt"; exit 1; }
while pgrep -f "seaglass_rl\.(train_lobby|train_search|ladder|distill)" >/dev/null; do sleep 60; done
log "code: warm $(cat $R/warm/code/COMMIT), scratch $(cat $R/scratch/code/COMMIT); HOURS=$HOURS WARM_LR=$WARM_LR SCRATCH_LR=$SCRATCH_LR SEED=$SEED WARM_ONLY=$WARM_ONLY FROM_TAG=$FROM_TAG"

stage() {  # $1 name, $2 function
  [ -f $R/_$P$1_done ] && { log "stage $P$1 already done"; return 0; }
  stopped "$P$1"
  log "stage $P$1 started"
  if $2; then date > $R/_$P$1_done; log "stage $P$1 done"; else fail "stage $P$1"; fi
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
resume() {  # $1 run dir; the rest: train_lobby flags. The code frozen in the run dir, the log beside it.
  local D=$1; shift
  SEAGLASS_MAX_LOBBIES=$MAX_LOBBIES PYTHONPATH=$ROOT/$D/code/rl:$ROOT/$D/code/bots \
    python -m seaglass_rl.train_lobby --run-dir $D --resume $D/latest.pt "${COMMON[@]}" "$@" > $D.$P.log 2>&1
}

stage_k() {
  [ -f $R/warm_$FROM_TAG.pt ] || cp $R/warm/latest.pt $R/warm_$FROM_TAG.pt || return 1
  [ -f $R/scratch_$FROM_TAG.pt ] || cp $R/scratch/latest.pt $R/scratch_$FROM_TAG.pt || return 1
}
stage_c() {
  resume $R/warm "${WARM_FLAGS[@]}" &
  local pw=$! ps=
  if [ "$WARM_ONLY" != 1 ]; then
    sleep 30
    resume $R/scratch "${SCRATCH_FLAGS[@]}" &
    ps=$!
  fi
  log "warm pid $pw, scratch pid ${ps:-none}"
  local st=0
  wait $pw || { st=1; echo "warm failed"; tail -30 $R/warm.$P.log; }
  if [ -n "$ps" ]; then wait $ps || { st=1; echo "scratch failed"; tail -30 $R/scratch.$P.log; }; fi
  return $st
}
stage_r() {
  local st=0 W=$R/warm/latest.pt S=$R/scratch/latest.pt W0=$R/init/$WARM_FROM.pt names
  versus $W $R/warm_$FROM_TAG.pt ${P}_warm_$FROM_TAG || st=1
  versus $W $W0 ${P}_warm_w0 || st=1
  if [ "$WARM_ONLY" != 1 ]; then
    versus $S $R/scratch_$FROM_TAG.pt ${P}_scratch_$FROM_TAG || st=1
    versus $W $S ${P}_warm_scratch || st=1
    rate $S rate_scratch_$P || st=1
    names="${P}_warm_$FROM_TAG ${P}_warm_w0 ${P}_scratch_$FROM_TAG ${P}_warm_scratch rate_warm_$P rate_scratch_$P"
  else
    versus $W $S ${P}_warm_scratch_$FROM_TAG || st=1
    names="${P}_warm_$FROM_TAG ${P}_warm_w0 ${P}_warm_scratch_$FROM_TAG rate_warm_$P"
  fi
  rate $W rate_warm_$P || st=1
  {
    echo "Season 15 runs continued $HOURS h from $FROM_TAG (warm lr $WARM_LR, scratch lr $SCRATCH_LR, seed $SEED), finished $(now)"
    for f in $names; do echo "== $f"; tail -6 $R/$f.txt 2>/dev/null; done
  } > $R/summary_$P.txt
  return $st
}

stage K stage_k
stage C stage_c
stage R stage_r
date > $R/done_$P.txt
log "continue_s15 round '$ROUND' done"
