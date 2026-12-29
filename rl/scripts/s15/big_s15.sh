#!/bin/bash
# Season 15: the converted 4x net (Season 14's size_big, 0.70M parameters) trained on Patch 37.2 beside the warm
# 0.18M net, side by side for HOURS each. The warm net had the Mac shared with the scratch net for its first 48 hours,
# so the 4x net at 24 hours against warm_24h.pt is a race at equal hours and an equal share of the machine. After 48
# hours the two 0.18M nets gained less per hour (warm 0.26 places in its last 24 hours): this asks whether size is the
# limit.
#
#   K   keep the warm net at 48 hours: runs/s15/warm_48h.pt
#   T   side by side, HOURS each, --overlap, ppo_big's flags (L2's league and schools, 256 lobbies, one epoch):
#         big   train_lobby --init init/size_big.pt (migrated by queue_s15.sh), lr 5e-5 annealed, its own run dir
#               runs/s15/big with code frozen at the checkout's commit
#         warm  the warm net resumed from latest.pt (as continue_s15.sh), lr 5e-5 annealed, log warm.big.log
#   R   races of 4 seats against 4 (VS_GAMES lobbies): big against warm_24h (equal hours), big against warm now, big
#       against its start (init/size_big.pt), warm now against warm_48h; fast-ladder ratings of both; a summary in
#       runs/s15/summary_big.txt
#
# Launch from the checkout (jpfeiff-updates, the venv active) when nothing else trains:
#   cp rl/scripts/s15/big_s15.sh runs/s15/ && nohup caffeinate -i bash runs/s15/big_s15.sh > runs/s15/big.log 2>&1 &
# A further round resumes the 4x net (ROUND, FROM_TAG = its hours so far), alone with BIG_ONLY=1:
#   ROUND=2 FROM_TAG=24h HOURS=48 SEED=19 BIG_ONLY=1 nohup caffeinate -i bash runs/s15/big_s15.sh > runs/s15/big2.log 2>&1 &
#   K keeps runs/s15/big_<FROM_TAG>.pt; T logs big.cont<ROUND>.log (and warm.big<ROUND>.log unless BIG_ONLY=1); R races
#   the 4x net against big_<FROM_TAG>.pt and against the warm net's latest.pt, rates it, summary_big<ROUND>.txt.
# The environment may set HOURS, VS_GAMES, RATE_GAMES, GAMES, WORKERS, MAX_LOBBIES, DEVICE, THREADS, LR, SEED,
# BIG_FROM, BIG_EXTRA, ROUND, FROM_TAG, BIG_ONLY. Stage markers runs/s15/_big<ROUND><stage>_done; touch
# runs/s15/queue_stop to stop between stages.
ROOT=${SEAGLASS_ROOT:-/Users/jamespfeiffer/seaglass}
cd "$ROOT" || exit 1
R=runs/s15
HOURS=${HOURS:-24}
VS_GAMES=${VS_GAMES:-2000}
RATE_GAMES=${RATE_GAMES:-500}
GAMES=${GAMES:-256}
WORKERS=${WORKERS:-4}
MAX_LOBBIES=${MAX_LOBBIES:-32}
DEVICE=${DEVICE:-mps}
THREADS=${THREADS:-2}
LR=${LR:-5e-5}
SEED=${SEED:-18}
BIG_FROM=${BIG_FROM:-$R/init/size_big.pt}
read -r -a BIG_EXTRA <<< "${BIG_EXTRA:-}"
ROUND=${ROUND:-}
FROM_TAG=${FROM_TAG:-24h}
BIG_ONLY=${BIG_ONLY:-0}
P=big$ROUND
export PATH="/opt/homebrew/opt/rustup/bin:/opt/homebrew/bin:$PATH"
COMMON=(--max-steps-per-turn 80 --no-reposition --max-lost-plays 10 --games $GAMES --epochs 1 --workers $WORKERS
  --iterations 1000000 --time-limit $HOURS --anneal-lr --anneal-time --overlap --eval-every 15 --threads $THREADS
  --device $DEVICE)
FLAGS=(--p-bot 0.15 --force-curve standard --force-share 0.0 --school-tribes 1:0.3,2:0.2 --lr $LR --replays
  --seed $SEED)

now() { date '+%Y-%m-%d %H:%M:%S %Z'; }
log() { echo "$(now) $1" | tee -a $R/progress.txt; }
fail() { echo "$(now) $1" >> $R/failures.txt; echo "FAILED: $1"; }
stopped() { [ -f $R/queue_stop ] && { log "stopped by queue_stop before $1"; exit 0; }; }

log "big_s15 round '$ROUND' started, pid $$"
if [ -z "$ROUND" ]; then
  [ -f $R/warm/latest.pt ] && [ -f $R/warm_24h.pt ] && [ -f $BIG_FROM ] \
    || { fail "big_s15: needs runs/s15/warm/latest.pt, warm_24h.pt and $BIG_FROM"; exit 1; }
else
  [ -f $R/big/latest.pt ] && [ -f $R/warm/latest.pt ] \
    || { fail "big_s15 round $ROUND: needs runs/s15/big/latest.pt and warm/latest.pt"; exit 1; }
fi
while pgrep -f "seaglass_rl\.(train_lobby|train_search|ladder|distill)" >/dev/null; do sleep 60; done
COMMIT=$(git rev-parse HEAD)
PYTHONPATH=rl:bots python -c "import seaglass_rl.actions as a; assert a.ACTION_SPACE_SIZE == 336, a.ACTION_SPACE_SIZE" \
  || { fail "big_s15: the installed extension or code is not Season 15's"; exit 1; }
log "code $COMMIT; HOURS=$HOURS LR=$LR SEED=$SEED BIG_FROM=$BIG_FROM BIG_EXTRA=${BIG_EXTRA[*]} ROUND=$ROUND FROM_TAG=$FROM_TAG BIG_ONLY=$BIG_ONLY"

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

stage_k() {
  if [ -z "$ROUND" ]; then [ -f $R/warm_48h.pt ] || cp $R/warm/latest.pt $R/warm_48h.pt
  else [ -f $R/big_$FROM_TAG.pt ] || cp $R/big/latest.pt $R/big_$FROM_TAG.pt; fi
}
stage_t() {
  local D=$R/big st=0 pw=
  if [ -n "$ROUND" ]; then
    SEAGLASS_MAX_LOBBIES=$MAX_LOBBIES PYTHONPATH=$ROOT/$D/code/rl:$ROOT/$D/code/bots \
      python -m seaglass_rl.train_lobby --run-dir $D --resume $D/latest.pt "${COMMON[@]}" "${FLAGS[@]}" "${BIG_EXTRA[@]}" \
      > $R/big.cont$ROUND.log 2>&1 &
  elif [ ! -e $D/latest.pt ]; then
    rm -rf $D && mkdir -p $D/code && git archive $COMMIT rl bots | tar -x -C $D/code && echo $COMMIT > $D/code/COMMIT \
      || return 1
    SEAGLASS_MAX_LOBBIES=$MAX_LOBBIES PYTHONPATH=$ROOT/$D/code/rl:$ROOT/$D/code/bots \
      python -m seaglass_rl.train_lobby --run-dir $D --init $BIG_FROM "${COMMON[@]}" "${FLAGS[@]}" "${BIG_EXTRA[@]}" \
      > $D.train.log 2>&1 &
  else  # a restart after a stop: resume the big net
    SEAGLASS_MAX_LOBBIES=$MAX_LOBBIES PYTHONPATH=$ROOT/$D/code/rl:$ROOT/$D/code/bots \
      python -m seaglass_rl.train_lobby --run-dir $D --resume $D/latest.pt "${COMMON[@]}" "${FLAGS[@]}" "${BIG_EXTRA[@]}" \
      >> $D.train.log 2>&1 &
  fi
  local pb=$!
  if [ "$BIG_ONLY" != 1 ]; then
    sleep 30
    SEAGLASS_MAX_LOBBIES=$MAX_LOBBIES PYTHONPATH=$ROOT/$R/warm/code/rl:$ROOT/$R/warm/code/bots \
      python -m seaglass_rl.train_lobby --run-dir $R/warm --resume $R/warm/latest.pt "${COMMON[@]}" "${FLAGS[@]}" \
      > $R/warm.$P.log 2>&1 &
    pw=$!
  fi
  log "big pid $pb, warm pid ${pw:-none}"
  wait $pb || { st=1; echo "big failed"; tail -30 $D.train.log $R/big.cont$ROUND.log 2>/dev/null; }
  if [ -n "$pw" ]; then wait $pw || { st=1; echo "warm failed"; tail -30 $R/warm.$P.log; }; fi
  return $st
}
stage_r_round() {  # a further round: the 4x net against its start of the round and the warm net
  local st=0 B=$R/big/latest.pt W=$R/warm/latest.pt names="${P}_big_$FROM_TAG ${P}_big_warm rate_$P"
  versus $B $R/big_$FROM_TAG.pt ${P}_big_$FROM_TAG || st=1
  versus $B $W ${P}_big_warm || st=1
  rate $B rate_$P || st=1
  {
    echo "Season 15: the 4x net, round $ROUND from $FROM_TAG, $HOURS h (lr $LR, seed $SEED, BIG_ONLY=$BIG_ONLY), code $COMMIT, finished $(now)"
    for f in $names; do echo "== $f"; tail -6 $R/$f.txt 2>/dev/null; done
  } > $R/summary_$P.txt
  return $st
}
stage_r() {
  [ -n "$ROUND" ] && { stage_r_round; return; }
  local st=0 B=$R/big/latest.pt W=$R/warm/latest.pt names="big_warm24h big_warm big_w0 bigrun_warm_48h rate_big rate_warm_big"
  versus $B $R/warm_24h.pt big_warm24h || st=1
  versus $B $W big_warm || st=1
  versus $B $BIG_FROM big_w0 || st=1
  versus $W $R/warm_48h.pt bigrun_warm_48h || st=1
  rate $B rate_big || st=1
  rate $W rate_warm_big || st=1
  {
    echo "Season 15: the 4x net beside the warm net, $HOURS h each (lr $LR, seed $SEED), code $COMMIT, finished $(now)"
    for f in $names; do echo "== $f"; tail -6 $R/$f.txt 2>/dev/null; done
  } > $R/summary_big.txt
  return $st
}

stage K stage_k
stage T stage_t
stage R stage_r
date > $R/done_$P.txt
log "big_s15 round '$ROUND' done"
