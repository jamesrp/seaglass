#!/bin/bash
# Season 15: grow a 16x net (256 wide, 6 layers, 8 heads, ff 512; 3.63M parameters) from the 4x net at 120 hours
# (runs/s15/big/latest.pt, 0.71M, the best Season 15 net), as the 4x net was grown from ppo_big in Amber Eye's
# queue 4 (docs/amber-eye-plan.md, "The 4x student"): a fresh student fitted to the 4x net's games, then PPO.
# The 4x net gained 0.21 places in its last 48 hours; measure_s15.sh found a 16x net trains at about 2 minutes an
# iteration on the Mac (2.2 times the 4x net).
#
#   K   keep the 4x net: runs/s15/big_120h.pt (the teacher, and the rival in the races)
#   G   distill generate: GEN_LOBBIES lobbies (2,000: about 2.1M decisions, as many as the 4x student had) of the
#       4x net with the search (no lines, 8 candidates, 16 samples) on four seats, runs/s15/grow/data
#   D   distill train --student 256,6,8,512: the 4x net's policy on every decision, the search's on the searched
#       ones, the 4x net's place distribution as the critic's target; STUDENT_EPOCHS epochs at STUDENT_LR, minibatch
#       2048, MPS (the CPU if MPS fails): runs/s15/grow/student.pt. Then a race of the student against the 4x net
#       (grow_student_big). If the student is more than GATE places behind (a − 4.5 > GATE), the queue stops here.
#   T   PPO from the student for HOURS, alone, the 4x net's flags (lr 5e-5 annealed over the hours, --overlap,
#       256 lobbies, one epoch, league and schools) and minibatch 2048: runs/s15/<RUN16> with code frozen at the
#       checkout's commit, log runs/s15/<RUN16>.train.log (RUN16 is big16 unless set)
#   R   races of 4 seats against 4 (VS_GAMES lobbies): the 16x net against the 4x net at 120 hours and against its
#       start (the student); a fast-ladder rating; a summary in runs/s15/summary_grow_<RUN16>.txt
#
# Launch from the checkout (jpfeiff-updates, the venv active) when nothing else trains:
#   cp rl/scripts/s15/grow_s15.sh runs/s15/ && nohup caffeinate -i bash runs/s15/grow_s15.sh > runs/s15/grow.log 2>&1 &
# The environment may set HOURS, GEN_LOBBIES, STUDENT_EPOCHS, STUDENT_LR, GATE, VS_GAMES, RATE_GAMES, GAMES, WORKERS,
# MAX_LOBBIES, DEVICE, THREADS, LR, SEED, RUN16, POOL_SEED, INIT16, WAIT_FOR, YIELD_TO, YIELD_DONE, MINIBATCH, MICRO,
# CODE, EXT and SRC.
# A second try at stage T (the first 16x run, big16, fell behind the 4x net from its first iterations: its league was
# empty for 10 iterations, so it played rule bots alone, and its updates moved 3 times as far as the 4x net's):
#   RUN16=big16b LR=2.5e-5 SEED=23 POOL_SEED="runs/s15/grow/student.pt runs/s15/big_120h.pt" \
#     nohup caffeinate -i bash runs/s15/grow_s15.sh > runs/s15/grow2.log 2>&1 &
#   RUN16 names the run dir (stages K, G and D are skipped as done); POOL_SEED's nets are copied into its snapshots as
#   iter_00000_<n>.pt before the first iteration, so the league holds them from the start (they sort before its own).
# A later round of PPO from the 16x net that a run ended with (INIT16, instead of the student; the race "start" is
# then against that net) after that run's queue is done (WAIT_FOR, a file to wait for):
#   RUN16=big16e INIT16=runs/s15/big16d/latest.pt LR=1.25e-5 SEED=26 WAIT_FOR=runs/s15/done_grow_big16d.txt \
#     POOL_SEED="runs/s15/big16d/latest.pt runs/s15/big_120h.pt" \
#     nohup caffeinate -i bash runs/s15/grow16e.sh > runs/s15/grow16e.log 2>&1 &
#   (from a copy under another name: bash reads a script as it runs, so do not overwrite the copy a queue runs from)
#   YIELD_TO and YIELD_DONE let another queued run go first: once WAIT_FOR is there, if the file YIELD_TO exists
#   (e.g. runs/s15/engine1_queued, made when that run is placed on the Mac), wait for YIELD_DONE as well
#   (runs/s15/done_engine1.txt). The code is frozen at the checkout's commit after the last wait.
# MINIBATCH (2048) is the rows of one optimizer step; MICRO splits it into chunks of that many rows for memory
# (train_lobby --micro-batch): MINIBATCH=4096 MICRO=2048 is the 4x recipe's batch on the 16x net in 16 GB.
# CODE, EXT and SRC run a round on code and an engine of its own, so the checkout and its venv stay as they are:
# start_grow.sh COMMIT builds them (CODE the commit to freeze, EXT the unpacked extension, SRC that commit's tree,
# paths under the checkout) and runs this script from SRC. Without them, the checkout's code and the venv's engine.
# Stage markers runs/s15/_grow<stage>_done (T and R with RUN16 in the name); touch runs/s15/queue_stop to stop
# between stages. A restart after a stop skips finished stages and resumes the 16x net from its latest.pt.
ROOT=${SEAGLASS_ROOT:-/Users/jamespfeiffer/seaglass}
cd "$ROOT" || exit 1
R=runs/s15
G=$R/grow
TEACHER=$R/big_120h.pt
STUDENT=$G/student.pt
INIT16=${INIT16:-$STUDENT}
WAIT_FOR=${WAIT_FOR:-}
YIELD_TO=${YIELD_TO:-}
YIELD_DONE=${YIELD_DONE:-}
CODE=${CODE:-}
EXT=${EXT:-}
SRC=${SRC:-}
RUN16=${RUN16:-big16}
D16=$R/$RUN16
read -r -a POOL_SEED <<< "${POOL_SEED:-}"
HOURS=${HOURS:-48}
GEN_LOBBIES=${GEN_LOBBIES:-2000}
STUDENT_EPOCHS=${STUDENT_EPOCHS:-6}
STUDENT_LR=${STUDENT_LR:-1e-3}
GATE=${GATE:-0.10}
VS_GAMES=${VS_GAMES:-2000}
RATE_GAMES=${RATE_GAMES:-500}
GAMES=${GAMES:-256}
WORKERS=${WORKERS:-4}
MAX_LOBBIES=${MAX_LOBBIES:-32}
DEVICE=${DEVICE:-mps}
THREADS=${THREADS:-2}
MINIBATCH=${MINIBATCH:-2048}
MICRO=${MICRO:-}
LR=${LR:-5e-5}
SEED=${SEED:-22}
export PATH="/opt/homebrew/opt/rustup/bin:/opt/homebrew/bin:$PATH"
COMMON=(--max-steps-per-turn 80 --no-reposition --max-lost-plays 10 --games $GAMES --epochs 1 --workers $WORKERS
  --iterations 1000000 --time-limit $HOURS --anneal-lr --anneal-time --overlap --eval-every 15 --threads $THREADS
  --device $DEVICE --minibatch $MINIBATCH)
[ -n "$MICRO" ] && COMMON+=(--micro-batch $MICRO)
FLAGS=(--p-bot 0.15 --force-curve standard --force-share 0.0 --school-tribes 1:0.3,2:0.2 --lr $LR --replays
  --seed $SEED)

now() { date '+%Y-%m-%d %H:%M:%S %Z'; }
log() { echo "$(now) $1" | tee -a $R/progress.txt; }
fail() { echo "$(now) $1" >> $R/failures.txt; echo "FAILED: $1"; }
stopped() { [ -f $R/queue_stop ] && { log "stopped by queue_stop before $1"; exit 0; }; }

log "grow_s15 started, pid $$"
if [ -n "$WAIT_FOR" ]; then
  log "waiting for $WAIT_FOR"
  while [ ! -f "$WAIT_FOR" ]; do stopped "the wait for $WAIT_FOR"; sleep 60; done
fi
if [ -n "$YIELD_TO" ] && [ -e "$YIELD_TO" ]; then
  log "$YIELD_TO is there: waiting for $YIELD_DONE"
  while [ ! -f "$YIELD_DONE" ]; do stopped "the wait for $YIELD_DONE"; sleep 60; done
fi
[ -f $R/big/latest.pt ] || [ -f $TEACHER ] || { fail "grow_s15: no 4x net at $R/big/latest.pt"; exit 1; }
while pgrep -f "seaglass_rl\.(train_lobby|train_search|ladder|distill)" >/dev/null; do sleep 60; done
if [ -n "$CODE" ]; then
  COMMIT=$(git rev-parse --verify "$CODE^{commit}") || { fail "grow_s15: no commit $CODE"; exit 1; }
else
  COMMIT=$(git rev-parse HEAD)
fi
# The code and engine of the checks and races (the run itself uses its frozen copy, with EXT before it).
if [ -n "$EXT" ]; then
  [ -n "$SRC" ] || { fail "grow_s15: EXT without SRC"; exit 1; }
  LIBPY=$ROOT/$EXT:$ROOT/$SRC/rl:$ROOT/$SRC/bots
else
  LIBPY=rl:bots
fi
PYTHONPATH=$LIBPY python -c "import seaglass_rl.actions as a; assert a.ACTION_SPACE_SIZE == 336, a.ACTION_SPACE_SIZE" \
  || { fail "grow_s15: the installed extension or code is not Season 15's"; exit 1; }
log "code $COMMIT${EXT:+ (engine $EXT)}; MINIBATCH=$MINIBATCH MICRO=${MICRO:-none} GAMES=$GAMES HOURS=$HOURS GEN_LOBBIES=$GEN_LOBBIES STUDENT_EPOCHS=$STUDENT_EPOCHS STUDENT_LR=$STUDENT_LR GATE=$GATE LR=$LR SEED=$SEED RUN16=$RUN16 INIT16=$INIT16"

stage() {  # $1 name, $2 function
  [ -f $R/_grow$1_done ] && { log "stage grow$1 already done"; return 0; }
  stopped "grow$1"
  log "stage grow$1 started"
  if $2; then date > $R/_grow$1_done; log "stage grow$1 done"; return 0; fi
  fail "stage grow$1"; return 1
}
versus() {  # $1 net a, $2 net b, $3 name
  [ -f $R/$3.json ] && { echo "versus $3: already done"; return 0; }
  PYTHONPATH=$LIBPY python -m seaglass_rl.ladder versus $1 $2 --games $VS_GAMES --seed 7950000 --workers 8 \
    --no-yardstick --out $R/$3.json > $R/$3.txt 2>&1
  local st=$?; tail -4 $R/$3.txt; return $st
}
rate() {  # $1 net, $2 name
  [ -f $R/$2.json ] && { echo "rate $2: already done"; return 0; }
  PYTHONPATH=$LIBPY python -m seaglass_rl.ladder rate $1 --games $RATE_GAMES --workers 8 --no-yardstick \
    --out $R/$2.json > $R/$2.txt 2>&1
  local st=$?; tail -6 $R/$2.txt; return $st
}
gap() {  # $1 race name: its "a - 4.5" figure
  sed -n 's/^a - 4\.5: \([-+0-9.]*\).*/\1/p' $R/$1.txt | tail -1
}

stage_k() { [ -f $TEACHER ] || cp $R/big/latest.pt $TEACHER; }
stage_g() {
  mkdir -p $G
  [ -f $G/data/meta.json ] && { echo "data already generated"; return 0; }
  rm -rf $G/data
  SEAGLASS_MAX_LOBBIES=20 PYTHONPATH=rl:bots python -m seaglass_rl.distill generate --model $TEACHER \
    --lobbies $GEN_LOBBIES --search-seats 4 --search-no-lines --out $G/data --workers 8 --seed 9200000 \
    > $G/generate.log 2>&1
  local st=$?; tail -3 $G/generate.log; return $st
}
stage_d() {
  if [ ! -f $STUDENT ]; then
    PYTHONPATH=rl:bots python -m seaglass_rl.distill train --init $TEACHER --data $G/data --student 256,6,8,512 \
      --value-target teacher --anchor-coef 1.0 --epochs $STUDENT_EPOCHS --lr $STUDENT_LR --minibatch 2048 \
      --device $DEVICE --threads $THREADS --out $STUDENT > $G/train.log 2>&1
    if [ $? -ne 0 ]; then
      echo "the student's training failed on $DEVICE; again on the cpu"; tail -5 $G/train.log
      PYTHONPATH=rl:bots python -m seaglass_rl.distill train --init $TEACHER --data $G/data --student 256,6,8,512 \
        --value-target teacher --anchor-coef 1.0 --epochs $STUDENT_EPOCHS --lr $STUDENT_LR --minibatch 2048 \
        --device cpu --threads 8 --out $STUDENT >> $G/train.log 2>&1 || return 1
    fi
  fi
  tail -3 $G/train.log
  versus $STUDENT $TEACHER grow_student_big || return 1
  local g; g=$(gap grow_student_big)
  [ -n "$g" ] || { echo "no result in grow_student_big.txt"; return 1; }
  if awk -v g="$g" -v t="$GATE" 'BEGIN { exit !(g > t) }'; then
    echo "the student is $g places behind the 4x net (a - 4.5 > $GATE): stopping before PPO"
    return 1
  fi
}
stage_t() {
  if [ -e $D16/latest.pt ]; then  # a restart after a stop: resume the 16x net
    SEAGLASS_MAX_LOBBIES=$MAX_LOBBIES PYTHONPATH=${EXT:+$ROOT/$EXT:}$ROOT/$D16/code/rl:$ROOT/$D16/code/bots \
      python -m seaglass_rl.train_lobby --run-dir $D16 --resume $D16/latest.pt "${COMMON[@]}" "${FLAGS[@]}" \
      >> $D16.train.log 2>&1
  else
    [ -f $INIT16 ] || { echo "INIT16: no file $INIT16"; return 1; }
    rm -rf $D16 && mkdir -p $D16/code $D16/snapshots && git archive $COMMIT rl bots | tar -x -C $D16/code \
      && echo $COMMIT > $D16/code/COMMIT || return 1
    local n=0 f
    for f in "${POOL_SEED[@]}"; do
      [ -f "$f" ] || { echo "POOL_SEED: no file $f"; return 1; }
      n=$((n + 1)); cp "$f" $D16/snapshots/iter_00000_$n.pt && echo "league seed iter_00000_$n.pt: $f"
    done
    SEAGLASS_MAX_LOBBIES=$MAX_LOBBIES PYTHONPATH=${EXT:+$ROOT/$EXT:}$ROOT/$D16/code/rl:$ROOT/$D16/code/bots \
      python -m seaglass_rl.train_lobby --run-dir $D16 --init $INIT16 "${COMMON[@]}" "${FLAGS[@]}" \
      > $D16.train.log 2>&1
  fi
  local st=$?; [ $st -eq 0 ] || tail -30 $D16.train.log; return $st
}
stage_r() {
  local st=0 B=$D16/latest.pt start=grow_${RUN16}_student
  [ "$INIT16" = "$STUDENT" ] || start=grow_${RUN16}_start
  local names="grow_student_big grow_${RUN16}_big $start rate_$RUN16"
  versus $B $TEACHER grow_${RUN16}_big || st=1
  versus $B $INIT16 $start || st=1
  rate $B rate_$RUN16 || st=1
  {
    echo "Season 15: the 16x net grown from the 4x net at 120 hours, then $HOURS h of PPO in $D16 from $INIT16 (lr $LR, minibatch $MINIBATCH${MICRO:+ in chunks of $MICRO}, $GAMES lobbies, seed $SEED, league seeds: ${POOL_SEED[*]:-none}), code $COMMIT, finished $(now)"
    echo "== the student"; grep -E "epoch|agree|saved" $G/train.log 2>/dev/null | tail -8
    for f in $names; do echo "== $f"; tail -6 $R/$f.txt 2>/dev/null; done
  } > $R/summary_grow_$RUN16.txt
  return $st
}

stage K stage_k || exit 1
stage G stage_g || exit 1
stage D stage_d || exit 1
stage T$RUN16 stage_t || exit 1
stage R$RUN16 stage_r
date > $R/done_grow_$RUN16.txt
log "grow_s15 done"
