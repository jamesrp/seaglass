#!/bin/bash
# Toy Battlegrounds queue (plan doc "Toy Battlegrounds: plan"). Runs from the toy clone (~/seaglass/runs/toyclone, made
# by setup_clone.sh), never from the ~/seaglass checkout itself: the clone has its own venv and engine build, pinned to
# the old patch, and sits in the checkout's ignored runs/ folder. Results go to ~/seaglass/runs/toy.
#   H   the hypothesis runs: four from-scratch runs (--pure), one per game in H_GAMES (full vanilla five mech), today's
#       size (the transformer 64 wide, 3 layers), H_ITERS iterations of H_LOBBIES lobbies, one epoch, the same seed:
#       runs/toy/hyp_<game>.
#   HC  their checks: each run's snapshots H_CHECKS (50 100 200 300) in its own game with toycheck.py (Tier by turn,
#       Tier 5+ buys, boards, watched cards, comps, yardstick) and, except in mech, boardtypes.py (the type played on
#       turn 13); then one toycheck report per iteration across the games: runs/toy/checks/.
#   W   the Mech week: --pure from scratch at WEEK_ARCH, 256 lobbies an iteration, one epoch, a constant rate WEEK_LR,
#       WEEK_ARMOR Armor in WEEK_SEG_HOURS segments for WEEK_DAYS days, then WEEK_LAST_HOURS at each Armor of
#       WEEK_STEPS (30 15): runs/toy/week. With WEEK_CURVE_DAYS above 0 the first that many days add WEEK_CURVE (a
#       forced levelling curve on a share of the seats) and the whole week trains with --p-bot 0 instead of --pure.
#       After every segment a check (runs/toy/checks/week_<segment>_*): toycheck.py
#       at the segment's Armor and at 15, and ladder versus ppo_big in the Mech toy (15 Armor).
# Waits for queue 4 in ~/seaglass to end (runs/amber/queue4_done.txt and no trainer running). runs/toy/queue_env, if it
# exists then, is sourced: it may set STAGES (default "H HC W"), H_GAMES, H_ITERS, H_LOBBIES, H_SEED, H_CHECKS,
# H_SNAP, H_EXTRA, WEEK_ARCH, WEEK_ARMOR, WEEK_DAYS, WEEK_SEG_HOURS, WEEK_STEPS, WEEK_LAST_HOURS, WEEK_LR, WEEK_SEED,
# WEEK_LOBBIES, WEEK_CURVE_DAYS, WEEK_CURVE, WEEK_EXTRA, CHECK_LOBBIES, CHECK_WORKERS, DEVICE.
# Each run uses a frozen copy of rl/ and bots/ in <run dir>/code. A restart skips finished parts: a run marked _done is
# skipped, an unfinished one resumes from its latest.pt. Stop between parts with runs/toy/queue_stop.
# Files in runs/toy: queue_progress.txt, queue_failures.txt, queue_done.txt, queue_COMMIT, stage_<name>.log.
# Launch (Mac), from ~/seaglass:
#   cp runs/toyclone/rl/scripts/toy/queue_toy.sh runs/toy/ && nohup caffeinate -i bash runs/toy/queue_toy.sh > runs/toy/queue.log 2>&1 &
MAIN=${MAIN:-/Users/jamespfeiffer/seaglass}
TOY=${TOY:-$MAIN/runs/toyclone}
R=${R:-$MAIN/runs/toy}
cd $TOY || exit 1
BRANCH=claude/project-thread-dcxfao
STAGES="H HC W"
H_GAMES="full vanilla five mech"
H_ITERS=300
H_LOBBIES=256
H_SEED=21
H_CHECKS="50 100 200 300"
H_SNAP=10
H_EXTRA=()
WEEK_ARCH="128,4,4,256"  # d_model, layers, heads, ff: the 4x net of queue 4 (0.70M); today's size is 64,3,4,128
WEEK_ARMOR=45
WEEK_DAYS=6
WEEK_SEG_HOURS=24
WEEK_STEPS="30 15"
WEEK_LAST_HOURS=12
WEEK_LR=3e-4
WEEK_SEED=31
WEEK_LOBBIES=256
WEEK_CURVE_DAYS=0  # the first days with a forced levelling curve on a share of the seats (0: --pure throughout)
WEEK_CURVE="--force-curve standard --force-share 0.25"
WEEK_EXTRA=()
CHECK_LOBBIES=400
CHECK_WORKERS=8
DEVICE=mps
PPO_BIG=$R/nets/ppo_big.pt
unset SEAGLASS_MAX_LOBBIES SEAGLASS_GAME
export PATH="/opt/homebrew/opt/rustup/bin:/opt/homebrew/bin:$PATH"
mkdir -p $R/checks
now() { date '+%Y-%m-%d %H:%M:%S %Z'; }
fail() { echo "$(now) $1" >> $R/queue_failures.txt; echo "FAILED: $1"; }
halt() { fail "$1"; date > $R/queue_done.txt; exit 1; }
stopped() { if [ -f $R/queue_stop ]; then echo "$(now) stopped by queue_stop before: $1" >> $R/queue_progress.txt; echo "stop file found; exiting before $1"; exit 0; fi; }
progress() { echo "$(now) $1" >> $R/queue_progress.txt; echo "$1"; }

echo "toy queue started $(now), pid $$"
rm -f $R/queue_done.txt

# ---- wait for queue 4 ----
while true; do
  if [ -f $MAIN/runs/amber/queue4_done.txt ]; then
    pgrep -f "seaglass_rl\.(train_lobby|train_search|ladder|distill)" >/dev/null || break
  fi
  stopped "queue 4's end"
  sleep 60
done
echo "queue 4 has ended $(now)"
if [ -f $R/queue_env ]; then source $R/queue_env; echo "sourced queue_env"; fi
IFS=, read -r W_D W_L W_H W_F <<< "$WEEK_ARCH"
echo "STAGES=$STAGES H_GAMES=$H_GAMES H_ITERS=$H_ITERS H_LOBBIES=$H_LOBBIES H_SEED=$H_SEED H_CHECKS=$H_CHECKS H_EXTRA=${H_EXTRA[*]}"
echo "WEEK_ARCH=$W_D,$W_L,$W_H,$W_F WEEK_ARMOR=$WEEK_ARMOR WEEK_DAYS=$WEEK_DAYS x ${WEEK_SEG_HOURS}h WEEK_STEPS=$WEEK_STEPS x ${WEEK_LAST_HOURS}h WEEK_LR=$WEEK_LR WEEK_EXTRA=${WEEK_EXTRA[*]}"

# ---- code ----
[ "$(git branch --show-current)" = "$BRANCH" ] || halt "the clone is on '$(git branch --show-current)', not $BRANCH"
SETUP=$(git rev-parse HEAD)
if [ -z "$SKIP_PULL" ]; then
  git fetch origin $BRANCH || halt "git fetch failed"
  git merge --ff-only origin/$BRANCH || halt "git merge --ff-only origin/$BRANCH was refused (not a fast-forward, or local changes)"
fi
COMMIT=$(git rev-parse HEAD)
echo $COMMIT > $R/queue_COMMIT
source .venv/bin/activate || halt "no venv in $TOY"
if [ -n "$(git diff --stat $SETUP HEAD -- engine)" ]; then
  echo "engine changed since $SETUP; rebuilding"
  (cd rl && maturin develop --release --manifest-path ../engine/Cargo.toml --features python) || halt "engine rebuild failed"
fi
PYTHONPATH=rl:bots python -c "import seaglass; g = seaglass.LobbyGame(seed=1, lobby_tribes=['mech'], armor=45, heroes=False); assert g.tribes == ['mech'], g.tribes" \
  || halt "the engine build has no toy options: wrong build"
echo "code at $COMMIT"

COMMON=(--epochs 1 --max-steps-per-turn 80 --no-reposition --max-lost-plays 10 --threads 2 --device $DEVICE)

frozen() {  # $1 run dir: a frozen copy of rl/ and bots/ at COMMIT (kept if the run dir has one)
  [ -d $1/code/rl ] && return 0
  mkdir -p $1/code && git archive $COMMIT rl bots | tar -x -C $1/code && echo $COMMIT > $1/code/COMMIT
}
iteration() {  # $1 checkpoint: its iteration
  PYTHONPATH=rl:bots python -c "import sys, torch; print(int(torch.load(sys.argv[1], map_location='cpu', weights_only=False)['iteration']))" $1
}
train() {  # $1 run dir, $2 game; the rest: train_lobby flags. Resumes from latest.pt when there is one.
  local run=$1 game=$2; shift 2
  frozen $run || return 1
  local from=()
  [ -f $run/latest.pt ] && from=(--resume $run/latest.pt)
  echo "train $run ($game) ${from[*]} $* started $(now)"
  PYTHONPATH=$run/code/rl:$run/code/bots python -m seaglass_rl.train_lobby --run-dir $run --game $game "${COMMON[@]}" \
    "${from[@]}" "$@" >> $run/train.txt 2>&1
  local st=$?
  tail -3 $run/train.txt
  return $st
}
yardstick_of() { [ "$1" = mech ] && echo hspulse-2026-11-30-mech || echo hspulse-2026-11-30; }
toycheck() {  # $1 game, $2 net, $3 out name; the rest: toycheck flags (code from the run's frozen copy in $CODE)
  local game=$1 net=$2 name=$3; shift 3
  [ -f $R/checks/$name.json ] && { echo "check $name: already done"; return 0; }
  SEAGLASS_GAME=$game PYTHONPATH=$CODE/rl:$CODE/bots python $CODE/rl/scripts/review/toycheck.py $net 9400000 $CHECK_LOBBIES \
    $R/checks/$name.json --turns 10,12,14,16 --yardstick $(yardstick_of $game) --workers $CHECK_WORKERS "$@" \
    > $R/checks/$name.log 2>&1
  local st=$?
  [ $st -eq 0 ] || echo "check $name failed (exit $st)"
  return $st
}
run_stage() {  # $1 stage name, $2 function
  stopped "stage $1"
  echo; echo "===== stage $1 started $(now)"
  $2 2>&1 | tee -a $R/stage_$1.log
  local st=${PIPESTATUS[0]}
  progress "$1 exit $st"
  if [ $st -ne 0 ]; then
    { echo "stage $1 exited $st at $(now); last 30 log lines:"; tail -30 $R/stage_$1.log; echo; } >> $R/queue_failures.txt
  fi
  echo "===== stage $1 ended $(now), exit $st"
}

# ---- H: the hypothesis runs ----
stage_h() {
  local st=0 g run it left
  for g in $H_GAMES; do
    run=$R/hyp_$g
    [ -f $run/_done ] && { echo "hyp_$g: done"; continue; }
    stopped "hyp_$g"
    left=$H_ITERS
    if [ -f $run/latest.pt ]; then it=$(iteration $run/latest.pt) && left=$((H_ITERS - it)); fi
    if [ $left -gt 0 ]; then
      train $run $g --pure --model transformer --d-model 64 --layers 3 --heads 4 --ff 128 --iterations $left \
        --games $H_LOBBIES --lr 3e-4 --anneal-lr --snapshot-every $H_SNAP --seed $H_SEED "${H_EXTRA[@]}" || { fail "hyp_$g training"; st=1; continue; }
    fi
    date > $run/_done
    progress "hyp_$g done"
  done
  return $st
}

# ---- HC: their checks ----
stage_hc() {
  local st=0 g i net
  for g in $H_GAMES; do
    CODE=$R/hyp_$g/code
    for i in $H_CHECKS; do
      stopped "check hyp_${g}_$i"
      net=$R/hyp_$g/snapshots/iter_$(printf %05d $i).pt
      [ -f $net ] || { echo "hyp_$g: no snapshot $i"; st=1; continue; }
      toycheck $g $net hyp_${g}_$i || st=1
      if [ $g != mech ] && [ ! -f $R/checks/types_${g}_$i.json ]; then
        SEAGLASS_GAME=$g NET=$net PYTHONPATH=$CODE/rl:$CODE/bots python $CODE/rl/scripts/review/boardtypes.py 9500000 \
          $CHECK_LOBBIES $R/checks/types_${g}_$i.json --curve off --workers $CHECK_WORKERS > $R/checks/types_${g}_$i.log 2>&1 \
          || { echo "boardtypes hyp_${g}_$i failed"; st=1; }
      fi
    done
  done
  for i in $H_CHECKS; do  # one report per iteration, the games side by side
    local files=()
    for g in $H_GAMES; do [ -f $R/checks/hyp_${g}_$i.json ] && files+=($R/checks/hyp_${g}_$i.json); done
    [ ${#files[@]} -gt 0 ] && PYTHONPATH=$CODE/rl:$CODE/bots python $CODE/rl/scripts/review/toycheck.py --report "${files[@]}" \
      > $R/checks/report_hyp_$i.txt 2>&1
  done
  return $st
}

# ---- W: the Mech week ----
week_check() {  # $1 segment name, $2 Armor
  local st=0 net=$R/week/latest.pt
  CODE=$R/week/code
  toycheck mech $net week_${1}_a$2 --armor $2 || st=1
  [ "$2" != 15 ] && { toycheck mech $net week_${1}_a15 --armor 15 || st=1; }
  if [ -f $PPO_BIG ] && [ ! -f $R/checks/week_${1}_vs_ppo_big.json ]; then
    PYTHONPATH=$CODE/rl:$CODE/bots python -m seaglass_rl.ladder versus $net $PPO_BIG --game mech --games $CHECK_LOBBIES \
      --seed 9600000 --workers $CHECK_WORKERS --no-yardstick --out $R/checks/week_${1}_vs_ppo_big.json \
      > $R/checks/week_${1}_vs_ppo_big.txt 2>&1 || { echo "versus week_$1 failed"; st=1; }
    tail -3 $R/checks/week_${1}_vs_ppo_big.txt
  fi
  return $st
}
week_segment() {  # $1 segment name, $2 Armor, $3 hours; the rest: more train_lobby flags
  local run=$R/week name=$1 armor=$2 hours=$3; shift 3
  [ -f $run/_seg_$name ] && { echo "week segment $name: done"; return 0; }
  stopped "week segment $name"
  train $run mech --model transformer --d-model $W_D --layers $W_L --heads $W_H --ff $W_F --armor $armor --time-limit $hours \
    --iterations 1000000 --games $WEEK_LOBBIES --lr $WEEK_LR --snapshot-every 50 --seed $WEEK_SEED "$@" "${WEEK_EXTRA[@]}" \
    || { fail "week segment $name"; return 1; }
  date > $run/_seg_$name
  progress "week segment $name (Armor $armor, ${hours}h, $*) done at iteration $(iteration $run/latest.pt)"
  week_check $name $armor || fail "week check $name"
  return 0
}
stage_w() {
  local d a mode=(--pure) curve
  read -r -a curve <<< "$WEEK_CURVE"
  [ "$WEEK_CURVE_DAYS" -gt 0 ] && mode=(--p-bot 0)  # a curve is a scaffold: the run is no longer --pure
  for d in $(seq 1 $WEEK_DAYS); do
    if [ $d -le $WEEK_CURVE_DAYS ]; then week_segment day$d $WEEK_ARMOR $WEEK_SEG_HOURS "${mode[@]}" "${curve[@]}" || return 1
    else week_segment day$d $WEEK_ARMOR $WEEK_SEG_HOURS "${mode[@]}" || return 1; fi
  done
  for a in $WEEK_STEPS; do week_segment armor$a $a $WEEK_LAST_HOURS "${mode[@]}" || return 1; done
  date > $R/week/_done
}

for s in $STAGES; do
  case $s in
    H) run_stage H stage_h ;;
    HC) run_stage HC stage_hc ;;
    W) run_stage W stage_w ;;
    *) fail "unknown stage $s" ;;
  esac
done
date > $R/queue_done.txt
progress "queue done"
