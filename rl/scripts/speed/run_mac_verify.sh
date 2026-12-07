#!/bin/bash
# Verifies the speed work (docs/speed-plan.md) on the Mac mini, in its own clone and venv, so the main
# checkout's branch or engine can change meanwhile and the toy runs are not touched.
#
#   From the main checkout:  nohup caffeinate -i bash /tmp/run_mac_verify.sh COMMIT > runs/speed/verify.log 2>&1 &
#   (git show COMMIT:rl/scripts/speed/run_mac_verify.sh > /tmp/run_mac_verify.sh first, so the checkout can be on any branch)
#
#   setup   runs/speedclone: a clone of this repository at COMMIT (`git clone --shared`), its own venv (the
#           main venv's Python and torch version) and engine build. Reused if present.
#   2b      the GPU update's floor with other bucket counts and under torch.compile (5 minutes)
#   off/on  train_lobby from ppo_big with ppo_big's settings, ITERS iterations, without and with --overlap
#           (same seed): the speed per iteration and the learning
#   fp16    the same with --overlap --amp fp16 for FP16_ITERS iterations: it runs on MPS, and its speed
#   races   on against off (VS_GAMES lobbies), each against ppo_big (VS_GAMES_REF lobbies)
#   summary seconds per iteration of each arm, and the races
#
# Results: runs/speed/verify-<time>/ in the main checkout (summary.txt, each arm's log.jsonl and train.log, the
# races' .txt/.json). Each stage is skipped if its result exists, so a rerun resumes. About 75 minutes.
# Overrides for a test elsewhere: ITERS, FP16_ITERS, GAMES, VS_GAMES, VS_GAMES_REF, DEVICE, WORKERS, VS_WORKERS,
# NET, VENV (use this venv as it is: no venv or engine build), OUT, EVAL_GAMES, SKIP_2B=1.
set -u
COMMIT=${1:?usage: run_mac_verify.sh COMMIT}
MAIN=$(pwd)
CL=$MAIN/runs/speedclone
NET=${NET:-$MAIN/runs/amber/ppo_big/latest.pt}
ITERS=${ITERS:-60}
FP16_ITERS=${FP16_ITERS:-15}
GAMES=${GAMES:-256}
VS_GAMES=${VS_GAMES:-1000}
VS_GAMES_REF=${VS_GAMES_REF:-600}
DEVICE=${DEVICE:-mps}
WORKERS=${WORKERS:-5}
VS_WORKERS=${VS_WORKERS:-8}
OUT=${OUT:-$MAIN/runs/speed/verify-$(date +%Y%m%d-%H%M)}
export PATH="/opt/homebrew/opt/rustup/bin:/opt/homebrew/bin:$PATH"
unset SEAGLASS_MAX_LOBBIES SEAGLASS_DEVICE SEAGLASS_WORKERS SEAGLASS_THREADS SEAGLASS_AMP
now() { date '+%Y-%m-%d %H:%M:%S %Z'; }
step() { echo "$(now) $1" | tee -a $OUT/progress.txt; }
die() { step "FAILED: $1"; exit 1; }
mkdir -p $OUT
[ -f "$NET" ] || die "no network at $NET"
if pgrep -f "python.* -m seaglass_rl\.(train_lobby|train_search|ladder|distill)" > /dev/null; then
  die "another Seaglass run is using the Mac: $(pgrep -fl 'seaglass_rl\.' | head -3)"
fi
step "verify started, commit $COMMIT, out $OUT"

# ---- setup ----
git cat-file -e "$COMMIT^{commit}" 2>/dev/null || git fetch origin claude/project-thread-q1mh5m || die "git fetch failed"
git cat-file -e "$COMMIT^{commit}" || die "commit $COMMIT not found"
if [ ! -d $CL/.git ]; then
  git clone --shared --no-checkout "$MAIN" $CL || die "clone failed"
fi
git -C $CL fetch -q "$MAIN" "$COMMIT" 2>/dev/null || true
git -C $CL checkout -q --detach "$COMMIT" || die "checkout of $COMMIT in the clone failed"
if [ -n "${VENV:-}" ]; then
  PY=$VENV/bin/python
else
  PY=$CL/.venv/bin/python
  if [ ! -x $PY ]; then
    BASE=$($MAIN/.venv/bin/python -c "import sys; print(sys._base_executable)")
    step "venv from $BASE with the main venv's packages (minus the engine)"
    $BASE -m venv $CL/.venv || die "venv failed"
    $MAIN/.venv/bin/python -m pip freeze --exclude-editable | grep -v -i -E '^seaglass|@ file:' > $CL/.venv/requirements-from-main.txt
    $CL/.venv/bin/python -m pip install -q --upgrade pip && $CL/.venv/bin/python -m pip install -q -r $CL/.venv/requirements-from-main.txt \
      && $CL/.venv/bin/python -m pip install -q maturin pytest || die "pip install failed"
  fi
  if [ ! -f $CL/.engine_built ] || [ "$(cat $CL/.engine_built)" != "$COMMIT" ]; then
    step "building the engine"
    (cd $CL/rl && VIRTUAL_ENV=$CL/.venv PATH=$CL/.venv/bin:$PATH maturin develop --release \
      --manifest-path ../engine/Cargo.toml --features python > $OUT/engine_build.txt 2>&1) || die "engine build failed (engine_build.txt)"
    echo "$COMMIT" > $CL/.engine_built
  fi
fi
cd $CL
export PYTHONPATH=$CL/rl:$CL/bots:$CL/rl/scripts/speed
S=$CL/rl/scripts/speed
[ -f $OUT/start.pt ] || cp $NET $OUT/start.pt
grep -q -- "--overlap" rl/seaglass_rl/train_lobby.py || die "the clone has no --overlap: wrong commit"
step "smoke test"
$PY - "$OUT/start.pt" > $OUT/smoke.txt 2>&1 <<'EOF' || die "smoke test failed (smoke.txt): does the network match this engine?"
import sys
from seaglass_rl import checkpoint
from seaglass_rl.play import GameSpec, LobbyConfig, PlayOptions, play_games
model, _ = checkpoint.load(sys.argv[1])
res = play_games(LobbyConfig(), [GameSpec(seed=1, controllers=["m"] * 8)], {"m": model}, PlayOptions(max_steps_per_turn=80), ("m",))
print("smoke ok:", res[0].turns, "turns")
EOF

# ---- 2b ----
if [ -z "${SKIP_2B:-}" ] && [ ! -f $OUT/mps_2b.txt ]; then
  step "2b"
  OMP_NUM_THREADS=1 $PY $S/rollout_prof.py $OUT/start.pt 16 --capture $OUT/cap16.pkl > $OUT/rollout16.txt 2>&1 || die "2b capture"
  $PY $S/device_bench.py $OUT/cap16.pkl $OUT/start.pt --device $DEVICE --sizes 1x,4x --no-ppo --no-infer \
    --buckets 1,2,4,16 --compile > $OUT/mps_2b.tmp 2>&1 && mv $OUT/mps_2b.tmp $OUT/mps_2b.txt || step "2b failed (mps_2b.tmp)"
  rm -f $OUT/cap16.pkl
fi

# ---- the arms ----
FLAGS=(--max-steps-per-turn 80 --no-reposition --max-lost-plays 10 --p-bot 0.15 --force-curve standard --force-share 0.0
  --school-tribes 1:0.3,2:0.2 --lr 5e-5 --anneal-lr --threads 2 --device $DEVICE --games $GAMES --epochs 1
  --workers $WORKERS --seed 21 --eval-every 100000 --eval-games ${EVAL_GAMES:-200} --no-eval-probe --no-eval-yardstick)
arm() {  # $1 name, $2 iterations, rest: extra flags
  local A=$1 D=$OUT/$1 N=$2; shift 2
  if [ -f $D/latest.pt ] && [ "$(grep -c . $D/log.jsonl 2>/dev/null)" -ge "$N" ]; then step "arm $A: already done"; return 0; fi
  rm -rf $D && mkdir -p $D/snapshots && cp $OUT/start.pt $D/snapshots/iter_00000.pt
  step "arm $A ($N iterations) $*"
  $PY -m seaglass_rl.train_lobby --run-dir $D --init $OUT/start.pt "${FLAGS[@]}" --iterations $N ${1+"$@"} > $D/train.log 2>&1 \
    || { step "arm $A failed"; tail -30 $D/train.log; return 1; }
  step "arm $A done"
}
arm off $ITERS
arm on $ITERS --overlap
arm fp16 $FP16_ITERS --overlap --amp fp16

# ---- races ----
versus() {  # $1 net a, $2 net b, $3 lobbies, $4 name
  [ -f $OUT/$4.json ] && return 0
  [ -f $1 ] && [ -f $2 ] || { step "race $4: a network is missing"; return 1; }
  step "race $4 ($3 lobbies)"
  $PY -m seaglass_rl.ladder versus $1 $2 --games $3 --seed 7900000 --workers $VS_WORKERS --no-yardstick \
    --out $OUT/$4.json > $OUT/$4.txt 2>&1 || step "race $4 failed"
}
versus $OUT/on/latest.pt $OUT/off/latest.pt $VS_GAMES on_vs_off
versus $OUT/on/latest.pt $OUT/start.pt $VS_GAMES_REF on_vs_start
versus $OUT/off/latest.pt $OUT/start.pt $VS_GAMES_REF off_vs_start

# ---- summary ----
$PY - $OUT > $OUT/summary.txt 2>&1 <<'EOF'
import json, sys, pathlib, statistics as st
out = pathlib.Path(sys.argv[1])
print("arm    iters  s/iter (2..n-1)  play  update  wait   final place  kl")
for arm in ("off", "on", "fp16"):
    p = out / arm / "log.jsonl"
    if not p.exists():
        print(f"{arm:6s} missing"); continue
    rows = [json.loads(l) for l in p.read_text().splitlines() if l.strip()]
    mid = rows[1:-1] or rows
    per = [r.get("iter_s", r["play_s"] + r["update_s"]) for r in mid]
    print(f"{arm:6s} {len(rows):5d}  {st.mean(per):14.1f}  {st.mean(r['play_s'] for r in mid):5.1f}  "
          f"{st.mean(r['update_s'] for r in mid):6.1f}  {st.mean(r.get('wait_s', 0) for r in mid):5.1f}   "
          f"{st.mean(r['learner_place'] for r in rows[-10:]):10.2f}  {st.mean(r['kl'] for r in mid):.4f}")
print()
for name in ("on_vs_off", "on_vs_start", "off_vs_start"):
    t = out / f"{name}.txt"
    print(f"== {name}"); print("\n".join(t.read_text().splitlines()[-4:]) if t.exists() else "missing"); print()
EOF
step "done"
cat $OUT/summary.txt
