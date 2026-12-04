#!/bin/bash
# The Mac mini's half of the speed measurements (docs/speed-plan.md): about 10 minutes, with the Mac
# otherwise idle (no training run: they share the GPU and the cores, and both would read wrong).
# From the checkout root:  bash rl/scripts/speed/run_mac.sh [NET]
# The scripts can also run from a copy elsewhere (e.g. `git archive` of this branch's rl/scripts/speed
# into /tmp): they use the checkout's rl/ and bots/, and only need train_lobby's current flags.
# Results go to runs/speed/<date-time>/ (the *.txt files; cap16.pkl is a large scratch file).
set -u
NET=${1:-runs/amber/ppo_big/latest.pt}
[ -f "$NET" ] || { echo "no network at $NET"; exit 1; }
OUT=runs/speed/$(date +%Y%m%d-%H%M)
mkdir -p $OUT
source .venv/bin/activate
S=$(cd "$(dirname "$0")" && pwd)
export PYTHONPATH=rl:bots:$S
step() { echo "$(date +%H:%M:%S) $1"; }
# One worker's rollout, as Player runs it (one thread): a 64-lobby iteration's share, a 256-lobby
# one's, and the 256 one with every opponent seat on one snapshot net.
step rollout; OMP_NUM_THREADS=1 python $S/rollout_prof.py $NET 16 --capture $OUT/cap16.pkl > $OUT/rollout16.txt 2>&1
OMP_NUM_THREADS=1 python $S/rollout_prof.py $NET 64 > $OUT/rollout64.txt 2>&1
OMP_NUM_THREADS=1 python $S/rollout_prof.py $NET 64 --opponents 1 > $OUT/rollout64_one_opp.txt 2>&1
OMP_NUM_THREADS=1 python $S/lockstep_sim.py $NET 64 > $OUT/lockstep64.txt 2>&1
# The CPU forward by batch and net size (one thread, as a rollout worker).
step forward; OMP_NUM_THREADS=1 python $S/fwd_bench.py $OUT/cap16.pkl $NET > $OUT/fwd_cpu1.txt 2>&1
# The update and inference on the GPU: today's ppo_update against the floor, float16, inference.
step mps; python $S/device_bench.py $OUT/cap16.pkl $NET --device mps --amp --sizes 1x,4x > $OUT/mps.txt 2>&1
python $S/device_bench.py $OUT/cap16.pkl $NET --device mps --amp --sizes 16x --minibatch 2048 >> $OUT/mps.txt 2>&1
# The same update on the CPU, for the GPU's speed-up.
step cpu; python $S/device_bench.py $OUT/cap16.pkl $NET --device cpu --threads 4 --sizes 1x,4x --rows 8192 > $OUT/cpu4.txt 2>&1
rm -f $OUT/cap16.pkl
step done; tail -n +1 $OUT/*.txt
