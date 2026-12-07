#!/bin/bash
# Step 2b of docs/speed-plan.md on the Mac mini: can the GPU update do with fewer operations? Times
# the floor with 1, 2, 4 and 16 length buckets per minibatch (the trainer uses 8) and under
# torch.compile, for the 1x and 4x nets. About 5 minutes, with the Mac otherwise idle.
# From the checkout root:  bash rl/scripts/speed/run_mac_2b.sh [NET]
set -u
NET=${1:-runs/amber/ppo_big/latest.pt}
[ -f "$NET" ] || { echo "no network at $NET"; exit 1; }
OUT=runs/speed/2b-$(date +%Y%m%d-%H%M)
mkdir -p $OUT
source .venv/bin/activate
S=$(cd "$(dirname "$0")" && pwd)
export PYTHONPATH=rl:bots:$S
echo "$(date +%H:%M:%S) capture"
OMP_NUM_THREADS=1 python $S/rollout_prof.py $NET 16 --capture $OUT/cap16.pkl > $OUT/rollout16.txt 2>&1
echo "$(date +%H:%M:%S) mps"
python $S/device_bench.py $OUT/cap16.pkl $NET --device mps --sizes 1x,4x --no-ppo --no-infer --buckets 1,2,4,16 --compile > $OUT/mps_2b.txt 2>&1
rm -f $OUT/cap16.pkl
echo "$(date +%H:%M:%S) done"; grep -v "^W1\|^ *~\|^$" $OUT/mps_2b.txt | tail -n 30
