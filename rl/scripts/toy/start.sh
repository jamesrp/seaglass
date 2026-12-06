#!/bin/bash
# Starts the toy queue once queue 4 has ended (plan doc "Toy Battlegrounds: plan"). It waits without using the CPU, then
# makes the clone with setup_clone.sh (if runs/toyclone is missing) and runs queue_toy.sh in its place.
# Launch (Mac), from ~/seaglass:
#   nohup caffeinate -i bash runs/toy/start.sh > runs/toy/start.log 2>&1 &
# runs/toy/queue_stop stops it while it waits (and the queue between parts).
MAIN=${MAIN:-/Users/jamespfeiffer/seaglass}
R=$MAIN/runs/toy
BRANCH=claude/project-thread-dcxfao
export PATH="/opt/homebrew/opt/rustup/bin:/opt/homebrew/bin:$PATH"
cd $MAIN || exit 1
mkdir -p $R
echo "start.sh $(date), pid $$: waiting for queue 4"
while [ ! -f runs/amber/queue4_done.txt ] || pgrep -f "seaglass_rl\.(train_lobby|train_search|ladder|distill)" >/dev/null; do
  [ -f $R/queue_stop ] && { echo "queue_stop found; exiting $(date)"; exit 0; }
  sleep 60
done
echo "queue 4 has ended $(date)"
if [ ! -d runs/toyclone ]; then
  git fetch origin $BRANCH && git show origin/$BRANCH:rl/scripts/toy/setup_clone.sh > $R/setup_clone.sh \
    || { echo "$(date) start.sh: could not fetch setup_clone.sh" >> $R/queue_failures.txt; exit 1; }
  echo "making the clone $(date)"
  if ! MAIN=$MAIN bash $R/setup_clone.sh > $R/setup.log 2>&1; then
    tail -20 $R/setup.log
    echo "$(date) setup_clone.sh failed: see runs/toy/setup.log" >> $R/queue_failures.txt
    exit 1
  fi
  tail -3 $R/setup.log
fi
cp runs/toyclone/rl/scripts/toy/queue_toy.sh $R/queue_toy.sh || exit 1
echo "starting the queue $(date): runs/toy/queue.log"
MAIN=$MAIN exec bash $R/queue_toy.sh >> $R/queue.log 2>&1
