#!/bin/bash
# R34 queue: per seed, OFF then FIX3 back to back (box drift cancels within a seed).
cd ~/exp/R34
ITERS=${1:-30}; SEEDS=${2:-"1 2 3 4 5"}
for s in $SEEDS; do
  env ND_CE_PLAN=0 XLA_PYTHON_CLIENT_MEM_FRACTION=0.1 ./venv/bin/python search.py OFF $s $ITERS > res/log_OFF_s$s.txt 2>&1
  env ND_CE_PLAN=1 ND_CE_ALPHA=3 XLA_PYTHON_CLIENT_MEM_FRACTION=0.1 ./venv/bin/python search.py FIX3 $s $ITERS > res/log_FIX3_s$s.txt 2>&1
done
echo QUEUE DONE > res/queue_done.txt
