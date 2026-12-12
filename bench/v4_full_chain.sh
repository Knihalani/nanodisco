#!/bin/bash
# Full post-wave chain: validate -> package -> validate artifact -> pixel bench.
set -x
cd /home/ubuntu/repos/nanodisco
PY=/home/ubuntu/venvs/discorl/bin/python
export XLA_PYTHON_CLIENT_MEM_FRACTION=0.6
CKPT=${1:-checkpoints/keyema_wave.pkl}
# 1. validate wave output (rule-level, includes hidim cells + catch)
$PY bench/fval_v4.py $CKPT 1024 > logs/fvalv4_wave.log 2>&1
echo "=== wave validation done"
