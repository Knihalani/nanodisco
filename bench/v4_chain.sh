#!/bin/bash
# Post-wave validation chain: run after whitened wave completes.
set -x
cd /home/ubuntu/repos/nanodisco
PY=/home/ubuntu/venvs/discorl/bin/python
export XLA_PYTHON_CLIENT_MEM_FRACTION=0.6
# validate whitened wave output at both slot configs
$PY bench/fval_v4.py checkpoints/whitened_wave.pkl 1024 > logs/fvalv4_whitened.log 2>&1
$PY bench/fval_v4.py checkpoints/whitened_wave.pkl 2048 > logs/fvalv4_whitened2048.log 2>&1
echo CHAIN DONE
