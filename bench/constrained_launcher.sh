#!/bin/bash
cd /home/ubuntu/repos/nanodisco
# wait for round-11 validation to finish (finalwatch writes completion marker)
while ! grep -q "validation+control done" logs/round11_final.log 2>/dev/null; do sleep 60; done
echo "[$(date -u +%H:%M)] launching constrained phased discovery" >> logs/constrained_watch.log
setsid nohup env ND_CONTRAST_DIR=1 ND_DIRSCALE=4.0 XLA_PYTHON_CLIENT_MEM_FRACTION=0.66 /home/ubuntu/venvs/discorl/bin/python bench/waves/constrained_wave.py checkpoints/round11_wave.pkl > logs/constrained.log 2>&1 < /dev/null &
while ps -eo cmd | grep -q "[c]onstrained_wave"; do sleep 60; done
echo "[$(date -u +%H:%M)] constrained wave exited; validating" >> logs/constrained_watch.log
sed 's/round10_wave/constrained_final/g; s/pixel_round10/pixel_constrained/g; s/fval_round10/fval_constrained/g; s/chain_round10/chain_constrained/g' bench/round10_chain.sh > bench/constrained_chain.sh
ND_CONTRAST_DIR=1 ND_DIRSCALE=4.0 XLA_PYTHON_CLIENT_MEM_FRACTION=0.5 bash bench/constrained_chain.sh > logs/constrained_chain_run.log 2>&1
ND_CONTRAST_DIR=1 ND_DIRSCALE=4.0 XLA_PYTHON_CLIENT_MEM_FRACTION=0.3 timeout 1800 /home/ubuntu/venvs/discorl/bin/python bench/control_probe.py checkpoints/constrained_final.pkl constrained > logs/control_constrained.log 2>&1
echo "[$(date -u +%H:%M)] constrained validation+control done" >> logs/constrained_watch.log
