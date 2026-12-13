#!/bin/bash
cd /home/ubuntu/repos/nanodisco
while ps -eo cmd | grep -q "[w]aves/round11_wave"; do sleep 60; done
echo "[$(date -u +%H:%M)] round-11 exited; validating" >> logs/round11_final.log
sed 's/round10_wave/round11_wave/g; s/pixel_round10/pixel_round11/g; s/fval_round10/fval_round11/g; s/chain_round10/chain_round11/g' bench/round10_chain.sh > bench/round11_chain.sh
ND_CONTRAST_DIR=1 XLA_PYTHON_CLIENT_MEM_FRACTION=0.5 bash bench/round11_chain.sh > logs/round11_chain_run.log 2>&1
ND_CONTRAST_DIR=1 XLA_PYTHON_CLIENT_MEM_FRACTION=0.3 timeout 1800 /home/ubuntu/venvs/discorl/bin/python bench/control_probe.py checkpoints/round11_wave.pkl round11 > logs/control_round11.log 2>&1
echo "[$(date -u +%H:%M)] round-11 validation+control done" >> logs/round11_final.log
