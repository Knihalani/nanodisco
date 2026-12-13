#!/bin/bash
cd /home/ubuntu/repos/nanodisco
while ps -eo cmd | grep -q "[o]vernight_wave"; do sleep 90; done
echo "[$(date -u +%H:%M)] overnight wave exited; validating" >> logs/overnight_watch.log
sed 's/round10_wave/overnight_final/g; s/pixel_round10/pixel_overnight/g; s/fval_round10/fval_overnight/g; s/chain_round10/chain_overnight/g' bench/round10_chain.sh > bench/overnight_chain.sh
ND_CONTRAST_DIR=1 ND_DIRSCALE=4.0 XLA_PYTHON_CLIENT_MEM_FRACTION=0.5 bash bench/overnight_chain.sh > logs/overnight_chain_run.log 2>&1
ND_CONTRAST_DIR=1 ND_DIRSCALE=4.0 XLA_PYTHON_CLIENT_MEM_FRACTION=0.3 timeout 1800 /home/ubuntu/venvs/discorl/bin/python bench/control_probe.py checkpoints/overnight_final.pkl overnight > logs/control_overnight.log 2>&1
echo "[$(date -u +%H:%M)] overnight validation+control done" >> logs/overnight_watch.log
