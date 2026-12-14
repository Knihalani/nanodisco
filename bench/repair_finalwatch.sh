#!/bin/bash
cd /home/ubuntu/repos/nanodisco
while ps -eo cmd | grep -q "[r]epair_wave"; do sleep 90; done
echo "[$(date -u +%H:%M)] repair wave exited; validating" >> logs/repair_watch.log
sed 's/overnight_final/repair_wave/g; s/fval_overnight/fval_repair/g; s/chain_overnight/chain_repair/g; s/pixel_overnight/pixel_rep/g' bench/overnight_chain.sh > bench/repair_chain.sh
ND_CONTRAST_DIR=1 ND_DIRSCALE=4.0 XLA_PYTHON_CLIENT_MEM_FRACTION=0.5 bash bench/repair_chain.sh > logs/repair_chain_run.log 2>&1
ND_CONTRAST_DIR=1 ND_DIRSCALE=4.0 XLA_PYTHON_CLIENT_MEM_FRACTION=0.3 timeout 1800 /home/ubuntu/venvs/discorl/bin/python bench/control_probe.py checkpoints/repair_wave.pkl repair > logs/control_repair.log 2>&1
echo "[$(date -u +%H:%M)] repair validation+control done" >> logs/repair_watch.log
