#!/bin/bash
cd /home/ubuntu/repos/nanodisco
while ps -eo cmd | grep -q "[s]ubstrate_wave"; do sleep 60; done
echo "[$(date -u +%H:%M)] substrate wave exited; validating" >> logs/substrate_watch.log
sed 's/round10_wave/substrate_final/g; s/pixel_round10/pixel_substrate/g; s/fval_round10/fval_substrate/g; s/chain_round10/chain_substrate/g' bench/round10_chain.sh > bench/substrate_chain.sh
ND_CONTRAST_DIR=1 ND_DIRSCALE=4.0 XLA_PYTHON_CLIENT_MEM_FRACTION=0.5 bash bench/substrate_chain.sh > logs/substrate_chain_run.log 2>&1
ND_CONTRAST_DIR=1 ND_DIRSCALE=4.0 XLA_PYTHON_CLIENT_MEM_FRACTION=0.3 timeout 1800 /home/ubuntu/venvs/discorl/bin/python bench/control_probe.py checkpoints/substrate_final.pkl substrate > logs/control_substrate.log 2>&1
echo "[$(date -u +%H:%M)] substrate validation+control done" >> logs/substrate_watch.log
