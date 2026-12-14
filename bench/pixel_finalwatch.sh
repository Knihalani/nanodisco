#!/bin/bash
cd /home/ubuntu/repos/nanodisco
while ps -eo cmd | grep -q "[p]ixel_wave"; do sleep 90; done
echo "[$(date -u +%H:%M)] pixel wave exited; validating" >> logs/pixel_watch.log
sed 's/overnight_final/pixel_wave/g; s/fval_overnight/fval_pixelwave/g; s/chain_overnight/chain_pixelwave/g; s/pixel_overnight/pixel_pwave/g' bench/overnight_chain.sh > bench/pixel_chain.sh
ND_CONTRAST_DIR=1 ND_DIRSCALE=4.0 XLA_PYTHON_CLIENT_MEM_FRACTION=0.5 bash bench/pixel_chain.sh > logs/pixel_chain_run.log 2>&1
ND_CONTRAST_DIR=1 ND_DIRSCALE=4.0 XLA_PYTHON_CLIENT_MEM_FRACTION=0.3 timeout 1800 /home/ubuntu/venvs/discorl/bin/python bench/control_probe.py checkpoints/pixel_wave.pkl pixelwave > logs/control_pixelwave.log 2>&1
echo "[$(date -u +%H:%M)] pixel validation+control done" >> logs/pixel_watch.log
