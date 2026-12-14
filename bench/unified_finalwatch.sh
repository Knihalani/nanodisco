#!/bin/bash
cd /home/ubuntu/repos/nanodisco
while ps -eo cmd | grep -q "[u]nified_wave"; do sleep 90; done
echo "[$(date -u +%H:%M)] unified wave exited; validating" >> logs/unified_watch.log
sed 's/overnight_final/unified_wave/g; s/fval_overnight/fval_unified/g; s/chain_overnight/chain_unified/g; s/pixel_overnight/pixel_uni/g' bench/overnight_chain.sh > bench/unified_chain.sh
ND_CONTRAST_DIR=1 ND_DIRSCALE=4.0 XLA_PYTHON_CLIENT_MEM_FRACTION=0.5 bash bench/unified_chain.sh > logs/unified_chain_run.log 2>&1
ND_CONTRAST_DIR=1 ND_DIRSCALE=4.0 XLA_PYTHON_CLIENT_MEM_FRACTION=0.3 timeout 1800 /home/ubuntu/venvs/discorl/bin/python bench/control_probe.py checkpoints/unified_wave.pkl unified > logs/control_unified.log 2>&1
echo "[$(date -u +%H:%M)] unified validation+control done" >> logs/unified_watch.log
