#!/bin/bash
cd /home/ubuntu/repos/nanodisco
while ps -eo cmd | grep -q "[r]ound9_wave"; do sleep 60; done
echo "[$(date -u +%H:%M)] round-9 exited; validating" >> logs/round9_watch.log
XLA_PYTHON_CLIENT_MEM_FRACTION=0.5 bash bench/round9_chain.sh > logs/round9_chain_run.log 2>&1
# control env probe — key needle-transfer evidence
XLA_PYTHON_CLIENT_MEM_FRACTION=0.3 timeout 1800 /home/ubuntu/venvs/discorl/bin/python bench/control_probe.py checkpoints/round9_wave.pkl round9 > logs/control_round9.log 2>&1
echo "[$(date -u +%H:%M)] round-9 validation+control done" >> logs/round9_watch.log
