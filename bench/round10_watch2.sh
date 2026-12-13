#!/bin/bash
cd /home/ubuntu/repos/nanodisco
while ps -eo cmd | grep -q "waves/round10_wave"; do sleep 60; done
echo "[$(date -u +%H:%M)] round-10 exited; validating" >> logs/round10_watch.log
XLA_PYTHON_CLIENT_MEM_FRACTION=0.5 bash bench/round10_chain.sh > logs/round10_chain_run.log 2>&1
XLA_PYTHON_CLIENT_MEM_FRACTION=0.3 timeout 1800 /home/ubuntu/venvs/discorl/bin/python bench/control_probe.py checkpoints/round10_wave.pkl round10 > logs/control_round10.log 2>&1
echo "[$(date -u +%H:%M)] round-10 validation+control done" >> logs/round10_watch.log
