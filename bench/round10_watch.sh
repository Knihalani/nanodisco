#!/bin/bash
cd /home/ubuntu/repos/nanodisco
# wait for round-9 validation to complete (marker written by round9_watch.sh)
while ! grep -q "validation+control done" logs/round9_watch.log 2>/dev/null; do sleep 60; done
echo "[$(date -u +%H:%M)] launching round-10" >> logs/round10_watch.log
setsid nohup env XLA_PYTHON_CLIENT_MEM_FRACTION=0.66 /home/ubuntu/venvs/discorl/bin/python bench/waves/round10_wave.py checkpoints/round9_wave.pkl > logs/round10.log 2>&1 < /dev/null &
while ps -eo cmd | grep -q "[r]ound10_wave"; do sleep 60; done
echo "[$(date -u +%H:%M)] round-10 exited; validating" >> logs/round10_watch.log
XLA_PYTHON_CLIENT_MEM_FRACTION=0.5 bash bench/round10_chain.sh > logs/round10_chain_run.log 2>&1
XLA_PYTHON_CLIENT_MEM_FRACTION=0.3 timeout 1800 /home/ubuntu/venvs/discorl/bin/python bench/control_probe.py checkpoints/round10_wave.pkl round10 > logs/control_round10.log 2>&1
echo "[$(date -u +%H:%M)] round-10 validation+control done" >> logs/round10_watch.log
