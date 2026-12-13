#!/bin/bash
# Round-7 -> round-8 process-based chain. Waits for a wave PID-list to vanish,
# validates, launches next. Robust to mid-wave snapshot writes (unlike file watching).
cd /home/ubuntu/repos/nanodisco
PY=/home/ubuntu/venvs/discorl/bin/python
echo "[$(date -u +%H:%M)] chain2 start, waiting for round-7 wave" >> logs/chain2.log
while ps -eo cmd | grep -q "[r]ound7_wave"; do sleep 30; done
echo "[$(date -u +%H:%M)] round-7 exited; validating" >> logs/chain2.log
XLA_PYTHON_CLIENT_MEM_FRACTION=0.5 bash bench/round7_chain.sh > logs/round7_chain_run.log 2>&1
echo "[$(date -u +%H:%M)] round-7 validation done; launching round-8" >> logs/chain2.log
setsid nohup env XLA_PYTHON_CLIENT_MEM_FRACTION=0.66 $PY bench/waves/round8_wave.py checkpoints/round7_wave.pkl > logs/round8.log 2>&1 < /dev/null &
while ps -eo cmd | grep -q "[r]ound8_wave"; do sleep 30; done
echo "[$(date -u +%H:%M)] round-8 exited; validating" >> logs/chain2.log
XLA_PYTHON_CLIENT_MEM_FRACTION=0.5 bash bench/round8_chain.sh > logs/round8_chain_run.log 2>&1
echo "[$(date -u +%H:%M)] round-8 validation done — chain2 complete" >> logs/chain2.log
