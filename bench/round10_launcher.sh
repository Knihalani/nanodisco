#!/bin/bash
cd /home/ubuntu/repos/nanodisco
# wait for round-9 validation GPU work to finish (control probe is last)
while ps -eo cmd | grep -q "control_probe.py checkpoints/round9"; do sleep 30; done
sleep 5
echo "[$(date -u +%H:%M)] launching round-10" >> logs/round10_watch.log
setsid nohup env XLA_PYTHON_CLIENT_MEM_FRACTION=0.66 /home/ubuntu/venvs/discorl/bin/python bench/waves/round10_wave.py checkpoints/round9_wave.pkl > logs/round10.log 2>&1 < /dev/null &
setsid nohup bash bench/round10_watch2.sh > /dev/null 2>&1 < /dev/null &
