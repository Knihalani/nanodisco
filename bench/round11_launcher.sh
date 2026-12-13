#!/bin/bash
cd /home/ubuntu/repos/nanodisco
# wait for round-10 wave process to exit (file-exec scripts only, no self-match)
while ps -eo cmd | grep -q "waves/round10_wave"; do sleep 60; done
echo "[$(date -u +%H:%M)] round-10 exited; launching round-11 in parallel with round-10 validation" >> logs/round11_watch.log
# validate round-10 first at reduced fraction, round-11 after a delay to avoid compile-time clash
XLA_PYTHON_CLIENT_MEM_FRACTION=0.35 bash bench/round10_chain.sh > logs/round10_chain_run.log 2>&1 &
CHAINPID=$!
sleep 900  # let validation compiles finish before the wave grabs memory
setsid nohup env XLA_PYTHON_CLIENT_MEM_FRACTION=0.45 /home/ubuntu/venvs/discorl/bin/python bench/waves/round11_wave.py checkpoints/round10_wave.pkl > logs/round11.log 2>&1 < /dev/null &
wait $CHAINPID
XLA_PYTHON_CLIENT_MEM_FRACTION=0.2 timeout 1800 /home/ubuntu/venvs/discorl/bin/python bench/control_probe.py checkpoints/round10_wave.pkl round10 > logs/control_round10.log 2>&1
echo "[$(date -u +%H:%M)] round-10 validation+control done; round-11 training" >> logs/round11_watch.log
# wait for round-11 wave then validate
while ps -eo cmd | grep -q "waves/round11_wave"; do sleep 60; done
echo "[$(date -u +%H:%M)] round-11 exited; validating" >> logs/round11_watch.log
sed 's/round10_wave/round11_wave/g; s/pixel_round10/pixel_round11/g; s/fval_round10/fval_round11/g; s/chain_round10/chain_round11/g' bench/round10_chain.sh > bench/round11_chain.sh
XLA_PYTHON_CLIENT_MEM_FRACTION=0.5 bash bench/round11_chain.sh > logs/round11_chain_run.log 2>&1
XLA_PYTHON_CLIENT_MEM_FRACTION=0.3 timeout 1800 /home/ubuntu/venvs/discorl/bin/python bench/control_probe.py checkpoints/round11_wave.pkl round11 > logs/control_round11.log 2>&1
echo "[$(date -u +%H:%M)] round-11 validation+control done" >> logs/round11_watch.log
