#!/bin/bash
# after wave2 completes: run final_compare, then launch accum wave
while ! grep -q "WAVE DONE\|Traceback" /home/ubuntu/repos/nanodisco/logs/advwave2.log 2>/dev/null; do sleep 120; done
sleep 5
cd /home/ubuntu/repos/nanodisco
echo "=== wave2 finished $(date -u) ===" >> logs/chain3.log
XLA_PYTHON_CLIENT_MEM_FRACTION=0.4 /home/ubuntu/venvs/discorl/bin/python bench/final_compare.py >> logs/chain3.log 2>&1
echo "=== launching accum wave $(date -u) ===" >> logs/chain3.log
XLA_PYTHON_CLIENT_MEM_FRACTION=0.85 /home/ubuntu/venvs/discorl/bin/python bench/waves/accum_wave.py > logs/accumwave.log 2>&1
echo "=== accum wave finished $(date -u) ===" >> logs/chain3.log
