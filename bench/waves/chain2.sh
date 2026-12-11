#!/bin/bash
while ! grep -q "WAVE DONE\|Traceback" /home/ubuntu/repos/nanodisco/logs/advwave2.log 2>/dev/null; do sleep 120; done
sleep 5
cd /home/ubuntu/repos/nanodisco
echo "=== wave2 finished $(date -u) ===" >> logs/chain2.log
XLA_PYTHON_CLIENT_MEM_FRACTION=0.6 /home/ubuntu/venvs/discorl/bin/python bench/final_compare.py >> logs/chain2.log 2>&1
echo "=== chain2 complete ===" >> logs/chain2.log
