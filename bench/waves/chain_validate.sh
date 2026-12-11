#!/bin/bash
# wait for wave completion then run validation chain
while ! grep -q "WAVE DONE\|Traceback" /home/ubuntu/repos/nanodisco/logs/advwave.log 2>/dev/null; do sleep 60; done
sleep 5
cd /home/ubuntu/repos/nanodisco
echo "=== wave finished, running final compare ===" >> logs/chain.log
XLA_PYTHON_CLIENT_MEM_FRACTION=0.5 /home/ubuntu/venvs/discorl/bin/python bench/final_compare.py >> logs/chain.log 2>&1
echo "=== running iter test ===" >> logs/chain.log
XLA_PYTHON_CLIENT_MEM_FRACTION=0.4 /home/ubuntu/venvs/discorl/bin/python /tmp/iter_test.py >> logs/chain.log 2>&1
echo "=== running bptt adam test ===" >> logs/chain.log
XLA_PYTHON_CLIENT_MEM_FRACTION=0.4 /home/ubuntu/venvs/discorl/bin/python bench/bptt_refine.py >> logs/chain.log 2>&1
echo "=== chain complete ===" >> logs/chain.log
