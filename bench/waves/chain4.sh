#!/bin/bash
# after accum wave completes: full validation of both candidate artifacts
while ! grep -q "ACCUM WAVE DONE\|Traceback" /home/ubuntu/repos/nanodisco/logs/accumwave.log 2>/dev/null; do sleep 120; done
sleep 5
cd /home/ubuntu/repos/nanodisco
echo "=== accum wave finished $(date -u) ===" >> logs/chain4.log
XLA_PYTHON_CLIENT_MEM_FRACTION=0.45 setsid nohup /home/ubuntu/venvs/discorl/bin/python bench/final_validation.py checkpoints/accum_wave.pkl accum > logs/fval_accum.log 2>&1 &
XLA_PYTHON_CLIENT_MEM_FRACTION=0.45 setsid nohup /home/ubuntu/venvs/discorl/bin/python bench/final_validation.py checkpoints/adv_wave.pkl adv > logs/fval_adv.log 2>&1 &
wait
echo "=== validation complete $(date -u) ===" >> logs/chain4.log
