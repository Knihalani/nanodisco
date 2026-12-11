#!/bin/bash
# Final validation suite for the shipped wave-3 artifact — one command.
set -x
export XLA_PYTHON_CLIENT_MEM_FRACTION=0.7
P=/home/ubuntu/venvs/discorl/bin/python
cd /home/ubuntu/repos/nanodisco

# 1. package
$P bench/final_package_v35.py

# 2. narrow regression at slots-1024 (det/stoch/noisy)
$P bench/regression_eval.py artifacts/nanodisco_rule_v2.pkl 50001 50002 2>&1 | grep -E 'det:|stoch:|noisy:'

# 3. catch validation
$P /tmp/catch_v35.py 2>&1 | grep -E '@'
