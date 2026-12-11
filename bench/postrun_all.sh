#!/bin/bash
# chained post-run validation: slots diag -> group validation -> catch -> throughput
set -x
export XLA_PYTHON_CLIENT_MEM_FRACTION=0.8
P=/home/ubuntu/venvs/discorl/bin/python
cd /home/ubuntu/repos/nanodisco
$P bench/slots_diagnostic.py artifacts/nanodisco_rule_v1.pkl 50001 2>&1 | grep -viE '^W|warn' | grep -E 'det|stoch'
$P bench/postrun_validate.py artifacts/cma_v33groups_ckpt.pkl 50001 2>&1 | grep -viE '^W|warn' | grep -vE '^E12'
