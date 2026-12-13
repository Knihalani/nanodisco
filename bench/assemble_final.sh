#!/bin/bash
# Final assembly after substrate validation: bench final artifact, gen table, update docs, push.
cd /home/ubuntu/repos/nanodisco
PY=/home/ubuntu/venvs/discorl/bin/python
echo "[$(date -u +%H:%M)] final bench starting" >> logs/substrate_watch.log
XLA_PYTHON_CLIENT_MEM_FRACTION=0.5 timeout 3000 $PY bench/final_bench.py artifacts/nanodisco_rule_v8.pkl v8 3 > logs/finalbench_v8.log 2>&1
$PY bench/gen_final_table.py v8 > logs/final_table_v8.md 2>&1
echo "[$(date -u +%H:%M)] final bench done" >> logs/substrate_watch.log
