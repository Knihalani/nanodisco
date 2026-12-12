#!/bin/bash
# Final v4 chain after iterread wave: validate checkpoint -> package -> validate artifact
# -> pixel bench -> catch extended -> throughput.  Usage: v4_final_chain.sh [checkpoint]
set -x
cd /home/ubuntu/repos/nanodisco
PY=/home/ubuntu/venvs/discorl/bin/python
export XLA_PYTHON_CLIENT_MEM_FRACTION=0.75
CKPT=${1:-checkpoints/iterread_wave.pkl}
# 1. validate wave checkpoint rule-level (std + hidim + catch)
$PY bench/fval_v4.py $CKPT 1024 > logs/fvalv4_iter.log 2>&1
echo "=== checkpoint validation done"
# 2. package
$PY bench/package_v4.py $CKPT artifacts/nanodisco_rule_v4.pkl > logs/package_v4.log 2>&1
echo "=== packaged"
# 3. validate packaged artifact itself
$PY bench/fval_v4.py artifacts/nanodisco_rule_v4.pkl 1024 > logs/fvalv4_artifact.log 2>&1
cp bench/fval_v4_nanodisco_rule_v4.pkl.json bench/fval_v4_artifact.json 2>/dev/null
echo "=== artifact validation done"
# 4. pixel multi-seed bench
$PY bench/pixel_ms_v4.py artifacts/nanodisco_rule_v4.pkl > logs/pixel_v4.log 2>&1
echo "=== pixel bench done"
# 5. throughput with iterreads
$PY bench/throughput_bench.py artifacts/nanodisco_rule_v4.pkl --iterreads > logs/tput_v4.log 2>&1
echo "=== throughput done"
echo CHAIN DONE
# 6. assemble comparison table
$PY bench/assemble_round4.py > logs/assemble_round4.log 2>&1
cat logs/assemble_round4.log
