#!/bin/bash
# R34 truth queue: waits for the search queue, then CE-on pass (11 rules) and CE-off pass (start + OFF).
cd ~/exp/R34
while [ ! -f res/queue_done.txt ]; do sleep 60; done
G=base16,chainlike,manyact,fewact,hidim,s24a6,hidimlong
SEEDS=${1:-"1 2 3 4 5"}
ON="start=artifacts/nanodisco_rule_v11exp.pkl"; OFFR="start=artifacts/nanodisco_rule_v11exp.pkl"
for s in $SEEDS; do ON="$ON OFF$s=$HOME/exp/R34/res/search_OFF_s$s.pkl"; OFFR="$OFFR OFF$s=$HOME/exp/R34/res/search_OFF_s$s.pkl"; done
for s in $SEEDS; do ON="$ON FIX$s=$HOME/exp/R34/res/search_FIX3_s$s.pkl"; done
env ND_CE_PLAN=1 ND_CE_ALPHA=3 XLA_PYTHON_CLIENT_MEM_FRACTION=0.1 ./venv/bin/python truth.py res/truth_on.pkl $G 0,1 150 $ON > res/log_truth_on.txt 2>&1
env ND_CE_PLAN=0 XLA_PYTHON_CLIENT_MEM_FRACTION=0.1 ./venv/bin/python truth.py res/truth_off.pkl $G 0,1 150 $OFFR > res/log_truth_off.txt 2>&1
echo TRUTH DONE > res/truth_done.txt
