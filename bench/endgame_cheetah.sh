#!/bin/bash
cd /home/ubuntu/repos/nanodisco
NANO=$1
PPO=$2
for spec in "$NANO nano" "$PPO ppo"; do
  set -- $spec
  art=$1; kind=$2
  name=$(basename "$art" .pkl)
  echo "=== $name ($kind) strict eval halfcheetah"
  EVAL_ENV=halfcheetah EVAL_BACKEND=spring XLA_PYTHON_CLIENT_MEM_FRACTION=0.05 timeout 1200 /home/ubuntu/venvs/discorl/bin/python bench/cont_eval.py "$art" "$kind" 2>/dev/null | grep -vE "Warn|warn|warp"
  echo "=== $name render"
  EVAL_ENV=halfcheetah EVAL_BACKEND=spring XLA_PYTHON_CLIENT_MEM_FRACTION=0.05 timeout 900 /home/ubuntu/venvs/discorl/bin/python bench/cont_video.py "$art" "/tmp/${name}_run.mp4" 500 "$kind" 2>/dev/null | tail -1
done
nano_name=$(basename "$NANO" .pkl)
ppo_name=$(basename "$PPO" .pkl)
bash bench/compose_sidebyside.sh "/tmp/${nano_name}_run.mp4" "/tmp/${ppo_name}_run.mp4" /tmp/cheetah_comparison.mp4 "NanoDisco" "PPO"
echo "ENDGAME COMPLETE: /tmp/cheetah_comparison.mp4"
