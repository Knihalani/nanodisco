#!/bin/bash
# Humanoid sprint endgame: strict eval + render both + compose side-by-side.
# Usage: bash bench/endgame_humanoid.sh NANO_PKL PPO_PKL [ppo_kind]
cd /home/ubuntu/repos/nanodisco
NANO=$1
PPO=$2
for spec in "$NANO nano" "$PPO ppo"; do
  set -- $spec
  art=$1; kind=$2
  name=$(basename "$art" .pkl)
  echo "=== $name ($kind) strict eval generalized humanoid"
  XLA_PYTHON_CLIENT_MEM_FRACTION=0.05 timeout 1200 /home/ubuntu/venvs/discorl/bin/python bench/humanoid_eval.py "$art" "$kind" 2>/dev/null | grep -vE "Warn|warn|warp"
  echo "=== $name render"
  XLA_PYTHON_CLIENT_MEM_FRACTION=0.05 timeout 900 /home/ubuntu/venvs/discorl/bin/python bench/humanoid_video.py "$art" "/tmp/${name}_sprint.mp4" 600 "$kind" 2>/dev/null | tail -1
done
nano_name=$(basename "$NANO" .pkl)
ppo_name=$(basename "$PPO" .pkl)
bash bench/compose_sidebyside.sh "/tmp/${nano_name}_sprint.mp4" "/tmp/${ppo_name}_sprint.mp4" /tmp/humanoid_sprint_comparison.mp4 "NanoDisco" "PPO"
echo "ENDGAME COMPLETE: /tmp/humanoid_sprint_comparison.mp4"
