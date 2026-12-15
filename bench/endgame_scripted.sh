#!/bin/bash
# Endgame for scripted-launch artifacts: strict unassisted eval + render both sides.
# Usage: bash bench/endgame_scripted.sh NANO_PKL PPO_PKL
cd /home/ubuntu/repos/nanodisco
NANO=$1
PPO=$2
for spec in "$NANO nano" "$PPO ppo"; do
  set -- $spec
  art=$1; kind=$2
  name=$(basename "$art" .pkl)
  echo "=== $name ($kind) strict eval: unassisted, fade 0, gravity 1.0, mjx"
  env -u LAUNCH_FADE ASSIST_OFF=1 GRAVITY_SCALE=1.0 SYM_ACTIONS=1 BRAX_BACKEND=mjx XLA_PYTHON_CLIENT_MEM_FRACTION=0.05 timeout 1200 /home/ubuntu/venvs/discorl/bin/python bench/bf_final_eval.py "$art" "$kind" 2000 2>/dev/null | grep -vE "Warn|warn"
  echo "=== $name render"
  env -u LAUNCH_FADE ASSIST_OFF=1 GRAVITY_SCALE=1.0 SYM_ACTIONS=1 BRAX_BACKEND=mjx XLA_PYTHON_CLIENT_MEM_FRACTION=0.05 timeout 900 /home/ubuntu/venvs/discorl/bin/python bench/final_render.py "$art" "$kind" "/tmp/${name}_final.mp4" 600 6 2>/dev/null | tail -2
done
