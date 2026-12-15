#!/bin/bash
# Endgame: strict eval + render for a list of artifacts. Usage: bash bench/endgame_eval.sh art1.pkl art2.pkl ...
cd /home/ubuntu/repos/nanodisco
for art in "$@"; do
  name=$(basename "$art" .pkl)
  echo "=== $name strict eval"
  ASSIST_OFF=1 GRAVITY_SCALE=1.0 XLA_PYTHON_CLIENT_MEM_FRACTION=0.05 timeout 900 /home/ubuntu/venvs/discorl/bin/python bench/bf_final_eval.py "artifacts/$name.pkl" nano 2000 2>/dev/null | grep -vE "Warn"
  echo "=== $name render"
  ASSIST_OFF=1 GRAVITY_SCALE=1.0 BRAX_BACKEND=mjx XLA_PYTHON_CLIENT_MEM_FRACTION=0.05 timeout 800 /home/ubuntu/venvs/discorl/bin/python bench/backflip_video.py "artifacts/$name.pkl" "/tmp/${name}_strict.mp4" 400 nano 2>/dev/null | tail -1
done
