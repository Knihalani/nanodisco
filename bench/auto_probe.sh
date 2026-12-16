#!/bin/bash
# Auto-probe loop: periodically deployment-test the latest meta-training artifact on leap.
# Usage: auto_probe.sh ARTIFACT_PREFIX OUTLOG  (e.g. artifacts/phys3_deep.pkl /tmp/autoprobe.log)
ART=$1
LOG=${2:-/tmp/autoprobe.log}
cd /home/ubuntu/repos/nanodisco
LAST=""
while true; do
  CAND=""
  [ -f "${ART}.best" ] && CAND="${ART}.best"
  if [ -n "$CAND" ]; then
    MT=$(stat -c %Y "$CAND")
    if [ "$MT" != "$LAST" ]; then
      echo "$(date +%H:%M) probing $CAND (mtime $MT)" >> "$LOG"
      DSTAGES=1 DINNER_LR=2e-3 DPROBES=16 DEPOCHS=2 MJX_PRIVILEGED=1 MJX_REWSCALE=20 MUJOCO_GL=egl \
        XLA_PYTHON_CLIENT_MEM_FRACTION=0.12 XLA_FLAGS="--xla_gpu_enable_command_buffer=" \
        timeout 1500 /home/ubuntu/venvs/handenv/bin/python -u bench/cont_deploy.py leapcube "$CAND" /tmp/autoprobe_dep.pkl 300 256 >> "$LOG" 2>&1
      MJX_PRIVILEGED=1 XLA_PYTHON_CLIENT_MEM_FRACTION=0.06 XLA_FLAGS="--xla_gpu_enable_command_buffer=" MUJOCO_GL=egl \
        timeout 600 /home/ubuntu/venvs/handenv/bin/python bench/leap_eval.py /tmp/autoprobe_dep.pkl >> "$LOG" 2>&1
      echo "---" >> "$LOG"
      LAST="$MT"
    fi
  fi
  sleep 300
done
