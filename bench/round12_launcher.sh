#!/bin/bash
# Round-12 discovery with the decided recipe (reports/decisions.md), end to end:
#   1. the wave (bench/waves/round12_wave.py, NANODISCO_RECIPE=new by default);
#   2. the held-out scoreboard: wave input vs output, all 7 groups, CE on at deployment constants;
#   3. the P1c adoption gate, fail closed: the next wave may only chain on an ACCEPTed output;
#   4. the post-wave pixel/bsuite probe through the compile-once suite (wave_pixel_probe.py).
#
#   bash bench/round12_launcher.sh [START.pkl]      # prints the checkpoint the next wave should start from
#
# fval_v4 / fval_chain are not part of this chain: they build CE-free memory, and the scoreboard
# covers their groups with fresh seeds and confidence intervals.
set -u
REPO=$(cd "$(dirname "$0")/.." && pwd)
cd "$REPO"
PY=${PY:-python}
RECIPE=${NANODISCO_RECIPE:-new}
START=${1:-artifacts/nanodisco_rule_v11exp.pkl}
OUT=checkpoints/round12_${RECIPE}.pkl
mkdir -p logs checkpoints
echo "[$(date -u +%H:%M)] round-12 ($RECIPE) wave from $START" >> logs/round12_watch.log
NANODISCO_RECIPE=$RECIPE XLA_PYTHON_CLIENT_MEM_FRACTION=${WAVE_MEM:-0.45} \
  $PY bench/waves/round12_wave.py "$START" "$OUT" > logs/round12_${RECIPE}.log 2>&1 || {
  echo "[$(date -u +%H:%M)] wave failed; see logs/round12_${RECIPE}.log" >> logs/round12_watch.log; exit 1; }
echo "[$(date -u +%H:%M)] wave done; scoreboard + gate" >> logs/round12_watch.log
XLA_PYTHON_CLIENT_MEM_FRACTION=${EVAL_MEM:-0.3} $PY bench/scoreboard.py "$OUT:initial_rule" "$OUT" \
  --json logs/scoreboard_round12_${RECIPE}.json > logs/scoreboard_round12_${RECIPE}.log 2>&1
# The gate evaluates both rules with the CE planner at its deployment constants (as the scoreboard
# does); ND_CE_AUTO=0 stops the candidate's discovery-time record (warm, 2 sweeps) from overriding them.
SEED=$(env ND_CE_PLAN=1 ND_CE_AUTO=0 ND_CE_ALPHA=3 ND_CE_SWEEPS=20 ND_CE_WARM=0 \
       XLA_PYTHON_CLIENT_MEM_FRACTION=${EVAL_MEM:-0.3} PY="$PY" \
       bash bench/gate_adopt.sh "$OUT" --contrast-dir 1 --log logs/round12_${RECIPE}.log)
XLA_PYTHON_CLIENT_MEM_FRACTION=${EVAL_MEM:-0.3} $PY bench/wave_pixel_probe.py "$SEED" \
  bench/pixel_round12_${RECIPE}_probe.json > logs/pixel_round12_${RECIPE}.log 2>&1
echo "[$(date -u +%H:%M)] round-12 ($RECIPE) done: $(grep 'SCOREBOARD VERDICT' logs/scoreboard_round12_${RECIPE}.log); next start $SEED" >> logs/round12_watch.log
echo "$SEED"
