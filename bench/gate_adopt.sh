#!/bin/bash
# Gate a finished wave checkpoint and emit the checkpoint the next wave should be seeded from.
#
#   SEED=$(bash bench/gate_adopt.sh checkpoints/round10_wave.pkl [wave_gate flags...])
#   python bench/waves/round11_wave.py "$SEED"
#
# Writes checkpoints/<name>_gated.pkl = the wave checkpoint with rule/best_rule set to the
# candidate (best_rule) on ACCEPT, or to the wave's own initial_rule on REJECT, plus a "gate"
# record; prints only that path on stdout (all gate output goes to logs/gate_<name>.log and
# logs/gate_<name>.json).  Every wave script loads d.get("best_rule") or d["rule"], so the next
# wave never chains on a regressed output.  If the gate errors, falls back to the incumbent (fail closed).
# Pass the wave's own flags, e.g. --contrast-dir 1, and --log logs/<wave>.log for the claim-null check.
set -u
CKPT=$1; shift
REPO=$(cd "$(dirname "$0")/.." && pwd)
PY=${PY:-python}
NAME=$(basename "$CKPT" .pkl)
OUT=$REPO/checkpoints/${NAME}_gated.pkl
cd "$REPO"
XLA_PYTHON_CLIENT_MEM_FRACTION=${XLA_PYTHON_CLIENT_MEM_FRACTION:-0.1} timeout ${GATE_TIMEOUT:-3600} \
  $PY bench/wave_gate.py "$CKPT" --json logs/gate_${NAME}.json "$@" > logs/gate_${NAME}.log 2>&1
RC=$?
$PY - "$CKPT" "$OUT" "$RC" logs/gate_${NAME}.json <<'PYEOF' >&2
import json, os, pickle, sys
ckpt, out, rc, js = sys.argv[1], sys.argv[2], int(sys.argv[3]), sys.argv[4]
d = pickle.load(open(ckpt, "rb"))
accept = rc == 0
rec = json.load(open(js)) if os.path.exists(js) else {"decision": "ERROR", "rc": rc}
chosen = (d.get("best_rule") or d["rule"]) if accept else d["initial_rule"]
g = dict(d); g["rule"] = chosen; g["best_rule"] = chosen
g["gate"] = {"decision": "ACCEPT" if accept else ("REJECT" if rc == 1 else "ERROR->REJECT"),
             "reason": rec.get("reason"), "source": ckpt, "stats": rec.get("looks", [])[-1:] }
pickle.dump(g, open(out, "wb"))
print(f"gate {os.path.basename(ckpt)}: {g['gate']['decision']} ({rec.get('reason')}) -> {out}")
PYEOF
echo "$OUT"
