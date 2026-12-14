#!/bin/bash
# Morning assembly: package overnight final as v9, full bench, tables, docs, push.
cd /home/ubuntu/repos/nanodisco
PY=/home/ubuntu/venvs/discorl/bin/python
echo "[$(date -u +%H:%M)] morning assembly start" >> logs/overnight_watch.log
# package v9 from overnight final
$PY - <<'PYEOF'
import pickle, time
d = pickle.load(open("checkpoints/unified_wave.pkl", "rb"))
rule = dict(d.get("rule") or d.get("best_rule"))
rule["_contrast_dir"] = True
rule["_dirscale"] = 4.0
out = {"rule": rule, "memconfig": {"value_dim": 64, "slots": 1024},
       "meta": {"source": "unified wave: novelty+longhorizon-protection+arcade+exploration-control mixture, heads polish over overnight substrate",
                "packaged": time.strftime("%Y-%m-%d %H:%M UTC"),
                "keyema": True, "iter_reads": 1, "contrast_dir": True, "dirscale": 4.0,
                "notes": "nov_gain trained; inversion-protected fitness"}}
pickle.dump(out, open("artifacts/nanodisco_rule_v9.pkl", "wb"))
print("packaged v9")
PYEOF
XLA_PYTHON_CLIENT_MEM_FRACTION=0.45 timeout 2400 $PY bench/final_bench.py artifacts/nanodisco_rule_v9.pkl v9 2 > logs/finalbench_v9.log 2>&1
$PY bench/gen_final_table.py v9 > logs/table_v9.md 2>&1
echo "[$(date -u +%H:%M)] morning assembly bench done" >> logs/overnight_watch.log
