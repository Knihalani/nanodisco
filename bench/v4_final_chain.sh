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
# 7. catch extended (long-horizon stability)
$PY - <<'PYEOF' > logs/catch_ext_v4.log 2>&1
import sys
sys.path.insert(0, "/home/ubuntu/repos/nanodisco")
sys.path.insert(0, "/home/ubuntu/repos/nanodisco/bench")
import nanodisco.compilecache as _cc
_cc.enable()
from nanodisco import rule_episodic
rule_episodic.KEY_EMA = True
import pickle, time, json
import numpy as np
from catch_nano_eval import run_catch
d = pickle.load(open("artifacts/nanodisco_rule_v4.pkl", "rb"))
rp = d["rule"]; agent = d["agents"]["catch"]; mc = d["memconfig"]
for seed in (0, 1):
    t0 = time.time()
    vals, interactions = run_catch(rp, agent, mc, seed=seed, inner_steps=1900)
    curve = [(int(i), float(v)) for v, i in zip(vals, interactions) if np.isfinite(v)]
    finals = [v for _, v in curve[-5:]]
    print(f"seed {seed}: final5mean {np.mean(finals):.3f} wall {time.time()-t0:.0f}s", flush=True)
print("CATCH EXT V4 DONE", flush=True)
PYEOF
# 8. oracle-gap measure
$PY bench/diagnose_inner.py 50001 artifacts/nanodisco_rule_v4.pkl > logs/oracle_v4.log 2>&1
echo "=== oracle done"

echo CHAIN DONE
# 6. assemble comparison table
$PY bench/assemble_round4.py > logs/assemble_round4.log 2>&1
cat logs/assemble_round4.log
