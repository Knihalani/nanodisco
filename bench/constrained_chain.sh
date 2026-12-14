#!/bin/bash
# Round-5 post-wave chain: validate pixelsub output fast.
set -x
cd /home/ubuntu/repos/nanodisco
PY=/home/ubuntu/venvs/discorl/bin/python
export XLA_PYTHON_CLIENT_MEM_FRACTION=0.3
CKPT=${1:-checkpoints/constrained_final.pkl}
# validate wave checkpoint (std + hidim + catch)
timeout 1500 $PY bench/fval_v4.py $CKPT 1024 > logs/fval_constrained.log 2>&1 &
FVALPID=$!
# needle/chain validation (the round-8 axis)
timeout 1200 $PY bench/fval_chain.py $CKPT > logs/chain_constrained.log 2>&1 &
CHAINPID=$!
# pixel probe on wave output (the key question)
timeout 1500 $PY - <<'PYEOF' > logs/pixel_constrained.log 2>&1
import sys
sys.path.insert(0, "/home/ubuntu/repos/nanodisco")
sys.path.insert(0, "/home/ubuntu/repos/nanodisco/bench")
import nanodisco.compilecache as _cc
_cc.enable()
import pickle, json
from nanodisco import rule_episodic
rule_episodic.KEY_EMA = True
rule_episodic.ITER_READS = 1
from nanodisco_pixel_bench import run_bench
d = pickle.load(open("checkpoints/constrained_final.pkl", "rb"))
art = {"rule": d.get("best_rule") or d["rule"], "memconfig": d["memconfig"]}
pickle.dump(art, open("/tmp/pixelsub_art.pkl", "wb"))
out = {}
for env in ["Freeway-MinAtar", "Breakout-MinAtar", "Asterix-MinAtar", "SpaceInvaders-MinAtar", "MemoryChain-bsuite"]:
    for seed in ((0, 1) if env in ("Freeway-MinAtar", "Breakout-MinAtar") else (0,)):
        r = run_bench(env, artifact="/tmp/pixelsub_art.pkl", inner_steps=400, seed=seed)
        vals = [v for _, v, _ in r["curve_interactions_greedyreturn"]]
        out[f"{env}_{seed}"] = {"final": sum(vals[-4:]) / 4, "peak": max(vals)}
        print(env, seed, "final", round(sum(vals[-4:]) / 4, 4), "peak", round(max(vals), 4), flush=True)
json.dump(out, open("bench/pixel_constrained_probe.json", "w"))
print("PIXELSUB PROBE DONE", flush=True)
PYEOF
wait $FVALPID
wait $CHAINPID
echo "=== both done"
cp logs/chain_constrained.log logs/chain_$(basename $CKPT .pkl).log 2>/dev/null
cp logs/fval_constrained.log logs/fval_$(basename $CKPT .pkl).log 2>/dev/null
echo ROUND5 CHAIN DONE
