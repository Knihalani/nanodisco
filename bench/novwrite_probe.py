import sys, pickle, os
sys.path.insert(0, "/home/ubuntu/repos/nanodisco")
sys.path.insert(0, "/home/ubuntu/repos/nanodisco/bench")
import numpy as np
import nanodisco.compilecache as _cc
_cc.enable()
import jax.numpy as jnp
from nanodisco import rule_episodic
rule_episodic.KEY_EMA = True; rule_episodic.ITER_READS = 1
rule_episodic.CONTRAST_DIR = True
from nanodisco_pixel_bench import run_bench

base = pickle.load(open("checkpoints/overnight_final.pkl", "rb"))
rule0 = dict(base.get("best_rule") or base["rule"])
for nw in [0.3, 0.7, 1.0]:
    rule = dict(rule0)
    rule["novwrite_gain"] = jnp.float32(nw)
    art = {"rule": rule, "memconfig": {"value_dim": 64, "slots": 1024}, "meta": {}}
    p = f"/tmp/nwart_{nw}.pkl"
    pickle.dump(art, open(p, "wb"))
    for seed in [0, 1]:
        try:
            r = run_bench("MemoryChain-bsuite", artifact=p, inner_steps=400, seed=seed)
            vals = [v for _, v, _ in r["curve_interactions_greedyreturn"]]
            print(f"novwrite {nw} seed{seed}: final {sum(vals[-4:])/4:.4f} peak {max(vals):.4f}", flush=True)
        except Exception as ex:
            print(f"novwrite {nw} seed{seed}: FAIL {type(ex).__name__} {str(ex)[:90]}", flush=True)
# control: no gating
p0 = "/tmp/nwart_base.pkl"
pickle.dump({"rule": rule0, "memconfig": {"value_dim": 64, "slots": 1024}, "meta": {}}, open(p0, "wb"))
r = run_bench("MemoryChain-bsuite", artifact=p0, inner_steps=400, seed=0)
vals = [v for _, v, _ in r["curve_interactions_greedyreturn"]]
print(f"baseline seed0: final {sum(vals[-4:])/4:.4f} peak {max(vals):.4f}", flush=True)
