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
print("nov_gain in artifact:", float(np.asarray(rule0.get("nov_gain", 0.0))), flush=True)
for ng in [0.0, 0.3, 1.0, 3.0]:
    rule = dict(rule0)
    rule["nov_gain"] = jnp.float32(ng)
    art = {"rule": rule, "memconfig": {"value_dim": 64, "slots": 1024}, "meta": {}}
    p = f"/tmp/novart_{ng}.pkl"
    pickle.dump(art, open(p, "wb"))
    for env in ["MountainCar-v0", "DeepSea-bsuite"]:
        try:
            r = run_bench(env, artifact=p, inner_steps=300, seed=0)
            vals = [v for _, v, _ in r["curve_interactions_greedyreturn"]]
            print(f"nov_gain {ng}: {env} final {sum(vals[-4:])/4:.4f} peak {max(vals):.4f}", flush=True)
        except Exception as ex:
            print(f"nov_gain {ng}: {env} FAIL {type(ex).__name__} {str(ex)[:100]}", flush=True)
