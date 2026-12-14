import sys, pickle
sys.path.insert(0, "/home/ubuntu/repos/nanodisco")
sys.path.insert(0, "/home/ubuntu/repos/nanodisco/bench")
import nanodisco.compilecache as _cc
_cc.enable()
import jax.numpy as jnp
from nanodisco import rule_episodic
rule_episodic.KEY_EMA = True; rule_episodic.ITER_READS = 1
rule_episodic.CONTRAST_DIR = True
from nanodisco_pixel_bench import run_bench

base = pickle.load(open("artifacts/nanodisco_rule_v10.pkl", "rb"))
onf = pickle.load(open("checkpoints/overnight_final.pkl", "rb"))
ro = dict(onf.get("rule") or onf.get("best_rule"))
ng = ro.get("nov_gain")
print("overnight nov_gain:", float(ng) if ng is not None else None, flush=True)
for val in [ng, jnp.float32(1.0)]:
    rule = dict(base["rule"])
    rule["nov_gain"] = val
    p = f"/tmp/v10nov_{float(val)}.pkl"
    pickle.dump({"rule": rule, "memconfig": {"value_dim": 64, "slots": 1024}, "meta": {}}, open(p, "wb"))
    for env in ["MemoryChain-bsuite", "SpaceInvaders-MinAtar", "MountainCar-v0"]:
        try:
            r = run_bench(env, artifact=p, inner_steps=400, seed=0)
            vals = [v for _, v, _ in r["curve_interactions_greedyreturn"]]
            print(f"nov={float(val):.2f} {env} seed0: final {sum(vals[-4:])/4:.4f} peak {max(vals):.4f}", flush=True)
        except Exception as ex:
            print(f"nov={float(val):.2f} {env} seed0: FAIL {str(ex)[:80]}", flush=True)
print("NOVINJ DONE", flush=True)
