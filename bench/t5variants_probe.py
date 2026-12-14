"""T5 seed0-repair variants: cheap composition probes.
V1: nov_gain zeroed (test if intrinsic bonus destabilizes seed0)
V2: pi_mem also from v8r (less v7 in policy pathway)
V3: assoc_temp/decay from v8r too (only write_gate+pi_gain from v7)"""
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

v7 = pickle.load(open("artifacts/nanodisco_rule_v7.pkl", "rb"))
r7 = v7["rule"] if "rule" in v7 else v7
v8r = pickle.load(open("artifacts/nanodisco_rule_v8r.pkl", "rb"))
r8 = dict(v8r["rule"])

def build(keys_from_v7, nov_zero=False, name="x"):
    rule = dict(r8)
    for k in keys_from_v7:
        if k in r7:
            rule[k] = r7[k]
    if nov_zero:
        rule["nov_gain"] = jnp.float32(0.0)
    rule["_contrast_dir"] = True
    rule["_dirscale"] = 4.0
    p = f"/tmp/var_{name}.pkl"
    pickle.dump({"rule": rule, "memconfig": {"value_dim": 64, "slots": 1024}, "meta": {}}, open(p, "wb"))
    return p

T5KEYS = ["pi_mem", "lr_scale", "pi_gain", "assoc_temp", "write_gate", "assoc_decay", "nov_gain"]
variants = {
    "V1nov0": build(T5KEYS, nov_zero=True, name="V1nov0"),
    "V2pimem8": build(["lr_scale", "pi_gain", "assoc_temp", "write_gate", "assoc_decay", "nov_gain"], name="V2pimem8"),
    "V3wgpg": build(["write_gate", "pi_gain"], name="V3wgpg"),
}
for name, p in variants.items():
    for env in ["MemoryChain-bsuite", "SpaceInvaders-MinAtar"]:
        for seed in [0, 1]:
            try:
                r = run_bench(env, artifact=p, inner_steps=400, seed=seed)
                vals = [v for _, v, _ in r["curve_interactions_greedyreturn"]]
                print(f"{name} {env} seed{seed}: final {sum(vals[-4:])/4:.4f} peak {max(vals):.4f}", flush=True)
            except Exception as ex:
                print(f"{name} {env} seed{seed}: FAIL {str(ex)[:80]}", flush=True)
print("VARIANTS DONE", flush=True)
