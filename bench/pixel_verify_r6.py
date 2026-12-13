import sys, pickle, json
sys.path.insert(0, "/home/ubuntu/repos/nanodisco")
sys.path.insert(0, "/home/ubuntu/repos/nanodisco/bench")
import nanodisco.compilecache as _cc
_cc.enable()
from nanodisco import rule_episodic
rule_episodic.KEY_EMA = True
rule_episodic.ITER_READS = 1
from nanodisco_pixel_bench import run_bench
d = pickle.load(open("checkpoints/coresub2_wave.pkl", "rb"))
art = {"rule": d.get("best_rule") or d["rule"], "memconfig": d["memconfig"]}
pickle.dump(art, open("/tmp/r6_art.pkl", "wb"))
out = {}
for env in ["SpaceInvaders-MinAtar", "Freeway-MinAtar", "MemoryChain-bsuite"]:
    for seed in (1, 2, 3):
        r = run_bench(env, artifact="/tmp/r6_art.pkl", inner_steps=400, seed=seed)
        vals = [v for _, v, _ in r["curve_interactions_greedyreturn"]]
        out[f"{env}_{seed}"] = {"final": sum(vals[-4:]) / 4, "peak": max(vals)}
        print(env, seed, "final", round(sum(vals[-4:]) / 4, 4), "peak", round(max(vals), 4), flush=True)
json.dump(out, open("bench/pixel_r6_verify.json", "w"))
print("R6 VERIFY DONE", flush=True)
