import sys, pickle
sys.path.insert(0, "/home/ubuntu/repos/nanodisco")
sys.path.insert(0, "/home/ubuntu/repos/nanodisco/bench")
import nanodisco.compilecache as _cc
_cc.enable()
from nanodisco import rule_episodic
rule_episodic.KEY_EMA = True; rule_episodic.ITER_READS = 1
rule_episodic.CONTRAST_DIR = True
from nanodisco_pixel_bench import run_bench
import pickle as pk
pk.dump({"rule": pk.load(open("checkpoints/T2_composed.pkl","rb"))["rule"], "memconfig": {"value_dim": 64, "slots": 1024}, "meta": {}}, open("/tmp/t2art.pkl","wb"))
for env in ["Breakout-MinAtar", "SpaceInvaders-MinAtar", "UmbrellaChain-bsuite"]:
    for seed in [0, 1]:
        try:
            r = run_bench(env, artifact="/tmp/t2art.pkl", inner_steps=400, seed=seed)
            vals = [v for _, v, _ in r["curve_interactions_greedyreturn"]]
            print(f"T2 {env} seed{seed}: final {sum(vals[-4:])/4:.4f} peak {max(vals):.4f}", flush=True)
        except Exception as ex:
            print(f"T2 {env} seed{seed}: FAIL {str(ex)[:80]}", flush=True)
