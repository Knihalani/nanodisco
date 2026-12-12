"""Multi-seed pixel validation for v4 artifact with correct deployment flags."""
import sys, json
sys.path.insert(0, "/home/ubuntu/repos/nanodisco")
sys.path.insert(0, "/home/ubuntu/repos/nanodisco/bench")
import nanodisco.compilecache as _cc
_cc.enable()
from nanodisco import rule_episodic
rule_episodic.KEY_EMA = True
import pickle as _pk
_art0 = _pk.load(open(sys.argv[1] if len(sys.argv) > 1 else "artifacts/nanodisco_rule_v4.pkl", "rb"))
_has_qr = "qrefine" in _art0.get("rule", {}) and bool((_art0["rule"]["qrefine"]["w"] != 0).any())
rule_episodic.ITER_READS = 2 if _has_qr else 1
from nanodisco_pixel_bench import run_bench

artifact = sys.argv[1] if len(sys.argv) > 1 else "artifacts/nanodisco_rule_v4.pkl"
ENVS = ["Breakout-MinAtar", "Asterix-MinAtar", "Freeway-MinAtar", "SpaceInvaders-MinAtar", "DeepSea-bsuite", "MemoryChain-bsuite"]
out = {}
for env in ENVS:
  for seed in range(3):
    r = run_bench(env, artifact=artifact, inner_steps=400, seed=seed)
    curve = r["curve_interactions_greedyreturn"]
    vals = [v for _, v, _ in curve]
    out[f"{env}_{seed}"] = {"final": float(sum(vals[-4:]) / 4), "peak": float(max(vals)), "curve": curve}
    print(f"{env} seed{seed}: final {sum(vals[-4:])/4:.4f} peak {max(vals):.4f}", flush=True)
json.dump(out, open("bench/pixel_v4_ms.json", "w"))
print("PIXEL V4 DONE", flush=True)
