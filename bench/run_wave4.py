"""Wave 4: catch-focused strict long-horizon polish warm from wave-2 best, MDP anchor."""
import sys, pickle, time
sys.path.insert(0, "/home/ubuntu/repos/nanodisco")
from nanodisco import rule_episodic
from nanodisco.discovery.blackbox_catchfocus import cma_catchfocus

ck = pickle.load(open("artifacts/cma_v34wave2_ckpt.pkl", "rb"))
rp = dict(ck.get("best_rule", ck.get("rule")))
t0 = time.time()
res, hist = cma_catchfocus(
    rule_episodic, rp, {"value_dim": 64, "slots": 1024},
    batch=32, pop=20, iters=60, inner_steps=50,
    catch_weight=0.6,
    pi_scale_pieces=[32, 32, 32, 1, 1, 1, 8, 64, 64, 64, 1, 1],
    time_limit=3300,
    out_path="artifacts/cma_v36wave4_ckpt.pkl")
print("done", time.time() - t0, "best", hist["best"])
