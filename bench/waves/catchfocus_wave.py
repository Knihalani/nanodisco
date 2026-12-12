"""Final catch-focused polish with MDP anchoring (the v2 recipe) to restore catch
competence after pure-MDP waves."""
import sys, pickle
sys.path.insert(0, "/home/ubuntu/repos/nanodisco")
from nanodisco import rule_episodic
from nanodisco.discovery.blackbox_catchfocus import cma_catchfocus

src = sys.argv[1] if len(sys.argv) > 1 else "checkpoints/polish_best.pkl"
d = pickle.load(open(src, "rb"))
rule = dict(d.get("best_rule", d["rule"]))
pi_scale_pieces = [32, 32, 32, 1, 1, 1, 8, 64, 64, 64, 1, 1]
snap, info = cma_catchfocus(
    rule_episodic, rule, {"value_dim": 64, "slots": 1024},
    batch=32, pop=20, iters=35, inner_steps=80,
    pi_scale_pieces=pi_scale_pieces, log=True, seed=5,
    time_limit=1.2*3600, out_path="checkpoints/catchfocus_wave.pkl")
print("CATCHFOCUS DONE", info.get("best"), flush=True)
