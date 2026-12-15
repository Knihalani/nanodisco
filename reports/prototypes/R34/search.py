"""R34 search: production cma_refine_groups, R32/R33 recipe.
usage: ND_CE_PLAN=0|1 ND_CE_ALPHA=3 python search.py ARM SEED ITERS     (ARM = OFF | FIX3)
Output: res/search_{ARM}_s{SEED}.pkl (rule, best_rule, hist, trace-derived per-gen data, gen_t)."""
import sys, os, time, pickle
os.environ.setdefault("XLA_PYTHON_CLIENT_MEM_FRACTION", "0.1")
os.environ.setdefault("JAX_PLATFORMS", "cpu")
TREE = "/home/user/nanodisco"
sys.path.insert(0, TREE); os.chdir(TREE)
arm, seed, iters = sys.argv[1], int(sys.argv[2]), int(sys.argv[3])
RES = os.path.expanduser("~/exp/R34/res")
want_ce = {"OFF": False, "FIX3": True}[arm]
import numpy as np, jax
from nanodisco import rule_episodic as RI
assert RI.CE_PLAN == want_ce, (arm, RI.CE_PLAN)
if want_ce:
  assert RI.CE_ALPHA == 3.0, RI.CE_ALPHA
art = pickle.load(open("artifacts/nanodisco_rule_v11exp.pkl", "rb"))
RI.apply_artifact_arch(art)
RI.KEY_EMA = True; RI.ITER_READS = 1
assert RI.CONTRAST_DIR
assert RI.CE_PLAN == want_ce  # v11exp has no CE record: caller state preserved
rule = dict(art.get("best_rule") or art["rule"])
assert "ce_alpha" not in rule
from nanodisco.envgroups import GROUP_CONFIGS, HIGHDIM_GROUPS
from nanodisco.discovery.blackbox_groups import cma_refine_groups
pieces = [32, 32, 32, 1, 1, 1, 8, 64, 64, 64, 1, 1]
# start == CMA start point iff every pi_in_scale piece is constant
a = np.asarray(rule["pi_in_scale"]); o = 0
for n in pieces:
  assert np.all(a[o:o + n] == a[o]), ("non-constant piece", o, n); o += n
ks = np.asarray(rule["key_in_scale"]); assert ks.size == 64 and all(np.all(ks[i*16:(i+1)*16] == ks[i*16]) for i in range(4))
allg = {g["name"]: g for g in list(GROUP_CONFIGS) + list(HIGHDIM_GROUPS)}
groups = [allg[n] for n in ("base16", "chainlike", "manyact", "fewact", "hidim")]
families = ("det", "stoch", "noisy", "sparse", "chain_easy", "det_dense", "chain", "chain_hard")
trace = []
out = f"{RES}/run_{arm}_s{seed}.pkl"
t0 = time.time()
snap, info = cma_refine_groups(
    RI, rule, {"value_dim": 64, "slots": 1024},
    batch=8, scen_per_group=3, pop=16, iters=iters, inner_steps=50, rotate_every=2,
    pi_scale_pieces=pieces, adversarial=True, include_catch=False, log=True, seed=seed,
    groups=groups, core_subspace_dim=0, families=families, out_path=out, trace=trace,
    sigma0=0.15, group_agg=None, late_mode="min", term_norm="z", family_rotation=True,
    agent_init="per_scenario", adv_scale_invariant=True)   # train_keys default (HEAD_KEYS)
wall = time.time() - t0
ts = [t["t"] for t in trace]
gen_t = np.diff([0.0] + ts)
rec = {k: snap["rule"][k] for k in snap["rule"] if str(k).startswith("_ce")}
print("CE RECORD", arm, rec, flush=True)
if want_ce:
  assert rec.get("_ce_plan") is True and rec.get("_ce_alpha0") == 3.0, rec
else:
  assert not rec, rec
assert "ce_alpha" not in snap["rule"]
pickle.dump({"arm": arm, "seed": seed, "rule": snap["rule"], "best_rule": snap["best_rule"],
             "hist": info["hist"], "best": info["best"], "seconds": info["seconds"], "wall": wall,
             "gen_t": gen_t, "center_fg": [t["center_fg"] for t in trace], "w": [t["w"] for t in trace],
             "sigma": [t["sigma"] for t in trace], "center": [t["center"] for t in trace],
             "meanfit": [float(np.mean(t["fits"])) for t in trace], "ce_record": rec},
            open(f"{RES}/search_{arm}_s{seed}.pkl", "wb"))
print(f"DONE {arm} s{seed} wall {wall:.0f}s gen0 {gen_t[0]:.1f}s median s/gen(>0) {np.median(gen_t[1:]):.1f}", flush=True)
