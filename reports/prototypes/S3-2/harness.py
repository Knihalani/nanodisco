"""S3-2 toy harness: run cma_refine_groups (or blackbox_cma.cma_refine) at a tiny shape.

usage: python harness.py TREE OUT.pkl '{"snapshot_meta": true, ...}' [iters] [pop] [ckpt] [mode]
  mode = groups (default) | cma
Flags as round11 (KEY_EMA, ITER_READS=1, CONTRAST_DIR).  trace=[] records per-gen
mean/sigma/fits/w/center/center_fg/elite; the snapshot written to OUT.pkl.snap and
the returned snapshot are kept too, so rule/best_rule/initial_rule and the pickle
bytes can be compared.
"""
import sys, os, json, pickle, time, hashlib
tree = sys.argv[1]
out = os.path.abspath(sys.argv[2])
sys.path.insert(0, tree)
os.chdir(tree)
import numpy as np
import jax
from nanodisco import rule_episodic
rule_episodic.KEY_EMA = True
rule_episodic.ITER_READS = 1
rule_episodic.CONTRAST_DIR = True

kw = json.loads(sys.argv[3]) if len(sys.argv) > 3 else {}
iters = int(sys.argv[4]) if len(sys.argv) > 4 else 3
pop = int(sys.argv[5]) if len(sys.argv) > 5 else 6
ckpt = sys.argv[6] if len(sys.argv) > 6 and sys.argv[6] else "checkpoints/round11_wave.pkl"
mode = sys.argv[7] if len(sys.argv) > 7 else "groups"
snap_path = out + ".snap"
t0 = time.time()
trace = []
if mode == "groups":
  from nanodisco.envgroups import GROUP_CONFIGS
  from nanodisco.discovery.blackbox_groups import cma_refine_groups
  d = pickle.load(open(ckpt, "rb"))
  rule = dict(d.get("best_rule") or d["rule"])
  groups = [g for g in GROUP_CONFIGS if g["name"] in ("base16", "fewact")]
  families = ("det", "stoch", "noisy", "sparse", "chain_easy", "det_dense", "chain", "chain_hard")
  base = dict(batch=8, scen_per_group=2, pop=pop, iters=iters, inner_steps=10,
              pi_scale_pieces=[32, 32, 32, 1, 1, 1, 8, 64, 64, 64, 1, 1], adversarial=True,
              include_catch=True, log=False, seed=7, groups=groups, families=families,
              rotate_every=3, out_path=snap_path)
  base.update(kw)
  snap, info = cma_refine_groups(rule_episodic, rule, {"value_dim": 64, "slots": 64}, trace=trace, **base)
else:
  from nanodisco import agent as compact_agent
  from nanodisco.discovery.blackbox_cma import cma_refine
  memconfig = {"value_dim": 64, "slots": 64}
  agent_params = compact_agent.init_params(jax.random.PRNGKey(0), 17, 4, hidden=64, latent=8, rank=8,
                                           torso=(48,), key_dim=32, key_mode=3)
  rule = rule_episodic.init_params(jax.random.PRNGKey(1), 24, latent=8, hidden=64, memory=12, rank=32,
                                   key_dim=64, value_dim=64, slots=64, key_input_dim=64, state_key_dim=32)
  base = dict(batch=4, scen=2, pop=pop, iters=iters, inner_steps=10, mixed=True, log=False, out_path=snap_path,
              pi_scale_pieces=[32, 32, 32, 1, 1, 1, 8, 64, 64, 64, 1, 1])
  base.update(kw)
  snap, info = cma_refine(rule_episodic, rule, agent_params, memconfig, **base)
wall = time.time() - t0
file_bytes = open(snap_path, "rb").read()
written = pickle.loads(file_bytes)
pickle.dump({"trace": trace, "hist": info["hist"], "best": info["best"], "wall": wall, "kw": kw, "mode": mode,
             "ret": {k: v for k, v in snap.items() if k != "meta"}, "ret_meta": snap.get("meta"),
             "file": {k: v for k, v in written.items() if k != "meta"}, "file_meta": written.get("meta"),
             "file_sha256": hashlib.sha256(file_bytes).hexdigest(), "file_keys": sorted(written)},
            open(out, "wb"))
print("done", out, "mode", mode, "wall", round(wall, 1), "file keys", sorted(written),
      "file sha256", hashlib.sha256(file_bytes).hexdigest()[:16], flush=True)
