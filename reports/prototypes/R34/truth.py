"""R34 truth (R32/R33 protocol): K150, B24, 8 scen/group (one per family), 2 seed sets.
usage: ND_CE_PLAN=0|1 ND_CE_ALPHA=3 python truth.py OUT.pkl GROUPS SSETS K name=path ...
  path = artifact pkl (key 'rule'/'best_rule') or search pkl (key 'rule').
Env seed sd = 7100000 + 104729*ss + 271*gi; agents sd+31+7s; rngs sd+5.  CRN across rules:
all rules run in one lax.map on identical env/agent/rng inputs.  CE mode is the process env
(read at import); memory gets CE leaves via ce_extend_memory (identity when CE is off).
Output: {"curves": {(group, ss): (R, 8, K) validation curves (NaN at non-validated)}, "names", ...}"""
import sys, os, time, pickle
os.environ.setdefault("XLA_PYTHON_CLIENT_MEM_FRACTION", "0.1")
os.environ.setdefault("JAX_PLATFORMS", "cpu")
out_path = os.path.abspath(os.path.expanduser(sys.argv[1]))
TREE = "/home/user/nanodisco"
sys.path.insert(0, TREE); os.chdir(TREE)
GN = sys.argv[2].split(","); SSETS = [int(x) for x in sys.argv[3].split(",")]; K = int(sys.argv[4])
specs = sys.argv[5:]
import numpy as np, jax, jax.numpy as jnp
from nanodisco import rule_episodic as RI, mdps, agent as compact_agent, meta_train
from nanodisco.core import Adam
from nanodisco.mdp_validate import make_zero_hidden_regret_soft_hard, make_modal_returns
from nanodisco.envgroups import GROUP_CONFIGS, HIGHDIM_GROUPS, make_group_batch, init_agents_for_group
CE = RI.CE_PLAN
print("CE_PLAN", CE, "CE_ALPHA", RI.CE_ALPHA, flush=True)
start_art = pickle.load(open("artifacts/nanodisco_rule_v11exp.pkl", "rb"))
RI.apply_artifact_arch(start_art)
RI.KEY_EMA = True; RI.ITER_READS = 1
assert RI.CONTRAST_DIR and RI.CE_PLAN == CE
names, rules = [], []
for s in specs:
  name, path = s.split("=", 1)
  d = pickle.load(open(os.path.expanduser(path) if path.startswith(("/", "~")) else os.path.join(TREE, path), "rb"))
  r = dict(d.get("best_rule") or d["rule"]) if "arm" not in d else dict(d["rule"])
  names.append(name); rules.append(r)
_static = (bool, int, float, str, type(None))
stat0 = {k: v for k, v in rules[0].items() if isinstance(v, _static) and not str(k).startswith("_ce")}
for n, r in zip(names, rules):
  st = {k: v for k, v in r.items() if isinstance(v, _static)}
  ce_rec = {k: v for k, v in st.items() if str(k).startswith("_ce")}
  assert {k: v for k, v in st.items() if not str(k).startswith("_ce")} == stat0, (n, st)
  assert "ce_alpha" not in r, n
  if ce_rec:
    # a CE-recorded rule: check that apply_artifact_arch would deploy it with CE on, alpha 3
    assert ce_rec.get("_ce_plan") is True and ce_rec.get("_ce_alpha0") == 3.0, (n, ce_rec)
    assert CE, f"{n} carries a CE record; the CE-off pass must not include it"
    RI.apply_artifact_arch({"rule": r})
    assert RI.CE_PLAN and RI.CE_ALPHA == 3.0 and RI.CE_SLOTS == 64 and RI.CE_THETA == 0.9 and RI.CE_SWEEPS == 20 and RI.CE_H == 0
    RI.apply_artifact_arch(start_art); RI.KEY_EMA = True; RI.ITER_READS = 1
    assert RI.CE_PLAN == CE and RI.CE_ALPHA == 3.0
  print("rule", n, "CE record", ce_rec, flush=True)
dyn = [{k: v for k, v in r.items() if not isinstance(v, _static)} for r in rules]
keys0 = sorted(dyn[0])
for n, d in zip(names, dyn):
  assert sorted(d) == keys0, n
stacked = jax.tree.map(lambda *xs: jnp.stack([jnp.asarray(x) for x in xs]), *dyn)
allg = {g["name"]: g for g in list(GROUP_CONFIGS) + list(HIGHDIM_GROUPS)}
allg["s24a6"] = {"name": "s24a6", "num_states": 24, "num_actions": 6, "horizon": 24}
families = ("det", "stoch", "noisy", "sparse", "chain_easy", "det_dense", "chain", "chain_hard")
NS, B, HID = len(families), 24, 64
GORDER = ["base16", "chainlike", "manyact", "fewact", "hidim", "s24a6", "hidimlong"]
res = {"names": names, "K": K, "CE": CE, "CE_ALPHA": RI.CE_ALPHA, "curves": {}, "secs": {}}
T0 = time.time()
for gname in GN:
  g = allg[gname]; gi = GORDER.index(gname)
  S, A, H = g["num_states"], g["num_actions"], g["horizon"]
  for ss in SSETS:
    t0 = time.time()
    sd = 7100000 + 104729 * ss + 271 * gi
    arrays, qtab, vtab, init_obs = make_group_batch(sd, g, NS, B, families=families)
    aps = init_agents_for_group(g, [sd + 31 + 7 * s for s in range(NS)], hidden=HID, obs_dim=16 + 1)
    rngs = jax.random.split(jax.random.PRNGKey(sd + 5), (NS, K, H))
    ap0 = jax.tree.map(lambda x: x[0], aps)
    rm = RI.ce_extend_memory(RI.initial_memory(12, B, value_dim=64, slots=1024), B, ap0, A)
    assert ("ce_n" in rm) == CE

    def one(rp_dyn, ap, arr, q, v, x, r):
      rp = dict(rp_dyn) | stat0
      es, obs = x
      env = dict(arr)
      env.update({"batch_size": B, "num_states": S, "num_actions": A, "horizon": H,
                  "obs_dim": arr["embed"].shape[-1] + 1, "transition": None})
      env_step = mdps.Stepper(env)
      _sh = make_zero_hidden_regret_soft_hard(env, q, v, A, HID, stride=4)
      _mr = make_modal_returns(env, A, HID)
      def vfn(p):
        soft, hard = _sh(p)
        modal = jnp.mean(jnp.array(v)[:, 0, :] - _mr(p)) / env["horizon"]
        return -(0.25 * soft + 0.25 * hard + 0.5 * modal)
      _, vals = meta_train.scan_online_inner_updates_adam_curve(
          ap, Adam.init(ap), rp, rm, env_step, es, obs, compact_agent.initial_state(B, HID), r, A, HID, 1e-2,
          vfn, y_cost=0.0, z_cost=0.0, inner_backprop=False, rule_impl=RI, validation_stride=5)
      return vals

    @jax.jit
    def run(stk, aps, arrays, qtab, vtab, init_obs, rngs):
      per_rule = lambda rd: jax.vmap(lambda a, e, q, v, x, r: one(rd, a, e, q, v, x, r))(aps, arrays, qtab, vtab, init_obs, rngs)
      return jax.lax.map(per_rule, stk)
    cur = np.asarray(run(stacked, aps, arrays, qtab, vtab, init_obs, rngs))  # (R, NS, K)
    res["curves"][(gname, ss)] = cur; res["secs"][(gname, ss)] = time.time() - t0
    reg = -np.nanmean(cur, axis=(1, 2))
    print(f"{gname} ss{ss} {time.time()-t0:.0f}s  whole-curve regret: " +
          " ".join(f"{n}={x:.3f}" for n, x in zip(names, reg)), flush=True)
    pickle.dump(res, open(out_path, "wb"))
res["total_secs"] = time.time() - T0
pickle.dump(res, open(out_path, "wb"))
print("TRUTH DONE", out_path, f"{res['total_secs']:.0f}s", flush=True)
