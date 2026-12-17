"""Physics-inclusive segmented-TBPTT meta-training -- the real one.

History: bench/cont_bptt_phys.py used the DEAD inner_train_scan from
cont_bptt.py (backprop=False): exactly-zero gradients on 44/45 leaves, so the
rule never updated at all -- overnight "trends" were pure CRN-resampling noise
(verified: iter-95 ckpt bit-identical to init rule).  This trainer ports the
PROVEN segmented-TBPTT inner loop from cont_bptt6.py (backprop=True within
segments, stop-grad segment boundaries) to the physics-inclusive mixture:

  - procedural anchors: cbanditd, ctrack (cheap, keep discrete-side transfer)
  - physics: halfcheetah, hopper, humanoid (spring backend) with VELOCITY
    objectives -- env reward is unusable there (alive bonus rewards standing)
  - inner_lr matches deployment (1e-2) -- inner-lr consistency lesson
  - CRN stream resampling every RESAMPLE iters
  - fixed-stream holdout printed every 10 iters for noise-free progress

Usage: python bench/cont_bptt_phys2.py [inner_steps] [batch] [iters] [meta_lr] [seglen] [out]
"""
import sys
import os
import time
import pickle

import jax
import jax.numpy as jnp
import numpy as np

sys.path.insert(0, "/home/ubuntu/repos/nanodisco")
from nanodisco import contmdps, agent_cont, rule_cont
from nanodisco.core import Adam
from nanodisco.compilecache import enable as enable_compile_cache
import nanodisco.contenvs as contenvs
from bench.cont_bptt6 import inner_segment, HORIZON, HIDDEN, LATENT, KEY_DIM, VALUE_DIM, SLOTS, MEMVEC, NUM_PROBES


def make_meta_objective_phys(env, batch, inner_steps, inner_lr, epochs, seglen):
  """Physics objective: maximize mean forward velocity (qd[:, 0]) of the
  deterministic validation policy.  Everything else identical to cont_bptt6."""
  act_d = env["act_dim"]
  obs_dim = env["obs_dim"]

  def objective(rparams, stream_key):
    rng, k1, kr = jax.random.split(stream_key, 3)
    aparams = agent_cont.init_params(k1, obs_dim, act_d, num_probes=NUM_PROBES,
                                     hidden=HIDDEN, latent=LATENT, rank=8, key_dim=KEY_DIM)
    memory = rule_cont.initial_memory(MEMVEC, batch, key_dim=64, value_dim=VALUE_DIM, slots=SLOTS)
    opt = Adam.init(aparams)
    env_state, obs = env["reset"](kr)
    astate = agent_cont.initial_state(batch, HIDDEN)
    carry = (aparams, opt, env_state, obs, astate, memory)
    nseg = max(1, inner_steps // seglen)
    # deployment-regime validation: most inner steps run with the rule params
    # stop-gradiented (forward-only, cheap); meta-gradient flows only through
    # the last DIFF_TAIL inner steps, so validation measures learning in the
    # late/deployment-like regime instead of the first-steps transient.
    # Fixes the validation-deployment mismatch: short-horizon validation was
    # optimizing transient adaptation that never compounds in deployment.
    diff_tail = int(os.environ.get("DIFF_TAIL", str(inner_steps)))
    diff_from = max(0, inner_steps - diff_tail)
    # scan-over-segments instead of python unrolling: the unrolled loop made
    # the XLA graph nseg times larger (compile times of 30-45min). Scan
    # compiles the segment body once. Same math.
    all_rngs = jax.vmap(lambda r: jax.vmap(lambda r2: jax.random.split(r2, HORIZON))(jax.random.split(r, seglen)))(jax.random.split(rng, nseg))
    # hmm: fold_in per segment for independent stream noise
    all_rngs = jax.vmap(lambda i: jax.vmap(lambda r: jax.random.split(r, HORIZON))(jax.random.split(jax.random.fold_in(rng, i), seglen)))(jnp.arange(nseg))
    npre = max(0, diff_from // seglen)
    sg = lambda t: jax.tree.map(lambda x: jax.lax.stop_gradient(x) if isinstance(x, jnp.ndarray) else x, t)
    rp_frozen = sg(rparams)
    def seg_scan(rp):
      def body(c, r):
        c = sg(c)
        return jax.checkpoint(lambda cc: inner_segment(rp, cc, r, env, inner_lr, epochs))(c), None
      return body
    if npre > 0:
      carry, _ = jax.lax.scan(seg_scan(rp_frozen), carry, all_rngs[:npre])
    if npre < nseg:
      carry, _ = jax.lax.scan(seg_scan(rparams), carry, all_rngs[npre:])
    p, opt_state, env_state, obs, h, memory = carry

    # validation-inflation fix: run a LONGER validation window and measure
    # velocity only in the last portion -- a policy that lunges once then
    # stalls scores zero; only sustained locomotion scores.  (Measured exploit:
    # iter-70 rule hit 0.33 m/s peak window but 0.01 mean in deployment.)
    def vstep(carry2, step_rng):
      es, o, hh = carry2
      out_t, new_h = agent_cont.forward(p, hh, o, act_d)
      act_rng, env_rng = jax.random.split(step_rng)
      nes, nobs, rew, term = jax.checkpoint(env["step"])(env_rng, es, out_t["mu"])
      vel = jnp.mean(nes[0].pipeline_state.qd[:, 0])
      return (nes, nobs, new_h), vel
    import os as _os
    vlen = int(_os.environ.get("VAL_LEN", "60"))
    vtail = int(_os.environ.get("VAL_TAIL", "30"))
    vr = jax.random.split(jax.random.PRNGKey(123), vlen)
    _, vels = jax.lax.scan(vstep, (env_state, obs, astate), vr)
    trained_vel = jnp.mean(vels[-vtail:])

    # DIFFERENTIAL OBJECTIVE: validate the UNTRAINED agent from the same reset
    # state and subtract.  Diagnosis: validation velocity is dominated by
    # random agent-init luck (a lucky init oscillates into transient velocity)
    # -- pre-physics rules scored as well as trained ones, and zero-lr controls
    # showed most of the signal is init noise.  The untreated baseline shares
    # the init/env/rng exactly, so init-dependent velocity cancels in the
    # difference and the meta-gradient measures ONLY what inner learning adds.
    reset_state, reset_obs = env["reset"](kr)
    def vstep0(carry2, step_rng):
      es, o, hh = carry2
      out_t, new_h = agent_cont.forward(aparams, hh, o, act_d)
      act_rng, env_rng = jax.random.split(step_rng)
      nes, nobs, rew, term = jax.checkpoint(env["step"])(env_rng, es, out_t["mu"])
      vel = jnp.mean(nes[0].pipeline_state.qd[:, 0])
      return (nes, nobs, new_h), vel
    _, vels0 = jax.lax.scan(vstep0, (reset_state, reset_obs, astate), vr)
    baseline_vel = jnp.mean(vels0[-vtail:])
    return -(trained_vel - baseline_vel)

  return objective


def make_meta_objective_manip(env, batch, inner_steps, inner_lr, epochs, seglen):
  """Manipulation objective: maximize mean ENV REWARD of the deterministic
  validation policy in the tail window, differential vs untrained control.
  Unlike locomotion, env reward is legitimate here: rotation speed is dense
  and there is no alive-bonus trap."""
  act_d = env["act_dim"]
  obs_dim = env["obs_dim"]

  def objective(rparams, stream_key):
    rng, k1, kr = jax.random.split(stream_key, 3)
    aparams = agent_cont.init_params(k1, obs_dim, act_d, num_probes=NUM_PROBES,
                                     hidden=HIDDEN, latent=LATENT, rank=8, key_dim=KEY_DIM)
    memory = rule_cont.initial_memory(MEMVEC, batch, key_dim=64, value_dim=VALUE_DIM, slots=SLOTS)
    opt = Adam.init(aparams)
    env_state, obs = env["reset"](kr)
    astate = agent_cont.initial_state(batch, HIDDEN)
    carry = (aparams, opt, env_state, obs, astate, memory)
    nseg = max(1, inner_steps // seglen)
    # deployment-regime validation: most inner steps run with the rule params
    # stop-gradiented (forward-only, cheap); meta-gradient flows only through
    # the last DIFF_TAIL inner steps, so validation measures learning in the
    # late/deployment-like regime instead of the first-steps transient.
    # Fixes the validation-deployment mismatch: short-horizon validation was
    # optimizing transient adaptation that never compounds in deployment.
    diff_tail = int(os.environ.get("DIFF_TAIL", str(inner_steps)))
    diff_from = max(0, inner_steps - diff_tail)
    # scan-over-segments instead of python unrolling: the unrolled loop made
    # the XLA graph nseg times larger (compile times of 30-45min). Scan
    # compiles the segment body once. Same math.
    all_rngs = jax.vmap(lambda r: jax.vmap(lambda r2: jax.random.split(r2, HORIZON))(jax.random.split(r, seglen)))(jax.random.split(rng, nseg))
    # hmm: fold_in per segment for independent stream noise
    all_rngs = jax.vmap(lambda i: jax.vmap(lambda r: jax.random.split(r, HORIZON))(jax.random.split(jax.random.fold_in(rng, i), seglen)))(jnp.arange(nseg))
    npre = max(0, diff_from // seglen)
    sg = lambda t: jax.tree.map(lambda x: jax.lax.stop_gradient(x) if isinstance(x, jnp.ndarray) else x, t)
    rp_frozen = sg(rparams)
    def seg_scan(rp):
      def body(c, r):
        c = sg(c)
        return jax.checkpoint(lambda cc: inner_segment(rp, cc, r, env, inner_lr, epochs))(c), None
      return body
    if npre > 0:
      carry, _ = jax.lax.scan(seg_scan(rp_frozen), carry, all_rngs[:npre])
    if npre < nseg:
      carry, _ = jax.lax.scan(seg_scan(rparams), carry, all_rngs[npre:])
    p, opt_state, env_state, obs, h, memory = carry

    import os as _os
    vlen = int(_os.environ.get("VAL_LEN", "60"))
    vtail = int(_os.environ.get("VAL_TAIL", "30"))

    def vstep(carry2, step_rng):
      es, o, hh = carry2
      out_t, new_h = agent_cont.forward(p, hh, o, act_d)
      act_rng, env_rng = jax.random.split(step_rng)
      nes, nobs, rew, term = jax.checkpoint(env["step"])(env_rng, es, out_t["mu"])
      return (nes, nobs, new_h), jnp.mean(rew)

    vr = jax.random.split(jax.random.PRNGKey(123), vlen)
    _, rews = jax.lax.scan(vstep, (env_state, obs, astate), vr)
    trained_rew = jnp.mean(rews[-vtail:])

    reset_state, reset_obs = env["reset"](kr)
    def vstep0(carry2, step_rng):
      es, o, hh = carry2
      out_t, new_h = agent_cont.forward(aparams, hh, o, act_d)
      act_rng, env_rng = jax.random.split(step_rng)
      nes, nobs, rew, term = jax.checkpoint(env["step"])(env_rng, es, out_t["mu"])
      return (nes, nobs, new_h), jnp.mean(rew)
    _, rews0 = jax.lax.scan(vstep0, (reset_state, reset_obs, astate), vr)
    baseline_rew = jnp.mean(rews0[-vtail:])
    return -(trained_rew - baseline_rew)

  return objective


def main():
  enable_compile_cache()
  inner_steps = int(sys.argv[1]) if len(sys.argv) > 1 else 16
  batch = int(sys.argv[2]) if len(sys.argv) > 2 else 8
  iters = int(sys.argv[3]) if len(sys.argv) > 3 else 400
  meta_lr = float(sys.argv[4]) if len(sys.argv) > 4 else 2e-3
  seglen = int(sys.argv[5]) if len(sys.argv) > 5 else 4
  out = sys.argv[6] if len(sys.argv) > 6 else "artifacts/contbptt_physreal.pkl"
  epochs = int(os.environ.get("EPOCHS", "2"))
  inner_lr = float(os.environ.get("META_INNER_LR", "2e-3"))
  K = int(os.environ.get("CRN_STREAMS", "2"))
  only_phys = os.environ.get("ONLY_PHYS", "0") == "1"

  envs = []
  if not only_phys:
    envs.append(("cbanditd", contmdps.make_env("cbanditd", batch, horizon=HORIZON, act_dim=4, seed=0), "proc"))
    envs.append(("ctrack", contmdps.make_env("ctrack", batch, horizon=HORIZON, act_dim=4, seed=0), "proc"))
  for name in os.environ.get("PHYS_ENVS", "halfcheetah,hopper,humanoid").split(","):
    nm = name.strip()
    kind = "manip" if nm.lower().startswith(("leapcube", "panda", "mjxhand")) else "phys"
    envs.append((nm, contenvs.make_env(nm, batch, horizon=HORIZON), kind))

  art = pickle.load(open(os.environ.get("BPTT_INIT", "artifacts/rule_cont_final.pkl"), "rb"))
  base_rule = dict(art.get("rule", art))
  base_rule["kernel_tau"] = jnp.asarray(base_rule.get("kernel_tau", jnp.asarray(-1.2, dtype=jnp.float32)), dtype=jnp.float32)

  from bench.cont_bptt6 import make_meta_objective as make_obj_proc
  train_keys = {k: jax.random.split(jax.random.PRNGKey(1000 + i), K) for i, (k, _, _) in enumerate(envs)}
  holdout_keys = {k: jax.random.split(jax.random.PRNGKey(5000 + i), 2) for i, (k, _, _) in enumerate(envs)}

  objectives = {}
  for k, e, kind in envs:
    mk = make_meta_objective_manip if kind == "manip" else (make_meta_objective_phys if kind == "phys" else make_obj_proc)
    obj = mk(e, batch, inner_steps, inner_lr, epochs, seglen)
    vg = jax.jit(jax.value_and_grad(obj))
    def make_streamed(vg):
      def streamed(rparams, keys):
        loss0, g0 = vg(rparams, keys[0])
        n = 1.0
        for ki in range(1, keys.shape[0]):
          li, gi = vg(rparams, keys[ki])
          loss0 = loss0 + li
          g0 = jax.tree.map(lambda a, b: a + b, g0, gi)
          n += 1.0
        return loss0 / n, jax.tree.map(lambda x: x / n, g0)
      return streamed
    objectives[k] = make_streamed(vg)
    print(f"objective ready: {k} ({kind})", flush=True)

  # ---- gradient sanity gate: verify nonzero meta-gradients before training
  physk = [k for k, _, kind in envs if kind in ("phys", "manip")]
  if physk:
    kk = physk[0]
    l0, g0 = objectives[kk](base_rule, train_keys[kk])
    nz = sum(1 for x in jax.tree_util.tree_leaves(g0) if isinstance(x, jnp.ndarray) and bool(jnp.any(x != 0)))
    nl = len(jax.tree_util.tree_leaves(g0))
    print(f"GRAD CHECK {kk}: nonzero leaves {nz}/{nl} loss {float(l0):.4f}", flush=True)
    if nz < 5:
      print("FATAL: meta-gradient still dead on physics -- aborting", flush=True)
      sys.exit(1)

  opt = Adam.init(base_rule)
  rparams = base_rule
  hist = []
  best_holdout = 1e9
  RESAMPLE = int(os.environ.get("RESAMPLE", "60"))
  for it in range(iters):
    t0 = time.time()
    if it > 0 and it % RESAMPLE == 0:
      train_keys = {k: jax.random.split(jax.random.PRNGKey(1000 + i + it * 131), K) for i, (k, _, _) in enumerate(envs)}
    tot_loss, tot_grads = 0.0, None
    per_stream = {}
    for k, _, _ in envs:
      loss, g = objectives[k](rparams, train_keys[k])
      per_stream[k] = float(loss)
      tot_loss += float(loss) / len(envs)
      # per-stream gradient normalization: without it, the largest-magnitude
      # stream dominates the update and streams oscillate instead of jointly
      # converging (measured: ant/hopper/humanoid trade off iteration to iteration)
      g = jax.tree.map(lambda x: jnp.nan_to_num(x, nan=0.0, posinf=0.0, neginf=0.0) if isinstance(x, jnp.ndarray) else x, g)
      gl = [x for x in jax.tree_util.tree_leaves(g) if isinstance(x, jnp.ndarray)]
      grms = max(sum(float(jnp.mean(x ** 2)) for x in gl) / max(len(gl), 1), 1e-24) ** 0.5
      scale = float(os.environ.get("STREAM_NORM", "1")) / (grms + 1e-12)
      g = jax.tree.map(lambda x: x * scale if isinstance(x, jnp.ndarray) else x, g)
      tot_grads = g if tot_grads is None else jax.tree.map(lambda a, b: a + b, tot_grads, g)
    tot_grads = jax.tree.map(lambda x: x / len(envs), tot_grads)
    tot_grads = jax.tree.map(lambda x: jnp.nan_to_num(x, nan=0.0, posinf=0.0, neginf=0.0) if isinstance(x, jnp.ndarray) else x, tot_grads)
    gnorm = jnp.sqrt(sum(jnp.sum(jnp.square(x)) for x in jax.tree.leaves(tot_grads) if isinstance(x, jnp.ndarray)))
    scale = jnp.minimum(1.0, 1.0 / (gnorm + 1e-9))
    tot_grads = jax.tree.map(lambda x: x * scale, tot_grads)
    rparams, opt = Adam.update(rparams, tot_grads, opt, lr=meta_lr)
    hist.append(tot_loss)
    if it % 10 == 0 or it == iters - 1:
      ho = 0.0
      ho_streams = {}
      for k, _, _ in envs:
        loss, _ = objectives[k](rparams, holdout_keys[k])
        ho += float(loss) / len(envs)
        ho_streams[k] = round(float(loss), 4)
      marker = ""
      if ho < best_holdout:
        best_holdout = ho
        pickle.dump({"rule": jax.tree.map(lambda x: np.asarray(x), rparams), "hist": hist, "holdout": ho},
                    open(out + ".best", "wb"))
        marker = "  <-- best"
      print(f"iter {it}: train {tot_loss:.4f} holdout {ho:.4f} streams {ho_streams} ({time.time()-t0:.0f}s){marker}", flush=True)
      pickle.dump({"rule": jax.tree.map(lambda x: np.asarray(x), rparams), "hist": hist}, open(out + ".ckpt", "wb"))


if __name__ == "__main__":
  main()
