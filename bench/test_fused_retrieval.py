"""ND_RETR_FUSED: the fused (Pallas, interpreter mode) reads match the XLA reads in apply_rule.

Runs several rule steps from empty memory (dead, mixed and fully live slots) with the
novelty terms on, comparing pi / memory / retrieved values between RETR_FUSED modes.
  python bench/test_fused_retrieval.py
"""
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import jax
import jax.numpy as jnp

from nanodisco import rule_episodic as re_

T, B, A, KD, VD, M = 6, 3, 4, 16, 8, 32


def run(mode, steps=8, half=False):
  re_.RETR_FUSED = mode
  re_.KEY_EMA = True  # production artifacts: enables the deferred (fused) novelty path
  for name, val in (("RETR_DTYPE", "fp16" if half else "fp32"), ("RETR_NATIVE", half),
                    ("SLOT_DTYPE", "fp16" if half and mode != "0" else "fp32"),
                    ("SLOT_NATIVE", half and mode != "0")):
    setattr(re_, name, val)
  p = re_.init_params(jax.random.PRNGKey(0), re_.feature_dim(8), latent=8, rank=16, key_dim=KD,
                      value_dim=VD, slots=M)
  p = p | {"nov_gain": jnp.float32(0.3), "novwrite_gain": jnp.float32(0.5)}
  mem = re_.initial_memory(memory=24, batch_size=B, key_dim=KD, value_dim=VD, slots=M)
  step = jax.jit(lambda *a: re_.apply_rule(*a))  # fresh trace per mode (flags are trace-time)
  outs = []
  for i in range(steps):
    k = jax.random.split(jax.random.PRNGKey(i + 1), 6)
    agent_out = {"logits": jax.random.normal(k[0], (T, B, A)), "z": jax.random.normal(k[1], (T, B, A, 8)),
                 "key": jax.random.normal(k[2], (T, B, A, KD)), "state_key": jax.random.normal(k[3], (T, B, 8))}
    actions = jax.random.randint(k[4], (T, B), 0, A)
    rewards = jax.random.normal(k[5], (T, B))
    out, mem = step(p, mem, agent_out, actions, rewards, jnp.zeros((T, B), bool))
    outs.append({n: out[n] for n in ("pi", "retrieved_old", "retrieved_new", "conf_old", "conf_new")}
                | {"slot_mass": mem["slot_mass"], "slot_val": mem["slot_val"]})
  return outs


def main():
  ref = run("0")
  worst = 0.0
  for mode in ("interpret", "interpret_dual"):
    got = run(mode)
    for i, (r, g) in enumerate(zip(ref, got)):
      for n in r:
        d = float(jnp.max(jnp.abs(r[n] - g[n])))
        worst = max(worst, d)
        assert d < 1e-4, (mode, i, n, d)
    print("OK", mode, "max abs diff", worst)
  # half: XLA native fp16 reads (fp32 tables) vs fused fp16 reads on fp16 tables
  ref = run("0", half=True)
  for mode in ("interpret", "interpret_dual"):
    got = run(mode, half=True)
    w = max(float(jnp.max(jnp.abs(r[n].astype(jnp.float32) - g[n].astype(jnp.float32))))
            for r, g in zip(ref, got) for n in r)
    assert w < 2e-2, (mode, w)
    print("OK half", mode, "max abs diff", w)
  check_attend()
  check_rule_grad()
  print("FUSED RETRIEVAL TEST PASS")


def check_rule_grad():
  """jax.grad through apply_rule with the fused reads on (meta_train.inner_update* differentiate
  the agent loss through the rule).  The fused kernels have no derivative rules: their custom_jvp
  differentiates the XLA reference, so the gradients match the XLA path."""
  for name, val in (("RETR_DTYPE", "fp32"), ("RETR_NATIVE", False), ("SLOT_DTYPE", "fp32"),
                    ("SLOT_NATIVE", False)):
    setattr(re_, name, val)
  re_.KEY_EMA = True
  p = re_.init_params(jax.random.PRNGKey(0), re_.feature_dim(8), latent=8, rank=16, key_dim=KD,
                      value_dim=VD, slots=M)
  p = p | {"nov_gain": jnp.float32(0.3), "novwrite_gain": jnp.float32(0.5)}
  mem0 = re_.initial_memory(memory=24, batch_size=B, key_dim=KD, value_dim=VD, slots=M)
  k = jax.random.split(jax.random.PRNGKey(7), 6)
  ao = {"logits": jax.random.normal(k[0], (T, B, A)), "z": jax.random.normal(k[1], (T, B, A, 8)),
        "key": jax.random.normal(k[2], (T, B, A, KD)), "state_key": jax.random.normal(k[3], (T, B, 8))}
  actions = jax.random.randint(k[4], (T, B), 0, A)
  rewards = jax.random.normal(k[5], (T, B))

  def grads(mode):
    re_.RETR_FUSED = mode

    def loss(ao):
      mem = mem0
      tot = 0.0
      for _ in range(3):  # live slots by the later steps
        out, mem = re_.apply_rule(p, mem, ao, actions, rewards, jnp.zeros((T, B), bool))
        tot = tot + sum(jnp.sum(jnp.square(out[n])) for n in ("pi", "retrieved_old", "retrieved_new"))
      return tot
    return jax.jit(lambda a: jax.grad(loss)(a))(ao)  # fresh trace per mode

  ref = grads("0")
  for mode in ("interpret", "interpret_dual"):
    got = grads(mode)
    for n in ref:
      d = float(jnp.max(jnp.abs(ref[n] - got[n])) / (jnp.max(jnp.abs(ref[n])) + 1e-9))
      assert d < 1e-4, (mode, n, d)
  re_.RETR_FUSED = "0"
  print("OK grad through apply_rule, fused (interpret) vs XLA")


def check_attend():
  """attend_fp32 / rule_cont.attend_bm through the fused single read (values, conf = inv_z,
  and gradients through the custom_jvp, which differentiates the XLA reference)."""
  import nanodisco.rule_cont as rc
  k = jax.random.split(jax.random.PRNGKey(3), 6)
  t, b, a, kd, m, v = 3, 2, 5, 16, 64, 16
  q = jax.random.normal(k[0], (t, b, a, kd))
  keys = jax.random.normal(k[1], (b, m, kd))
  vals = jax.random.normal(k[2], (b, m, v))
  lm = jax.random.normal(k[3], (b, m))
  temp = jnp.float32(1.7)
  read = {"w": jax.random.normal(k[4], (v, 1)), "b": jnp.zeros((1,))}
  loss = lambda *x: jnp.sum(re_.attend_fp32(*x)[0] ** 2) + jnp.sum(re_.attend_fp32(*x)[1])
  for name, val in (("RETR_DTYPE", "fp32"), ("RETR_NATIVE", False), ("SLOT_DTYPE", "fp32"), ("SLOT_NATIVE", False)):
    setattr(re_, name, val)  # undo the half-precision runs above
  out = {}
  for mode in ("0", "interpret"):
    re_.RETR_FUSED = mode
    out[mode] = (jax.jit(lambda *x: re_.attend_fp32(*x))(q, keys, vals, lm, temp),
                 jax.jit(lambda *x: rc.attend_bm(*x))(jnp.swapaxes(q, 0, 1), keys, vals, lm, temp, read),
                 jax.jit(jax.grad(loss, argnums=(0, 1, 2, 3, 4)))(q, keys, vals, lm, temp))
  re_.RETR_FUSED = "0"
  for i, name in enumerate(("attend_fp32", "attend_bm", "grad")):
    for r, g in zip(out["0"][i], out["interpret"][i]):
      rel = float(jnp.max(jnp.abs(r - g)) / (jnp.max(jnp.abs(r)) + 1e-6))
      assert rel < 2e-5, (name, rel)
    print("OK", name, "fused (interpret) vs XLA")


if __name__ == "__main__":
  main()
