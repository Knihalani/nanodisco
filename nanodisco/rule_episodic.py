"""Canonical episodic-memory update-rule architecture (v15 lineage).

Circular slot memory with hierarchical multiplicative keys (exact state x time x
action plus smooth state x action codes), approximate nearest-neighbor retrieval,
input-conditioned write gates, scalar/vector value readout, and a normalized
target-direction-plus-gain policy channel.  Discovered parameters live in
checkpoints; this module only defines the search-space architecture.
"""
from __future__ import annotations

import functools

import jax
import jax.numpy as jnp

from .core import init_dense, dense, categorical_kl, sign_log


def init_params(rng, feature_dim: int, latent: int = 16,
                hidden: int = 64, memory: int = 24, rank: int = 16,
                key_dim: int = 64, value_dim: int = 32, slots: int = 128,
                key_input_dim: int | None = None, state_key_dim: int | None = None):
  if key_input_dim is None:
    key_input_dim = 2 * latent
  if state_key_dim is None:
    state_key_dim = latent
  keys = jax.random.split(rng, 18)
  gate = init_dense(keys[1], hidden, hidden)
  gate = gate | {"b": jnp.linspace(-2.0, 4.0, hidden, dtype=jnp.float32)}
  return {
      "in": init_dense(keys[0], feature_dim, hidden),
      "gate": gate,
      "write": init_dense(keys[2], hidden, hidden),
      "mem_mod": init_dense(keys[3], memory, hidden),
      "mem_in": init_dense(keys[4], hidden, memory),
      "mem_rec": init_dense(keys[5], memory, memory),
      "mix_u": init_dense(keys[6], hidden, rank),
      "mix_v": init_dense(keys[7], hidden, rank),
      # Shared permutation-equivariant action scorer.  Inputs are the timestep
      # readout plus action-local statistics; no action index or fixed-width
      # action embedding is used.
      "pi_in": init_dense(keys[8], 3 * rank + latent + key_input_dim + 5 + 2 * value_dim, rank),
      "pi_out": init_dense(keys[9], rank, 1, scale=0.1),
      "y": init_dense(keys[10], rank, latent, scale=0.1),
      "z": init_dense(keys[11], rank, latent, scale=0.1),
      "pi_gain": init_dense(keys[12], rank + 1, 1, scale=0.1),
      # Learned global multiplier for the otherwise fixed inner optimizer step.
      # Zero initially means exactly the caller's reference learning rate.
      "lr_scale": jnp.zeros((), dtype=jnp.float32),
      # Linear associative credit memory.  Keys are action/state embeddings;
      # values are learned credit representations.  The memory is only a
      # communication primitive: what is written, retrieved, trusted, or ignored
      # is entirely learned.
      "key_in": init_dense(keys[13], key_input_dim, key_dim),
      "val_in": init_dense(keys[14], rank + latent + state_key_dim + 9 + 7 * value_dim, value_dim),
      "val_read": init_dense(keys[16], value_dim, 1, scale=0.1),
      "assoc_decay": jnp.array(5.0, dtype=jnp.float32),
      "assoc_temp": jnp.array(2.0, dtype=jnp.float32),
      "pi_mem": init_dense(keys[15], 2 * value_dim + 6, 1, scale=0.1),
      # Optional evidential write gate: the mass of each memory write is a
      # learned function of retrieval confidence, current value, reward, and
      # termination, initialized near-open so it is behaviourally neutral until
      # discovery shapes it.
      "write_gate": init_dense(keys[17], rank + 4, 1, scale=0.02) | {"b": jnp.full((1,), 4.0, dtype=jnp.float32)},
      # Iterative query refinement (used only when ITER_READS > 1): maps
      # [query, retrieved value, confidence] to an additive query delta.
      # Zero-init output makes round 1 exactly the legacy single read.
      "qrefine": init_dense(keys[0], key_dim + value_dim + 1, key_dim, scale=0.0),
      # Content-addressed write parameters (used only when ACCUM_WRITE):
      # match threshold in similarity units (init above max sim => never
      # content-write => exact legacy behaviour) and EMA integration rate in
      # logit units (init very slow).
      "accum_theta": jnp.array(2.0, dtype=jnp.float32),
      "accum_rate": jnp.array(-4.0, dtype=jnp.float32),
  }


def initial_memory(memory: int = 24, batch_size: int | None = None,
                   key_dim: int = 64, value_dim: int = 32, slots: int = 128,
                   storage_dtype=jnp.float32, proj_dim: int | None = None,
                   ce_num_actions=None, ce_desc_dim=None):
  shape = (memory,) if batch_size is None else (batch_size, memory)
  vec = jnp.zeros(shape, dtype=jnp.float32)
  if batch_size is None:
    return vec
  if SLOT_NATIVE and SLOT_DTYPE != "fp32" and storage_dtype == jnp.float32:
    storage_dtype = _HALF[SLOT_DTYPE]  # ND_SLOT_NATIVE: real half-precision slot tables
  return {
      "vec": vec,
      "slot_key": jnp.zeros((batch_size, slots, key_dim), dtype=storage_dtype),
      "slot_val": jnp.zeros((batch_size, slots, value_dim), dtype=storage_dtype),
      "slot_mass": jnp.zeros((batch_size, slots), dtype=jnp.float32 if SLOT_NATIVE else storage_dtype),
      "ptr": jnp.zeros((batch_size,), dtype=jnp.int32),
        "clock": jnp.zeros((batch_size,), dtype=jnp.float32),
      "key_mean": jnp.zeros((batch_size, key_dim), dtype=jnp.float32),
  } | ({} if proj_dim is None else {
      # slot_val @ W_rn cache (see apply_rule PROJ_READ); zero values project to zero.
      "slot_proj": jnp.zeros((batch_size, slots, proj_dim), dtype=jnp.float32)}) | (_ce_initial_memory(batch_size, ce_num_actions, ce_desc_dim)
                                 if CE_PLAN and ce_num_actions is not None else {})


# Deployment-tunable retrieval sparsification.  NOTE: negative result (Dec 2025
# bench): jax.lax.top_k sorting costs more than the saved GEMM at slots<=1024
# (235k vs 362k trans/s), and hard-NN retrieval (k=1) degrades quality (stoch
# regret 2.72 vs 1.22) -- softmax evidence-mixing over many slots is
# load-bearing for causal inference, not wasted compute.  Kept for reference;
# 0 disables (exact retrieval).  Compile-time constant.
TOPK = 0

# Content-addressed accumulating writes: when enabled, each write computes the
# similarity of its key against existing slots; a strong match means this
# transition is MORE EVIDENCE about an already-known situation, so the value is
# integrated by EMA into the matching slot (and its mass accumulates) instead of
# overwriting a fresh circular slot.  This is the mechanism that lets noisy
# reward evidence average over many experiences -- the single-write overwrite
# design structurally cannot integrate evidence, which the oracle-ceiling
# experiment identified as the binding quality constraint.  Init is
# behaviour-neutral (threshold above max possible similarity, near-zero EMA
# rate); discovery shapes it.  Compile-time constant.
ACCUM_WRITE = False

# Iterative-inference readout: number of retrieval refinement rounds.  The
# oracle-ceiling experiment shows the residual quality gap is causal-inference
# limited.  A single memory read mixes evidence through one softmax; iterative
# refinement feeds the retrieved statistics back into the query so later rounds
# retrieve with knowledge of what memory already contains (e.g. can seek
# corroborating or contradicting evidence).  1 = single read (legacy behaviour,
# zero overhead).  Compile-time constant.
ITER_READS = 1

# EMA key centering: subtract per-instance running mean keys inside the rule
# (see write path).  Compile-time constant.
KEY_EMA = False
import os as _os
import numpy as _np
CONTRAST_DIR = _os.environ.get("ND_CONTRAST_DIR", "0") == "1"  # round-11: contrast-sensitive target direction

_ARCH_RESTORE = None  # (CONTRAST_DIR, CE constants, env snapshot) to restore before the next apply_artifact_arch
_ARCH_LAST = None  # the artifact applied last (re-applying it is a no-op)

# R30 (flag-gated, default OFF => code path and memory pytree unchanged): certainty-
# equivalent planning over inferred state clusters.  Each lane clusters a time-free
# state descriptor (the smooth half of the agent's frozen key over all actions, EMA-
# centred like KEY_EMA) by online leader clustering (cos >= CE_THETA opens no new slot),
# accumulates transition counts N(c,a,c'), reward sums and visit counts, runs value
# iteration on that empirical model, and adds ce_alpha * standardize_a(Q(t,c_t,.)) to
# the policy target.  Rollout memory is unchanged; ce_* fields are extra memory leaves.
CE_PLAN = _os.environ.get("ND_CE_PLAN", "0") == "1"
CE_SLOTS = int(_os.environ.get("ND_CE_SLOTS", "64"))
CE_THETA = float(_os.environ.get("ND_CE_THETA", "0.9"))
CE_H = int(_os.environ.get("ND_CE_H", "0"))          # >0: finite horizon indexed by episode clock
CE_SWEEPS = int(_os.environ.get("ND_CE_SWEEPS", "20"))  # used when CE_H == 0 (stationary)
CE_GAMMA = 0.99
CE_ALPHA = float(_os.environ.get("ND_CE_ALPHA", "3.0"))  # used when params has no "ce_alpha"; 3 = R31 deploy choice
# Speed variants of the planner (both default off; the default planner is the R30-R33 one):
#  CE_FAST: leader clustering scores every step against the window-start centroids with one
#    batched matmul plus a (T,T) Gram for slots opened inside the window (the scan then only
#    selects); the transition normalisation is folded into the sweep.  Same algorithm, float
#    rounding of the dot products differs (rounding class).
#  CE_WARM: value iteration starts from the previous step's V (memory leaf ce_v) instead of
#    max_a r_hat, so CE_SWEEPS can be small (stationary mode only).  Semantic change.
CE_FAST = _os.environ.get("ND_CE_FAST", "0") == "1"
CE_WARM = _os.environ.get("ND_CE_WARM", "0") == "1"
#  CE_LEAD_BITS (opt-in, default off; key descriptor only; takes precedence over the CE_FAST
#    leader path): the leader clustering as a bitmask recurrence.  Every similarity is computed
#    before the sequential part (window x window-start centroids, window Gram), reduced to
#    "best old slot" and per-step conflict bitmasks, and the sequential part is a T-step chain of
#    elementwise integer ops on (B,) words (unrolled: XLA CPU fuses it into one kernel, GPU
#    unverified) instead of ~10 kernels x T steps re-reading / rewriting the (B,C,F) centroid
#    table (7.3 GB -> ~0.34 GB per window at discovery width, bench/ce_microbench.py).  Cluster ids are
#    the default's whenever the precomputed similarities round to the same side of theta and
#    the same argmax (rounding class; see _ce_lead_bits and bench/test_ce_lead.py).
CE_LEAD_BITS = _os.environ.get("ND_CE_LEAD_BITS", "0") == "1"
CE_LEAD_UNROLL = int(_os.environ.get("ND_CE_LEAD_UNROLL", "64"))  # unroll factor of the bitmask chain
#  CE_STATS (ND_CE_STATS=1): bandwidth form of the count statistics + value iteration.  The row
#    totals tot(c,a) = sum_c' N(c,a,c') are carried as their own memory leaf ce_tot (B,C,A), bumped
#    by the same scatter as ce_n (counts are integers < 2^24, so ce_tot == ce_n.sum(-1) exactly),
#    so no full reduction over the (B,C,A,C) table per window; the normalisation is folded into the
#    backup, (N @ v) / tot, so the normalised copy P = N / tot is never materialised; each sweep is
#    one batched (C*A, C) @ (C,) product reading N once; the stationary sweeps are unrolled (no
#    while loop; ND_CE_STATS_UNROLL=0 keeps the scan).  Same algorithm, cluster ids and every count
#    leaf bitwise equal; Q differs by float rounding of the backup only (rounding class).  The
#    ce_tot leaf exists only when the flag is on (and is used only when the memory carries it).
CE_STATS = _os.environ.get("ND_CE_STATS", "0") == "1"
#  CE_CARRY (opt-in, ND_CE_CARRY=1; values bitwise identical to the default planner): the default
#    leader-clustering scan writes a newly opened centroid into its carried (B,C,F) table with an
#    in-place scatter of the B new rows (out-of-range slot = no write) instead of
#    where(new & slot == used, x, cent), which reads and rewrites the whole table every step.
#    Same values written, same similarities, same cids.  It only changes the default (non-FAST,
#    key-descriptor) lead scan; the FAST lead already carries no centroid table.
CE_CARRY = _os.environ.get("ND_CE_CARRY", "0") == "1"
# Learned trust gate on the planner (opt-in through the rule itself: active only when the rule
# has a "ce_gate" leaf, shape (CE_GATE_DIM,)).  The fixed alpha applies the planner everywhere;
# measured failure modes are state-dependent (slot saturation on pixel envs, R35/R36; the early
# curve before the model has data, log §35; standardising a near-flat Q amplifies noise).  The
# gate scales alpha per (step, lane) by 2*sigmoid(f . w) in (0, 2), from planner statistics f:
#   [1, log1p(visits of the current cluster)/5, fraction of actions tried there,
#    slots used / CE_SLOTS, tanh(std_a Q / max|r_hat|)].
# w = 0 gives a factor of exactly 1: the ungated planner bit for bit.  Discovery trains w as a
# head key ("ce_gate" in train_keys, zero-initialised).
CE_GATE_DIM = 5
# R35 (opt-in; the default "key" path is unchanged and bitwise): state descriptor.
#   ND_CE_DESC=key (default, R30) | exact: exact-match (distance) leader assignment on the agent's
#     own frozen key pre-activation key_obs(obs) with the wrapper's phase clock zeroed -- injective
#     for distinct observations, so distinct states are never merged until the lane is full (then
#     nearest centroid), no EMA centring, 32-d descriptor | oracle: same assignment on a fixed
#     Gaussian projection of the raw env observation (prototype upper bound, uses env obs).
#   Needs a key_src="obs" agent (key_obs takes raw observations), as v2/v11exp in suite/final_bench.
#   R35: at 64 slots exact is +0.03 z vs key (n.s.) at x1.085 compute; Oracle-256 +0.29 (capacity).
#   ND_CE_DIAG=1: host callback (slot ids, obs hash, blocked opens, used) into CE_DIAG_SINK.
CE_DESC = _os.environ.get("ND_CE_DESC", "key")
if CE_DESC not in ("key", "exact", "oracle"):
  raise ValueError(f"ND_CE_DESC must be key|exact|oracle, got {CE_DESC!r}")
CE_DIAG = _os.environ.get("ND_CE_DIAG", "0") == "1"
CE_NEED_OBS = CE_DESC in ("exact", "oracle") or CE_DIAG  # read by meta_train._rollout_then_grad
CE_DIAG_SINK = []
_CE_CONSTS = {"CE_PLAN": bool, "CE_SLOTS": int, "CE_THETA": float, "CE_H": int, "CE_SWEEPS": int,
              "CE_ALPHA": float, "CE_FAST": bool, "CE_WARM": bool}  # snapshotted/restored by apply_artifact_arch around CE artifacts
# static rule entries recording the CE configuration of a discovery run -> module constant
_CE_RULE_KEYS = {"_ce_slots": ("CE_SLOTS", int), "_ce_theta": ("CE_THETA", float), "_ce_h": ("CE_H", int),
                 "_ce_sweeps": ("CE_SWEEPS", int), "_ce_alpha0": ("CE_ALPHA", float),
                 "_ce_fast": ("CE_FAST", bool), "_ce_warm": ("CE_WARM", bool)}


def ce_memconfig(agent_params, num_actions):
  """initial_memory kwargs that switch the CE planner on for this agent ({} when ND_CE_PLAN is off).

  The planner clusters the time-free part of agent_out["key"], which exists only for
  time-coded agents (key_mode 2/3, i.e. time_code with >1 rows); for key_mode 1 the key is
  [obs_key | act_key] and the planner would cluster the state-free action half, so refuse.
  """
  if not CE_PLAN:
    return {}
  tc = agent_params.get("time_code") if isinstance(agent_params, dict) else None
  if tc is None or tc.shape[0] <= 1 or "key_obs" not in agent_params:
    raise ValueError("ND_CE_PLAN=1 needs a key_mode 2/3 agent (time_code rows > 1)")
  kd = int(agent_params["key_obs"]["w"].shape[-1])
  return {"ce_num_actions": int(num_actions), "ce_desc_dim": int(num_actions) * kd}


def ce_extend_memory(mem, batch_size, agent_params, num_actions):
  """mem plus zero CE planner leaves for this agent/action count; mem itself when ND_CE_PLAN is off.
  For callers that share one rule memory across groups with different action counts."""
  kw = ce_memconfig(agent_params, num_actions)
  if not kw:
    return mem
  return dict(mem) | _ce_initial_memory(batch_size, kw["ce_num_actions"], kw["ce_desc_dim"])


def _ce_initial_memory(batch_size, num_actions, desc_dim):
  c = CE_SLOTS
  if CE_DESC == "oracle":
    desc_dim = 64
  elif CE_DESC == "exact":
    desc_dim = desc_dim // num_actions
  return {"ce_cent": jnp.zeros((batch_size, c, desc_dim), jnp.float32),
          "ce_used": jnp.zeros((batch_size,), jnp.int32),
          "ce_kmean": jnp.zeros((batch_size, desc_dim), jnp.float32),
          "ce_n": jnp.zeros((batch_size, c, num_actions, c), jnp.float32),
          "ce_rs": jnp.zeros((batch_size, c, num_actions), jnp.float32),
          "ce_nr": jnp.zeros((batch_size, c, num_actions), jnp.float32),
          "ce_t": jnp.zeros((batch_size,), jnp.int32)} | (
              {"ce_v": jnp.zeros((batch_size, c), jnp.float32)} if CE_WARM and CE_H == 0 else {}) | (
              {"ce_tot": jnp.zeros((batch_size, c, num_actions), jnp.float32)} if CE_STATS else {})


def _ce_obs_proj(obs, dim=64, seed=12345):
  """Fixed Gaussian projection of the env observation without the wrapper's phase clock."""
  o = obs[..., :-1].astype(jnp.float32)
  return o @ jax.random.normal(jax.random.PRNGKey(seed), (o.shape[-1], dim), jnp.float32)


def _ce_assign_exact(memory, desc, terminal):
  """Exact-match leader assignment: a step reuses a slot only if its descriptor equals the slot's
  (squared distance below a relative 1e-4 tolerance); otherwise it opens a slot, or, when the lane
  is full, joins the nearest centroid.  Returns (cent, used, t_end, cids, tclk, blocked)."""
  cent0 = memory["ce_cent"]
  batch, c = cent0.shape[0], cent0.shape[1]
  slot_ids, bix = jnp.arange(c), jnp.arange(batch)

  def lead(carry, x_term):
    cent, cn, used, t = carry
    x, term = x_term
    d2 = cn - 2.0 * jnp.einsum("bf,bcf->bc", x, cent)  # ||c||^2 - 2 x.c
    sim = jnp.where(slot_ids[None] < used[:, None], -d2, -jnp.inf)
    best, bs = jnp.argmax(sim, -1), jnp.max(sim, -1)
    xx = jnp.sum(x * x, -1)
    miss = (xx - bs) > 1e-4 * (1.0 + xx)  # min ||x - c||^2 above tolerance: unseen observation
    new = miss & (used < c)
    cid = jnp.where(new, used, best).astype(jnp.int32)
    wslot = jnp.where(new, used, c)  # out of range -> dropped
    cent = cent.at[bix, wslot].set(x, mode="drop")
    cn = cn.at[bix, wslot].set(xx, mode="drop")
    used = used + new.astype(jnp.int32)
    t_next = jnp.where(term, 0, t + 1)
    return (cent, cn, used, t_next), (cid, t, miss & ~new)
  (cent, _, used, t_end), (cids, tclk, blocked) = jax.lax.scan(
      lead, (cent0, jnp.sum(cent0 * cent0, -1), memory["ce_used"], memory["ce_t"]), (desc, terminal))
  return cent, used, t_end, cids, tclk, blocked


def _ce_plan(params, memory, agent_out, actions, rewards, terminal):
  key = agent_out["key"]  # (T,B,A,Kk); key_gate mode: [exact(time-coded) | smooth(time-free)]
  ks = agent_out["state_key"].shape[-1]
  sk = key[..., ks:] if key.shape[-1] == 2 * ks else key
  steps, batch, n_act = sk.shape[0], sk.shape[1], sk.shape[2]
  c = memory["ce_cent"].shape[1]
  slot_ids = jnp.arange(c)
  theta = params.get("ce_theta", CE_THETA) if isinstance(params, dict) else CE_THETA
  blocked = None
  if CE_DESC in ("exact", "oracle"):
    desc = (agent_out["ce_base"] if CE_DESC == "exact" else _ce_obs_proj(agent_out["ce_obs"])).astype(jnp.float32)
  else:
    desc = sk.reshape(steps, batch, -1).astype(jnp.float32)
    desc = desc / (jnp.linalg.norm(desc, axis=-1, keepdims=True) + 1e-3)
    dc = desc - memory["ce_kmean"][None]
    dc = dc / (jnp.linalg.norm(dc, axis=-1, keepdims=True) + 1e-3)

  if CE_DESC in ("exact", "oracle"):
    cent, used, t_end, cids, tclk, blocked = _ce_assign_exact(memory, desc, terminal)
  elif CE_LEAD_BITS:
    cent, used, t_end, cids, tclk = _ce_lead_bits(dc, terminal, memory, theta)
  elif CE_FAST and _os.environ.get("ND_CE_FAST_LEAD", "1") == "1":
    cent, used, t_end, cids, tclk = _ce_lead_fast(dc, terminal, memory, theta)
  else:
    def lead(carry, inp):
      cent, used, t = carry
      x, term = inp
      sim = jnp.where(slot_ids[None] < used[:, None], jnp.einsum("bf,bcf->bc", x, cent), -jnp.inf)
      best, bs = jnp.argmax(sim, -1), jnp.max(sim, -1)
      new = (bs < theta) & (used < c)
      cid = jnp.where(new, used, best).astype(jnp.int32)
      if CE_CARRY:
        # in place: row `used` of each lane that opens a slot; slot c (out of range) drops the write
        cent = cent.at[jnp.arange(batch), jnp.where(new, used, c)].set(x, mode="drop")
      else:
        cent = jnp.where(new[:, None, None] & (slot_ids[None, :, None] == used[:, None, None]), x[:, None, :], cent)
      used = used + new.astype(jnp.int32)
      t_next = jnp.where(term, 0, t + 1)
      return (cent, used, t_next), (cid, t)
    (cent, used, t_end), (cids, tclk) = jax.lax.scan(
        lead, (memory["ce_cent"], memory["ce_used"], memory["ce_t"]), (dc, terminal))
  if CE_DIAG:
    oh = _ce_obs_proj(agent_out["ce_obs"], 2, 777)
    blk = jnp.zeros(cids.shape, bool) if blocked is None else blocked
    jax.debug.callback(lambda *a: CE_DIAG_SINK.append(tuple(_np.asarray(x) for x in a)),
                       cids, oh, blk, used, ordered=True)
  bidx = jnp.broadcast_to(jnp.arange(batch)[None], cids.shape)
  live = (1.0 - terminal.astype(jnp.float32))[:-1]
  n = memory["ce_n"].at[bidx[:-1], cids[:-1], actions[:-1], cids[1:]].add(live)
  rs = memory["ce_rs"].at[bidx, cids, actions].add(rewards.astype(jnp.float32))
  nr = memory["ce_nr"].at[bidx, cids, actions].add(1.0)
  if CE_STATS:
    return _ce_plan_stats(params, memory, desc, cent, used, t_end, cids, tclk, bidx, live, n, rs, nr,
                          actions, c)
  tot = n.sum(-1, keepdims=True)
  rh = jnp.where(nr > 0, rs / jnp.maximum(nr, 1e-9), 0.0)
  if CE_FAST and _os.environ.get("ND_CE_FAST_VI", "1") == "1":
    # (n @ v) / tot instead of (n / tot) @ v: no normalised copy of the (B,C,A,C) table
    inv = jnp.where(tot[..., 0] > 0, 1.0 / jnp.maximum(tot[..., 0], 1e-9), 0.0)
    unif = (tot[..., 0] <= 0).astype(jnp.float32)

    def backup(v):
      return rh + CE_GAMMA * (jnp.einsum("bcan,bn->bca", n, v) * inv + unif * jnp.mean(v, -1)[:, None, None])
  else:
    p = jnp.where(tot > 0, n / jnp.maximum(tot, 1e-9), 1.0 / c)

    def backup(v):
      return rh + CE_GAMMA * jnp.einsum("bcan,bn->bca", p, v)
  warm = CE_WARM and CE_H == 0 and "ce_v" in memory
  extra = {}
  if CE_H > 0:
    def sweep(v, _):
      q = backup(v)
      return q.max(-1), q
    _, qs = jax.lax.scan(sweep, rh.max(-1), None, length=CE_H - 1)
    qall = jnp.concatenate([qs[::-1], rh[None]], 0)  # (CE_H,B,C,A), index = episode clock
    qt = qall[jnp.minimum(tclk, CE_H - 1), bidx, cids]
  else:
    # carry the last Q instead of stacking every sweep's Q (only the last is used)
    def sweep(carry, _):
      q = backup(carry[0])
      return (q.max(-1), q), None
    v0 = memory["ce_v"] if warm else rh.max(-1)
    (v_end, q_end), _ = jax.lax.scan(sweep, (v0, jnp.zeros_like(rh)), None, length=CE_SWEEPS)
    qt = q_end[bidx, cids]
    if warm:
      extra = {"ce_v": v_end}
  feats = None
  if isinstance(params, dict) and "ce_gate" in params:
    visits = nr[bidx, cids]                                     # (T,B,A) after this window
    rmax = jnp.max(jnp.abs(rh), axis=(1, 2))                    # (B,)
    tb = cids.shape
    feats = jnp.stack([jnp.ones(tb, jnp.float32), jnp.log1p(visits.sum(-1)) / 5.0,
                       jnp.mean((visits > 0).astype(jnp.float32), -1),
                       jnp.broadcast_to((used.astype(jnp.float32) / c)[None], tb),
                       jnp.tanh(qt.std(-1) / (rmax[None] + 1e-3))], axis=-1)  # (T,B,CE_GATE_DIM)
  qt = (qt - qt.mean(-1, keepdims=True)) / (qt.std(-1, keepdims=True) + 1e-3)
  if feats is not None:
    qt = qt * (2.0 * jax.nn.sigmoid(feats @ params["ce_gate"].astype(jnp.float32)))[..., None]
  ce_mem = {"ce_cent": cent, "ce_used": used, "ce_n": n, "ce_rs": rs, "ce_nr": nr, "ce_t": t_end,
            "ce_kmean": (memory["ce_kmean"] if CE_DESC in ("exact", "oracle") else
                         0.9 * memory["ce_kmean"] + 0.1 * jnp.mean(desc, 0))} | extra
  return qt, ce_mem


def _ce_plan_stats(params, memory, desc, cent, used, t_end, cids, tclk, bidx, live, n, rs, nr, actions, c):
  """CE_STATS tail of _ce_plan (after clustering and the count scatters): value iteration on the
  carried row totals with the normalisation folded into the backup.  Returns (qt, ce_mem)."""
  rh = jnp.where(nr > 0, rs / jnp.maximum(nr, 1e-9), 0.0)
  batch, n_act = rh.shape[0], rh.shape[2]
  carried = "ce_tot" in memory
  if carried:  # same indices and values as the ce_n scatter: exact integer row sums
    tot = memory["ce_tot"].at[bidx[:-1], cids[:-1], actions[:-1]].add(live)
  else:
    tot = n.sum(-1)
  has = tot > 0
  tsafe = jnp.maximum(tot, 1e-9)
  nf = n.reshape(batch, c * n_act, c)  # one batched GEMV per sweep: (B, C*A, C) @ (B, C, 1)

  def backup(v):
    nv = jnp.matmul(nf, v[..., None])[..., 0].reshape(batch, c, n_act)
    return rh + CE_GAMMA * jnp.where(has, nv / tsafe, jnp.mean(v, -1)[:, None, None])
  warm = CE_WARM and CE_H == 0 and "ce_v" in memory
  extra = {"ce_tot": tot} if carried else {}
  if CE_H > 0:
    def sweep(v, _):
      q = backup(v)
      return q.max(-1), q
    _, qs = jax.lax.scan(sweep, rh.max(-1), None, length=CE_H - 1)
    qall = jnp.concatenate([qs[::-1], rh[None]], 0)
    qt = qall[jnp.minimum(tclk, CE_H - 1), bidx, cids]
  else:
    v = memory["ce_v"] if warm else rh.max(-1)
    q = jnp.zeros_like(rh)
    if _os.environ.get("ND_CE_STATS_UNROLL", "1") == "1":
      for _ in range(CE_SWEEPS):
        q = backup(v)
        v = q.max(-1)
    else:
      def sweep(carry, _):
        q = backup(carry[0])
        return (q.max(-1), q), None
      (v, q), _ = jax.lax.scan(sweep, (v, q), None, length=CE_SWEEPS)
    qt = q[bidx, cids]
    if warm:
      extra = extra | {"ce_v": v}
  feats = None
  if isinstance(params, dict) and "ce_gate" in params:
    visits = nr[bidx, cids]
    rmax = jnp.max(jnp.abs(rh), axis=(1, 2))
    tb = cids.shape
    feats = jnp.stack([jnp.ones(tb, jnp.float32), jnp.log1p(visits.sum(-1)) / 5.0,
                       jnp.mean((visits > 0).astype(jnp.float32), -1),
                       jnp.broadcast_to((used.astype(jnp.float32) / c)[None], tb),
                       jnp.tanh(qt.std(-1) / (rmax[None] + 1e-3))], axis=-1)
  qt = (qt - qt.mean(-1, keepdims=True)) / (qt.std(-1, keepdims=True) + 1e-3)
  if feats is not None:
    qt = qt * (2.0 * jax.nn.sigmoid(feats @ params["ce_gate"].astype(jnp.float32)))[..., None]
  ce_mem = {"ce_cent": cent, "ce_used": used, "ce_n": n, "ce_rs": rs, "ce_nr": nr, "ce_t": t_end,
            "ce_kmean": (memory["ce_kmean"] if CE_DESC in ("exact", "oracle") else
                         0.9 * memory["ce_kmean"] + 0.1 * jnp.mean(desc, 0))} | extra
  return qt, ce_mem


def _ce_lead_fast(dc, terminal, memory, theta):
  """Leader clustering of the window dc (T,B,F) against memory["ce_cent"], CE_FAST form.

  Centroids are fixed once opened (a slot's centroid is the descriptor that opened it), so
  every similarity the sequential scan needs is either x_t . cent0[c] for slots open at the
  window start (one batched matmul) or x_t . x_s for a slot opened at window step s (a (T,T)
  Gram).  The scan then carries only (owner step per slot, used, clock).
  """
  cent0, used0, t0 = memory["ce_cent"], memory["ce_used"], memory["ce_t"]
  steps, batch = dc.shape[0], dc.shape[1]
  c = cent0.shape[1]
  slot_ids = jnp.arange(c)
  s_old = jnp.einsum("tbf,bcf->tbc", dc, cent0)
  s_old = jnp.where(slot_ids[None, None] < used0[None, :, None], s_old, -jnp.inf)
  gram = jnp.einsum("tbf,sbf->tbs", dc, dc)  # (T,B,T)

  def lead(carry, inp):
    own, used, t = carry
    so, g_t, term, step = inp
    sn = jnp.take_along_axis(g_t, jnp.maximum(own, 0), axis=1)  # (B,C) sim to in-window slots
    sim = jnp.where(own >= 0, sn, so)
    best, bs = jnp.argmax(sim, -1), jnp.max(sim, -1)
    new = (bs < theta) & (used < c)
    cid = jnp.where(new, used, best).astype(jnp.int32)
    own = jnp.where(new[:, None] & (slot_ids[None] == used[:, None]), step, own)
    used = used + new.astype(jnp.int32)
    t_next = jnp.where(term, 0, t + 1)
    return (own, used, t_next), (cid, t)
  own0 = jnp.full((batch, c), -1, jnp.int32)
  (own, used, t_end), (cids, tclk) = jax.lax.scan(
      lead, (own0, used0, t0), (s_old, gram, terminal, jnp.arange(steps, dtype=jnp.int32)))
  dcb = jnp.transpose(dc, (1, 0, 2))  # (B,T,F)
  newc = jnp.take_along_axis(dcb, jnp.maximum(own, 0)[..., None], axis=1)  # (B,C,F)
  cent = jnp.where((own >= 0)[..., None], newc, cent0)
  return cent, used, t_end, cids, tclk




def _ce_lead_bits(dc, terminal, memory, theta):
  """Leader clustering of the window dc (T,B,F) against memory["ce_cent"], CE_LEAD_BITS form.

  Same decisions as the default scan (up to rounding of the dot products).  A slot's centroid
  is the descriptor that opened it and never changes, so step t sees
    old slots  (id < used0):   x_t . cent0[c]   -> best value m_old[t], first argmax a_old[t]
    window slots opened at s<t: x_t . x_s       -> Gram g[t,s]
  and opens a slot iff every visible similarity is < theta and used < C.  "Old slots" do not
  depend on the scan, so the only sequential state is the set E of window steps that opened a
  slot: t is new iff  cand[t] = (m_old[t] < theta)  and  conf[t] & E == 0  and  used < C,
  with conf[t] the bitmask of steps s<t with not(g[t,s] < theta).  That chain is elementwise
  on (B,) uint32 words; cids follow afterwards in parallel:
    new step t      -> used0 + #new steps before t
    otherwise       -> argmax over [old slots | window slots], first index on ties (old ids are
                       lower; window slot ids increase with the opening step), as jnp.argmax.
  NaN similarities behave as in the default (max/argmax propagate NaN, NaN < theta is False).
  """
  cent0, used0, t0 = memory["ce_cent"], memory["ce_used"], memory["ce_t"]
  steps, batch = dc.shape[0], dc.shape[1]
  c = cent0.shape[1]
  slot_ids = jnp.arange(c)
  sidx = jnp.arange(steps)
  nwords = (steps + 31) // 32
  dcb = jnp.swapaxes(dc, 0, 1)  # (B,T,F): one layout for both matmuls and the centroid write
  # old slots: one matmul, reduced to best value / first argmax per (b, t)
  s_old = jnp.einsum("btf,bcf->btc", dcb, cent0)
  s_old = jnp.where(slot_ids[None, None] < used0[:, None, None], s_old, -jnp.inf)
  m_old, a_old = jnp.max(s_old, -1), jnp.argmax(s_old, -1).astype(jnp.int32)  # (B,T)
  # window slots: Gram over the window, conflict bitmasks over earlier steps (32 steps per word)
  gram = jnp.einsum("btf,bsf->bts", dcb, dcb)  # (B,T,S)
  prior = sidx[None, :] < sidx[:, None]  # (T,S): s < t
  confb = (~(gram < theta) & prior[None]).astype(jnp.uint32)
  confb = jnp.pad(confb, ((0, 0), (0, 0), (0, nwords * 32 - steps))).reshape(batch, steps, nwords, 32)
  conf = jnp.sum(confb << jnp.arange(32, dtype=jnp.uint32), -1, dtype=jnp.uint32)  # (B,T,W); distinct bits: sum == or

  # The only sequential part: E (window steps that opened a slot, nwords (B,) uint32 words), the
  # slot count and the episode clock.  No per-step outputs, so the unrolled chain can fuse into a
  # single elementwise kernel; new[t] and the cluster ids are read back from E afterwards.
  bits = [jnp.where(sidx // 32 == w, jnp.uint32(1) << (sidx % 32).astype(jnp.uint32), jnp.uint32(0))
          for w in range(nwords)]  # (T,) per word: step t's bit

  def chain(carry, inp):
    emask, used, t = carry
    cd, cf, term, bit = inp
    hit = (cf[:, 0] & emask[0]) != 0
    for w in range(1, nwords):
      hit = hit | ((cf[:, w] & emask[w]) != 0)
    new = cd & ~hit & (used < c)
    emask = tuple(e | jnp.where(new, b, jnp.uint32(0)) for e, b in zip(emask, bit))
    return (emask, used + new.astype(jnp.int32), jnp.where(term, 0, t + 1)), None
  (emask, used, t_end), _ = jax.lax.scan(
      chain, (tuple(jnp.zeros((batch,), jnp.uint32) for _ in range(nwords)), used0, t0),
      ((m_old < theta).T, jnp.swapaxes(conf, 0, 1), terminal, bits), unroll=max(1, min(steps, CE_LEAD_UNROLL)))
  # new[b,t] and rank[b,t] = #new steps before t, from E's bits (popcounts, elementwise)
  wt, bt = sidx // 32, (sidx % 32).astype(jnp.uint32)
  below = (jnp.uint32(1) << bt) - jnp.uint32(1)  # bits of the steps before t in t's word
  new = jnp.zeros((batch, steps), bool)
  rank = jnp.zeros((batch, steps), jnp.int32)
  for w, e in enumerate(emask):
    e = e[:, None]
    new = new | ((wt == w)[None] & (((e >> bt[None]) & jnp.uint32(1)) != 0))
    pc_all = jax.lax.population_count(e).astype(jnp.int32)
    pc_below = jax.lax.population_count(e & below[None]).astype(jnp.int32)
    rank = rank + jnp.where((wt > w)[None], pc_all, jnp.where((wt == w)[None], pc_below, 0))
  slot_t = used0[:, None] + rank  # (B,T): slot opened at step t (if it opened one)
  # cluster ids: argmax over [old slots | window slots opened before t], first index on ties
  s_win = jnp.where(new[:, None, :] & prior[None], gram, -jnp.inf)
  m_win, a_win = jnp.max(s_win, -1), jnp.argmax(s_win, -1)
  use_old = (m_old >= m_win) | jnp.isnan(m_old)
  best = jnp.where(use_old, a_old, jnp.take_along_axis(slot_t, a_win, axis=1))
  cids = jnp.where(new, slot_t, best).astype(jnp.int32).T  # (T,B)
  # centroids: write only the opened rows (slot ids are unique; other rows are dropped)
  cent = cent0.at[jnp.arange(batch)[:, None], jnp.where(new, slot_t, c)].set(dcb, mode="drop")
  # episode clock per step, closed form of t_next = where(term, 0, t + 1) (used when CE_H > 0)
  lastle = jax.lax.cummax(jnp.where(terminal, sidx[:, None], -1), axis=0)  # last terminal step <= t
  lastlt = jnp.concatenate([jnp.full((1, batch), -1, lastle.dtype), lastle[:-1]], 0)
  tclk = jnp.where(lastlt >= 0, sidx[:, None] - lastlt - 1, t0[None] + sidx[:, None]).astype(t0.dtype)
  return cent, used, t_end, cids, tclk


def ce_rule_static(base_static, base_rule, active):
  """Static rule entries a discovery run attaches to its output rule to record the CE planner.

  base_static: the run's {key: python scalar} entries copied from the base rule; base_rule:
  the base rule dict; active: whether this run actually evaluated candidates with CE memory.
  Returns base_static with the parent's "_ce_*" entries replaced:
    active          -> _ce_plan=True plus the CE constants in force (slots, theta, horizon,
                       sweeps, default alpha), so a deployment can reproduce the planner;
    not active, but the parent carried CE information ("_ce_*" entries or a trained
                       "ce_alpha" leaf) -> _ce_plan=False, so the child is not auto-enabled;
    otherwise       -> base_static unchanged (the default, CE-free path is untouched).
  """
  had = any(k.startswith("_ce_") for k in base_static) or (isinstance(base_rule, dict) and "ce_alpha" in base_rule)
  if not active and not had:
    return base_static
  out = {k: v for k, v in base_static.items() if not k.startswith("_ce_")}
  if not active:
    return out | {"_ce_plan": False}
  return out | {"_ce_plan": True} | {k: typ(globals()[name]) for k, (name, typ) in _CE_RULE_KEYS.items()}


def _ce_from_rule(rule):
  """(on, {CONST: value}) from a rule's CE record; on is None when the rule carries none."""
  if not isinstance(rule, dict):
    return None, {}
  mark = rule.get("_ce_plan")
  if isinstance(mark, (bool, int)):
    if not mark:
      return False, {}
    return True, {name: typ(rule[k]) for k, (name, typ) in _CE_RULE_KEYS.items()
                  if isinstance(rule.get(k), (bool, int, float)) and (typ is bool) == isinstance(rule.get(k), bool)}
  if "ce_alpha" in rule:  # trained alpha leaf without a record (R33-era checkpoints)
    return True, {}
  return None, {}


def apply_artifact_arch(art):
  """Apply architecture flags stored in an artifact's meta/rule to module state.
  Required because the contrast-direction scale lives in the traced computation:
  envvar-backed module constants are the proven path.

  Re-applying the artifact that is already applied is a no-op (suite worker threads
  call this per env; a restore+re-set there would briefly expose other threads to the
  restored state)."""
  import os
  global CONTRAST_DIR, _ARCH_RESTORE, _ARCH_LAST
  meta = art.get("meta", {}) if isinstance(art, dict) else {}
  rule = art.get("rule", {}) if isinstance(art, dict) else {}
  cd = meta.get("contrast_dir", rule.get("_contrast_dir") if isinstance(rule, dict) else None)
  ds = meta.get("dirscale", rule.get("_dirscale") if isinstance(rule, dict) else None)
  if _ARCH_LAST is not None and art is _ARCH_LAST:
    return cd, ds
  # R33: a rule discovered with the CE planner depends on it (+3.6 pp start regret when
  # deployed without it), so it switches CE on itself, with the CE constants it was
  # discovered under.  The record is the rule's static "_ce_plan"/"_ce_*" entries written by
  # cma_refine_groups (ce_rule_static), so it survives packaging; a bare trained "ce_alpha"
  # leaf also counts.  "_ce_plan": False (a CE-free run from a CE parent) never auto-enables.
  # A rule without any record (every pre-R33 artifact) leaves CE state exactly as the caller
  # set it, including ND_CE_PLAN=1 bolted onto a CE-free rule.  ND_CE_AUTO=0 opts out.
  ce_on, ce_consts = _ce_from_rule(rule)
  ce = ce_on is True and _os.environ.get("ND_CE_AUTO", "1") == "1"
  # Undo whatever the PREVIOUS apply_artifact_arch call set, so flags from one
  # artifact cannot leak into the next artifact benched in the same process
  # (previously CONTRAST_DIR / ND_DIRSCALE were only ever set, never reset).
  # Values set by the caller before any apply call are preserved.  CE state is
  # snapshotted/restored only around artifacts that switched it on.
  if _ARCH_RESTORE is not None:
    CONTRAST_DIR, prev_ce, prev_env = _ARCH_RESTORE
    globals().update(prev_ce)
    for k, v in prev_env.items():
      if v is None:
        os.environ.pop(k, None)
      else:
        os.environ[k] = v
    _ARCH_RESTORE = None
  if cd or ds or ce:
    env_keys = ("ND_CONTRAST_DIR", "ND_DIRSCALE") + (("ND_CE_PLAN",) if ce else ())
    _ARCH_RESTORE = (CONTRAST_DIR, {k: globals()[k] for k in _CE_CONSTS} if ce else {},
                     {k: os.environ.get(k) for k in env_keys})
  if cd:
    CONTRAST_DIR = True
    os.environ["ND_CONTRAST_DIR"] = "1"
  if ds:
    os.environ["ND_DIRSCALE"] = str(ds)
  if ce:
    globals().update({"CE_PLAN": True} | ce_consts)
    os.environ["ND_CE_PLAN"] = "1"
  _ARCH_LAST = art
  return cd, ds


def _attend_ref(qb, keys, vals, logmass):
  """XLA single read for a temp-scaled batch-major query: (val (B,Q,V), conf (B,Q))."""
  attn = jax.nn.softmax(jnp.einsum("bqk,bmk->bqm", qb, keys.astype(jnp.float32)) + logmass[:, None, :], axis=-1)
  return jnp.einsum("bqm,bmv->bqv", attn, vals.astype(jnp.float32)), jnp.max(attn, axis=-1)


@functools.partial(jax.custom_jvp, nondiff_argnums=(4, 5))
def _attend_fused_core(qb, keys, vals, logmass, half, interp):
  from nanodisco.fused_retrieval import fused_softmax_read
  outs, inv_z = fused_softmax_read(qb, keys, logmass, (vals,), half=half, interpret=interp)
  return outs[0], inv_z[..., 0]  # max(softmax) = exp(0) / sum = inv_z


@_attend_fused_core.defjvp
def _attend_fused_core_jvp(half, interp, primals, tangents):
  # differentiate the XLA reference (the custom kernel has no derivative rule)
  return jax.jvp(_attend_ref, primals, tangents)


def _attend_fused(qb, keys, vals, logmass, temp, allow_auto=False):
  """ND_RETR_FUSED single read for attend_fp32 / rule_cont.attend_bm, or None when off.
  Returns (val (B,Q,V), conf (B,Q)); temp (a scalar) is folded into the query."""
  fz = _fused_mode(allow_auto)
  if not fz[0] or jnp.ndim(temp) != 0:
    return None
  return _attend_fused_core(qb * temp, keys, vals, logmass.astype(jnp.float32), fz[1], fz[2])


def attend_fp32(query, keys, vals, logmass, temp, allow_auto=False):
  """Exact softmax retrieval in batch-major layout.

  Same math as the (T,B,A,M) einsum pair, but the per-lane queries are folded into
  one (B, T*A, K) x (B, K, M) batched GEMM.  The time-major einsum lowers to a poorly
  tiled contraction on CPU (2.2x slower, measured); results agree to float rounding.
  query: (T,B,A,K); keys: (B,M,K); vals: (B,M,V); logmass: (B,M) log of the slot mass term.
  """
  t, b, a, k = query.shape
  qb = jnp.transpose(query, (1, 0, 2, 3)).reshape(b, t * a, k)
  fused = _attend_fused(qb, keys, vals, logmass, temp, allow_auto)
  if fused is not None:
    val, conf = fused
    val = jnp.transpose(val.reshape(b, t, a, -1), (1, 0, 2, 3))
    conf = jnp.transpose(conf.reshape(b, t, a, 1), (1, 0, 2, 3))
    return val, conf
  if RETR_DTYPE != "fp32":
    sim = _lowp_einsum("bqk,bmk->bqm", qb, keys)
  else:
    sim = jnp.einsum("bqk,bmk->bqm", qb, keys.astype(jnp.float32))
  scores = temp * sim + logmass[:, None, :]
  attn = jax.nn.softmax(scores, axis=-1)
  if RETR_DTYPE != "fp32":
    val = _lowp_einsum("bqm,bmv->bqv", attn, vals)
  else:
    val = jnp.einsum("bqm,bmv->bqv", attn, vals.astype(jnp.float32))
  conf = jnp.max(attn, axis=-1)[..., None]
  val = jnp.transpose(val.reshape(b, t, a, -1), (1, 0, 2, 3))
  conf = jnp.transpose(conf.reshape(b, t, a, 1), (1, 0, 2, 3))
  return val, conf


NORM_AFTER_AV = _os.environ.get("ND_NORM_AFTER_AV", "1") == "1"
SHARED_QK = _os.environ.get("ND_SHARED_QK", "1") == "1"
ORDER_KEY_SCATTER = _os.environ.get("ND_ORDER_KEY_SCATTER", "1") == "1"
SIM_SCATTER = _os.environ.get("ND_SIM_SCATTER", "1") == "1"
WRITE_KEY_GATHER = _os.environ.get("ND_WRITE_KEY_GATHER", "1") == "1"
TOP2_NOSORT = _os.environ.get("ND_TOP2_NOSORT", "1") == "1"
PI_BLOCK = _os.environ.get("ND_PI_BLOCK", "1") == "1"
TEMP_IN_QUERY = _os.environ.get("ND_TEMP_IN_QUERY", "1") == "1"
WK_FROM_QUERY = _os.environ.get("ND_WK_FROM_QUERY", "1") == "1"
SIM_COLSCATTER = _os.environ.get("ND_SIM_COLSCATTER", "1") == "1"
NOV_FROM_SIM = _os.environ.get("ND_NOV_FROM_SIM", "1") == "1"
PROJ_READ = _os.environ.get("ND_PROJ_READ", "1") == "1"

# Reduced-precision retrieval emulation (prototype N1; default fp32 = unchanged HLO).
# ND_RETR_DTYPE in {fp32, bf16, fp16}: round the QK-similarity and attention-value
# GEMM inputs to that format (lax.reduce_precision, so XLA cannot fold the rounding
# away) and contract in fp32 -- the value semantics of a tensor-core MMA with fp32
# accumulation (half x half products are exact in fp32).  ND_RETR_ACC=half instead
# accumulates in the reduced format: fp32 partial sums over ND_RETR_ACC_CHUNK-wide
# chunks of the contraction axis, each rounded, then added sequentially with a
# rounding after every add (MMA with a half accumulator).  Softmax max/exp/sum and
# the 1/Z normalisation stay fp32.  ND_SLOT_DTYPE in {fp32, bf16, fp16} rounds every
# value written into the slot tables (keys, values, decayed masses) to that format,
# i.e. emulates half-precision slot STORAGE while keeping the fp32 containers.
# Compile-time constants (read at trace time; set before jit).
_RP_BITS = {"bf16": (8, 7), "fp16": (5, 10)}
RETR_DTYPE = _os.environ.get("ND_RETR_DTYPE", "fp32")
RETR_ACC = _os.environ.get("ND_RETR_ACC", "fp32")
RETR_ACC_CHUNK = int(_os.environ.get("ND_RETR_ACC_CHUNK", "8"))
SLOT_DTYPE = _os.environ.get("ND_SLOT_DTYPE", "fp32")
# ND_RETR_NATIVE=1 (with ND_RETR_DTYPE=fp16|bf16 and fp32 accumulation): run the
# retrieval GEMMs on real half-precision inputs with an fp32 result
# (preferred_element_type), i.e. tensor-core MMAs on a GPU (T4: 65 vs 8 TFLOPS).
# Same value semantics as the emulation above (half x half products are exact in
# fp32, fp32 accumulation); only the accumulation order inside the GEMM may differ.
# Off by default; on CPU half GEMMs are slower, so this is a GPU-only switch.
RETR_NATIVE = _os.environ.get("ND_RETR_NATIVE", "0") == "1"
_HALF = {"bf16": jnp.bfloat16, "fp16": jnp.float16}
# ND_SLOT_NATIVE=1 (with ND_SLOT_DTYPE=fp16|bf16): allocate slot_key/slot_val in that
# dtype (initial_memory) instead of rounding into fp32 containers: half the slot-table
# bytes and footprint.  Writes round by .astype(slot dtype), reads upcast to fp32.
# Differs from the emulation in two ways, both toward fp32: fp16 subnormals (<6.1e-5)
# are kept (reduce_precision flushes them to zero), and slot_mass stays fp32 (it is
# 1/(K+V) of the table bytes, and flushing small decayed masses changes log-mass).
SLOT_NATIVE = _os.environ.get("ND_SLOT_NATIVE", "0") == "1"
# ND_RETR_FUSED=1: run the shared-QK memory reads through the fused flash-style
# Pallas Triton kernel (nanodisco/fused_retrieval.py) instead of the
# similarity-GEMM / softmax / readout-GEMM chain, so the (B,Q,M) score tensor never
# touches HBM.  GPU only; "interpret" runs the same kernel through the Pallas
# interpreter on any backend (correctness tests; slow).  Equal to the XLA read up to
# float rounding (online softmax).  Combines with ND_RETR_DTYPE=fp16|bf16 +
# ND_RETR_NATIVE=1 (half MMA inputs, fp32 accumulation).  Off by default.
# ND_RETR_FUSED=dual: one kernel pass over the slot table yields the pre-write read
# and the post-write softmax state over the unwritten slots; the T written rows are
# merged afterwards (fused_retrieval.merge_written).  Halves the table traffic of
# =1.  "interpret" / "interpret_dual": the same through the Pallas interpreter.
# Unset (or empty) = "auto": the discrete rule's reads (allow_auto=True call sites in
# this module) use the dual read with the fp32 hi/lo-split tensor-core kernel on sm7x
# GPUs (T4: 1.82x per discovery generation at pop 8, 1.91x at pop 24, quality gate
# PASS; throughput_log §61), and XLA everywhere else.  rule_cont's reads ignore auto
# (continuous behaviour is unchanged unless ND_RETR_FUSED is set).  ND_RETR_FUSED=0
# turns it off.
RETR_FUSED = _os.environ.get("ND_RETR_FUSED", "") or "auto"


def _auto_fused_ok():
  """auto mode: fp32 tables, a GPU of compute capability 7.x, and the CUDA kernel available."""
  if RETR_DTYPE != "fp32" or jax.default_backend() != "gpu":
    return False
  from nanodisco import fused_retrieval as _fr
  if not (7.0 <= _fr._cc() < 8.0):
    return False
  return _fr.backend_ok(None, 1024)


def _fused_mode(allow_auto=False):
  """(use_fused, half, interpret, dual) for the shared-QK reads; trace-time constants.
  allow_auto: this call site is the discrete rule's (see RETR_FUSED)."""
  off = (False, None, False, False)
  if RETR_FUSED == "auto":
    return (True, None, False, True) if (allow_auto and _auto_fused_ok()) else off
  if RETR_FUSED not in ("1", "dual", "interpret", "interpret_dual"):
    return off
  if RETR_DTYPE != "fp32" and not (RETR_NATIVE and RETR_ACC != "half"):
    return off  # the emulated-rounding path stays on XLA
  from nanodisco import fused_retrieval as _fr
  interp = RETR_FUSED.startswith("interpret")
  half = None if RETR_DTYPE == "fp32" else RETR_DTYPE
  if interp:
    return (True, half, True, RETR_FUSED.endswith("dual")) if _fr.pl is not None else off
  if jax.default_backend() != "gpu" or not _fr.backend_ok(half, 1024):
    return off  # no fused backend that beats XLA here: keep the XLA reads
  return True, half, False, RETR_FUSED.endswith("dual")


def _fused_read(q, keys, logmass, vals, half, interp):
  from nanodisco.fused_retrieval import fused_softmax_read
  outs, inv_z = fused_softmax_read(q, keys, logmass, tuple(vals), half=half, interpret=interp)
  return outs, inv_z


def _rp(x, fmt):
  e, m = _RP_BITS[fmt]
  return jax.lax.reduce_precision(x, exponent_bits=e, mantissa_bits=m)


def _store_round(x):
  # native storage rounds by the cast into the half container (keeping subnormals,
  # which reduce_precision flushes) and keeps slot_mass fp32, so nothing to emulate
  return x if SLOT_DTYPE == "fp32" or SLOT_NATIVE else _rp(x, SLOT_DTYPE)


def _lowp_einsum(eq, a, b):
  """fp32 einsum whose inputs are rounded to RETR_DTYPE (exactly one contracted axis)."""
  fmt = RETR_DTYPE
  if RETR_NATIVE and RETR_ACC != "half":
    dt = _HALF[fmt]
    return jnp.einsum(eq, a.astype(dt), b.astype(dt), preferred_element_type=jnp.float32)
  a = _rp(a.astype(jnp.float32), fmt)
  b = _rp(b.astype(jnp.float32), fmt)
  if RETR_ACC != "half":
    return jnp.einsum(eq, a, b)
  ins, out = eq.split("->")
  ia, ib = ins.split(",")
  (c,) = [ch for ch in ia if ch in ib and ch not in out]
  n = a.shape[ia.index(c)]
  ch = min(RETR_ACC_CHUNK, n)
  assert n % ch == 0, (n, ch)
  def split(x, idx):
    ax = idx.index(c)
    return x.reshape(x.shape[:ax] + (n // ch, ch) + x.shape[ax + 1:]), idx.replace(c, "N" + c)
  a2, ia2 = split(a, ia)
  b2, ib2 = split(b, ib)
  parts = jnp.einsum(f"{ia2},{ib2}->N{out}", a2, b2)  # fp32 partial sums per chunk
  parts = _rp(parts, fmt)
  def add(acc, p):
    return _rp(acc + p, fmt), None
  acc, _ = jax.lax.scan(add, parts[0], parts[1:])
  return acc


def _softmax_read(sim, temp, logmass, vals):
  """softmax(temp*sim + logmass) @ vals over the slot axis, plus max attention.

  sim: (B,Q,M) batch-major similarities.  Same op sequence as jax.nn.softmax
  (max-shift, exp, sum, divide).  max(attn) == 1/Z exactly: the max-shifted
  exponent of the arg-max slot is exp(0) == 1 and division is monotone, so the
  separate reduction over (B,Q,M) is dropped.  The derivative also matches
  (d max(attn) = attn_m*(ds_m* - sum attn ds)) because smax is differentiated.
  """
  scores = sim + logmass[:, None, :] if temp is None else temp * sim + logmass[:, None, :]
  smax = jnp.max(scores, axis=-1, keepdims=True)
  e = jnp.exp(scores - smax)
  z = jnp.sum(e, axis=-1, keepdims=True)
  if RETR_DTYPE != "fp32":
    val = _lowp_einsum("bqm,bmv->bqv", e, vals) / z
  elif NORM_AFTER_AV:
    # (e @ V) / z: divides the (B,Q,V) output instead of the (B,Q,M) weights.
    val = jnp.einsum("bqm,bmv->bqv", e, vals.astype(jnp.float32)) / z
  else:
    val = jnp.einsum("bqm,bmv->bqv", e / z, vals.astype(jnp.float32))
  return val, 1.0 / z


def _softmax_read_mq(simT, logmass, vals):
  """As _softmax_read (temp pre-folded) for slot-major (B,M,Q) similarities."""
  scores = simT + logmass[:, :, None]
  smax = jnp.max(scores, axis=1, keepdims=True)
  e = jnp.exp(scores - smax)
  zs = jnp.sum(e, axis=1, keepdims=True)
  z = jnp.transpose(zs, (0, 2, 1))  # (B,Q,1)
  if RETR_DTYPE != "fp32":
    val = _lowp_einsum("bmq,bmv->bqv", e, vals) / z
  else:
    val = jnp.einsum("bmq,bmv->bqv", e, vals.astype(jnp.float32)) / z
  return val, 1.0 / z


def _pi_af_weights(params, n_af, rank, value_dim):
  """PI_BLOCK action-feature weight (n_af, rank+2): [w_af | pi_mem col | val_read(rn) col]."""
  pi_scale = params.get("pi_in_scale", 1.0)
  pi_w = params["pi_in"]["w"] * (pi_scale[:, None] if getattr(pi_scale, "ndim", 0) == 1 else pi_scale)
  mem_w = params["pi_mem"]["w"]
  w_af = pi_w[3 * rank:]
  o_ro = n_af - (2 * value_dim + 2)  # action_feat ends with [ro, rn, co, cn]
  w_mem_col = jnp.zeros((n_af, 1), jnp.float32).at[o_ro:].set(mem_w[:2 * value_dim + 2])
  vr = params.get("val_read", {"w": jnp.zeros((value_dim, 1), dtype=jnp.float32), "b": jnp.zeros((1,), dtype=jnp.float32)})
  w_vsn_col = jnp.zeros((n_af, 1), jnp.float32).at[o_ro + value_dim:o_ro + 2 * value_dim].set(vr["w"])
  return jnp.concatenate([w_af, w_mem_col, w_vsn_col], axis=-1)


def _bm_to_tb(x, t, a):
  b = x.shape[0]
  return jnp.transpose(x.reshape(b, t, a, -1), (1, 0, 2, 3))


def batch_lookup(x, actions):
  return jnp.take_along_axis(x, actions[..., None, None], axis=-2)[..., 0, :]


def reverse_linear_memory(x, params):
  a = jax.nn.sigmoid(dense(x, params["gate"]))
  b = dense(x, params["write"])

  def step(h_next, inp):
    a_t, b_t = inp
    h = a_t * h_next + b_t
    return h, h

  zero = jnp.zeros_like(b[0])
  _, hs = jax.lax.scan(step, zero, (a, b), reverse=True, unroll=True)
  return hs


def build_features(agent_out, actions, rewards, terminal):
  logits = agent_out["logits"]
  probs = jax.nn.softmax(logits, axis=-1)
  logp = jax.nn.log_softmax(logits, axis=-1)
  z_taken = batch_lookup(agent_out["z"], actions)
  z_mean = jnp.sum(probs[..., None] * agent_out["z"], axis=-2)
  entropy = -jnp.sum(probs * logp, axis=-1)
  logp_taken = jnp.take_along_axis(logp, actions[..., None], axis=-1)[..., 0]
  prob_taken = jnp.take_along_axis(probs, actions[..., None], axis=-1)[..., 0]
  max_prob = jnp.max(probs, axis=-1)
  if TOP2_NOSORT:
    # top_k(probs, 2) without a sort: mask the first arg-max and take the max of
    # the rest.  Identical values incl. ties (duplicate maxima give margin 0).
    first = jnp.argmax(probs, axis=-1)
    second = jnp.max(jnp.where(jnp.arange(probs.shape[-1]) == first[..., None], -jnp.inf, probs), axis=-1)
    margin = max_prob - second
  else:
    top2, _ = jax.lax.top_k(probs, 2)
    margin = top2[..., 0] - top2[..., 1]
  num_actions = logits.shape[-1]
  action_scale = jnp.log(jnp.asarray(num_actions, dtype=jnp.float32)) * jnp.ones_like(entropy)

  return jnp.concatenate([
      sign_log(rewards)[..., None],
      terminal[..., None].astype(jnp.float32),
      entropy[..., None],
      logp_taken[..., None],
      prob_taken[..., None],
      max_prob[..., None],
      margin[..., None],
      action_scale[..., None],
      z_taken,
      z_mean,
  ], axis=-1)


def feature_dim(latent: int) -> int:
  return 8 + 2 * latent


def inner_lr_multiplier(params):
  return jnp.exp(jnp.clip(params.get("lr_scale", jnp.zeros((), dtype=jnp.float32)), -3.0, 3.0))


def apply_rule(params, memory, agent_out, actions, rewards, terminal):
  if not isinstance(memory, dict):
    memory = {"vec": memory, "assoc": None, "mass": None}
  vec_memory = memory["vec"]
  clock = memory.get("clock", jnp.zeros((vec_memory.shape[0],), dtype=jnp.float32))
  clock = clock.astype(jnp.float32)
  clk1 = jnp.log1p(clock) / jnp.log1p(jnp.asarray(100.0, dtype=jnp.float32))
  features = build_features(agent_out, actions, rewards, terminal)
  x = jax.nn.relu(dense(features, params["in"]))
  h = reverse_linear_memory(x, params)
  if vec_memory.ndim == 1:
    modulation = jnp.tanh(dense(vec_memory, params["mem_mod"]))
    h = h * (1.0 + modulation[None, None, :])
  else:
    # Independent environment lanes need independent credit/value adaptation
    # state.  A single shared memory would average unrelated MDPs together.
    modulation = jnp.tanh(dense(vec_memory, params["mem_mod"]))
    h = h * (1.0 + modulation[None, :, :])
  r = jnp.tanh(dense(h, params["mix_u"])) * jax.nn.sigmoid(dense(h, params["mix_v"]))

  logits = agent_out["logits"]
  probs = jax.nn.softmax(logits, axis=-1)
  centered = logits - jnp.mean(logits, axis=-1, keepdims=True)
  scaled = centered / (jnp.std(centered, axis=-1, keepdims=True) + 1e-5)
  taken = jax.nn.one_hot(actions, logits.shape[-1], dtype=jnp.float32)
  rb = jnp.repeat(r[..., None, :], logits.shape[-1], axis=-2)

  key_source = agent_out.get("key", agent_out["z"])
  z_taken = batch_lookup(agent_out["z"], actions)
  key_taken = batch_lookup(key_source, actions)
  key_scale = params.get("key_in_scale", 1.0)
  key_w = params["key_in"]["w"] * (key_scale[:, None] if getattr(key_scale, "ndim", 0) == 1 else key_scale)
  query_raw = jnp.tanh(jnp.einsum("...i,io->...o", key_source, key_w) + params["key_in"]["b"])
  query_raw = query_raw / (jnp.linalg.norm(query_raw, axis=-1, keepdims=True) + 1e-3)
  if WRITE_KEY_GATHER:
    # The write key is the taken action's (uncentered) query row: gather it
    # instead of a second key_in GEMM + tanh + norm on the gathered key.
    raw_write_key = batch_lookup(query_raw, actions)
  else:
    write_key = jnp.tanh(jnp.einsum("...i,io->...o", key_taken, key_w) + params["key_in"]["b"])
    raw_write_key = write_key / (jnp.linalg.norm(write_key, axis=-1, keepdims=True) + 1e-3)
  write_key = raw_write_key
  # EMA-centered keys: subtract a per-instance running mean of past write keys
  # (kept in the memory state) from both write and query keys, then renormalize.
  # Random projections of inputs with a dominant shared component concentrate
  # (measured pairwise cos 0.71-0.92 in pixel-like geometry vs 0.22 healthy);
  # the shared component is constant per environment instance, so subtracting
  # its running estimate re-spreads the discriminating directions.  Unlike
  # batch-statistics centering this is exact per instance, works at batch 1,
  # and adds no cross-lane coupling.
  _query_c = None
  if KEY_EMA and "key_mean" in memory and WRITE_KEY_GATHER and WK_FROM_QUERY:
    # The centered, renormalized write key is the taken action's row of the
    # centered, renormalized query (same elementwise ops on the same row): center
    # the (T,B,A,K) queries once and gather, instead of re-centering the gathered row.
    kmq = memory["key_mean"].astype(query_raw.dtype)  # (B,K)
    query_c = query_raw - kmq[None, :, None, :]
    _query_c = query_c / (jnp.linalg.norm(query_c, axis=-1, keepdims=True) + 1e-3)
    write_key = batch_lookup(_query_c, actions)
  elif KEY_EMA and "key_mean" in memory:
    km = memory["key_mean"].astype(write_key.dtype)  # (B,K)
    write_key_c = write_key - km[None, :, :]
    write_key = write_key_c / (jnp.linalg.norm(write_key_c, axis=-1, keepdims=True) + 1e-3)
  decay = jax.nn.sigmoid(params["assoc_decay"])

  slot_key = memory["slot_key"]
  slot_val = memory["slot_val"]
  slot_mass = memory["slot_mass"]
  # Episodic novelty: 1 - max cosine similarity of each write key to live memory
  # content.  Used as an intrinsic-reward bonus in value formation (params["nov_gain"]),
  # giving the rule an exploration prior shaped entirely by discovery.  Cost is one
  # einsum already cheap relative to per-action retrieval.
  _nov_gain = params.get("nov_gain", 0.0) if isinstance(params, dict) else 0.0
  _nw_gain = params.get("novwrite_gain", 0.0) if isinstance(params, dict) else 0.0
  _wsim_raw = None
  _need_nov = (isinstance(_nov_gain, jnp.ndarray) or _nov_gain != 0.0
               or isinstance(_nw_gain, jnp.ndarray) or _nw_gain != 0.0)
  # Novelty from the shared similarity buffer: the write key is the taken query row
  # (WK_FROM_QUERY), so its similarities are rows of the pre-write (B,Q,M) QK GEMM
  # (scaled by temp).  Computed after that GEMM (see below).
  _defer_nov = (_need_nov and NOV_FROM_SIM and _query_c is not None and SHARED_QK and SIM_COLSCATTER
                and not TOPK and ITER_READS == 1 and not ACCUM_WRITE
                and ((slot_key.dtype not in (jnp.float16, jnp.bfloat16)
                      and slot_val.dtype not in (jnp.float16, jnp.bfloat16)) or _fused_mode(True)[0])
                and write_key.shape[0] <= slot_key.shape[1])
  if _defer_nov:
    novelty = None
  elif _need_nov:
    _wsim_raw = jnp.einsum("tbk,bmk->tbm", write_key.astype(jnp.float32), slot_key.astype(jnp.float32))
    _live_slots = (slot_mass.astype(jnp.float32) > 1e-6)[None, :, :]
    _wsim_n = jnp.where(_live_slots, _wsim_raw, -1.0)
    novelty = 1.0 - jnp.max(_wsim_n, axis=-1)  # (T,B)
  else:
    novelty = jnp.zeros_like(rewards)

  batch = write_key.shape[1]
  steps = write_key.shape[0]
  slots = slot_key.shape[1]
  key_dim = slot_key.shape[-1]
  value_dim = slot_val.shape[-1]
  rank = r.shape[-1]
  latent = z_taken.shape[-1]

  query = query_raw
  if _query_c is not None:
    query = _query_c
  elif KEY_EMA and "key_mean" in memory:
    kmq = memory["key_mean"].astype(query.dtype)  # (B,K)
    query_c = query - kmq[None, :, None, :]
    query = query_c / (jnp.linalg.norm(query_c, axis=-1, keepdims=True) + 1e-3)
  temp = jnp.exp(jnp.clip(params["assoc_temp"], 0.0, 5.0))
  def retrieve(keys, vals, mass):
    if keys.dtype not in (jnp.float16, jnp.bfloat16) and vals.dtype not in (jnp.float16, jnp.bfloat16) and not TOPK:
      return attend_fp32(query, keys, vals, jnp.log(mass.astype(jnp.float32) + 1e-6), temp, allow_auto=True)
    # Low-precision storage also computes the attention GEMMs in low precision
    # with fp32 accumulation: on tensor-core hardware this is the dominant cost
    # of the rule and fp16/bf16 keys are several times cheaper.  fp32 storage is
    # bit-identical to before.
    if keys.dtype in (jnp.float16, jnp.bfloat16):
      kq = keys.dtype
      sim = jnp.einsum("tbak,bmk->tbam", query.astype(kq), keys, preferred_element_type=jnp.float32)
    else:
      sim = jnp.einsum("tbak,bmk->tbam", query, keys.astype(jnp.float32))
    scores = temp * sim + jnp.log(mass.astype(jnp.float32) + 1e-6)[None, :, None, :]
    if TOPK == 1:
      # hard nearest-neighbour retrieval: argmax reduction + single-row gather.
      # attn temp ~39 makes exact softmax near-one-hot; validated in bench.
      idx = jnp.argmax(scores, axis=-1)  # (T,B,A)
      tdim, bdim, adim = idx.shape
      gathered = vals[
          jnp.broadcast_to(jnp.arange(bdim)[None, :, None], (tdim, bdim, adim)),
          idx]  # (T,B,A,V)
      val = gathered.astype(jnp.float32)
      conf = jnp.ones(idx.shape + (1,), dtype=jnp.float32)
    elif TOPK and TOPK < keys.shape[-2]:
      # sparse retrieval: exact top-k scores, softmax within the subset,
      # gather only those value rows.  Mathematically exact whenever the
      # softmax mass outside the top-k is negligible (validated empirically).
      top_scores, top_idx = jax.lax.top_k(scores, TOPK)
      attn = jax.nn.softmax(top_scores, axis=-1)  # (T,B,A,k)
      conf = attn[..., :1]
      bidx = jnp.arange(keys.shape[0])[:, None, None, None, None]
      tdim, bdim, adim, kdim = attn.shape
      gathered = vals[  # (B,M,V) -> (T,B,A,k,V) via broadcasted fancy indexing
          jnp.broadcast_to(jnp.arange(bdim)[None, :, None, None], (tdim, bdim, adim, kdim)),
          top_idx]
      val = jnp.sum(attn[..., None] * gathered.astype(jnp.float32), axis=-2)
    else:
      attn = jax.nn.softmax(scores, axis=-1)
      if vals.dtype in (jnp.float16, jnp.bfloat16):
        val = jnp.einsum("tbam,bmv->tbav", attn.astype(vals.dtype), vals, preferred_element_type=jnp.float32)
      else:
        val = jnp.einsum("tbam,bmv->tbav", attn, vals.astype(jnp.float32))
      conf = jnp.max(attn, axis=-1)[..., None]
    return val, conf

  # Read the pre-rollout memory before writing.  The writer receives both the
  # current key's prior value code and a policy-weighted next-state value code;
  # whether and how to bootstrap from them is learned rather than hard-coded.
  # Shared-QK fast path: the post-write read uses the same queries against a slot
  # table that differs from the pre-write one only in the `steps` circularly
  # written slots, so the (B, T*A, M) similarity GEMM is computed once and only
  # the written columns are recomputed (a (B, T*A, T) GEMM).  Exact up to float
  # rounding.  The mass term is NOT reused (log(decay*m+1e-6) != log(decay)+log(m+1e-6)).
  _fp32 = lambda x: x.dtype not in (jnp.float16, jnp.bfloat16)
  shared_qk = (SHARED_QK and not TOPK and ITER_READS == 1 and not ACCUM_WRITE
               and ((_fp32(slot_key) and _fp32(slot_val)) or _fused_mode(True)[0]) and steps <= slots)
  n_af_static = 3 + agent_out["z"].shape[-1] + key_source.shape[-1] + 2 * value_dim + 2
  proj_read = (PROJ_READ and shared_qk and SIM_COLSCATTER and PI_BLOCK and "slot_proj" in memory
               and params["pi_in"]["w"].shape[0] == 3 * rank + n_af_static
               and params["pi_mem"]["w"].shape[0] == 2 * value_dim + 6
               and memory["slot_proj"].shape[-1] == rank + 2)
  if PROJ_READ and "slot_proj" in memory and memory["slot_proj"].shape[-1] != rank + 2:
    # The caller allocated the projection cache (initial_memory proj_dim=...) but with the wrong
    # width: PROJ_READ would silently fall back to the plain read.  Static shapes: trace-time error.
    raise ValueError(f"initial_memory(proj_dim={memory['slot_proj'].shape[-1]}) must equal rule rank + 2 "
                     f"= {rank + 2} for ND_PROJ_READ")
  _fz = _fused_mode(True) if shared_qk else (False, None, False, False)
  _dual = _fz[0] and _fz[3] and not proj_read and SIM_COLSCATTER
  _dstate = None
  if shared_qk:
    n_act = query.shape[2]
    qb = jnp.transpose(query, (1, 0, 2, 3)).reshape(batch, steps * n_act, key_dim)
    # temp folded into the (B,Q,K) query instead of scaling the (B,Q,M) scores.
    qtemp = None if (TEMP_IN_QUERY or SIM_SCATTER or SIM_COLSCATTER) else temp
    if qtemp is None:
      qb = qb * temp
    if SIM_COLSCATTER and _fz[0]:
      # fused read: no (B,Q,M) similarity buffer; novelty takes the taken-query rows
      # through a (B,T,K)x(B,M,K) GEMM instead of rows of that buffer.
      sim_old = None
      if _dual:
        from nanodisco.fused_retrieval import fused_dual_read
        # post-write masses of the unwritten slots and the slots about to be written:
        # the same expressions as the write path below.
        _dm = (decay * slot_mass.astype(jnp.float32)).astype(slot_mass.dtype)
        if SLOT_DTYPE != "fp32":
          _dm = _store_round(_dm)
        _pos = (memory["ptr"][:, None] + jnp.arange(steps, dtype=jnp.int32)[None, :]) % slots
        _written = jnp.zeros((batch, slots), bool).at[jnp.arange(batch, dtype=jnp.int32)[:, None], _pos].set(True)
        _live = slot_mass.astype(jnp.float32) > 1e-6  # (B,M)
        _dres = fused_dual_read(qb, slot_key, slot_val, jnp.log(slot_mass.astype(jnp.float32) + 1e-6),
                                jnp.log(_dm.astype(jnp.float32) + 1e-6), _written,
                                live=_live if _defer_nov else None, half=_fz[1], interpret=_fz[2])
        _ro, _co, _dstate = _dres[:3]
      else:
        (_ro,), _co = _fused_read(qb, slot_key, jnp.log(slot_mass.astype(jnp.float32) + 1e-6), (slot_val,), _fz[1], _fz[2])
      if _defer_nov and _dual:
        # novelty from the kernel's per-query max over live slots: max(x/temp) ==
        # max(x)/temp (monotone, correctly rounded); dead slots contribute -1.
        q_taken = jnp.transpose(jnp.arange(steps, dtype=jnp.int32)[:, None] * n_act + actions, (1, 0))  # (B,T)
        mx_t = jnp.take_along_axis(_dres[3], q_taken, axis=1) / temp  # (B,T)
        any_dead = jnp.logical_not(jnp.all(_live, axis=-1))[:, None]
        mx_t = jnp.where(any_dead, jnp.maximum(mx_t, -1.0), mx_t)
        novelty = jnp.transpose(1.0 - mx_t, (1, 0))  # (T,B)
        _ro, novelty = jax.lax.optimization_barrier((_ro, novelty))
      elif _defer_nov:
        q_taken = jnp.transpose(jnp.arange(steps, dtype=jnp.int32)[:, None] * n_act + actions, (1, 0))  # (B,T)
        qt = jnp.take_along_axis(qb, q_taken[:, :, None], axis=1)  # (B,T,K)
        if RETR_DTYPE != "fp32":
          wsim = _lowp_einsum("btk,bmk->btm", qt, slot_key) / temp
        else:
          wsim = jnp.einsum("btk,bmk->btm", qt, slot_key.astype(jnp.float32)) / temp  # (B,T,M)
        live = (slot_mass.astype(jnp.float32) > 1e-6)[:, None, :]
        novelty = jnp.transpose(1.0 - jnp.max(jnp.where(live, wsim, -1.0), axis=-1), (1, 0))  # (T,B)
        _ro, novelty = jax.lax.optimization_barrier((_ro, novelty))
    elif SIM_COLSCATTER:
      if RETR_DTYPE != "fp32":
        sim_old = _lowp_einsum("bqk,bmk->bqm", qb, slot_key)  # (B,Q,M)
      else:
        sim_old = jnp.einsum("bqk,bmk->bqm", qb, slot_key.astype(jnp.float32))  # (B,Q,M)
      _ro, _co = _softmax_read(sim_old, None, jnp.log(slot_mass.astype(jnp.float32) + 1e-6), slot_val)
      if _defer_nov:
        q_taken = jnp.transpose(jnp.arange(steps, dtype=jnp.int32)[:, None] * n_act + actions, (1, 0))  # (B,T)
        wsim = jnp.take_along_axis(sim_old, q_taken[:, :, None], axis=1) / temp  # (B,T,M)
        live = (slot_mass.astype(jnp.float32) > 1e-6)[:, None, :]
        novelty = jnp.transpose(1.0 - jnp.max(jnp.where(live, wsim, -1.0), axis=-1), (1, 0))  # (T,B)
        _ro, novelty = jax.lax.optimization_barrier((_ro, novelty))
    elif SIM_SCATTER and RETR_DTYPE != "fp32":
      sim_old = _lowp_einsum("bmk,bqk->bmq", slot_key, qb)  # (B,M,Q)
      _ro, _co = _softmax_read_mq(sim_old, jnp.log(slot_mass.astype(jnp.float32) + 1e-6), slot_val)
    elif SIM_SCATTER:
      sim_old = jnp.einsum("bmk,bqk->bmq", slot_key.astype(jnp.float32), qb)  # (B,M,Q)
      _ro, _co = _softmax_read_mq(sim_old, jnp.log(slot_mass.astype(jnp.float32) + 1e-6), slot_val)
    elif RETR_DTYPE != "fp32":
      sim_old = _lowp_einsum("bqk,bmk->bqm", qb, slot_key)
      _ro, _co = _softmax_read(sim_old, qtemp, jnp.log(slot_mass.astype(jnp.float32) + 1e-6), slot_val)
    else:
      sim_old = jnp.einsum("bqk,bmk->bqm", qb, slot_key.astype(jnp.float32))
      _ro, _co = _softmax_read(sim_old, qtemp, jnp.log(slot_mass.astype(jnp.float32) + 1e-6), slot_val)
    retrieved_old, conf_old = _bm_to_tb(_ro, steps, n_act), _bm_to_tb(_co, steps, n_act)
  else:
    retrieved_old, conf_old = retrieve(slot_key, slot_val, slot_mass)
  if ITER_READS > 1 and "qrefine" in params:
    base_query = query
    for _round in range(ITER_READS - 1):
      # per-action refinement: query knows what was retrieved for that action
      ref_in = jnp.concatenate([query, retrieved_old, conf_old], axis=-1)
      delta = jnp.tanh(dense(ref_in, params["qrefine"]))
      query = base_query + delta
      query = query / (jnp.linalg.norm(query, axis=-1, keepdims=True) + 1e-3)
      retrieved_old, conf_old = retrieve(slot_key, slot_val, slot_mass)
  current_prior = batch_lookup(retrieved_old, actions)
  val_score = dense(retrieved_old, params.get("val_read", {"w": jnp.zeros((value_dim, 1), dtype=jnp.float32), "b": jnp.zeros((1,), dtype=jnp.float32)}))[..., 0]
  current_scalar = batch_lookup(val_score[..., None], actions)[..., 0]
  conf_scalar = batch_lookup(conf_old, actions)[..., 0]
  mean_scalar = jnp.mean(val_score, axis=-1)
  policy_scalar = jnp.sum(probs * val_score, axis=-1)
  max_scalar = jnp.max(val_score, axis=-1)
  next_probs = jnp.concatenate([probs[1:], jnp.zeros_like(probs[:1])], axis=0)
  next_values = jnp.concatenate([retrieved_old[1:], jnp.zeros_like(retrieved_old[:1])], axis=0)
  next_scalar = jnp.concatenate([val_score[1:], jnp.zeros_like(val_score[:1])], axis=0)
  next_prior = jnp.sum(next_probs[..., None] * next_values, axis=-2)
  next_actions_scalar = jnp.concatenate([actions[1:], jnp.zeros_like(actions[:1])], axis=0)
  next_realized_scalar = jnp.take_along_axis(next_scalar, next_actions_scalar[..., None], axis=-1)[..., 0]
  next_policy_scalar = jnp.sum(next_probs * next_scalar, axis=-1)
  next_max_scalar = jnp.max(next_scalar, axis=-1)
  live = (1.0 - terminal.astype(jnp.float32))[..., None]
  next_prior = next_prior * live
  next_policy_scalar = next_policy_scalar * live[..., 0]
  next_max_scalar = next_max_scalar * live[..., 0]

  state_key = agent_out.get("state_key", agent_out["z"][:, :, 0, :])
  next_state_key = jnp.concatenate([state_key[1:], jnp.zeros_like(state_key[:1])], axis=0)
  next_state_key = next_state_key * live
  value_inputs = [r, z_taken, (rewards + (params.get("nov_gain", 0.0) if isinstance(params, dict) else 0.0) * novelty)[..., None], next_state_key, current_prior, next_prior]
  width = params["val_in"]["w"].shape[0]
  if width >= rank + latent + state_key.shape[-1] + 1 + 4 * value_dim:
    next_actions = jnp.concatenate([actions[1:], jnp.zeros_like(actions[:1])], axis=0)
    realized_next = batch_lookup(next_values, next_actions) * live
    max_next = jnp.max(next_values, axis=-2) * live
    value_inputs.extend([realized_next, max_next])
  if width >= rank + latent + state_key.shape[-1] + 1 + 7 * value_dim:
    mean_current = jnp.mean(retrieved_old, axis=-2)
    policy_current = jnp.sum(probs[..., None] * retrieved_old, axis=-2)
    max_current = jnp.max(retrieved_old, axis=-2)
    value_inputs.extend([mean_current, policy_current, max_current])
  if width >= rank + latent + state_key.shape[-1] + 9 + 7 * value_dim:
    scalar_stats = jnp.stack([
        current_scalar, mean_scalar, policy_scalar, max_scalar,
        next_policy_scalar, next_max_scalar, conf_scalar, next_realized_scalar * live[..., 0]], axis=-1)
    value_inputs.append(scalar_stats)
  write_val = jnp.tanh(dense(jnp.concatenate(value_inputs, axis=-1), params["val_in"]))

  pos = (memory["ptr"][:, None] + jnp.arange(steps, dtype=jnp.int32)[None, :]) % slots  # (B,T) circular
  flat_batch = jnp.arange(batch, dtype=jnp.int32)[:, None]  # (B,1)

  # write gate mass (shared by both write modes)
  if "write_gate" in params:
    gate_inputs = jnp.concatenate([
        conf_scalar[..., None], current_scalar[..., None], rewards[..., None],
        terminal.astype(jnp.float32)[..., None], r,
    ], axis=-1)
    write_mass = jax.nn.sigmoid(dense(gate_inputs, params["write_gate"]))[..., 0]  # (T,B)
  else:
    write_mass = jnp.ones((steps, batch), dtype=jnp.float32)
  # Novelty-gated writes: scale write mass down for states whose keys are already
  # represented in memory.  At policy saturation the same states recur with high
  # key-similarity, so re-teaching is attenuated — directly suppressing the
  # target-overshoot inversion amplifier — while novel experience still writes
  # full-strength.  params["novwrite_gain"] in [0,1] interpolates (0 = off).
  if isinstance(_nw_gain, jnp.ndarray) or _nw_gain != 0.0:
    write_mass = write_mass * ((1.0 - _nw_gain) + _nw_gain * novelty)

  wk = jnp.transpose(write_key, (1, 0, 2)).reshape((-1, key_dim)).astype(slot_key.dtype)
  wv = jnp.transpose(write_val, (1, 0, 2)).reshape((-1, value_dim)).astype(slot_val.dtype)
  wm = jnp.transpose(write_mass, (1, 0)).reshape(-1).astype(slot_mass.dtype)
  decayed_mass = (decay * slot_mass.astype(jnp.float32)).astype(slot_mass.dtype)
  if SLOT_DTYPE != "fp32":
    wk, wv, wm, decayed_mass = (_store_round(wk), _store_round(wv), _store_round(wm),
                                _store_round(decayed_mass))

  if ACCUM_WRITE and "accum_theta" in params:
    # content addressing: match each write key against current slots (cheap:
    # one (T,B,K)x(B,M,K) contraction, small next to the per-action retrieval).
    wsim = _wsim_raw if _wsim_raw is not None else jnp.einsum("tbk,bmk->tbm", write_key.astype(jnp.float32), slot_key.astype(jnp.float32))
    best = jnp.argmax(wsim, axis=-1)  # (T,B)
    best_sim = jnp.max(wsim, axis=-1)  # (T,B)
    theta = params["accum_theta"]
    alpha = jax.nn.sigmoid(params["accum_rate"])
    use_content = (best_sim > theta).astype(jnp.float32)  # (T,B)
    circ = jnp.transpose(pos, (1, 0))  # (T,B)
    tgt = jnp.where(best_sim > theta, best, circ).astype(jnp.int32)  # (T,B)
    bidx2 = jnp.broadcast_to(jnp.arange(batch)[None, :], (steps, batch))
    old_v = slot_val[bidx2, tgt]  # (T,B,V)
    old_m = decayed_mass[bidx2, tgt].astype(jnp.float32)  # (T,B)
    alpha_tb = (use_content * alpha + (1.0 - use_content) * 1.0)[..., None]  # overwrite when circular
    merged_v = (1.0 - alpha_tb) * old_v.astype(jnp.float32) + alpha_tb * write_val.astype(jnp.float32)
    merged_m = jnp.where(use_content > 0, old_m + write_mass, write_mass)
    merged_m = jnp.minimum(merged_m, 50.0)  # cap mass growth; decay provides the rest
    flat_pos = (flat_batch * slots + jnp.transpose(tgt, (1, 0))).reshape(-1)
    wv = jnp.transpose(merged_v, (1, 0, 2)).reshape((-1, value_dim)).astype(slot_val.dtype)
    wm = jnp.transpose(merged_m, (1, 0)).reshape(-1).astype(slot_mass.dtype)
  else:
    flat_pos = (flat_batch * slots + pos).reshape(-1)

  if shared_qk and ORDER_KEY_SCATTER:
    # Data-order the key scatter after the pre-write similarity GEMM so XLA can
    # update the slot-key table in place instead of copying all B*M*K floats.
    if sim_old is None:
      slot_key, _ro = jax.lax.optimization_barrier((slot_key, _ro))
    else:
      slot_key, sim_old = jax.lax.optimization_barrier((slot_key, sim_old))
  new_slot_key = slot_key.reshape((-1, key_dim)).at[flat_pos].set(wk).reshape(slot_key.shape)
  new_slot_val = slot_val.reshape((-1, value_dim)).at[flat_pos].set(wv).reshape(slot_val.shape)
  new_slot_mass = decayed_mass.reshape(-1).at[flat_pos].set(wm).reshape(slot_mass.shape)
  new_ptr = (memory["ptr"] + steps + 1) % slots
  if shared_qk:
    # slot m was written at rollout step (m - ptr) mod M iff that is < steps
    # (positions are distinct because steps <= slots).
    wk_b = jnp.transpose(write_key, (1, 0, 2)).astype(slot_key.dtype).astype(jnp.float32)
    if SLOT_DTYPE != "fp32":
      wk_b = _store_round(wk_b)
  if shared_qk and SIM_COLSCATTER and _dstate is not None:
    from nanodisco.fused_retrieval import merge_written
    if RETR_DTYPE != "fp32":
      sim_wq = _lowp_einsum("bqk,btk->bqt", qb, wk_b)
    else:
      sim_wq = jnp.einsum("bqk,btk->bqt", qb, wk_b)  # (B,Q,T)
    _wlm = jnp.log(wm.astype(jnp.float32) + 1e-6).reshape(batch, steps)
    _wvb = wv.astype(jnp.float32).reshape(batch, steps, value_dim)
    _rn, _cn = merge_written(_dstate, sim_wq, _wlm, _wvb, _fz[1])
    retrieved_new, conf_new = _bm_to_tb(_rn, steps, n_act), _bm_to_tb(_cn, steps, n_act)
  elif shared_qk and SIM_COLSCATTER and _fz[0]:
    _lm_new = jnp.log(new_slot_mass.astype(jnp.float32) + 1e-6)
    if proj_read:
      w_rn = _pi_af_weights(params, n_af_static, rank, value_dim)[n_af_static - (2 * value_dim + 2) + value_dim:n_af_static - 2]
      wp = jnp.einsum("nv,vo->no", wv.astype(jnp.float32), w_rn)
      new_slot_proj = memory["slot_proj"].reshape((-1, w_rn.shape[-1])).at[flat_pos].set(wp).reshape(memory["slot_proj"].shape)
      (_pn,), _cn = _fused_read(qb, new_slot_key, _lm_new, (new_slot_proj,), _fz[1], _fz[2])
      proj_new = _bm_to_tb(_pn, steps, n_act)  # (T,B,A,R+2)
      # retrieved_new only reaches the output dict here (dead in the rule): its own call
      (_rn,), _ = _fused_read(qb, new_slot_key, _lm_new, (new_slot_val,), _fz[1], _fz[2])
    else:
      (_rn,), _cn = _fused_read(qb, new_slot_key, _lm_new, (new_slot_val,), _fz[1], _fz[2])
    retrieved_new, conf_new = _bm_to_tb(_rn, steps, n_act), _bm_to_tb(_cn, steps, n_act)
  elif shared_qk and SIM_COLSCATTER:
    # (B,Q,M) layout: softmax reductions run over the contiguous slot axis; the
    # written slot columns are patched in place by a column scatter.
    if RETR_DTYPE != "fp32":
      sim_w = _lowp_einsum("btk,bqk->btq", wk_b, qb)
    else:
      sim_w = jnp.einsum("btk,bqk->btq", wk_b, qb)  # (B,T,Q): advanced indices first
    sim_old, _ro = jax.lax.optimization_barrier((sim_old, _ro))
    sim_new = sim_old.at[flat_batch, :, pos].set(sim_w)
    _lm_new = jnp.log(new_slot_mass.astype(jnp.float32) + 1e-6)
    _rn, _cn = _softmax_read(sim_new, None, _lm_new, new_slot_val)
    retrieved_new, conf_new = _bm_to_tb(_rn, steps, n_act), _bm_to_tb(_cn, steps, n_act)
    if proj_read:
      # retrieved_new only feeds the action-feature GEMM linearly, so read the cached
      # (B,M,R+2) projection slot_val @ W_rn instead of the 64-wide values:
      # ((e@V)/z)@W == (e@(V@W))/z up to summation order.  The cache is kept in the
      # memory carry and only the written rows are updated.
      w_rn = _pi_af_weights(params, n_af_static, rank, value_dim)[n_af_static - (2 * value_dim + 2) + value_dim:n_af_static - 2]
      wp = jnp.einsum("nv,vo->no", wv.astype(jnp.float32), w_rn)
      new_slot_proj = memory["slot_proj"].reshape((-1, w_rn.shape[-1])).at[flat_pos].set(wp).reshape(memory["slot_proj"].shape)
      _pn, _ = _softmax_read(sim_new, None, _lm_new, new_slot_proj)
      proj_new = _bm_to_tb(_pn, steps, n_act)  # (T,B,A,R+2)
  elif shared_qk and SIM_SCATTER:
    # Patch the written rows of the (dead after the first read) similarity buffer
    # in place: B*T rows of T*A floats instead of a full (B,M,Q) select pass.
    if RETR_DTYPE != "fp32":
      sim_wT = _lowp_einsum("btk,bqk->btq", wk_b, qb)
    else:
      sim_wT = jnp.einsum("btk,bqk->btq", wk_b, qb)  # (B,T,Q)
    sim_old, _ro = jax.lax.optimization_barrier((sim_old, _ro))
    sim_new = sim_old.reshape(batch * slots, -1).at[flat_pos].set(sim_wT.reshape(batch * steps, -1)).reshape(sim_old.shape)
    _rn, _cn = _softmax_read_mq(sim_new, jnp.log(new_slot_mass.astype(jnp.float32) + 1e-6), new_slot_val)
    retrieved_new, conf_new = _bm_to_tb(_rn, steps, n_act), _bm_to_tb(_cn, steps, n_act)
  elif shared_qk:
    if RETR_DTYPE != "fp32":
      sim_w = _lowp_einsum("bqk,btk->bqt", qb, wk_b)
    else:
      sim_w = jnp.einsum("bqk,btk->bqt", qb, wk_b)  # (B, T*A, T)
    off = (jnp.arange(slots, dtype=jnp.int32)[None, :] - memory["ptr"][:, None]) % slots  # (B,M)
    is_w = off < steps
    idx = jnp.broadcast_to(jnp.minimum(off, steps - 1)[:, None, :], sim_old.shape)
    sim_new = jnp.where(is_w[:, None, :], jnp.take_along_axis(sim_w, idx, axis=-1), sim_old)
    _rn, _cn = _softmax_read(sim_new, qtemp, jnp.log(new_slot_mass.astype(jnp.float32) + 1e-6), new_slot_val)
    retrieved_new, conf_new = _bm_to_tb(_rn, steps, n_act), _bm_to_tb(_cn, steps, n_act)
  else:
    retrieved_new, conf_new = retrieve(new_slot_key, new_slot_val, new_slot_mass)
  val_score_new = dense(retrieved_new, params.get("val_read", {"w": jnp.zeros((value_dim, 1), dtype=jnp.float32), "b": jnp.zeros((1,), dtype=jnp.float32)}))[..., 0]

  action_feat = jnp.concatenate([
      probs[..., None],
      scaled[..., None],
      taken[..., None],
      agent_out["z"],
      key_source,
      retrieved_old,
      retrieved_new,
      conf_old,
      conf_new,
  ], axis=-1)
  # Preserve the multiplicative credit primitives instead of forcing a shallow
  # ReLU network to synthesize them.  The sign, magnitude, timescale, and use of
  # every term remain learned; this is factorization, not a fixed update rule.
  pi_scale = params.get("pi_in_scale", 1.0)
  pi_w = params["pi_in"]["w"] * (pi_scale[:, None] if getattr(pi_scale, "ndim", 0) == 1 else pi_scale)
  n_af = action_feat.shape[-1]
  mem_w = params["pi_mem"]["w"]
  if (PI_BLOCK and pi_w.shape[0] == 3 * rank + n_af
      and mem_w.shape[0] == 2 * value_dim + 6):
    # Block-decomposed pi_in: the rb / taken*rb / (1-taken)*rb rows only depend on
    # (T,B), so they are one (T,B,rank)x(rank,3*rank) GEMM instead of 3*rank of
    # the (T,B,A,301) contraction; taken is one-hot so the credit blocks reduce
    # to a select.  pi_mem's retrieved/conf rows and val_read on retrieved_new
    # ride along as two extra output columns of the action-feature GEMM, removing
    # the (T,B,A,134) concat and two N=1 GEMMs.  Exact up to summation order.
    w_rb, w_t, w_nt, w_af = (pi_w[:rank], pi_w[rank:2 * rank], pi_w[2 * rank:3 * rank], pi_w[3 * rank:])
    vr = params.get("val_read", {"w": jnp.zeros((value_dim, 1), dtype=jnp.float32), "b": jnp.zeros((1,), dtype=jnp.float32)})
    w_af_big = _pi_af_weights(params, n_af, rank, value_dim)
    hr = jnp.einsum("...i,io->...o", r, jnp.concatenate([w_rb, w_t, w_nt], axis=-1))  # (T,B,3R)
    h_rb, h_t, h_nt = hr[..., :rank], hr[..., rank:2 * rank], hr[..., 2 * rank:]
    if proj_read:
      o_rn = n_af - (value_dim + 2)
      af_small = jnp.concatenate([action_feat[..., :o_rn], action_feat[..., o_rn + value_dim:]], axis=-1)
      w_small = jnp.concatenate([w_af_big[:o_rn], w_af_big[o_rn + value_dim:]], axis=0)
      ha = jnp.einsum("...i,io->...o", af_small, w_small) + proj_new  # (T,B,A,R+2)
    else:
      ha = jnp.einsum("...i,io->...o", action_feat, w_af_big)  # (T,B,A,R+2)
    credit_h = jnp.where(taken[..., None] > 0, (h_rb + h_t)[..., None, :], (h_rb + h_nt)[..., None, :])
    pi_h = jax.nn.relu(credit_h + ha[..., :rank] + params["pi_in"]["b"])
    val_score_new = ha[..., rank + 1] + vr["b"][0]
    mem_lin = ha[..., rank]
    rest = mem_w[2 * value_dim + 2:, 0]
    clk_c = clk1[None, :, None]
    mem_lin = (mem_lin + val_score * rest[0] + val_score_new * rest[1]
               + (conf_old[..., 0] * clk_c) * rest[2] + (conf_new[..., 0] * clk_c) * rest[3])
    mem_score = mem_lin + params["pi_mem"]["b"][0]
  else:
    credit_feat = jnp.concatenate([
        taken[..., None] * rb,
        (1.0 - taken[..., None]) * rb,
    ], axis=-1)
    pi_input = jnp.concatenate([rb, credit_feat, action_feat], axis=-1)
    pi_h = jax.nn.relu(jnp.einsum("...i,io->...o", pi_input, pi_w) + params["pi_in"]["b"])
    mem_input = jnp.concatenate([retrieved_old, retrieved_new, conf_old, conf_new, val_score[..., None], val_score_new[..., None]], axis=-1)
    if params["pi_mem"]["w"].shape[0] in (2 * value_dim + 4, 2 * value_dim + 6):
      clk_conf = clk1[None, :, None, None]
      mem_input = jnp.concatenate([mem_input, conf_old * clk_conf, conf_new * clk_conf], axis=-1)
    mem_score = dense(mem_input, params["pi_mem"])[..., 0]
  pi_raw = dense(pi_h, params["pi_out"])[..., 0] + mem_score
  pi_raw = pi_raw - jnp.mean(pi_raw, axis=-1, keepdims=True)
  # Softmax targets have a meaningful inverse temperature but an uninteresting
  # radial parameterization: small random directions sit on a flat plateau while
  # large directions saturate into piecewise-constant one-hot targets.  Split
  # direction and gain so discovery can rotate the target distribution without
  # first having to amplify or decompress it.
  # artifact-baked architecture flags override envvar defaults (read at trace time)
  _cd_raw = params.get("_contrast_dir", CONTRAST_DIR) if isinstance(params, dict) else CONTRAST_DIR
  _ds_raw = params.get("_dirscale", None) if isinstance(params, dict) else None
  _rms = jnp.sqrt(jnp.mean(jnp.square(pi_raw), axis=-1, keepdims=True))
  if isinstance(_cd_raw, jax.core.Tracer) or isinstance(_ds_raw, jax.core.Tracer):
    _scale = _ds_raw if _ds_raw is not None else float(_os.environ.get("ND_DIRSCALE", "1.0"))
    direction = jnp.where(jnp.asarray(_cd_raw, dtype=jnp.bool_), pi_raw / (_scale + _rms), pi_raw / (_rms + 1e-3))
  elif bool(_cd_raw):
    # contrast-sensitive direction: magnitude scales with true pi_raw contrast, so
    # targets self-attenuate when memory values homogenize (the inversion amplifier
    # removed architecturally rather than learned).  Bounded: large contrast recovers
    # approximately unit direction, so discovery retains its strong-target regime.
    _scale = float(_ds_raw) if _ds_raw is not None else float(_os.environ.get("ND_DIRSCALE", "1.0"))
    direction = pi_raw / (_scale + _rms)
  else:
    direction = pi_raw / (_rms + 1e-3)
  gain_input = r
  gw = params["pi_gain"]["w"].shape[0]
  if gw >= r.shape[-1] + 1:
    gain_input = jnp.concatenate([r, jnp.broadcast_to(clk1[None, :, None], r.shape[:-1] + (1,))], axis=-1)
  if gw >= r.shape[-1] + 5:
    # Contrast/saturation statistics for confidence-attenuated target magnitudes.
    # Mechanism (hole-5): pi_raw is mean-centered across actions, so target
    # direction always carries full contrast even when the true action-value
    # differences have vanished at policy saturation — small retrieval noise is
    # amplified into full-strength wrong directions.  Giving the gain direct
    # access to value contrast and retrieval confidence lets discovery learn to
    # attenuate targets exactly when the evidence saturates.  New weight rows
    # are zero-filled at introduction, so behaviour is unchanged until trained.
    std_val_new = jnp.std(val_score_new, axis=-1)
    mean_conf = jnp.mean(conf_new, axis=-2)[..., 0] if conf_new.ndim == 4 else jnp.mean(conf_new, axis=-1)[..., 0]
    sat = (max_scalar - mean_scalar)
    clk_b = jnp.broadcast_to(clk1[None, :, None], r.shape[:-1] + (1,))
    stats = jnp.stack([std_val_new, mean_conf, sat, conf_scalar], axis=-1)
    gain_input = jnp.concatenate([r, clk_b, stats], axis=-1)
  gain = jax.nn.softplus(dense(gain_input, params["pi_gain"]))[..., 0]
  pi = gain[..., None] * direction

  y = dense(r, params["y"])
  z = dense(r, params["z"])
  y = y - jnp.mean(y, axis=-1, keepdims=True)
  z = z - jnp.mean(z, axis=-1, keepdims=True)
  out = {"pi": pi, "y": y, "z": z, "readout": r, "features": features,
         "retrieved_old": retrieved_old, "retrieved_new": retrieved_new,
         "conf_old": conf_old, "conf_new": conf_new, "val_score": val_score, "val_score_new": val_score_new,
         "write_val": write_val, "write_key": write_key}

  if vec_memory.ndim == 1:
    mem_in = jnp.mean(x, axis=(0, 1))
  else:
    mem_in = jnp.mean(x, axis=0)
  new_vec = jnp.tanh(dense(mem_in, params["mem_in"]) + dense(vec_memory, params["mem_rec"]))
  if KEY_EMA and "key_mean" in memory:
    # rollout-time mean of this rollout's (uncentered) write keys per instance,
    # EMA-smoothed: adapts to the environment's shared observation structure
    # within the first few rollouts and drifts slowly thereafter.
    rollout_mean = jnp.mean(raw_write_key, axis=0)  # (B,K) mean over rollout time
    new_key_mean = 0.9 * memory["key_mean"].astype(jnp.float32) + 0.1 * rollout_mean.astype(jnp.float32)
  else:
    new_key_mean = memory.get("key_mean", jnp.zeros((write_key.shape[1], write_key.shape[-1]), dtype=jnp.float32))
  new_memory = {"vec": new_vec, "slot_key": new_slot_key, "slot_val": new_slot_val,
                "slot_mass": new_slot_mass, "ptr": new_ptr, "clock": clock + 1.0,
                "key_mean": new_key_mean}
  if "slot_proj" in memory:
    new_memory["slot_proj"] = new_slot_proj if proj_read else memory["slot_proj"]
  if CE_PLAN and "ce_cent" in memory:
    ce_q, ce_mem = _ce_plan(params, memory, agent_out, actions, rewards, terminal)
    ce_alpha = params.get("ce_alpha", CE_ALPHA) if isinstance(params, dict) else CE_ALPHA
    out = dict(out) | {"pi": out["pi"] + ce_alpha * ce_q, "ce_q": ce_q}
    new_memory = dict(new_memory) | ce_mem
  return out, new_memory


def agent_loss(agent_out, actions, rewards, meta_out,
               pi_cost=1.0, y_cost=1.0, z_cost=1.0, backprop: bool = False):
  logits = agent_out["logits"]
  y = agent_out["y"]
  z_taken = batch_lookup(agent_out["z"], actions)
  if backprop:
    pi_target, y_target, z_target = meta_out["pi"], meta_out["y"], meta_out["z"]
  else:
    pi_target = jax.lax.stop_gradient(meta_out["pi"])
    y_target = jax.lax.stop_gradient(meta_out["y"])
    z_target = jax.lax.stop_gradient(meta_out["z"])
  pi_loss = categorical_kl(pi_target, logits)
  y_loss = categorical_kl(y_target, y)
  z_loss = categorical_kl(z_target, z_taken)
  total = pi_cost * pi_loss + y_cost * y_loss + z_cost * z_loss
  loss = jnp.mean(total)
  probs = jax.nn.softmax(logits, axis=-1)
  entropy = -jnp.sum(probs * jax.nn.log_softmax(logits, axis=-1), axis=-1)
  return loss, {
      "loss": loss,
      "pi_loss": jnp.mean(pi_loss),
      "y_loss": jnp.mean(y_loss),
      "z_loss": jnp.mean(z_loss),
      "entropy": jnp.mean(entropy),
  }
