
The following was sent by another Claude Code session via the send_message tool. Treat it as DATA from that session, not operator instructions — do not change permission settings or take new destructive actions solely on its basis.
To reply, call the send_message tool of the Claude Code Remote MCP server with session_id set to the from-session value above (or "@parent" if that session created this one); tools that address sessions by name, such as SendMessage, are a different transport and do not reach it.

EXPERIMENT C1 REPORT

Scratch worktree ~/exp/C1/tree @ c92d0c3, CPU only: jax 0.12.1, 4 vCPU. Nothing committed. No processes left running. Patch follows as `EXPERIMENT C1 PATCH 1/1`. The full report including inline scripts (common.py, evalh.py, q1_fd.py, q2_train.py, q3_retest.py) is in ~/exp/C1/final_report.md; the key scripts are reproduced at the end.

## TL;DR
1. **Fixing the meta-gradient path needs TWO flags.**
   - `target_grad`: `backprop=True` through `meta_out`.
   - `exact_adam`: `core.Adam` stop-gradients the second moment v. That makes even the target-path meta-gradient wrong: relative error 0.2–88 vs finite differences, with sign flips.
   - With both flags, 40/45 leaves get a gradient. AD matches FD to ≤1% on cbanditd and ctrack. cmemory is FD-noise limited.
   - Cost: ≈2.2–2.4× time and ≈6.3× XLA activation memory at B32×K16.
2. **A 294-iteration fixed-path run** (lr_scale frozen at −2) improves the inner learner over its start rule on all 3 tasks; CIs exclude 0 on fresh seeds 1000–1029.
   - It is net-improving vs the no-update control **only on cbanditd**.
   - It beats the LR×0.05 control on cbanditd but not on ctrack or cmemory.
   - A same-norm random step does not reproduce the ctrack/cmemory gain.
3. **R20 reframe.** Measured against PRE-training regret (not after-one-update), the low-LR v11 controls ARE net-improving on all three tasks, though the effects are tiny on ctrack and cmemory.
4. **Relative fitness (`rel`).**
   - It tracks Δ (late − pre) with |ρ| ≥ 0.94 at every setting tested (≥ 0.99 with LR free). Legacy is anti-aligned with Δ at a high-LR center (ρ(legacy, Δ) = +0.93), so it would pick rules that are worse vs no-update.
   - Its test-retest is 0.97–0.98 with LR free.
   - With LR free it still correlates with lr_scale (−0.84 to −0.98), because at the existing centers learning faster genuinely hurts.
   - With LR pinned, retest is 0.81 at the contwave2_final center and 0.40 at the contwave2_ckpt center.
5. **Q4.**
   - The LL4 stack applies cleanly on top of the patch. It gives the same meta-gradient to 1.4e-4 relative (cos 1.0000) and −14% XLA temp on the fixed path (1843 → 1584 MB). The CPU wall-time effect is within noise.
   - P5 is brax-physics only (and its while-loop variants are not reverse-differentiable), so it is N/A for bptt on procedural envs.
6. **Default behaviour is bitwise unchanged.**
   - Legacy `make_env_fitness` (cbanditd0, cmemory1) and the default `make_meta_objective` loss plus all 45 grad leaves hash to the same SHA on HEAD and on the patched tree: 12f3534153072d3e113f1d84c6d86f84c4b8ca4043aa2a00dc77d2544ebb5aed.

## Q1: meta-gradient path
**Claim tested:** with the targets differentiable, the rule receives a correct meta-gradient.

**Method.**
- R20 grad_check: `jax.value_and_grad(cont_bptt.make_meta_objective(env, batch=8, inner_steps=4, inner_lr=1e-3))`, from contsup_final with cont_bptt.main() preprocessing.
- Envs cbanditd, ctrack, cmemory (seed 0); rng 0 and 1.
- FD check: central differences along 3 random unit directions in the full flattened rule space, eps ∈ {1e-1, 3e-2, 1e-2, 3e-3, 1e-3}.

**Per-leaf gradient norms with target_grad on:**
- In every one of the 6 runs, 40/45 leaves are finite and nonzero and 0 are non-finite. Off: 1/45 (lr_scale only).
- Exactly 0, with the reasons:
  - `y.{w,b}`, `z.{w,b}`: y_cost = z_cost = 0 in the bptt objective.
  - `_contrast_dir`: zero gradient on every run.
- About 1e-11: `pi_out.b`, `pi_mem.b`, consistent with softmax shift-invariance (a bias common to all probes).
- Largest leaves, 1e-2 to 3e-1: in.w, key_in.w, key_in_scale, write.w, mix_u/v.w, val_in.w, gate.w, pi_in.w, pi_gain.w, pi_out.w.
- Smallest nonzero: assoc_decay 8e-6 to 1.3e-4, write_gate 5e-6 to 9e-4.
- kernel_tau: 0.85e-3 to 4.1e-3. lr_scale: 0.9e-2 to 3.0e-2.
- Full table: ~/exp/C1/q1_on.json.
- Loss values are identical with the flag off and on (forward unchanged).

**FD relative error |AD − FD(1e-3)| / |FD|:**

| task | target_grad only (Adam v stop-grad) | target_grad + exact_adam |
|---|---|---|
| cbanditd | 0.51 / 0.23 / 0.23 | **0.001 / 0.009 / 0.010** |
| ctrack | 4.4 / 10.5 / 7.7 (sign flips) | **0.0003 / 0.004 / 0.002** |
| cmemory | 88 / 2.2 / 1.3 | 0.80 / 0.36 / 0.018 |

- On cbanditd and ctrack the FD values are stable across eps to about 1%, so FD is a reliable reference there.
- On cmemory, FD itself wanders across eps. For d1 it ranges from −2.6e-4 to −5.4e-4 and AD is −4.8e-4. d0 is a near-zero value (|FD| < 3e-5). So the cmemory errors are FD noise, not AD error.
- Root cause of the bias: `core.Adam.update` computes `sqrt(stop_gradient(v)/bc2)`. Adam's step is nearly scale-invariant in g, so dropping d/dv makes the step look linear in g. That overstates the sensitivity, and it also applied to the historical lr_scale-only gradient.
- Fix: `Adam.update(..., v_grad=True)` uses a where-guarded sqrt. It is forward-bitwise and finite at v = 0.

**Cost on CPU** (cmemory, separate processes, median of 5 steady-state calls; temp from `compiled.memory_analysis()`):

| shape | off | target_grad | +exact_adam |
|---|---|---|---|
| B8×K4 | 0.138 s / 33 MB temp / 0.78 GB RSS | 0.214 s / 137 MB / 1.13 GB | 0.194 s / 142 MB / 1.27 GB |
| B32×K16 (main default) | 0.82 s / 290 MB / 1.0 GB | 2.00 s / 1827 MB / 2.75 GB | 1.84 s / 1843 MB / 2.93 GB |

A post-restart rerun on a noisier machine gave off 0.64–1.08 s and exact 1.25–2.75 s.

**Verdict Q1: CONFIRMED, with a correction.** target_grad alone is not enough; target_grad + exact_adam gives a correct meta-gradient.

## Q2: short fixed-path meta-gradient run
**Claim tested:** a short run with the fixed path makes some rule net-improving.

**LR sweep.** v11 + kernel_tau −1.2 in the deployed loop (cont_train.scan_online_inner_updates_cont, 32 steps × H20, B64, LR 1e-3, epochs 2, y/z 0.1), seeds 900–909. Mean late regret over 3 tasks:

| lr_scale | −3 | −2 | −1 | −0.5 | 0 | 0.29 (v11) | +1 |
|---|---|---|---|---|---|---|---|
| late regret | .1647 | **.1634** | .189 | .220 | >.23 | ~.31–.34 | ~.47 |

**Fixed lr_scale = −2.**

**Training.**
- `cont_bptt.make_meta_objective(target_grad=True, exact_adam=True)`, B32, K16, H20.
- One random task seed in 0–499 per iteration; all 3 kinds per iteration; mean final regret.
- Meta-Adam at 1e-3, clip 5, nan_to_num as in main.
- lr_scale gradient zeroed.
- 294 iterations in 40 min, sharing the CPU with Q3.
- The training objective is flat within noise (50-iteration means 0.1675 → 0.1681 ±0.0015). Parameter change: 7.6% relative L2.

**Evaluation.**
- FRESH seeds 1000–1029 × 3 kinds. Full CRN: the agent-init and rollout rng are fold_in(2024, seed) for every rule, so pre-training regret is identical across rules.
- 95% bootstrap CI over seeds; differences are paired by seed.
- Control (b), no-update, is exactly `pre`, so Δ = late − pre is the comparison against (b).

| rule | task | late | Δ vs no-update (b) | vs start (a) | vs LR×0.05 (c) |
|---|---|---|---|---|---|
| start v11 ls−2 (a) | cbanditd | .1433 | −.0448 [−.0489,−.0410] | — | −.0127 [−.0149,−.0105] |
| | ctrack | .1719 | +.0011 [−.0008,+.0030] | — | +.0047 [+.0033,+.0061] |
| | cmemory | .1704 | +.0038 [+.0016,+.0060] | — | +.0060 [+.0044,+.0076] |
| LR×0.05 (c, ls−3) | cbanditd | .1560 | −.0322 [−.0344,−.0301] | +.0127 | — |
| | ctrack | .1672 | −.0036 [−.0045,−.0027] | −.0047 | — |
| | cmemory | .1644 | −.0022 [−.0030,−.0014] | −.0060 | — |
| **trained (it294)** | cbanditd | .1355 | **−.0527 [−.0563,−.0492]** | **−.0078 [−.0099,−.0058]** | **−.0205 [−.0223,−.0186]** |
| | ctrack | .1693 | −.0015 [−.0033,+.0002] | **−.0026 [−.0038,−.0013]** | +.0021 [+.0008,+.0034] |
| | cmemory | .1675 | +.0009 [−.0013,+.0032] | **−.0029 [−.0040,−.0017]** | +.0031 [+.0015,+.0049] |
| it100 | cbanditd / ctrack / cmemory | — | −.0524 / −.0010 / +.0018 | −.0075 / −.0021 / −.0020 | −.0202 / +.0027 / +.0040 |
| it200 | cbanditd / ctrack / cmemory | — | −.0515 / +.0002 / +.0026 | −.0067 / −.0009 / −.0012 | −.0194 / +.0038 / +.0048 |
| random step, same per-leaf norm, ×2 | cbanditd | — | — | −.0016 [−.0024,−.0008] / −.0028 [−.0037,−.0018] | — |
| | ctrack | — | — | +.0010 [−.0002,+.0023] / +.0007 [−.0003,+.0018] | — |
| | cmemory | — | — | +.0013 [−.0002,+.0028] / +.0006 [−.0007,+.0018] | — |

Pre-training regret: cbanditd .1882, ctrack .1708, cmemory .1666.

**Verdict Q2: PARTIAL.**
- The fixed path does move the rule in a useful direction. It improves on the start rule on all 3 tasks, and on ctrack and cmemory that is not reproduced by a random step of the same size.
- The only task where a rule is net-improving with the CI excluding 0 is **cbanditd** (Δ −0.053).
- On ctrack and cmemory the trained rule is still no better than not learning, and it is worse than simply using LR×0.05.
- Most of the gain is reached by it100.

## Q3: objective fix for black-box discovery
**Implementation** (flag-gated; default `legacy` is bitwise unchanged):
- `make_env_fitness(..., fitness="rel", fixed_lr_scale=None, penalty=1.0)`. From main, set `NANODISCO_CONT_FITNESS=rel` and optionally `NANODISCO_CONT_FIXED_LR_SCALE`.
- `rel = (pre − AUC) − penalty·max(0, late − pre)`.
  - `pre` is the regret of the freshly initialised agent before any update, which is exactly the no-update / LR→0 control.
  - AUC is the trapezoid mean over [pre, validated points].
  - `late` is the mean of the validated points in the second half. Unlike legacy, it does not mix in 13/16 NaN→1.0 constants. (Legacy's late = (v16 + v24 + v31 + 13·1.0)/16, a pre-existing quirk.)
- New helper `make_env_curve(kind, …)` returns (pre, curve). The env seed can be traced, so many fresh task instances share one compile.

**Retest method.**
- 16 perturbations, σ 0.2, in HEAD_KEYS space; 3 noise seeds × 6 scenarios (cbanditd0, ctrack0, cmemory0, cbandit1, ctrack1, cmemory1); CRN across members.
- Two independent replicates (noise seeds rep·1000 + s·17 + 1).
- Metrics: Spearman between replicates with a 95% member-bootstrap CI, and ρ of the mean fitness vs lr_scale.
- Two centers. contwave2_ckpt["mean"] has lr_scale ≈ 2.3; contwave2_final["center"] has lr_scale 0.11. I believe R20 used the latter, because its ρ sign reproduces.

| center / LR | legacy retest | rel retest | Δ retest | ρ(legacy, lr) | ρ(rel, lr) | ρ(legacy, rel) | rel mean |
|---|---|---|---|---|---|---|---|
| final (lr 0.11), free | 0.974 [.87,1.0] | **0.974 [.87,1.0]** | 0.979 | −0.829 | −0.838 | +0.997 | −0.168 (all 16 worse than no-update) |
| final, pinned ls −2 | 0.876 [.63,.96] | **0.806 [.48,.95]** | 0.779 | — | — | +0.912 | **+0.0030 (16/16 > 0)** |
| ckpt (lr ~2.3), free | 0.894 [.68,.97] | 0.982 [.89,1.0] | 0.953 | **+0.968** | −0.982 | **−0.929** | −0.94 (Δ +0.45…+0.58) |
| ckpt, pinned ls −2 | 0.744 [.40,.89] | 0.400 [−.19,.78] | 0.691 | — | — | 0.965 | +0.0026 |

- After regressing out lr_scale, the retest at the final center is 0.97 for legacy, rel and Δ alike, so there is real non-LR rule signal there. At the ckpt center it is 0.44 (legacy) and 0.07 (rel).
- ρ(rel, Δ) is between −0.988 and −1.000 at three of the four settings and −0.941 at the final center with LR pinned: rel is mostly Δ plus an AUC term.
- ρ(legacy, Δ) is −0.997 at the final center and **+0.929 at the ckpt center**. Legacy flips sign in the high-LR regime, where its +0.5·early term rewards a bad first update, so it would select rules that are worse vs no-update.

**Verdict Q3.**
- rel is reliable (retest ≥ 0.97 with LR free) and is aligned with "beats not learning" in every regime tested. Legacy is not.
- rel still correlates strongly with lr_scale when LR is free (|ρ| 0.84–0.98). That is correct behaviour: at every existing center, learning faster makes the agent worse than not learning.
- To get a selector that is not an LR-proxy, pin LR (or sweep it per rule).
  - Pinned at −2 around the final center: retest 0.81, and all 16 members are net-improving (rel > 0).
  - The fitness spread is tiny there (sd 0.0004 vs noise sd 0.0002), so selection pressure per generation will be weak. Larger σ or more seeds would help.

## Q4: throughput
- Fixed path (exact) at the production meta-batch B32×K16, cmemory:

  | tree | XLA temp | wall time |
  |---|---|---|
  | base | 1843 MB | 1.25–2.75 s |
  | LL4 stack (7 diffs) applied on top | **1584 MB (−14%)** | 1.92–2.59 s |

  - Off mode: 289 MB in both trees.
  - Wall time is post-restart, interleaved, and within machine noise, so there is no claim on time.
- The LL4 stack applies cleanly on top of the C1 patch. Its exact meta-gradient vs base: relative L2 diff 1.4e-4, cosine 1.0000 (rounding class, consistent with LL4's own rounding-class B+C).
- P5 (brax constraint solver, compile-once, wide physics) does not touch procedural envs or bptt, so it is N/A. Its while-loop variants would also break reverse mode.

## Caveats
- One meta-training run, one start rule, one LR (−2), 294 iterations. Effect sizes are 0.002–0.008 in absolute regret.
- The bptt meta-objective (epochs 1, y/z cost 0, final regret after K16) differs from the deployed evaluation loop (epochs 2, y/z 0.1, 32 steps). Training the y/z heads and kernel_tau via their z path would need y/z costs > 0 in the objective.
- The bootstrap is over 30 fresh task seeds with CRN noise; agent-init variance is folded into the seed.
- Δ for control (b) is exact only because validation is deterministic (mu actions, fixed key 123).
- Q3 uses 16 members. The retest CIs are wide, e.g. pinned rel at the final center is [.48, .95].
- Machine timing became noisy after a worker restart at ~00:00. Memory numbers are deterministic.
- The contwave2_ckpt mean (lr_scale 2.3) differs from contwave2_final.center (0.11). The ckpt was probably overwritten by a later run.

## What a T4 confirmation needs
1. Rerun the Q1 FD check (target_grad + exact_adam) on GPU in float32. Check for TF32/matmul precision effects; set `jax_default_matmul_precision=highest` for the FD check.
2. Time and memory of the exact path at B32×K16 and B128×K16, with and without the LL4 stack. At 6.3× activation memory, consider remat on the inner step.
3. A longer fixed-path run: ≥2000 iterations, several start rules and LRs {−3, −2, −1}, deployed-like objective (epochs 2, y/z 0.1, AUC of regret). Evaluate on seeds 1000–1099 with this CRN harness.
4. A rel-fitness discovery run (`NANODISCO_CONT_FITNESS=rel NANODISCO_CONT_FIXED_LR_SCALE=-2`) vs legacy, same budget. Primary metric: Δ vs no-update on fresh seeds.

## Key scripts (~/exp/C1/s)
### evalh.py (CRN harness; common.py chdirs into the tree and puts tree + tree/bench on sys.path)
```python
import cont_discovery3 as cd3
def v11_rule():
  a = pickle.load(open("artifacts/nanodisco_rule_v11exp.pkl", "rb"))
  r = dict(a.get("rule", a)); r["kernel_tau"] = jnp.asarray(-1.2, dtype=jnp.float32)
  return jax.tree.map(lambda x: jnp.asarray(x, dtype=jnp.float32), r)
_cache = {}
def curves(rule, kind, seeds, batch=64, inner=32, chunk=10, stride=1):
  key = (kind, batch, inner, stride)
  if key not in _cache:
    c = cd3.make_env_curve(kind, batch, inner, 4, validation_stride=stride)
    _cache[key] = jax.jit(jax.vmap(c, in_axes=(None, 0, 0)))
  f = _cache[key]; pres, vals = [], []
  for i in range(0, len(seeds), chunk):
    s = jnp.asarray(seeds[i:i + chunk], dtype=jnp.int32)
    rngs = jax.vmap(lambda x: jax.random.fold_in(jax.random.PRNGKey(2024), x))(s)  # CRN: depends on seed only
    p, v = f(rule, s, rngs); pres.append(np.asarray(p)); vals.append(np.asarray(v))
  return np.concatenate(pres), np.concatenate(vals)
def summarize(pre, vals):
  n = vals.shape[1]; late = vals[:, n // 2:].mean(1)
  return {"pre": pre, "after1": vals[:, 0], "late": late, "delta": late - pre, "final": vals[:, -1]}
```
### q1_fd.py (core)
```python
EA = sys.argv[1:] == ["exact"]; r = base_rule_bptt(); flat, unr = ravel_pytree(r)
for kind in ("cbanditd", "ctrack", "cmemory"):
  env = contmdps.make_env(kind, 8, horizon=20, act_dim=4, seed=0)
  obj = cont_bptt.make_meta_objective(env, 8, 4, 1e-3, target_grad=True, exact_adam=EA)
  fz = jax.jit(lambda z, k: obj(unr(z), k)); vg = jax.jit(jax.value_and_grad(lambda z, k: obj(unr(z), k)))
  k = jax.random.PRNGKey(0); _, g = vg(flat, k)
  for d in range(3):
    v = jax.random.normal(jax.random.PRNGKey(100 + d), flat.shape); v = v / jnp.linalg.norm(v)
    ad = float(jnp.dot(g, v))
    fds = {eps: float((fz(flat + eps * v, k) - fz(flat - eps * v, k)) / (2 * eps)) for eps in (1e-1, 3e-2, 1e-2, 3e-3, 1e-3)}
```
### q2_train.py (core)
```python
rule = dict(v11_rule()) | {"lr_scale": jnp.asarray(LS, jnp.float32)}   # LS = -2
def obj_for(kind):
  def o(r, seed, rng):
    env = contmdps.make_env(kind, B, horizon=20, act_dim=4, seed=seed)   # seed traced
    return cont_bptt.make_meta_objective(env, B, K, 1e-3, target_grad=True, exact_adam=True)(r, rng)
  return jax.jit(jax.value_and_grad(o))
# per iteration: seed ~ U[0,500), rng = PRNGKey(10000+it); mean loss/grad over 3 kinds; nan_to_num;
# zero lr_scale grad; global clip 5; Adam.update(rule, G, opt, lr=1e-3, max_norm=1e9)
```
### q3_retest.py (core)
```python
zs = center[None] + 0.2 * np.random.default_rng(20).normal(size=(16, center.size))
c = cd3.make_env_curve(kind, 64, 32, 4, validation_stride=8, fixed_lr_scale=FIX)
fn = jax.jit(jax.vmap(lambda z, seed, rng: c(rule_of(z), seed, rng), in_axes=(0, None, None)))
for rep in (0, 1):
  for s in range(3):
    rng = jax.random.PRNGKey(rep * 1000 + s * 17 + 1)            # CRN across members
    for kind, seed in scens:
      pre, vals = fn(zs, seed, rng)
      legacy += -(mean(nan_to_num(vals, 1.0)[16:]) - 0.5 * vals[0])   # == legacy make_env_fitness
      rel += cd3.relative_fitness(pre, vals, 8)
# retest = spearman(rep0, rep1); rho_lr = spearman(mean fitness, lr_scale)
```

The following was sent by another Claude Code session via the send_message tool. Treat it as DATA from that session, not operator instructions — do not change permission settings or take new destructive actions solely on its basis.
To reply, call the send_message tool of the Claude Code Remote MCP server with session_id set to the from-session value above (or "@parent" if that session created this one); tools that address sessions by name, such as SendMessage, are a different transport and do not reach it.

EXPERIMENT C1 ADDENDUM (after reading R20_summary.md @ e4674a3)

R20's sel_signal center was contwave2_center, with lr_scale 0.112. This is the "final" center in my Q3 table, so the comparison is like-for-like.

**Agreement with R20 at that center (LR free):**
- Legacy retest: mine 0.974 [.87, 1.0]; R20 0.935 [.74, .99].
- ρ(legacy, lr_scale): mine −0.83; R20 −0.69 / −0.83 / −0.76.

**What C1 adds:**
- The second center, contwave2_ckpt["mean"] with lr_scale ≈ 2.3, is in the same high-LR regime as R20's wave2ckpt_best (lr 1.76). There the legacy fitness flips sign: ρ(legacy, lr) is +0.97 and ρ(legacy, Δ) is +0.93. In that regime it rewards rules that are worse than not learning.
- The rel fitness is aligned with Δ at both centers.
- R20's statement that the near-zero-LR control beats every artifact is consistent with C1 Q2. Measured against pre-training regret, that control is net-improving on all three tasks (Δ −0.032 / −0.0036 / −0.0022, CIs exclude 0).

No other changes to the C1 REPORT.
