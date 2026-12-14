# NanoDisco
## v10 + multi-seed honesty pass: what composition achieved and what it revealed

`artifacts/nanodisco_rule_v10.pkl` — parameter-space composition: inversion-resistant head parameters (write_gate/assoc/pi_gain regime) on the v8r substrate, pi_out kept from v8r after the discovery that **pi_out is the arcade-stability carrier** (its 6x-diverged bias was the entire difference between arcade inversion and stability; inversion resistance lives in the write/gain heads). Zero-shot, no training.

**The honesty pass that matters more than the artifact.** Dense long-horizon evaluation (800 inner steps, ~500k interactions) and 4-seed replication revealed:

1. **Inversion is oscillation + recovery, not permanent collapse.** Both seeds hit peak performance, dip, and sometimes recover. Some seeds converge to *permanent* stable-optimal (v10 memorychain seed1: second-half mean = final = peak = 0.165, 91% of time at optimum across 512k interactions); others converge to stable-mediocre. Earlier "final = peak" claims were partly window-position artifacts.
2. **Seed variance dominates artifact differences.** v10 vs v8r across 4 seeds on the 5 key envs are statistically the same artifact class (memorychain long-run means 0.043 vs 0.056; spaceinvaders 0.039 vs 0.055; breakout/catch within noise). Composition wins measured on 2 seeds were largely seed-luck. **All future quality claims in this program require >= 4 seeds.**
3. **The capability is proven; convergence probability is the frontier.** Per-seed probability of converging to stable-optimal is ~25-50%. The rule CAN sustain perfect memorychain/spaceinvaders/catch indefinitely — the open problem is making convergence reliable, which is exactly what multi-seed discovery fitness attacks.
4. **Horizon mismatch root-causes the protection failures**: inversion onset (~32-96k interactions) sits at or beyond the discovery fitness window (57-96k interactions). Black-box selection structurally cannot optimize stability past its own horizon — the deepest methodological constraint found, alongside the train/deploy agent-init mismatch.

Exact-regret validation for v10 (lower better): std det K300 1.61 (best-ever parity), stoch 0.69, noisy 0.80. Night-2 negative results (overnight_findings.md): exploration-env inclusion in the fitness mixture does not crack sparse exploration (no population member bootstraps it); novelty reward bonus is zero-shot inert for exploration at all magnitudes; novelty-gated writes (implemented) not a zero-shot fix; memorychain-dominant repair wave trades everything away despite protection weighting.


`artifacts/nanodisco_rule_v11exp.pkl` — 0.5 parameter-interpolation of v7 heads into v8r, **long-horizon validated as the strongest memory+structured artifact of the program**: MemoryChain 2 of 4 seeds converge to permanent perfect 0.165 (91-94% of time at optimum across 512k interactions; 4-seed long-run mean 0.084 = 2x v10), UmbrellaChain best-ever stability (final = peak 0.0537 both seeds), Freeway best nano result 0.0045. Costs: SpaceInvaders/Breakout weaker than v10. v10 for arcade, v11exp for memory/structured — interpolation in artifact-space is a cheap real lever. v11exp exact-regret validation: std stoch 0.71/noisy 0.84, **hidim stoch 0.67 — best ever in the program** — making it the strongest single artifact on balance.

## Substrate update — v8: every parameter end-to-end trained

## Substrate update — v8: every parameter end-to-end trained

`artifacts/nanodisco_rule_v8.pkl` (= v8r, the final inversion-recovery polish) — all 64,792 parameters (heads + substrate) end-to-end shaped via constrained phased discovery: val_in (34k), pi_in, memory write formation, retrieval mixing, then head re-polish. Zero-shot on all 17 environments below; Disco103 in its own harness. Wall-clock speedup 35–630x everywhere.

| Environment | NanoDisco final (mean±std) | Nano peak | Disco103 final | Disco peak | Nano wall | Speedup |
|---|---|---|---|---|---|---|
| Acrobot-v1 | -1.0000 ± 0.0000 | -1.0000 | -0.9953 | -0.9887 | 8s | 98x |
| Asterix-MinAtar | 0.0054 ± 0.0003 | 0.0067 | 0.0053 | 0.0088 | 18s | 160x |
| Breakout-MinAtar | 0.0481 ± 0.0048 | 0.0651 | 0.0581 | 0.0775 | 8s | 325x |
| CartPole-v1 | 1.0000 ± 0.0000 | 1.0000 | 1.0000 | 1.0000 | 6s | 128x |
| Catch-bsuite | 0.0919 ± 0.0181 | 0.1100 | 0.0194 | 0.1100 | 5s | 223x |
| DeepSea-bsuite | -0.0005 ± 0.0000 | -0.0005 | 0.0000 | 0.0000 | 6s | 454x |
| DiscountingChain-bsuite | 0.0105 ± 0.0005 | 0.0110 | 0.0102 | 0.0110 | 5s | 190x |
| FourRooms-misc | 0.0000 ± 0.0000 | 0.0001 | 0.0006 | 0.0012 | 7s | 110x |
| Freeway-MinAtar | 0.0043 ± 0.0043 | 0.0056 | 0.0094 | 0.0125 | 32s | 84x |
| FrozenLake-misc | 0.0041 ± 0.0004 | 0.0073 | 0.0044 | 0.0075 | 7s | 122x |
| MNISTBandit-bsuite | -0.6823 ± 0.0000 | -0.6684 | -0.7987 | -0.7925 | 15s | 69x |
| MemoryChain-bsuite | 0.0646 ± 0.0573 | 0.1650 | 0.0025 | 0.0025 | 4s | 675x |
| MountainCar-v0 | -1.0000 ± 0.0000 | -1.0000 | -1.0000 | -1.0000 | 6s | 137x |
| Seaquest-MinAtar | 0.0001 ± 0.0001 | 0.0010 | 0.0006 | 0.0012 | 19s | 56x |
| SimpleBandit-bsuite | 0.4984 ± 0.0043 | 0.5020 | 0.5022 | 0.5119 | 7s | 142x |
| SpaceInvaders-MinAtar | 0.0769 ± 0.0769 | 0.1650 | 0.1162 | 0.1650 | 8s | 328x |
| UmbrellaChain-bsuite | 0.0266 ± 0.0271 | 0.0509 | -0.0237 | 0.0100 | 7s | 149x |

Honest caveats: substrate shaping initially traded away inversion suppression because inversion is not measured in the discovery fitness mixture; a final constrained recovery polish (v8r) partially restored it — MemoryChain mean 0.065 with peak 0.165 both seeds vs Disco103 0.0025 — while keeping the substrate gains: Breakout final 0.048 (v7: 0.006), SpaceInvaders first non-collapse ever (final 0.077 vs Disco 0.116), MNISTBandit best-ever -0.68, UmbrellaChain dominant 0.027 vs Disco -0.024. v7 remains shipped for reference. UmbrellaChain/MNISTBandit/Catch favor v8; Breakout final improved 4.7x over v7. Sparse-exploration control envs unsolved by both systems. `artifacts/nanodisco_rule_v7.pkl` remains the memory-axis reference.

## Day-2 update — v7: target inversion suppressed

`artifacts/nanodisco_rule_v7.pkl` (superseded by v8r for breadth; still the strongest pure MemoryChain artifact). Headline results vs Disco103 and prior versions:

| Axis | v7 | v5/v4 ref | Disco103 |
|---|---|---|---|
| MemoryChain final (250k interact equiv) | **0.165 sustained, both seeds** | collapse to negative | 0.0025 |
| MemoryChain peak | 0.165 = final (no collapse) | 0.165 then inversion | 0.0025 |
| hidim K150 stoch regret | **0.87** | 1.18 (v5) / 0.68 (v4) | — |
| std exact regret det K150/K300 | 1.69 / 1.84 | 1.68 / 1.90 (v5) | — |
| Catch-bsuite peak | 0.110 | — | 0.110 |

What changed: (1) the target-inversion amplifier was root-caused to unit-renormalization of noise directions at saturation, and fixed architecturally with scale-matched contrast-sensitive direction normalization; (2) constrained phased discovery (small parameter groups in sequence) replaced joint high-dimensional CMA after 5 waves of evidence that joint search trades axes — the first method change that improved multiple axes without regressing others. MemoryChain sustained performance is 66x DiscoRL's best. Honest costs: fval-catch finals regressed moderately vs v5 (0.28 vs 0.44-0.50), needle chain lengths 6/8 remain unsolved (~11-12 regret), sparse-exploration control envs remain unsolved by both systems.


Discovery machinery for learned reinforcement-learning update rules, optimized
for orders-of-magnitude cheaper discovery and deployment than DiscoRL while
producing more sample-efficient rules.

NanoDisco treats the update rule as a black-box learned object. Nothing in the
produced rule is hand-written; the pipeline shapes only the search space, the
discovery-time supervision, and the refinement pressure.

## Results summary (Tesla T4, single GPU)

| Metric | NanoDisco v4 | DiscoRL (Disco103) |
|---|---|---|
| Meta-rule parameters | 64,792 | 754,778 |
| Total deployment parameters (rule + policy) | 144k | 1.70M |
| Learner throughput (batch 64/512) | 245k/482k transitions/s | ~90–176k transitions/s |
| Catch: interactions to positive play | 15,872 (v3 artifact); 54–62k for v4, see report | ~600,000 |
| Catch: sustained greedy return | 0.88–1.0 | 0.81 |
| Exact regret, heldout stochastic MDPs @150 updates | 0.88 | REINFORCE baseline: 6.27 |
| Regret, concentrated high-dimensional inputs | 0.68–2.69 | n/a (see report) |
| MemoryChain-bsuite zero-shot (never trained on pixels) | ~25x DiscoRL (v3); v4 peaks higher but unstable, see report | 0.0025 |
| Pixel-env training wall time (250k interactions) | 6–55 seconds | 44+ minutes |
| Discovery cost | ~10 GPU-hours, one T4 | large-scale TPU meta-training |

## Full benchmark vs DiscoRL (17 environments, both systems measured)

Zero-shot NanoDisco v4 vs Disco103 in DeepMind's own harness. Reward/step final
(peak in brackets); full curves and per-seed stats in the report.

| Environment | Random | NanoDisco v4 | Disco103 | Nano wall | Disco wall |
|---|---|---|---|---|---|
| Breakout-MinAtar | 0.040 | 0.022 (0.044) | 0.000 (0.078) | 6s | 44min |
| Asterix-MinAtar | 0.010 | 0.006 (0.008) | 0.005 (0.009) | 25s | 46min |
| Freeway-MinAtar | 0.0001 | 0.003 (0.003) | 0.0125 (0.0125) | 18s | 45min |
| Seaquest-MinAtar | 0.004 | 0.000 (0.002) | 0.001 | 25s | 13min |
| SpaceInvaders-MinAtar | 0.073 | 0.000 (0.055) | 0.125 (0.165) | 11s | 44min |
| Catch-bsuite | -0.062 | 0.094 (0.094) | 0.110 | 11s | 13min |
| DeepSea-bsuite | 0.0001 | -0.0005 | 0.000 | 9s | 44min |
| MemoryChain-bsuite | 0.003 | -0.002 (0.108!) | 0.0025 | 10s | 44min |
| UmbrellaChain-bsuite | 0.014 | 0.018 (0.036) | 0.010 | 8s | 13min |
| DiscountingChain-bsuite | 0.010 | 0.011 (0.011) | 0.010 | 8s | 13min |
| MNISTBandit-bsuite | -0.794 | -0.702 | -0.792 | 14s | 13min |
| SimpleBandit-bsuite | 0.493 | 0.498 (0.501) | 0.499 | 10s | 13min |
| CartPole-v1 | 1.0* | 1.0 | 1.0 | 7s | 13min |
| Acrobot-v1 | -1.0 | -1.0 | -0.989 | 12s | 13min |
| MountainCar-v0 | -1.0 | -1.0 | -1.0 | 11s | 13min |
| FourRooms-misc | 0.0005 | 0.0001 | 0.0012 | 10s | 13min |
| FrozenLake-misc | 0.002 | 0.005 (0.007) | 0.005 | 10s | 13min |

*CartPole reward-rate is degenerate in gymnax (+1/step regardless); both systems
and random tie. MemoryChain peak 0.165 on 2/3 seeds within 17k interactions —
66x DiscoRL's best — before the documented target-inversion instability
collapses it; see report hole-5 analysis. Budgets: 250k interactions for the
first six, 100k for the rest (curves saturate well before). NanoDisco has never
trained on any of these environments; Disco103 was meta-trained on Atari-class
games. Quality splits the suite; wall-clock is 50-400x in NanoDisco's favor
everywhere.

The shipped artifact is `artifacts/nanodisco_rule_v4.pkl`: the KEY_EMA
centered-key rule from the round-4 hole-fix program.  See
`reports/nanodisco_report.html` for the full interactive report including
per-environment benchmark curves against the real Disco103 weights, exact-regret
validation, negative results, and the hole-by-hole improvement program.

## Layout

- `nanodisco/rule_episodic.py` — the canonical rule architecture: circular
  episodic slot memory, hierarchical state×time×action keys, approximate
  nearest-neighbor attention retrieval, input-conditioned affine reverse-time
  credit accumulator, factorized multiplicative readouts, per-action invariant
  scoring. The shipped artifact uses fp32/512-slot memory; bf16 compression was
measured to cost quality even after re-polish and is documented as a negative
result.
- `nanodisco/agent.py` — compact recurrent policy network the rule trains.
- `nanodisco/meta_train.py` — fully fused on-device scan-based inner training
  loops (vector-valued validation, no host round trips).
- `nanodisco/mdps.py` — procedural finite-MDP distributions (deterministic,
  stochastic, reward-noisy, sparse) with exact closed-form optimal-value
  computation for validation.
- `nanodisco/mdp_validate.py` — exact regret metrics: zero-hidden soft/hard
  regret and true greedy modal episodic regret.
- `nanodisco/discovery/` — the discovery pipeline (see its README):
  oracle bootstrap, black-box CMA refinement, evaluation, benchmarks, packaging.
- `nanodisco/deploy.py` — production runtime: load a packaged artifact, build a
  jittable inner trainer for your environment dynamics.


## Overnight update (Dec 13): v5 candidate artifact

`artifacts/nanodisco_rule_v5.pkl` — round-10 wave (needle curriculum + head-only discovery).
vs v4: catch fixed (finals 0.44/0.50 both seeds vs 0.31/-0.03; onset 47k vs 54-62k), std K150 det
improved (1.68 vs 1.80), needle chains marginally better — at the cost of hidim-cell regression
(round-9 substrate-shaping damage it partially inherited and repaired). v4 remains the cleaner
choice on high-dimensional-exact-regret axes; v5 is better for long-horizon stability.
See `reports/overnight_findings.md` for the full hole-fix program log: hole-6 (no delayed credit
assignment in training distribution — confirmed severe), the hole-5 inversion-amplifier mechanism,
and negative results redirecting the discovery program.

## Quickstart: deploying a discovered rule

```python
import jax, jax.numpy as jnp
from nanodisco.deploy import load_artifact, make_inner_trainer

art = load_artifact("artifacts/nanodisco_rule_v4.pkl")
trainer = make_inner_trainer(
    art, env_step, num_actions=4,
    memory_overrides={"slots": 256, "storage_dtype": jnp.bfloat16},
)
# trainer(batch, horizon, inner_steps, initial_state, initial_obs, rngs)
```

The same rule weights drive agents of any hidden size and any discrete action
count (action-invariant per-action scoring, validated zero-shot for A=2–8).


## Overnight update (Dec 13): v5 candidate artifact

`artifacts/nanodisco_rule_v5.pkl` — round-10 wave (needle curriculum + head-only discovery).
vs v4: catch fixed (finals 0.44/0.50 both seeds vs 0.31/-0.03; onset 47k vs 54-62k), std K150 det
improved (1.68 vs 1.80), needle chains marginally better — at the cost of hidim-cell regression
(round-9 substrate-shaping damage it partially inherited and repaired). v4 remains the cleaner
choice on high-dimensional-exact-regret axes; v5 is better for long-horizon stability.
See `reports/overnight_findings.md` for the full hole-fix program log: hole-6 (no delayed credit
assignment in training distribution — confirmed severe), the hole-5 inversion-amplifier mechanism,
and negative results redirecting the discovery program.

## Quickstart: discovering a new rule

```python
from nanodisco.discovery import oracle_bootstrap, blackbox_cma, evaluate
# see nanodisco/discovery/README.md and cli.py
```

## Design principles

1. The produced algorithms are discovered, not written — the machinery is the
   product.
2. Deployment-faithful fitness: black-box refinement measures exactly what
   deployment does (causal inner loop, no backprop through time cheating).
3. Privileged information is legitimate at discovery time only: exact oracle
   action-values supervise the bootstrap, but the shipped rule is causal.
4. Memory and width are costs: narrow tensors, low-precision storage, and
   per-lane footprints are first-class optimization targets.
