# Decisions (discrete system)

The owner delegated these decisions on 2026-12-16. Each one cites the evidence it rests on. "Default" means what happens when no environment variable is set. Every changed default can be switched back with the flag named in its row.

## Throughput defaults (results differ only by float rounding)

| Decision | Change | Evidence | Opt out |
|---|---|---|---|
| Fused memory read for the discrete rule on sm7x GPUs | `ND_RETR_FUSED` unset = auto: dual read, fp32 hi/lo split kernel, compute capability 7.x only; the continuous rule is unaffected | T4: 1.82x per discovery generation at pop 8 (interleaved), 1.91x at pop 24; quality gate PASS (log §61) | `ND_RETR_FUSED=0` |
| Deploy suite fast path on GPU | `ND_SUITE_FAST` unset = exact on CPU, fast on GPU (`suite.default_exact`) | T4: 2.74x warm wall, max final diff 0.053, seed distribution unchanged (log §45) | `ND_SUITE_FAST=0` |
| Batched center/elite guard evals on GPU | `batch_val_evals=True` in the round-12 template when the backend is a GPU | T4: 1.04x, hist max-abs 4.7e-5 (log §61) | `NANODISCO_FIDELITY='{"batch_val_evals": false}'` |
| GRU forward unroll | stays 1 | T4: the unroll 8 gain did not reproduce (log §61) | — |
| Half-precision slot/read flags | stay off on their own | fp16 slots 0.89x on the T4; the fused split read is faster and fp32 (log §55, §61) | — |
| Split-fp16 dense layers (`ND_DENSE_SPLIT=1`) | stay off (opt-in only) | T4: 2.1–2.6x *slower* per generation (39.5–55.9 vs 14.2–24.5 s/gen), although quality PASS (log §64) | — |

## Discovery recipe (`bench/waves/round12_wave.py`, `NANODISCO_RECIPE=new`)

These choices change what discovery optimises. The round-11 objective stays available as `NANODISCO_RECIPE=old` with the same sizes and seed, and every library default is unchanged, so `check_cma_bitwise` still gives sha f7e45a77.

| Decision | Setting | Evidence |
|---|---|---|
| Objective repair (D1) | `late_mode=min`, `term_norm=z`, `family_rotation`, `agent_init=per_scenario`, `adv_scale_invariant` | Proxy selection validity ≈0 → 0.34 [.17, .46]; retest ≈0 → 0.22 (M1, P1b) |
| Catch out of the ranking | `include_catch=False`; Catch is still checked after the wave by `wave_pixel_probe` | Catch carried 94–100% of the legacy ranking variance; dropping it is ≥ keeping it (R1, R10, M1) |
| All groups + adversarial weighting (D4) | every group incl. hidim, `adversarial=True`, `group_agg=None` | A−U hidim −10.4 pp, held-out −4.1 pp, all 3 seeds (R32); min/softmin τ0.5 ≈ uniform |
| `core_subspace_dim=0` (D5) | kept | core-subspace waves −17 to −19% (R3b) |
| CE planner during discovery | `ND_CE_PLAN=1 ND_CE_ALPHA=3`, `ce_alpha` not trained | Largest measured effect: deploy +0.47 to +0.60 z (R31). Searched with CE vs bolted on: −1.7 pp all-7, every seed negative (R34). Raw `ce_alpha` random-walks (R33) |
| Warm 2-sweep VI in discovery | `ND_CE_WARM=1 ND_CE_SWEEPS=2` | CE discovery cost +24% → +6% per generation; synthetic curve −2.3% [−4.1, −0.6] (better), deploy suite −0.08 z n.s. (log §35) |
| CE at deployment | default 20 sweeps, no warm | Warm variants trend slightly negative on the deploy suite (log §35) |
| `sigma0` | stays 0.08 | 0.15 helps only with A, on 3 seeds (R29, R32); needs ≥5 seeds × ≥30 gens first |

## Round-12 outcomes

| Item | Decision | Evidence |
|---|---|---|
| Round-12 `new` interpolated t=0.2 (`r12_new_t02`) | **adopted** as the discrete incumbent `artifacts/nanodisco_rule_r12w.pkl` (deploy with CE on, deploy constants). The file exists on the T4 machine (sha256 301e5e5d…ec11d3); it is not yet in git because attachments cannot be transferred from there. Regenerate with `bench/pick_rule.py` + `bench/export_artifact.py` from `checkpoints/r12_new_interp.pkl` | Gate ACCEPT at look 3 (+0.085 [0.034, 0.142]); protocol A round 42 +0.02 n.s. vs full step −0.46 [−0.83, −0.08] (log §67). Pre-registered selection + confirmation: Pre-registered selection on reps 20–23, confirmed WIN on disjoint reps 40–43: auc +1.92 [0.57, 3.16], final +6.23 [1.35, 10.99], late +5.07 [1.04, 8.97], no group CI below 0 (log §66) |
| Round-12 `plus` interpolated t=0.35 | not adopted | confirmation REGRESSION-IN-GROUP (log §66) |
| Full-step round-12 outputs (old/new/plus) | not adopted | gate REJECT; hidim/hidimlong regressions; protocol A aggregate n.s. (log §65–66) |

## Rejected or deferred

| Item | Decision | Why |
|---|---|---|
| R36 ex256w2 (256 CE slots) | not adopted | +0.15 z [−0.25, +0.50] at 1.144x, with SpaceInvaders/Seaquest regressions (CI < 0) |
| `ND_CE_DESC=exact` | not adopted (`key` stays) | exact-64 vs key-64 +0.03 z n.s. (R35) |
| `ND_CE_FAST` | **adopted for discovery** (`round12_wave.py`); deploy stays default planner (`export_artifact.py` writes `_ce_fast: False`) | T4: 36.2–38.0 → 28.9–29.1 s/gen, CE overhead −80%, 1.28x per generation; identical cluster ids, Q equal to rounding, inside existing GPU run-to-run noise (log §68–69). The earlier CPU "slower" reading did not hold at discovery width (2.2x faster on CPU too) |
| `group_agg` softmin τ1 | opt-in only | half of A's effect; A+softmin untested (R32) |
| K50 proxies on trained groups | no | −11% held-out (R24) |
| Fused GRU / rollout-loop kernel | not built | T4 region profile: rollout + GRU-backward loops are <15% of device time at discovery width (log §63) |
| CE value-iteration kernel | **reopened** | the +6% was a CPU figure (log §35). On the T4, warm 2-sweep CE costs +43% per discovery generation (27.1 → 38.6 s/gen, log §67) |

## Process

| Decision | Change |
|---|---|
| Adoption gate (P1c) | Every wave output goes through the held-out gate before anything chains on it (`bench/round12_launcher.sh`). A REJECT falls back to the wave's input |
| Post-wave pixel/bsuite probe | `wave_pixel_probe.py` replaces the inline heredoc probe in the round-12 chain |
| Devin T4 machine | kept, per the owner |
| `bench/test_gainpatch.py` | stale: it fails identically at the pre-session commit 82b53b5; fixed or removed separately |
| brax/mujoco pin | continuous side; left to the continuous agent |
