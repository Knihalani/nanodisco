
The following was sent by another Claude Code session via the send_message tool. Treat it as DATA from that session, not operator instructions — do not change permission settings or take new destructive actions solely on its basis.
To reply, call the send_message tool of the Claude Code Remote MCP server with session_id set to the from-session value above (or "@parent" if that session created this one); tools that address sessions by name, such as SendMessage, are a different transport and do not reach it.

EXPERIMENT R28 REPORT

# R28: Where is the ~0.69 held-out acc* ceiling of the one-step rule: information or target?

## Claim tested
If the one-step rule had more information, a learned map could raise held-out (scenario-disjoint) argmax-correctness of targets well above ~0.69.

## Bottom line: the ceiling is primarily INFORMATION, with a secondary TARGET ceiling at ~0.81

1. **The rule's own inputs are saturated.**
   - An MLP probe on everything the rule sees (set b: logits, taken action, rule pi, val scores, conf, 2×64-D retrieved values, features, readout) reaches held-out acc* 0.694 [0.672, 0.717].
   - The rule itself gets 0.658 on the same held-out records; R25's best fitted head got 0.693.
2. **The cheap "obtainable" signals proposed in the brief carry ~nothing.**
   - Signals tried: n-step MC return-to-go, per-state and per-(s,a) visit counts, the current-episode reward history, and tabular MC Q-averages.
   - Together (set c) they add **+0.005 [+0.002, +0.007] acc*** and +0.004 accT.
   - No single signal adds more than +0.004.
   - Adding the true state id adds nothing either (−0.002), because ids are not shared across scenarios.
3. **Multi-step, model-based information lifts the ceiling a lot.**
   - **Oracle exact Q^π**: probe acc* 0.842 to 0.856, a gain over set c of **+0.141 [+0.105, +0.176]**.
   - **Obtainable certainty-equivalent Q\*** (CE-Q*): plan on each lane's own empirical model (counts of s,a→s' and mean rewards over the updates so far; finite-horizon VI).
     - Its raw argmax gets acc* **0.782 [0.729, 0.841]**, +0.124 [+0.090, +0.161] over the rule.
     - By family: det 0.977, stoch 0.705, noisy 0.665.
     - A probe on b+CE gets 0.766.
   - So the information **is in the experience the rule has seen**. It is **not** in the one-step inputs or memory reads, and it is not in Monte-Carlo summaries. It requires transition-model aggregation plus planning, i.e. multi-step bootstrapping across visits.
4. **Target ceiling.**
   - The teacher's own argmax is only 0.808 [0.791, 0.823] correct vs Q*. On det it is 0.772, below CE-Q*'s 0.977.
   - Greedy on exact Q^π gets 0.863.
   - With identical information, probes trained toward the teacher argmax top out at the teacher's own acc*: d→T gives 0.807, against 0.842 when trained toward Q* argmax. With CE information: b+ce→T 0.715 vs →Q* 0.766.
   - So fitting to the R22/R25 teacher caps acc* at ~0.81 even with perfect information. On det, the teacher is the binding limit.
5. **Optional regret check: the CE gain survives as held-out regret, large and not det-only.**
   - Setup: mo["pi"] ← mo["pi"] + α·standardize(CE-Q*(t, s_t, ·)) during K150 on 2×12 held-out scenarios, with CRN vs v11exp.
   - α=1: **−0.365 [−0.490, −0.255]** (−34%, 23/24 scenarios better).
   - α=3: **−0.542 [−0.762, −0.340]** (−43%).
   - α=10: −0.657 (−60%, 12/12).
   - Stoch and noisy also improve by about −0.2 to −0.3, unlike R22/R25's det-only gains.
   - A magnitude control (adding α·standardize(the rule's own pi)) gives no gain: α=1 −0.004, α=3 +0.154.

**Answer:** mostly information. Specifically, the rule lacks multi-step, state-keyed, model/bootstrapped value information; it is not short of extra one-step or MC signals. A secondary cap comes from the teacher target (≈0.81 acc*; on det, the target is the limit).

Important: the CE signal uses the **true state id**. It is not something the current rule can compute; see Caveats.

## Method
**Setup (R25 rebuilt)**
- CPU JAX 0.12.1, base16 (S16, A4, H20), B16, slots 1024, v11exp + apply_artifact_arch, KEY_EMA, ITER_READS=2.
- Fresh agents: hidden 64, torso 48, key_mode 3, key_dim 32, key_center 0.
- Inner step: a verbatim copy of `_rollout_then_grad` (y,z cost 0), plus freeze_key_grads and Adam(1e-2·lr_mult), plus capture of env state per step.

**Teacher (as R22/R25)**
- Zero-hidden logits table of the pre-update agent.
- Exact Q^π by backward induction (γ .99).
- tgt = log π + 3·standardize_a(A^π), gathered at visited (t, s_t).

**Records**
- Collected every 10th update (k%10==5) over K150: 15 records × 20 t × 16 b = 4800 samples per scenario.
- Train: 60 scenarios (seeds 100001+17i, agents 500+i); 50 to fit, 10 for validation and early stopping.
- Held-out: 24 scenarios (950001+17i, agents 700+i). Families cycle det/stoch/noisy.
- Sanity check: rule acc* 0.658 and accT 0.721 on held-out, vs R25's 0.667/0.730.
- acc* = predicted action ∈ argmax Q*(t,s) (tolerance 1e-5); accT = predicted action == teacher argmax.

**Probe**
- Action-equivariant scorer: a shared 2×128 GELU MLP, or linear, on [per-action features ‖ shared features] → logit per action → softmax.
- Loss: CE to Q*-argmax (uniform over ties) or to teacher argmax.
- AdamW 1e-3, batch 4096, 3000 steps, early-stopped on the 10 validation scenarios (every 250 steps).
- Robustness: a slow variant (lr 3e-4, eval every 50) for b/c/b+rtg gave identical results, within 0.002.

**Feature sets**
- (a) standardized agent logits.
- (b) + what the rule sees: taken one-hot, standardized rule pi, val_score, val_score_new, conf_old, conf_new, retrieved_old/new (64+64 per action), the 24-D build_features, and the 32-D readout.
- (c) + rtg: discounted return-to-go in the rollout (×taken; rtg − Q̂mc), and t/H.
- (c) + hist: cumulative episode reward before t, last 3 rewards.
- (c) + cnt: log N(s,a), log N(t,s,a), action share, log N(s).
- (c) + qmc: tabular MC mean rtg per (s,a) and per (t,s,a), standardized, with visited flags.
- c+sid: adds the true state one-hot.
- (d) + exact Q^π, standardized A^π, and zero-hidden log π (the teacher's inputs). d_only = a + d.
- +ce: CE-Q* per action at (t, s_t), standardized, plus a visited flag.

**CE-Q\***
- Per lane, cumulative over updates ≤ k (including the current rollout):
  - N(s,a,s′) from consecutive rollout steps;
  - mean R(s,a);
  - unvisited (s,a): R = 0 and uniform P.
- Finite-horizon value iteration, H = 20.

**Regret test**
- Same inner loop, with CE counts carried in the scan (jnp) and VI every update.
- mo["pi"] + α·standardize_a(CE-Q*[t_t, s_t]).
- Final greedy modal regret mean(V*₀ − modal return) at K150.
- 12 scenarios at 990001+17i and 12 at 960001+17i, agents 900+i, CRN across α (same seeds and RNG). α=0 reproduces v11exp.

**Statistics:** bootstrap 95% CIs over held-out scenarios (4000 resamples); contrasts are paired per scenario.

## Numbers

### Fixed predictors (held-out 24 scenarios, 115k samples)
| predictor | acc* | accT | acc* det / stoch / noisy |
|---|---|---|---|
| agent argmax | 0.567 [0.538, 0.597] | 0.645 [0.617, 0.675] | 0.656 / 0.545 / 0.500 |
| **rule pi (v11exp)** | **0.658 [0.633, 0.687]** | 0.721 [0.691, 0.749] | 0.734 / 0.644 / 0.597 |
| teacher argmax | 0.808 [0.791, 0.823] | 1 | 0.772 / 0.836 / 0.817 |
| greedy exact Q^π | 0.863 [0.843, 0.882] | 0.896 [0.888, 0.905] | 0.800 / 0.900 / 0.889 |
| tabular MC Q(t,s,a) argmax | 0.493 [0.453, 0.536] | 0.516 | 0.630 / 0.452 / 0.397 |
| **CE-Q\* argmax (own experience)** | **0.782 [0.729, 0.841]** | 0.703 [0.681, 0.727] | **0.977** / 0.705 / 0.665 |

MC coverage is the reason tabular MC fails:
- only 22% of samples have all 4 actions visited at (t,s);
- the mean N(t,s,a) is 2.3;
- MC-argmax on the fully covered subset is still only 0.50.

### Probes (MLP unless noted; held-out 24 scenarios)
| set | target | held acc* | held accT | acc* d / s / n | Δacc* vs rule (paired) |
|---|---|---|---|---|---|
| a | Q* | 0.567 [0.539, 0.598] | 0.645 | 0.656 / 0.545 / 0.500 | −0.091 |
| a | T | 0.567 | 0.645 [0.615, 0.677] | | |
| **b** | Q* | **0.694 [0.672, 0.717]** | 0.724 | 0.757 / 0.688 / 0.638 | +0.036 [+0.029, +0.043] |
| b | T | 0.682 | **0.757 [0.730, 0.786]** | | +0.024 |
| b, linear | Q* / T | 0.687 / 0.675 | 0.729 / 0.745 | | +0.028 |
| b+rtg | Q* | 0.698 | 0.732 | | +0.040 |
| b+hist | Q* | 0.690 | 0.718 | | +0.031 |
| b+cnt | Q* | 0.699 | 0.735 | | +0.040 |
| b+qmc | Q* | 0.700 | 0.729 | | +0.042 |
| **c** (all obtainable 1-step/MC) | Q* | **0.702 [0.679, 0.727]** | 0.735 | 0.771 / 0.694 / 0.641 | +0.044 [+0.038, +0.049] |
| c | T | 0.685 | **0.761 [0.733, 0.789]** | | +0.027 |
| c, linear | Q* / T | 0.688 / 0.676 | 0.729 / 0.747 | | +0.030 |
| a + c-extras (no rule feats) | Q* | 0.613 | 0.675 | | −0.045 |
| c + true state id | Q* / T | 0.699 / 0.684 | 0.734 / 0.759 | | +0.041 |
| **b+ce** | Q* | **0.766 [0.728, 0.810]** | 0.730 | 0.907 / 0.720 / 0.672 | **+0.108 [+0.089, +0.129]** |
| b+ce | T | 0.715 | 0.774 [0.748, 0.801] | 0.795 / 0.701 / 0.647 | +0.056 |
| a+ce | Q* / T | 0.769 / 0.721 | 0.717 / 0.746 | 0.936 / 0.704 / 0.666 | +0.111 |
| c+ce | Q* / T | 0.768 / 0.714 | 0.725 / 0.774 | | +0.109 |
| **d** (oracle Q^π) | Q* | **0.842 [0.823, 0.858]** | 0.871 | 0.787 / 0.870 / 0.869 | +0.184 [+0.143, +0.220] |
| d | T | 0.807 | **0.975 [0.972, 0.977]** | 0.771 / 0.836 / 0.815 | +0.149 |
| d_only (logits + Q^π) | Q* / T | 0.856 / 0.810 | 0.909 / 0.974 | | +0.198 |

Fit vs held-out gap is small (e.g. b: fit 0.717 / held 0.694), so the probes are not data-starved. Slow-lr reruns (b 0.696, c 0.701, b+rtg 0.696) match.

### Paired contrasts (MLP, held-out)
| contrast | Δacc* (Q* target) | ΔaccT (T target) |
|---|---|---|
| b − a | +0.129 [+0.119, +0.139] | +0.112 [+0.106, +0.118] |
| **c − b** | **+0.005 [+0.002, +0.007]** | **+0.004 [+0.002, +0.006]** |
| b+rtg − b | −0.000 [−0.002, +0.001] | +0.001 |
| b+qmc − b | +0.004 [+0.002, +0.006] | +0.002 |
| b+cnt − b | +0.002 [−0.000, +0.005] | +0.001 |
| b+hist − b | −0.007 [−0.009, −0.004] | +0.000 |
| c+sid − c | −0.002 | −0.002 |
| **d − c** | **+0.141 [+0.105, +0.176]** | **+0.214 [+0.187, +0.240]** |
| CE argmax − rule (fixed) | +0.124 [+0.090, +0.161] | |

### Regret: CE-Q* corrective target at K150 (CRN, Δ vs v11exp)
| rule | scenarios | regret | ΔR [95% CI] | det / stoch / noisy Δ | better |
|---|---|---|---|---|---|
| v11exp | 990001 (12) | 1.096 | | (abs 1.96 / 0.64 / 0.69) | |
| v11exp | 960001 (12) | 1.091 | | (abs 1.92 / 0.73 / 0.63) | |
| +1·std(CE-Q*) | 990001 | 0.692 | −0.405 [−0.599, −0.234] | −0.78 / −0.23 / −0.20 | 12/12 |
| +1·std(CE-Q*) | 960001 | 0.767 | −0.325 [−0.477, −0.191] | −0.47 / −0.30 / −0.21 | 11/12 |
| **+1·std(CE-Q\*) pooled** | 24 | | **−0.365 [−0.490, −0.255]** (−34%) | −0.62 / −0.26 / −0.21 | 23/24 |
| **+3·std(CE-Q\*) pooled** | 24 | | **−0.542 [−0.762, −0.340]** (−43%) | −1.14 / −0.31 / −0.17 | 22/24 |
| +10·std(CE-Q*) | 990001 | 0.439 | −0.657 [−1.063, −0.317] (−60%) | −1.45 / −0.26 / −0.27 | 12/12 |
| control: +1·std(rule pi) | 990001 | 1.092 | −0.004 [−0.245, +0.220] | | 4/12 |
| control: +3·std(rule pi) | 990001 | 1.250 | +0.154 [−0.047, +0.443] | +0.36 / +0.03 / +0.07 | 4/12 |

For scale, R25's best head DAgger was −0.124 at K300.

## Verdict
**Information, of a specific kind.**
- No learned map of the rule's current inputs exceeds ~0.70 held-out acc*: MLP 0.694, linear 0.687, R25 head 0.693, full-core fits ≤ 0.677.
- The proposed cheap add-ons recover essentially none of the gap. Return-to-go, visit counts, episode reward history and tabular MC averages together add +0.005.
- **So, do not add n-step returns or visit counts to the rule; the data says they won't help.**
- What does help is **model-based multi-step value information**:
  - exact Q^π gives +0.14 to +0.16;
  - certainty-equivalent planning on the lane's own (state-keyed) experience gives +0.11 to +0.12 acc*, with det near-perfect at 0.98;
  - as a corrective target, the CE signal cuts K150 regret by 34-60%, with 23/24 scenarios better, including stoch and noisy.

**Target is a real but secondary ceiling.**
- The R22/R25 MPO teacher is only 0.81 argmax-correct vs Q*; 0.77 on det, below what own-experience CE already achieves.
- Fitting to it caps acc* at ≈0.81 regardless of information.
- Future fidelity targets should use Q*-like or CE-Q*-like targets, not the β=3 Q^π teacher, at least on det.

**Concrete implication:** the useful new rule input is a bootstrapped, state-keyed value or model estimate aggregated across visits (e.g. a memory that stores (key, a) → (r̂, next-key) and does a few steps of value iteration or TD over slots), not per-step MC statistics. This is not yet evidence that a *learned* rule can extract it; see Caveats.

## Caveats
- **CE-Q\* uses the true state id and the true episode clock (t)** from the env state. In base16 (unit embeddings, unique per state) these are recoverable from observations, so the signal is "obtainable" in principle. The current rule's memory (soft key retrieval, no transition links, no planning) does not compute it. In hidim/pixel/catch, state identity is not given and CE would need learned state aggregation. Not tested.
- The regret test is a hand-designed oracle-ish corrective (CE + VI over true states). It is not a learned rule and not a DAgger of a probe.
  - The probe-argmax mixing from the brief was not run, because set c had no gain to transfer. CE was used instead.
  - α was not tuned on separate data; three values were shown, and all helped.
- One shape group (base16), B16, K150 only. There are no K300, fewact, hidim or catch numbers. CE det gains are largest, but stoch/noisy also gain (about −0.2 to −0.3 regret, about +0.06 acc*).
- Records come from v11exp's own on-policy trajectories (no DAgger re-collection). Held-out = scenario-disjoint, but these are the same family generator.
- Probe capacity: a 2×128 MLP with early stopping; it overfits within 250-500 steps. A probe on b+CE (0.766) underperforms the raw CE argmax (0.782), so the probe numbers are lower bounds on what the information supports.
- The "sid" probe can't generalize across scenarios by construction. Its null result says nothing about state identity being useless; CE shows state-keyed aggregation is exactly what matters.
- The teacher is reconstructed as in R25 (zero-hidden policy; the agent is recurrent, so the teacher's π ≠ the acting policy). Baseline fidelity matches R25 (0.658/0.721 vs 0.667/0.730).

## Key scripts (~/exp/R28; not committed)
```python
# collect.py OUT BASE N AGENTBASE — vmapped (3 scen) K150 scan; inner step = verbatim _rollout_then_grad (+ es_t capture)
#  + freeze_key_grads + Adam(1e-2*lr_mult); at k%10==5 store logits, mo[pi,features,readout,retrieved_old/new,conf_*,
#  val_score(_new)], teacher tgt=log_softmax(lt)+3*std_a(Q^pi-E_pi Q^pi) from zero-hidden table of PRE-update agent
#  (q_pi: backward induction with transition_probs, gamma .99), qstar=mdps.q_tables gathered at (t,s_t); light (s,t,a,r) every k.
# feats.py — per sample (rec,t,b): sets a,b,rtg,hist,cnt,qmc,d,sid as listed in Method; ystar = Q*>=max-1e-5
# ce.py — per lane cumulative over k: N[s,a,s'] (consecutive rollout steps), R̂[s,a]; unvisited -> R=0, P uniform
for tt in reversed(range(H)): q = Rh + (GAMMA*einsum("kbsan,kbn->kbsa",Ph,V) if tt<H-1 else 0); Q[:,:,tt]=q; V=q.max(-1)
# probe.py SET TARGET(star|T) ARCH(mlp|lin): score_a = MLP([pa_feats_a || shared]) (2x128 GELU), softmax over A,
#   CE to uniform-over-argmax(Q*) or onehot(argmax tgt); AdamW 1e-3 wd1e-4, bs 4096, 3000 steps, early stop on 10 val scen
# regret.py ALPHAS MODE(ce|self) BASE — same inner step; carry N,Rs,Nr (jnp .at[].add), VI each update;
#   mo["pi"] += alpha*std_a(CE-Q*[t_t,s_t]) (MODE=self: alpha*std_a(mo["pi"])); final mean(V*0 - modal_returns), CRN
# analyze.py / rstats.py — scenario bootstrap (4000), paired per-scenario contrasts, det/stoch/noisy = i%3
```

No commits, tracked files untouched, no processes left running.
