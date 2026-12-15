# R7: best-of-N restarts (D1-C) and stability probes (D1-B)

Source: cloud session session_01YBqayc7CqbTAif8geScyWM.

## D1-C: SUPPORTED on MemoryChain only
- Config: N=4 restarts of 80 updates (51k interactions each), selected by the learner's own training reward, then
  continue the winner to 384k total. Compute is equal.
- P(success): 0.32 -> 0.62 (v11exp), 0.28 -> 0.57 (v10), i.e. ×1.9-2.0.
- The pre-chosen config replicated on 2 held-out batches: ΔP +0.39 [+0.16, +0.54] and +0.27 [+0.08, +0.45].
- The rand truncation control is ≈0, so the gain comes from selection. Observable selection ≈ oracle selection.
- At T=192k: N=2 at f=0.5 gives ×1.5-1.6.
- Short restarts (≤20 updates) do not help, because they end before the inversion window (~26-45k).
- Procedural MDPs: harmful (stoch Δregret +0.005 to +0.17); det MDPs null.
- Catch: null to harmful.
- The effect exists only where outcomes are bimodal and decided early. Seed SD is unchanged; the mixture weight shifts.

## D1-B snapshot-branch probes: NOT SUPPORTED at this scale
- In the real "predict future collapse" case: lr×3 branch AUC 0.54-0.65 (CIs include 0.5); target shuffle 0.40-0.64.
- Neither beats the zero-cost observable reward at the snapshot (0.48-0.73).
- 4-10x horizon compression is possible, but the signal it compresses is weak.

## Descriptive
- MemoryChain collapse is absorbing.
- Median last update at optimum is 65-70 updates (≈42-45k interactions).
- About 37% of collapses happen after 96k interactions.

# R7b (pre-registered follow-up)
- Equal-interaction best-of-4 (f=0.5, t_r=80 updates, observable selection) replicates on SpaceInvaders (P x1.65-2.2), UmbrellaChain (x1.7-1.75), Breakout (mean x2.3, P borderline); DeepSea uninformative. Rand-truncation control ~0, so the gain is selection.
- Successive halving at equal interactions does NOT rescue stoch MDP (still harmful +0.078 regret); cloning (SHclone) adds nothing over N independent full runs.
- DEPLOYMENT POLICY: with parallel compute, run N full-length independent runs and keep the best by training reward over the last ~6%: never worse than 1 run in 13 datasets. At a fixed budget, default N=1, and use best-of-N only where an observable pilot gate (CI>0) says so. The pilot gate never chose USE where it was harmful (scored in-sample).
- Relevance to throughput: on a T4, N lanes vmap ~free -> deploy-time quality lever on bimodal envs (P(success) x1.7-2.2). NOT a discovery-fitness lever for MDPs.
