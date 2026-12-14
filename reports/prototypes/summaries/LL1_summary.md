# LL1 rule_episodic apply_rule hot path (production 1024 slots, B24, v10)
- Retrieval ~45% of inner step. T4 at B24 is LAUNCH-bound (~1050 kernels/step, apply_rule fwd ~156); FLOPs/bytes matter only at large B.
- WINS (ND_* toggles, default on in the patch; CHANGE DEFAULT->OFF or keep on after gate? decide at implementation):
  1. WK_FROM_QUERY (exact, bitwise 3 seeds): write key = gather of centred query under KEY_EMA. ~+1% CPU (noise), -3 kernels.
  2. SIM_COLSCATTER (rounding; leaf rel <=7.4e-5; perf_gate quality PASS): (B,Q,M) layout + in-place column patch. ~+4% at 1024 slots; neutral at 512.
  3. NOV_FROM_SIM (rounding): v9-lineage only (nov_gain); +12% CPU, bytes -17%. Inactive for v10/v11.
  4. PROJ_READ (rounding, opt-in memory format): +4% B24 CPU, FLOPs -13%, +3 kernels; CONDITIONAL on T4 large-B.
  - 1+2+4 combined: +8-13% CPU.
- NEGATIVE: Z via ones column (-2..-16%), fusing both AV reads (impossible: data dep), lazy mass decay (not exact), ring DUS writes, hoisting (XLA LICM already), donation (0.2%), converts (none).
- Patch: arriving as 'LOWLEVEL LL1 PATCH' -> patches/LL1/. Commit order WKQ -> COLSCATTER -> NOV -> (PROJ after T4).
- NOTE potential overlap with P4 SR1/GLUE (single shared read) — both edit retrieval; must check composability.
- PATCH transcribed: patches/LL1/{1_WKQ,2_COLSCATTER,3_NOV,4_PROJ}.diff, sequential git apply OK on HEAD (fixed 4_PROJ last-hunk header -734,6 -> -734,4: trailing blank lines lost in transport). combined_1-4.diff = full diff.
- CONFLICT: P4 patch (SR1/GLUE) no longer applies on top of LL1 (flag block at ~line 172 + retrieval path). Must rebase one onto the other at implementation; LL1 COLSCATTER and P4 SR1 both restructure the shared-QK read -> likely mutually exclusive designs; pick by T4 result.
- Defaults in patch are ON (ND_*=1). At implementation decide: WKQ (bitwise) on; COLSCATTER/NOV (rounding) on after perf_gate PASS; PROJ opt-in only.
