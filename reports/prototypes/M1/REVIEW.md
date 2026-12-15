# Independent review of the M1-on-INT commit (4eab2dc)

**Setup.** A two-lens adversarial review run as a workflow, compared against the baseline 4eab2dc~1.
- Lens 1: default-path exactness and merge correctness.
- Lens 2: flag-on fidelity to the original `M1.diff`.

**Default path.** Lens 1 confirmed it in detail. Examples:
- `curve_fitness(late_mode="legacy")` traces to the same jaxpr as the baseline inline formula.
- Every new program goes through `_program`, which covers the `exact_engine=False` closure path.
- Every new memory-building path goes through `_with_ce`.
- The S3-2 `_call_args` capture is first, as required.
- The `build_gen_envs` default seeds and cache keys are unchanged.

## Findings and dispositions (all fixed in the follow-up commit; see throughput_log §29)

| Sev | Finding | Fix |
|---|---|---|
| major | With `guard_every > 1`, S4-0 exact resume breaks. The forced last-gen guard of a segment is a guard that the straight run does not have. | Documented in the docstring, plus a runtime WARNING when `save_cma_state` is set and `(iters-1) % guard_every != 0`. Original M1 semantics are kept; resume is exact when segment ends lie on the guard schedule. |
| minor | `term_reliability` + `batch_val_evals`: the 2-member val pair overwrote `last_rel` with NaN, affecting the log and the saved state. | `popfitness_by_group(rel=False)` for the val pair. |
| minor | `adv_ref` was set whenever `adversarial=True`, so the default-flag `cma_state` gained a key. | Set only under `adv_scale_invariant`. |
| minor | `term_norm="none"` was not a no-op (it rescaled `val_combine`); typos failed late. | `"none"` → None; assert term_norm ∈ {None, "rank", "z"} at start. |
| minor | round11: FIDELITY keys that the script also passes explicitly (`seed`, `adversarial`, …) raised a duplicate-keyword TypeError. | One kwargs dict, with FIDELITY applied as overrides. |
| minor | The eval_hook `group_fns` entries lost M1's 4th element (per-scenario program). | Exposed again through the same D-vector wrapper. |
| minor | `diag=True` is not trajectory-neutral under `term_reliability` (~1-ulp: the rep program vs the per-scenario program). | Documented. |
