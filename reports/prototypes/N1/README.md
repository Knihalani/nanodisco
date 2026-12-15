# N1 — reduced-precision retrieval emulation

- Patch: `N1.diff` (sha256 781d81f6…, 7988 B). It is generated against 0e37c90 and applies cleanly on the current HEAD.
- Against the INT series it conflicts in the `rule_episodic.py` env-flag block (around line 173). Merge it by hand there when implementing.
- Defaults (`ND_RETR_DTYPE=fp32`, `ND_SLOT_DTYPE=fp32`) leave the HLO unchanged, as the agent checked with StableHLO and state sha256.
- Coordinator bitwise check (tiny adversarial CMA, `checks/ll5_cma.py`): **BITWISE identical** to base with defaults (sha f7e45a77…, hist/best equal).
- Full report: `../summaries/N1_summary.md`.
- **`N1_on_INT.diff`** is the coordinator's hand-merge of N1 on top of the INT series (`git am INT/series/*`).
  - INT adds the `SIM_COLSCATTER` (B,Q,M) retrieval path, which N1 did not cover. The merge keeps INT's path and sends its QK GEMMs (the pre-write similarity and the written-column patch) through `_lowp_einsum` when `ND_RETR_DTYPE != fp32`.
  - The AV reads on that path already go through N1's `_softmax_read` edit. `wk_b` gets the `ND_SLOT_DTYPE` store rounding.
  - Verified with `checks/ll5_cma.py`:
    - INT alone and INT + N1 with defaults give an identical sha f7e45a77… and identical hist.
    - INT + N1 with `ND_RETR_DTYPE=fp16 ND_SLOT_DTYPE=fp16` gives a different, finite result (sha 0f8edb18…), so the flag reaches INT's path.
