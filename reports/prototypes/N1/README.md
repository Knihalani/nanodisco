# N1 — reduced-precision retrieval emulation

- Patch: `N1.diff` (sha256 781d81f6…, 7988 B). It is generated against 0e37c90 and applies cleanly on the current HEAD.
- Against the INT series it conflicts in the `rule_episodic.py` env-flag block (around line 173). Merge it by hand there when implementing.
- Defaults (`ND_RETR_DTYPE=fp32`, `ND_SLOT_DTYPE=fp32`) leave the HLO unchanged, as the agent checked with StableHLO and state sha256.
- Coordinator bitwise check (tiny adversarial CMA, `checks/ll5_cma.py`): **BITWISE identical** to base with defaults (sha f7e45a77…, hist/best equal).
- Full report: `../summaries/N1_summary.md`.
