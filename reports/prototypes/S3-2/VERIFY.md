# S3-2 Lineage provenance and chain refusal: VERIFY

Base: HEAD 9d056a9 + P1a (scratch commit "base-P1a", 48151ea). Patch: `patches/S3-2/patch.diff`
(`git diff base-P1a`; `git apply --check` is clean on a fresh base-P1a worktree).
Class: **exact**. The meta is built on the host from values that already exist, the flag is off by
default, and the CMA trajectory is bitwise unchanged with the flag on or off.

## What changed (file:line, post-patch)
- `nanodisco/discovery/lineage.py` (new, 374 lines)
  - `snapshot_meta_enabled` :46. Resolves the kwarg: None means env `ND_SNAPSHOT_META` (default "0").
  - `rule_sha256` :66. sha256 over sorted key paths, dtype, shape and raw bytes of every leaf.
  - `module_flags` :151. Returns `{rule_impl, module: all UPPERCASE scalar switches of the rule module
    (ACCUM_WRITE, CONTRAST_DIR, ITER_READS, KEY_EMA, TOPK, NORM_AFTER_AV, ORDER_KEY_SCATTER, PI_BLOCK,
    SHARED_QK, SIM_SCATTER, TEMP_IN_QUERY, TOP2_NOSORT, WRITE_KEY_GATHER), env: every ND_* var,
    head_keys: blackbox HEAD_KEYS (accum_wave monkeypatches it), contrast_dir, dirscale}`.
  - `apply_flags` :205. Sets module attributes and ND_* env vars. With `clear_env` it also drops
    semantic ND_* vars that the record does not contain, such as a stray ND_DIRSCALE.
  - `start_meta` :243 / `snapshot_meta` :272. Meta contains: meta_version, fn, flags, top-level
    `contrast_dir`/`dirscale` (the keys the existing `rule_episodic.apply_artifact_arch` already reads),
    sanitized kwargs (arrays are summarized as hashes and modules by name; trace, base_rule and
    rule_impl are dropped), seed, parent `{path, sha256 (auto from base_rule), gate_verdict, ...}`
    from `parent_info`, git `{commit, dirty}`, versions (python, numpy, jax, jaxlib, backend), host,
    pid, argv, t_start. Each write adds: gen (= len(hist)), final, hist_center, best, seconds,
    t_write and the child's `rule_sha256`.
  - `load_parent(path, require=('ACCEPT',), pick='center', allow_ungated=False, flags=None, rule_impl=None, apply=True, clear_env=True, return_info=False, log=True)` :299.
    - Reads `<path>.gate.json`. If it is missing, or the verdict is not in `require`, it raises
      `LineageError` unless `allow_ungated`, which logs a WARNING and records it in info.warnings.
    - pick is center→`rule`, best→`best_rule`, initial→`initial_rule`.
    - A legacy checkpoint without meta needs `flags=` (a string such as
      `"KEY_EMA=1,ITER_READS=1,CONTRAST_DIR=1,ND_DIRSCALE=1.0"` or a dict). Explicit flags override
      meta and a warning is logged on a clash.
    - Applies the flags, then returns the rule. With `return_info` it also returns info, including a
      ready-made `parent_info` for the child call.
  - `append_edge` :369. Appends a `logs/lineage.jsonl` edge. This is a helper only; nothing calls it yet.
- `nanodisco/lineage.py` (new, 3 lines). Re-exports the above. The task asked for `nanodisco/lineage.py`
  and the spec names `nanodisco/discovery/lineage.py`, so both import paths work.
- `nanodisco/discovery/blackbox_groups.py`
  - :25 imports lineage.
  - :37 signature gains `snapshot_meta=None, parent_info=None`.
  - :61-65 adds a comment and `_call_args = dict(locals())`.
  - :71-75 builds `_meta0` only when enabled.
  - :509-516 `snapshot(final=False)` adds `snap["meta"]` only when `_meta0` is set.
  - :570-571 the final write and the return call `snapshot(final=True)`.
- `nanodisco/discovery/blackbox_cma.py`
  - :23 imports lineage.
  - :82-91 signature, docstring, `_call_args` and `_meta0`.
  - :199-205 `snapshot(final=False)`.
  - :243-244 final write and return.
  - `cma_refine` has no seed kwarg (its rng is fixed at 123), so `meta.seed` is None there.

**Flag:** kwarg `snapshot_meta` on both `cma_refine_groups` and `cma_refine`, plus `parent_info`.
- **Default:** `None`, which reads env `ND_SNAPSHOT_META`, which defaults to `"0"` = off. This is
  byte-identical to HEAD+P1a, including the snapshot pickle file.
- **To enable:** pass `snapshot_meta=True`, or export `ND_SNAPSHOT_META=1` in a launcher's
  environment. The env route needs no launcher edits.
- **Recommendation:** flip the default to on once reviewed. The pickle grows by about 2 KB and the
  trajectory is unaffected.

Not in this patch (spec S3-2 steps 3, 4 and 6; separate decisions):
- `hist_full` and `logs/<wave>.gen.jsonl`.
- The `% 5` checkpoint cadence, which changes file-write behaviour.
- Writing lineage.jsonl edges, which needs S3-1 gate outputs.
- Modifying `apply_artifact_arch`. It is untouched; it already restores CONTRAST_DIR and DIRSCALE from
  `meta.contrast_dir` and `meta.dirscale`, and a test confirms it.

## Flag-off bitwise evidence (and flag-on trajectory equality)
Toy shape for `cma_refine_groups`:
- round11 rule with KEY_EMA=1, ITER_READS=1 and CONTRAST_DIR=1
- groups base16 and fewact, 8 families
- pop 6, scen 2, B 8, K 10, iters 3, slots 64
- catch on, adversarial on, seed 7, rotate_every 3

Each run is a separate process.
```
cd /tmp/claude-0/s/156561199782/scratchpad/arch/forge/S3-2
export JAX_PLATFORMS=cpu XLA_PYTHON_CLIENT_MEM_FRACTION=0.1; P=../../patches/S3-2; CK=$PWD/tree/checkpoints/round11_wave.pkl
nice -n 10 python $P/harness.py $PWD/base $PWD/runs/base.pkl '{}' 3 6 $CK      # base = git archive of base-P1a
nice -n 10 python $P/harness.py $PWD/tree $PWD/runs/off.pkl  '{}' 3 6 $CK      # patched, default
nice -n 10 python $P/harness.py $PWD/tree $PWD/runs/on.pkl "{\"snapshot_meta\": true, \"parent_info\": {\"path\": \"$CK\", \"gate_verdict\": \"ACCEPT\"}}" 3 6 $CK
python $P/compare.py runs/base.pkl runs/off.pkl --file-bytes
python $P/compare.py runs/base.pkl runs/on.pkl
```
`compare.py` checks the following as raw bytes:
- the per-generation trace values mean, sigma, fits, w, center, center_fg and elite;
- hist and best;
- all 336 leaves of rule, best_rule, initial_rule, agents, config and memconfig, in both the returned
  snapshot and the pickle file written to disk.

With `--file-bytes` it also requires the written pickle files to have identical sha256.
```
== base vs off (--file-bytes)
gens 3 trace keys ('mean', 'sigma', 'fits', 'w', 'center', 'center_fg', 'elite') | hist/best equal True | snapshot leaves compared 336
file keys A ['agents', 'best_rule', 'config', 'initial_rule', 'memconfig', 'rule'] B ['agents', 'best_rule', 'config', 'initial_rule', 'memconfig', 'rule']
file sha256 A 8b23ed5cfbfd522a B 8b23ed5cfbfd522a equal True
center per gen [-0.9632193247477212, -0.9738439520200093, -1.0273023843765259]
BITWISE IDENTICAL
== base vs on
gens 3 ... | hist/best equal True | snapshot leaves compared 336
file keys A [...6 keys] B ['agents', 'best_rule', 'config', 'initial_rule', 'memconfig', 'meta', 'rule']
file sha256 A 8b23ed5cfbfd522a B bf4d9724c1888ee8 equal False      <- only the added meta key
BITWISE IDENTICAL
```
For `blackbox_cma.cma_refine` (fresh `init_params` rule, B4, scen 2, pop 6, iters 3, K10, mixed, slots 64),
the "on" run enables the flag through the env var:
```
ND_SNAPSHOT_META=0 nice -n 10 python $P/harness.py $PWD/base $PWD/runs/cmabase.pkl '{}' 3 6 "" cma
ND_SNAPSHOT_META=0 nice -n 10 python $P/harness.py $PWD/tree $PWD/runs/cmaoff.pkl  '{}' 3 6 "" cma
ND_SNAPSHOT_META=1 nice -n 10 python $P/harness.py $PWD/tree $PWD/runs/cmaon.pkl   '{}' 3 6 "" cma
python $P/compare.py runs/cmabase.pkl runs/cmaoff.pkl --file-bytes   -> file sha256 552781822a64bdb7 == 552781822a64bdb7, 316 leaves, BITWISE IDENTICAL
python $P/compare.py runs/cmabase.pkl runs/cmaon.pkl                  -> hist/best + 316 leaves BITWISE IDENTICAL; file adds 'meta'
```
`bench/perf_gate.py --quality-only` in the patched tree: `PERF_GATE verdict=PASS quality=ok`. That gate
does not touch the discovery path, so this only shows that nothing else broke.

## Flag-on functional evidence
The meta written by the "on" run (`runs/on.pkl.snap`, abridged):
- fn `blackbox_groups.cma_refine_groups`, gen 3, final True, seed 7
- flags.module `{ACCUM_WRITE: False, CONTRAST_DIR: True, ITER_READS: 1, KEY_EMA: True, NORM_AFTER_AV: True, ..., TOPK: 0}`
- flags.env `{}`, contrast_dir True, dirscale None
- head_keys and keys_to_train: the 7 HEAD_KEYS
- parent `{path: .../round11_wave.pkl, gate_verdict: ACCEPT, sha256: 52e0d4ce...}`
- git `{commit: 48151ea..., dirty: True}`. The scratch tree carries the uncommitted patch.
- versions `{jax 0.12.1, jaxlib 0.12.1, numpy 2.5.3, python 3.13.18, backend cpu}`
- t_start / t_write as ISO UTC, hist_center (3 values), rule_sha256 7cf4ffa1...
- kwargs: all 32 call kwargs, with groups as dicts, families, pi_scale_pieces, memconfig and so on.

**load_parent unit round-trip.** This runs in a fresh process, so the module starts with
KEY_EMA=False and CONTRAST_DIR=False.
```
python $P/roundtrip_test.py $PWD/tree $PWD/runs/on.pkl.snap $PWD/tree/checkpoints/round11_wave.pkl $PWD/runs/rt
```
All 19 checks pass (`runs/unit.log`):
- missing gate → LineageError, and no flags are applied on refusal
- a REJECT verdict raises; a NULL verdict is refused by default and accepted with `require=('ACCEPT','NULL')`
- `allow_ungated` loads and records a warning
- on ACCEPT:
  - the flags are applied (changed: CONTRAST_DIR False→True, KEY_EMA False→True)
  - every recorded module flag now matches
  - a stray `ND_DIRSCALE=0.25` is cleared
  - pick=center equals the rule bitwise (== meta.rule_sha256)
  - pick=best returns best_rule
  - pick=initial hash == meta.parent.sha256
  - parent_info is correct for the next child
- a recorded `ND_DIRSCALE=0.5` is restored
- `rule_episodic.apply_artifact_arch(d)` picks up meta.contrast_dir and meta.dirscale
- a legacy checkpoint (round11_wave.pkl) without flags → LineageError
- a legacy checkpoint with `flags="KEY_EMA=1,ITER_READS=1,CONTRAST_DIR=1,ND_DIRSCALE=1.0"` applies them
- an unknown flag name is refused

**Replay from meta (strongest round-trip).** This also runs in a fresh process with default flags:
`load_parent(snap, pick='initial')`, then `cma_refine_groups(rule_episodic, rule, **meta.kwargs)`.
```
python $P/roundtrip_test.py $PWD/tree $PWD/runs/on.pkl.snap $CK $PWD/runs/rt replay $PWD/runs/replay.pkl
python $P/compare.py runs/on.pkl runs/replay.pkl          -> BITWISE IDENTICAL (3 gens, all trace keys, 336 leaves)
```
The replay's written pickle (sha 8b23ed5c) is also byte-identical to the HEAD+P1a base run's pickle.

**Negative control.** The same replay with `apply=False`, i.e. the parent's flags are not restored:
```
python $P/roundtrip_test.py ... replay $PWD/runs/replay_noapply.pkl noapply
python $P/compare.py runs/on.pkl runs/replay_noapply.pkl  -> BITWISE DIFFERENT (hist -1.0139/-1.0152/-1.0461 vs -0.9632/-0.9738/-1.0273)
```
So the recorded flags are what makes the parent reproducible. This is exactly the round11 failure mode.

## CPU cost
- `start_meta` costs 24 ms once per call (git subprocess, cached; jax version import; sha256 of the base rule).
- `snapshot_meta` costs 0.4 ms per snapshot write on the round11 rule (1.2 MB). About 1.8 KB is
  added to the pickle.
- Toy wall times are base 75.1 s, off 76.7 s and on 68.2 s. They are within shared-box noise; there is
  no measurable delta.
- With the flag off, the only extra work is `dict(locals())` and one env lookup.

## Known risks
- **Pickle bytes are not deterministic when the flag is on.** Timestamps, pid, argv and seconds differ
  between runs. Compare the rule and hist, never the file sha, of meta-bearing checkpoints.
- **Order matters in launchers.** `load_parent(apply=True)` sets the parent's flags, and with
  `clear_env=True` it removes ND_* vars the parent did not record. A launcher that deliberately
  changes a flag for the child (round11 introduced CONTRAST_DIR=True on a round10 parent) must set it
  AFTER `load_parent`, or pass `flags=` to override.
- Flags are read at trace time. `load_parent` must run before anything is traced with the rule; it
  cannot detect earlier tracing.
- `NON_SEMANTIC_ENV` currently holds only `ND_SNAPSHOT_META`. Any future non-semantic ND_* var must be
  added there, or `load_parent` will clear or apply it.
- `module_flags` records every UPPERCASE scalar attribute of `rule_impl`. A new non-scalar switch, or a
  switch living in another module (blackbox `HEAD_KEYS` is recorded, but other modules are not), would
  be missed.
- `allow_ungated` also bypasses a REJECT verdict (a forced exploratory chain). It is always warned and
  returned in info.warnings.
- `git.dirty` reflects tracked-file changes only. On the GPU boxes the repo path is the package's
  parent directory, and the commit is None if git is unavailable.
- Default off means no provenance until launchers opt in (`ND_SNAPSHOT_META=1` or the kwarg).
  Recommend flipping the default to True in the follow-up; the class is still exact.

## Follow-up: migrate the 19 launcher loaders to `lineage.load_parent` (not done here)
`d.get("best_rule") or d["rule"]`-style sites in `bench/waves/*_wave.py`:
1. bench/waves/accum_wave.py:17 (`d.get("best_rule", d["rule"])`; also sets `bg.HEAD_KEYS` at :11)
2. bench/waves/catchfocus_wave.py:10 (`d.get("best_rule", d["rule"])`)
3. bench/waves/consol_wave.py:16
4. bench/waves/constrained_wave.py:22 (plus snapshot re-read :41)
5. bench/waves/coresub2_wave.py:19
6. bench/waves/coresub_wave.py:20
7. bench/waves/iterread_wave.py:17
8. bench/waves/memfix_wave.py:17 (`d.get("rule") or d.get("best_rule")`)
9. bench/waves/overnight_wave.py:18 (plus :44)
10. bench/waves/pixel_wave.py:17
11. bench/waves/pixelsub_wave.py:18
12. bench/waves/repair_wave.py:17 (`d.get("rule") or d.get("best_rule")`)
13. bench/waves/round10_wave.py:16
14. bench/waves/round11_wave.py:16
15. bench/waves/round7_wave.py:19
16. bench/waves/round8_wave.py:18
17. bench/waves/round9_wave.py:19
18. bench/waves/substrate_wave.py:18 (plus :39, :50)
19. bench/waves/unified_wave.py:18

Also named in the spec:
- bench/waves/extract_best.py:4
- bench/fval_v4.py:27
- bench/fval_chain.py:18

Plain `d["rule"]` loaders that are also worth migrating:
- adv_wave.py:9, adv_wave3.py:8, final_wave.py:8, final_wave2.py:8, iterread_wave_parallel.py:13,
  joint_wave.py:9, keyema_wave.py:15, polish_wave.py:8, whitened_wave.py:15

Migration pattern (put the child's new flags after the load):
```
rule, info = lineage.load_parent(src_ckpt, pick="center", return_info=True)
rule_episodic.CONTRAST_DIR = True   # child-specific change, if any
cma_refine_groups(..., snapshot_meta=True, parent_info=info["parent_info"])
```
Note that `pick="center"` is the S3-3 semantic change. Keep `pick="best"` to preserve today's seeding.
