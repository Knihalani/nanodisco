"""Bench N rules under protocol A (shared fresh CRN seed block) and print the paired table.

  python bench/protocol_a_run.py --round 7 --rules artifacts/nanodisco_rule_v10.pkl,artifacts/nanodisco_rule_v11exp.pkl
  python bench/protocol_a_run.py --round 7 --rules a.pkl,b.pkl --envs Catch-bsuite,DeepSea-bsuite \
      --seeds-per-env 2 --inner-steps 100 --out /tmp/protoA

The first rule is the baseline unless --baseline is given.  All rules run in this
process, sequentially (apply_artifact_arch resets per-artifact flags, see
rule_episodic).  Per-rule results are cached in --out/<rule>.json; --reuse skips
rules whose cached result matches the requested round/envs/inner_steps.
"""
import argparse
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
sys.path.insert(0, HERE)


def main(argv=None):
  ap = argparse.ArgumentParser()
  ap.add_argument("--rules", required=True, help="comma-separated artifact paths")
  ap.add_argument("--baseline", default=None, help="baseline rule name (default: first rule)")
  ap.add_argument("--round", type=int, required=True)
  ap.add_argument("--envs", default=None)
  ap.add_argument("--seeds-per-env", type=int, default=None)
  ap.add_argument("--inner-steps", type=int, default=None)
  ap.add_argument("--metric", default="final", choices=["final", "peak"])
  ap.add_argument("--n-boot", type=int, default=10000)
  ap.add_argument("--out", default="bench/protocolA_out")
  ap.add_argument("--reuse", action="store_true")
  ap.add_argument("--no-compile-cache", action="store_true")
  a = ap.parse_args(argv)

  if not a.no_compile_cache:
    import nanodisco.compilecache as _cc
    _cc.enable()
  from nanodisco import rule_episodic
  rule_episodic.KEY_EMA = True    # same module flags as bench/final_bench.py
  rule_episodic.ITER_READS = 1
  import protocol_a as pa

  rules = a.rules.split(",")
  names = [os.path.splitext(os.path.basename(r))[0] for r in rules]
  if len(set(names)) != len(names):
    raise SystemExit("rule basenames must be unique")
  envs = a.envs.split(",") if a.envs else pa.LIVE_ENVS
  steps = a.inner_steps or pa.DEFAULT_INNER_STEPS
  os.makedirs(a.out, exist_ok=True)
  results = {}
  for name, art in zip(names, rules):
    path = os.path.join(a.out, f"{name}.json")
    if a.reuse and os.path.exists(path):
      cached = json.load(open(path))
      from nanodisco.suite import default_exact  # ND_SUITE_FAST unset: fast on GPU, exact on CPU
      fast_now = (not default_exact()) and os.environ.get("ND_PROTOA_ENGINE", "suite") == "suite"
      if (cached.get("round") == a.round and cached.get("envs") == envs and cached.get("inner_steps") == steps
          and bool(cached.get("suite_fast", False)) == fast_now):
        results[name] = cached
        print(f"[protoA] reuse {path}", flush=True)
        continue
    results[name] = pa.bench_rule(art, a.round, envs, a.seeds_per_env, steps, log=lambda m: print(m, flush=True))
    json.dump(results[name], open(path, "w"), indent=1)

  baseline = a.baseline or names[0]
  rows = pa.paired_table(results, baseline, metric=a.metric, n_boot=a.n_boot)
  table = pa.format_table(rows, baseline, metric=a.metric)
  print(table)
  open(os.path.join(a.out, "paired_table.md"), "w").write(table + "\n")
  json.dump(rows, open(os.path.join(a.out, "paired_rows.json"), "w"), indent=1)
  n_err = sum(1 for r in results.values() for v in r["runs"].values() if "error" in v)
  if n_err:
    print(f"WARNING: {n_err} run(s) FAILED (ERROR rows above)", file=sys.stderr)
  return 0


if __name__ == "__main__":
  sys.exit(main())
