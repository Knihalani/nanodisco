"""Final breadth benchmark: all envs x seeds for one artifact. JSON + table output."""
import sys, os, json, time


def _suite_default_exact():
  # ND_SUITE_FAST unset: exact on CPU, fast (vmapped seeds) on GPU; see nanodisco.suite.default_exact
  from nanodisco.suite import default_exact
  return default_exact()

sys.path.insert(0, "/home/ubuntu/repos/nanodisco")
sys.path.insert(0, "/home/ubuntu/repos/nanodisco/bench")
import nanodisco.compilecache as _cc
_cc.enable()
from nanodisco import rule_episodic
rule_episodic.KEY_EMA = True
rule_episodic.ITER_READS = 1
from nanodisco_pixel_bench import run_bench

ENVS = ["Breakout-MinAtar", "Asterix-MinAtar", "Freeway-MinAtar", "Seaquest-MinAtar", "SpaceInvaders-MinAtar",
        "Catch-bsuite", "DeepSea-bsuite", "MemoryChain-bsuite", "UmbrellaChain-bsuite", "DiscountingChain-bsuite",
        "MNISTBandit-bsuite", "SimpleBandit-bsuite", "CartPole-v1", "Acrobot-v1", "MountainCar-v0",
        "FourRooms-misc", "FrozenLake-misc"]

if "--protocol" in sys.argv:
    # Opt-in protocol A (live envs, Neyman seed counts, fresh CRN seed block per
    # round, fresh eval key per seed).  The legacy path below is untouched.
    import protocol_a
    sys.exit(protocol_a.final_bench_cli(sys.argv[1:]))

art = sys.argv[1]
tag = sys.argv[2]
nseeds = int(sys.argv[3]) if len(sys.argv) > 3 else 3
out = {}
LEGACY = os.environ.get("ND_LEGACY_BENCH", "0") == "1"  # 1 = original per-seed run_bench loop
if not LEGACY:
    # compile-once suite path (nanodisco/suite.py): one program per env for all seeds,
    # batched validation, ND_SUITE_WORKERS envs in flight.  Bitwise == legacy on CPU
    # unless ND_SUITE_FAST=1 (rule-as-argument + vmapped seeds, for GPU).
    import threading
    from nanodisco import suite
    lock, timings, T0 = threading.Lock(), [], time.time()

    def record(env, res):
        with lock:
            if isinstance(res, Exception):
                print(f"FAIL {env}: {type(res).__name__} {str(res)[:100]}", flush=True)
                for seed in range(nseeds):
                    out[f"{env}|{seed}"] = {"error": str(res)[:100]}
            else:
                t = next((t for t in timings if t["env"] == env), {})
                wall = (t.get("compile_s", 0.0) + t.get("exec_s", 0.0)) / nseeds
                for seed, r in enumerate(res):
                    vals = [v for _, v, _ in r["curve_interactions_greedyreturn"]]
                    fin = float(sum(vals[-4:]) / 4)
                    out[f"{env}|{seed}"] = {"final": fin, "peak": float(max(vals)), "wall": wall,
                                            "tput": r.get("throughput_trans_s")}
                    print(f"{env} s{seed}: final {fin:.4f} peak {max(vals):.4f} wall {wall:.0f}s (amortised)", flush=True)
            json.dump(out, open(f"bench/finalbench_{tag}.json", "w"))

    suite.run_suite(ENVS, art, seeds=range(nseeds), workers=int(os.environ.get("ND_SUITE_WORKERS", "2")),
                    on_result=record, inner_steps=400, timings=timings,
                    exact=_suite_default_exact())
    print(f"suite wall {time.time() - T0:.0f}s", flush=True)
for env in (ENVS if LEGACY else []):
    for seed in range(nseeds):
        key = f"{env}|{seed}"
        try:
            t0 = time.time()
            r = run_bench(env, artifact=art, inner_steps=400, seed=seed)
            vals = [v for _, v, _ in r["curve_interactions_greedyreturn"]]
            fin = float(sum(vals[-4:]) / 4)
            out[key] = {"final": fin, "peak": float(max(vals)), "wall": time.time() - t0,
                        "tput": r.get("throughput_trans_s")}
            print(f"{env} s{seed}: final {fin:.4f} peak {max(vals):.4f} wall {out[key]['wall']:.0f}s", flush=True)
        except Exception as ex:
            print(f"FAIL {env} s{seed}: {type(ex).__name__} {str(ex)[:100]}", flush=True)
            out[key] = {"error": str(ex)[:100]}
        json.dump(out, open(f"bench/finalbench_{tag}.json", "w"))
n_err = sum(1 for v in out.values() if "error" in v)
if n_err:
    print(f"WARNING: {n_err} run(s) FAILED: {sorted({k.rsplit('|', 1)[0] for k, v in out.items() if 'error' in v})}",
          file=sys.stderr, flush=True)
print("FINAL BENCH DONE", flush=True)
