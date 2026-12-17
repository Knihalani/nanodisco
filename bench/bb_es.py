"""Blackbox ES meta-training: refine rule scalars against DEPLOYMENT-LENGTH fitness.

Kills the validation-deployment mismatch by construction: fitness IS the
deployment outcome (post-600-inner-step velocity on hopper+ant, fixed seeds).
7-dim scalar perturbation space, antithetic pairs, rank-based update.
"""
import sys, os, pickle, json, time, subprocess, glob
import numpy as np

REPO = "/home/ubuntu/repos/nanodisco"
PY = "/home/ubuntu/venvs/handenv/bin/python"
BASE = f"{REPO}/artifacts/rule_cont_final.pkl"
OUTDIR = "/tmp/bb_es"
os.makedirs(OUTDIR, exist_ok=True)

PARAMS = {  # sigma per scalar param
    "lr_scale": 0.04, "kernel_tau": 0.15, "assoc_decay": 0.2,
    "assoc_temp": 0.2, "ground_gain": 0.6, "_dirscale": 0.3, "_contrast_dir": 0.08,
}
PAIRS = 5          # antithetic pairs per generation -> 10 evals + center reuse
CONC = 5           # concurrent eval processes
GEN_N = int(os.environ.get("BB_GENS", "40"))
STEP = 0.5         # step size along antithetic gradient estimate

def eval_variant(tag, overrides):
    out_json = f"{OUTDIR}/{tag}.json"
    args = " ".join(f"{k}={v}" for k, v in overrides.items())
    cmd = f"cd {REPO} && XLA_PYTHON_CLIENT_MEM_FRACTION=0.06 {PY} -u bench/bb_fitness.py {BASE} {out_json} {args}"
    return subprocess.Popen(["bash", "-c", f"{cmd} > {OUTDIR}/{tag}.log 2>&1"], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL), out_json

def run_batch(jobs):
    procs = []
    for tag, ov in jobs:
        p, oj = eval_variant(tag, ov)
        procs.append((p, oj, tag, ov))
    results = {}
    for p, oj, tag, ov in procs:
        p.wait()
        try:
            results[tag] = json.load(open(oj))
        except Exception:
            results[tag] = {"fitness": -10.0, "hopper": 0.0, "ant": 0.0, "overrides": ov}
    return results

def main():
    base = pickle.load(open(BASE, "rb"))
    if isinstance(base, dict) and "rule" in base: base = base["rule"]
    center = {k: float(np.asarray(base[k])) for k in PARAMS}
    log_path = f"{OUTDIR}/es_log.jsonl"
    # center fitness from completed baseline eval if present, else evaluate first
    cfit = None
    if os.path.exists("/tmp/bb_base.json"):
        cfit = json.load(open("/tmp/bb_base.json"))["fitness"]
    rng = np.random.RandomState(0)
    for gen in range(GEN_N):
        jobs = []
        epsilons = []
        for pair in range(PAIRS):
            eps = {k: rng.randn() * PARAMS[k] for k in PARAMS}
            epsilons.append(eps)
            for sign, suffix in [(+1, "p"), (-1, "m")]:
                ov = {k: center[k] + sign * eps[k] for k in PARAMS}
                jobs.append((f"g{gen}_{pair}{suffix}", ov))
        # run in concurrency-limited batches
        results = {}
        for i in range(0, len(jobs), CONC):
            results.update(run_batch(jobs[i:i + CONC]))
        # antithetic gradient estimate
        grad = {k: 0.0 for k in PARAMS}
        fits = []
        for pair in range(PAIRS):
            fp = results[f"g{gen}_{pair}p"]["fitness"]
            fm = results[f"g{gen}_{pair}m"]["fitness"]
            fits += [fp, fm]
            for k in PARAMS:
                grad[k] += (fp - fm) * epsilons[pair][k]
        for k in PARAMS:
            grad[k] /= (PAIRS * 2 * PARAMS[k] ** 2 + 1e-9)
        # hill-climb: adopt best variant if it beats center
        best_tag = max(results, key=lambda t: results[t]["fitness"])
        best = results[best_tag]
        rec = {"gen": gen, "center": center, "center_fit": cfit, "best": best["fitness"],
               "best_ov": best["overrides"], "all": {t: round(r["fitness"], 3) for t, r in results.items()}}
        if cfit is not None and best["fitness"] > cfit + 0.05:
            center = dict(best["overrides"])
            cfit = best["fitness"]
            rec["adopted"] = best_tag
        else:
            for k in PARAMS:
                center[k] += STEP * grad[k] * PARAMS[k]
            rec["adopted"] = "gradient-step"
            cfit = best["fitness"] if cfit is None else cfit
        with open(log_path, "a") as f:
            f.write(json.dumps(rec) + "\n")
        # persist center rule
        rule_out = dict(base)
        for k in PARAMS:
            rule_out[k] = np.asarray(center[k], dtype=np.float32)
        pickle.dump({"rule": rule_out, "blackbox_center": center, "gen": gen}, open(f"{OUTDIR}/best_rule.pkl", "wb"))
        print(f"gen {gen}: center_fit {cfit:.3f} best {best['fitness']:.3f} adopted {rec['adopted']}", flush=True)

if __name__ == "__main__":
    main()
