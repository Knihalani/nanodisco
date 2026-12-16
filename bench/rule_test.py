"""Rapid rule-quality test: does a meta-rule produce locomotion learning in deployment?

One command answers the only question that matters for continuous transfer:
deploy the rule on a brax env for a fixed sample budget at production batch,
then strict-eval the final policy over full episodes and print speed/reward.

Usage: python bench/rule_test.py <rule.pkl> [env] [inner_steps] [batch]
"""
import sys
import time
import subprocess
import os

def main():
  rule = sys.argv[1] if len(sys.argv) > 1 else "artifacts/contbptt6_best.pkl"
  env = sys.argv[2] if len(sys.argv) > 2 else "halfcheetah"
  steps = int(sys.argv[3]) if len(sys.argv) > 3 else 1000
  batch = int(sys.argv[4]) if len(sys.argv) > 4 else 512
  out = f"/tmp/ruletest_{os.path.basename(rule).replace('.pkl','')}_{env}.pkl"
  envvars = dict(os.environ)
  envvars.update({
    "DSTAGES": "1", "DEPOCHS": "2", "DINNER_LR": os.environ.get("RT_INNER_LR", "1e-2"), "DSEG": "250", "DPROBES": "16",
    "BRAX_BACKEND": "spring", "XLA_PYTHON_CLIENT_MEM_FRACTION": "0.20",
    "XLA_FLAGS": "--xla_gpu_enable_command_buffer=",
  })
  t0 = time.time()
  r = subprocess.run(
    ["/home/ubuntu/venvs/discorl/bin/python", "bench/cont_deploy.py", env, rule, out, str(steps), str(batch)],
    cwd="/home/ubuntu/repos/nanodisco", env=envvars,
    capture_output=True, text=True, timeout=3000)
  deploy_t = time.time() - t0
  print(f"deploy: {deploy_t:.0f}s", flush=True)
  for line in r.stdout.splitlines():
    if "samples/s" in line or "done" in line:
      print(" ", line.strip(), flush=True)
  if not os.path.exists(out + ".stage0") and not os.path.exists(out):
    print("DEPLOY FAILED", r.stdout[-500:], r.stderr[-300:], flush=True)
    return
  # unwrap object-array agent and strict eval on cpu
  import pickle
  import numpy as np
  src = out if os.path.exists(out) else out + ".stage0"
  art = pickle.load(open(src, "rb"))
  def unwrap(x):
    if isinstance(x, np.ndarray) and x.dtype == object:
      if x.ndim == 0:
        return unwrap(x.item())
      return [unwrap(e) for e in x]
    if isinstance(x, dict):
      return {k: unwrap(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
      return [unwrap(e) for e in x]
    return x
  art["agent"] = {k: unwrap(v) for k, v in art["agent"].items()}
  fixed = src + ".fixed"
  pickle.dump(art, open(fixed, "wb"))
  envvars2 = dict(os.environ)
  envvars2.update({"EVAL_ENV": env, "EVAL_BACKEND": "spring", "JAX_PLATFORMS": "cpu"})
  r2 = subprocess.run(
    ["/home/ubuntu/venvs/discorl/bin/python", "bench/cont_eval.py", fixed, "nano"],
    cwd="/home/ubuntu/repos/nanodisco", env=envvars2,
    capture_output=True, text=True, timeout=1200)
  print(f"strict eval ({env}):", flush=True)
  for line in r2.stdout.splitlines():
    if any(k in line for k in ("reward_per_step", "speed_mean", "speed_max", "total_reward", "episode_len")):
      print(" ", line.strip(), flush=True)

if __name__ == "__main__":
  main()
