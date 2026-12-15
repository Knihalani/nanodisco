"""PPO with the same staged assist+gravity curriculum as the nano deployment:
chain of warm-started runs, env vars per stage (read at trace time).
Usage: python bench/ppo_curriculum.py outname [steps_per_stage]
"""
import os, sys, subprocess, pickle

def main():
  outname = sys.argv[1] if len(sys.argv) > 1 else "bfcurr"
  per = int(sys.argv[2]) if len(sys.argv) > 2 else 4_000_000
  stages = [(5.0, 0.55), (3.9, 0.66), (2.8, 0.78), (1.6, 0.89), (0.0, 1.0)]
  warm = None
  for i, (amax, grav) in enumerate(stages):
    env = dict(os.environ)
    env.update({
      "ASSIST_MIN": str(amax * 0.6), "ASSIST_MAX": str(amax),
      "ASSIST_UPMAX": str(0.0 if amax == 0.0 else 2.0 * (1 - i / 4) + 0.3 * (i / 4)),
      "GRAVITY_SCALE": str(grav),
      "CTRL_SCALE": "0.3", "RISE_SCALE": "3.0", "HEIGHT_SCALE": "3.0",
      "BRAX_BACKEND": "mjx", "XLA_PYTHON_CLIENT_MEM_FRACTION": "0.12",
    })
    ck = f"artifacts/ppo_curr_stage{i}.pkl"
    args = ["/home/ubuntu/venvs/discorl/bin/python", "bench/ppo_clean.py", "backflip", str(per)]
    if warm:
      args.append(warm)
    # point output at stage ckpt via symlink naming: ppo_clean writes artifacts/ppo_clean_backflip.pkl
    print(f"=== stage {i}: assist<={amax} grav {grav}", flush=True)
    r = subprocess.run(args, env=env, cwd="/home/ubuntu/repos/nanodisco")
    src = "artifacts/ppo_clean_backflip.pkl"
    if os.path.exists(src):
      os.replace(src, ck)
      warm = ck
    else:
      print("no artifact produced; aborting", flush=True)
      return
  # final artifact
  import shutil
  shutil.copy(warm, f"artifacts/ppo_{outname}.pkl")
  print("done ->", f"artifacts/ppo_{outname}.pkl", flush=True)

if __name__ == "__main__":
  main()
