"""PPO with the same staged assist+gravity curriculum as the nano deployment:
chain of warm-started runs, env vars per stage (read at trace time).
Usage: python bench/ppo_curriculum.py outname [steps_per_stage]
"""
import os, sys, subprocess, pickle

def main():
  outname = sys.argv[1] if len(sys.argv) > 1 else "bfcurr"
  per = int(sys.argv[2]) if len(sys.argv) > 2 else 4_000_000
  fades = [1.0, 0.75, 0.5, 0.25, 0.0]
  warm = None
  for i, fade in enumerate(fades):
    env = dict(os.environ)
    env.update({
      "ASSIST_OFF": "1",
      "LAUNCH_SCRIPT_PATH": "/home/ubuntu/repos/nanodisco/artifacts/flip_script.npy",
      "LAUNCH_FADE": str(fade),
      "GRAVITY_SCALE": "1.0",
      "SYM_ACTIONS": "1",
      "CTRL_SCALE": "0.3", "RISE_SCALE": "2.0", "HEIGHT_SCALE": "2.0",
      "BRAX_BACKEND": os.environ.get("PPO_BACKEND", "generalized"),
      "XLA_PYTHON_CLIENT_MEM_FRACTION": "0.12",
    })
    ck = f"artifacts/ppo_scripted_stage{i}.pkl"
    args = ["/home/ubuntu/venvs/discorl/bin/python", "bench/ppo_clean.py", "backflip", str(per)]
    if warm:
      args.append(warm)
    # point output at stage ckpt via symlink naming: ppo_clean writes artifacts/ppo_clean_backflip.pkl
    print(f"=== stage {i}: launch fade {fade}", flush=True)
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
