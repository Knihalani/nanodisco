"""PPO baseline for continuous control comparison (Brax reference implementation)."""
import sys, time, pickle
import jax
# brax 0.14.2 references deprecated jax API removed in newer jax
if not hasattr(jax, "device_put_replicated"):
  jax.device_put_replicated = lambda x, devices: jax.device_put(x, devices[0] if isinstance(devices, (list, tuple)) else devices)
sys.path.insert(0, "/home/ubuntu/repos/nanodisco")
from brax.training.agents.ppo import train as ppo_train_mod
from brax import envs
import functools

env_name = sys.argv[1] if len(sys.argv) > 1 else "halfcheetah"
num_timesteps = int(sys.argv[2]) if len(sys.argv) > 2 else 5_000_000

import os
env = envs.get_environment(env_name, backend=os.environ.get("BRAX_BACKEND", "generalized"))
curves = []

def progress(num_steps, metrics):
  curves.append((num_steps, float(metrics.get("eval/episode_reward", 0.0))))
  print(f"ppo {env_name} steps {num_steps}: reward {curves[-1][1]:.1f}", flush=True)

t0 = time.time()
train_fn = functools.partial(
    ppo_train_mod.train, environment=env, num_timesteps=num_timesteps,
    num_evals=20, episode_length=1000, num_envs=256, batch_size=256,
    seed=0)
make_policy, params, _ = train_fn(progress_fn=progress)
dt = time.time() - t0
print(f"PPO {env_name} done in {dt:.0f}s ({num_timesteps/dt:,.0f} trans/s sys)")
pickle.dump({"curves": curves, "wall_time": dt, "params": params},
            open(f"artifacts/ppo_{env_name}.pkl", "wb"))
print("final curve:", curves[-3:])
