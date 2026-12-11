"""Disco103 benchmark runner: single-device port of the upstream eval colab loop.

Measures learning curve (avg episode return vs environment interactions),
wall-clock training time, and throughput, on any gymnax env via the adapter.
"""
import sys, time, collections
import numpy as np
sys.path.insert(0, "/home/ubuntu/repos/disco_rl_upstream")
sys.path.insert(0, "/home/ubuntu/repos/nanodisco/bench")

import chex
import jax
import jax.numpy as jnp
import rlax

from disco_rl import types, utils, agent as agent_lib
from disco_rl.environments import base as base_env
from disco_rl.environments import jittable_envs
from disco_rl.environments.wrappers import batched_jittable_env as bje
from ml_collections import config_dict

import disco_gymnax_adapter

axis_name = 'i'


def unflatten_params(flat_params):
  params = {}
  for key_wb in flat_params:
    key = '/'.join(key_wb.split('/')[:-1])
    params[key] = {'b': flat_params[f'{key}/b'], 'w': flat_params[f'{key}/w']}
  return params


def get_gymnax_env(name, batch_size):
  return bje.BatchedJittableEnvironment(
      env_class=lambda: disco_gymnax_adapter.GymnaxDiscoEnv(name),
      batch_size=batch_size,
      env_settings=config_dict.ConfigDict({}),
  )


def unroll_actor_scan(params, actor_state, ts, env_state, rng, env, rollout_len, agent):
  def _single_step(carry, step_rng):
    env_state, ts, actor_state = carry
    actor_timestep, actor_state = agent.actor_step(params, step_rng, ts, actor_state)
    env_state, ts = env.step(env_state, actor_timestep.actions)
    return (env_state, ts, actor_state), actor_timestep
  (env_state, ts, actor_state), actor_rollout = jax.lax.scan(
      _single_step, (env_state, ts, actor_state), jax.random.split(rng, rollout_len))
  actor_rollout = types.ActorRollout.from_timestep(actor_rollout)
  return actor_rollout, actor_state, ts, env_state


def accumulate_rewards(acc_rewards, x):
  rewards, discounts = x
  def _step_fn(acc, x):
    rewards, discounts = x
    acc = acc + rewards
    return acc * discounts, acc
  return jax.lax.scan(_step_fn, acc_rewards, (rewards, discounts))


class SimpleReplayBuffer:
  def __init__(self, capacity, seed):
    self.buffer = collections.deque(maxlen=capacity)
    self.np_rng = np.random.default_rng(seed)
  def add(self, rollout):
    rollout = jax.device_get(rollout)
    split_tree = rlax.tree_split_leaves(rollout, axis=1)
    self.buffer.extend(split_tree)
  def sample(self, batch_size):
    indices = self.np_rng.integers(len(self.buffer), size=batch_size)
    return utils.tree_stack([self.buffer[i] for i in indices], axis=1)
  def __len__(self):
    return len(self.buffer)


def make_greedy_probe(agent, env, rollout_steps=400):
  """Jitted greedy-policy probe: mean reward/step over a rollout with argmax actions."""
  import distrax
  def probe(params, actor_state, ts, env_state, rng):
    def _step(carry, step_rng):
      env_state, ts, actor_state, tot = carry
      import dm_env
      should_reset = ts.step_type == dm_env.StepType.LAST
      agent_outs, next_actor_state = agent._network.one_step(
          params, actor_state, ts.observation, should_reset)
      actions = jnp.argmax(agent_outs['logits'], axis=-1).astype(jnp.int32)
      env_state, ts = env.step(env_state, actions)
      tot = tot + ts.reward
      return (env_state, ts, next_actor_state, tot), None
    init_tot = jnp.zeros((env.batch_size,))
    (env_state, ts, actor_state, tot), _ = jax.lax.scan(
        _step, (env_state, ts, actor_state, init_tot), jax.random.split(rng, rollout_steps))
    return jnp.sum(tot) / (env.batch_size * rollout_steps)
  return jax.jit(probe)


def run_bench(env_name, num_steps=1000, seed=0, batch_size=64, rollout_len=29,
              replay_ratio=32, log_every=50, step0=0):
  """Returns dict with interactions array, returns curve, wall time, final metrics."""
  rng_key = jax.random.PRNGKey(seed)
  env = get_gymnax_env(env_name, batch_size // replay_ratio)
  num_envs = env.batch_size

  agent_settings = agent_lib.get_settings_disco()
  agent_settings.net_settings.name = 'mlp'
  agent_settings.net_settings.net_args = dict(
      dense=(512, 512), model_arch_name='lstm', head_w_init_std=1e-2,
      model_kwargs=dict(head_mlp_hiddens=(128,), lstm_size=128))
  agent_settings.learning_rate = 1e-2

  agent = agent_lib.Agent(
      agent_settings=agent_settings,
      single_observation_spec=env.single_observation_spec(),
      single_action_spec=env.single_action_spec(),
      batch_axis_name=None)

  flat = np.load("/home/ubuntu/repos/disco_rl_upstream/disco_rl/update_rules/weights/disco_103.npz")
  update_rule_params = unflatten_params(flat)
  # cast numpy to jnp
  update_rule_params = jax.tree.map(jnp.array, update_rule_params)

  buffer = SimpleReplayBuffer(capacity=1024, seed=17)
  env_state, ts = env.reset(rng_key)
  learner_state = agent.initial_learner_state(rng_key)
  actor_state = agent.initial_actor_state(rng_key)

  actor_step_jit = jax.jit(agent.actor_step)
  learner_step_jit = jax.jit(agent.learner_step, static_argnums=(5,))
  unroll_jit = jax.jit(lambda p, ast, ts_, es, rng: unroll_actor_scan(p, ast, ts_, es, rng, env, rollout_len, agent))
  acc_jit = jax.jit(accumulate_rewards)

  probe_env = get_gymnax_env(env_name, num_envs)
  probe = make_greedy_probe(agent, probe_env)
  probe_rng_key = jax.random.PRNGKey(seed + 77)
  probe_env_state, probe_ts = probe_env.reset(probe_rng_key)
  probe_actor_state = agent.initial_actor_state(probe_rng_key)

  acc_rewards = jnp.zeros((num_envs,))
  total_steps = step0
  curve = []
  greedy_curve = []
  t_start = time.time()
  compile_done = None
  for step in range(num_steps):
    rng_key, rng_actor, rng_learner = jax.random.split(rng_key, 3)
    actor_rollout, actor_state, ts, env_state = unroll_jit(
        learner_state.params, actor_state, ts, env_state, rng_actor)
    if compile_done is None:
      compile_done = time.time()
    buffer.add(actor_rollout)
    total_steps += int(np.prod(actor_rollout.rewards.shape))
    acc_rewards, returns = acc_jit(acc_rewards, (actor_rollout.rewards, actor_rollout.discounts))
    if len(buffer) >= batch_size:
      learner_rollout = buffer.sample(batch_size)
      learner_state, _, metrics = learner_step_jit(
          rng_learner, learner_rollout, learner_state, actor_state, update_rule_params, False)
    if (step + 1) % log_every == 0 or step == 0:
      rr = jax.device_get(returns)
      disc = jax.device_get(actor_rollout.discounts)
      rew = jax.device_get(actor_rollout.rewards)
      curve.append((int(total_steps), float(np.mean(rew)), time.time() - t_start))
      probe_rng_key, prk = jax.random.split(probe_rng_key)
      g = float(probe(learner_state.params, probe_actor_state, probe_ts, probe_env_state, prk))
      greedy_curve.append((int(total_steps), g, time.time() - t_start))
      print(f"step {step+1}/{num_steps} interactions {total_steps} meanrew {np.mean(rew):.3f} greedy {g:.4f} elapsed {time.time()-t_start:.0f}s", flush=True)
  total_time = time.time() - t_start
  return {
      "env": env_name,
      "curve": curve,
      "greedy_curve": greedy_curve,
      "total_interactions": int(total_steps),
      "wall_time_s": total_time,
      "compile_time_s": (compile_done - t_start) if compile_done else None,
      "throughput_trans_s": int(total_steps) / total_time,
  }


if __name__ == "__main__":
  env_name = sys.argv[1] if len(sys.argv) > 1 else "Breakout-MinAtar"
  steps = int(sys.argv[2]) if len(sys.argv) > 2 else 200
  out = run_bench(env_name, num_steps=steps)
  print("throughput", round(out["throughput_trans_s"], 1), "trans/s")
