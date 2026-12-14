"""Humanoid backflip environment (Brax positional backend).

Task: perform a full backward pitch rotation (backflip) and land upright.
Reward:
  * rotation progress: positive delta in cumulative backward rotation angle
  * completion bonus when cumulative rotation exceeds 2pi
  * upright landing bonus: torso up-vector aligned with world up at episode end
  * small control cost
Observations: standard humanoid obs + torso pitch angle (sin,cos), cumulative
rotation fraction, and pitch angular velocity.
"""

from __future__ import annotations

import jax
import jax.numpy as jp
from brax.envs.humanoid import Humanoid
from brax.envs.base import State


def torso_up_angle(pipeline_state):
  """Pitch angle of the torso in the sagittal plane from its up vector.

  The torso local z axis in world coordinates, projected onto the world XZ
  plane: angle measured from upright, positive backward (toward -x rotation
  about the lateral y axis).
  """
  rot = pipeline_state.x.rot[0]  # quaternion (w, x, y, z) of torso root
  w, x, y, z = rot[0], rot[1], rot[2], rot[3]
  # world direction of torso local +z (up) axis
  ux = 2.0 * (x * z + w * y)
  uz = 1.0 - 2.0 * (x * x + y * y)
  return jp.arctan2(ux, uz), ux, uz


class Backflip(Humanoid):
  """Humanoid backflip task."""

  def reset(self, rng: jp.ndarray) -> State:
    state = super().reset(rng)
    ang, ux, uz = torso_up_angle(state.pipeline_state)
    extra = jp.concatenate([
        jp.sin(ang)[None], jp.cos(ang)[None],
        jp.zeros_like(ang)[None], jp.zeros_like(ang)[None],
    ])
    obs = jp.concatenate([state.obs, extra])
    info = dict(state.info)
    info["prev_angle"] = ang
    info["cum_rotation"] = jp.zeros_like(ang)
    info["flip_done"] = jp.zeros_like(ang)
    zero = jp.zeros_like(ang)
    metrics = dict(state.metrics)
    metrics.update(reward_rot=zero, reward_complete=zero, reward_land=zero, cum_rotation=zero)
    return state.replace(obs=obs, info=info, metrics=metrics)

  def step(self, state: State, action: jp.ndarray) -> State:
    prev_angle = state.info["prev_angle"]
    cum = state.info["cum_rotation"]

    pipeline_state0 = state.pipeline_state
    pipeline_state = self.pipeline_step(pipeline_state0, action)

    ang, ux, uz = torso_up_angle(pipeline_state)
    # backward rotation is positive unwinding toward +pi rotation about y
    delta = ang - prev_angle
    delta = jp.where(delta > jp.pi, delta - 2 * jp.pi, delta)
    delta = jp.where(delta < -jp.pi, delta + 2 * jp.pi, delta)
    new_cum = cum + delta

    # rotation progress reward (dense): encourage backward rotation
    rot_reward = 2.0 * delta

    # completion: full backward flip
    flip_complete = new_cum >= 2 * jp.pi
    completion_bonus = jp.where(flip_complete & (state.info["flip_done"] < 0.5), 10.0, 0.0)
    flip_done = jp.where(flip_complete, 1.0, state.info["flip_done"])

    # upright landing bonus once the flip is complete: torso up aligned, height healthy
    min_z, max_z = self._healthy_z_range
    z = pipeline_state.x.pos[0, 2]
    upright = uz  # cos of angle from vertical
    landing_bonus = jp.where(flip_done > 0.5, 2.0 * upright, 0.0)

    # airborne encouragement: height of torso above normal stand range rewards the jump
    height_reward = jp.clip(z - 1.4, 0.0, 1.0)

    ctrl_cost = 0.1 * jp.sum(jp.square(action))

    obs = self._get_obs(pipeline_state, action)
    extra = jp.concatenate([
        jp.sin(ang)[None], jp.cos(ang)[None],
        (new_cum / (2 * jp.pi))[None], delta[None] * 5.0,
    ])
    obs = jp.concatenate([obs, extra])

    reward = rot_reward + completion_bonus + landing_bonus + height_reward - ctrl_cost
    # terminate only on hard fall (very low), need airtime tolerance
    done = jp.where(z < 0.5, 1.0, 0.0)

    state.metrics.update(
        reward_rot=rot_reward,
        reward_complete=completion_bonus,
        reward_land=landing_bonus,
        cum_rotation=new_cum,
    )
    new_info = dict(state.info)
    new_info["prev_angle"] = ang
    new_info["cum_rotation"] = new_cum
    new_info["flip_done"] = flip_done
    return state.replace(pipeline_state=pipeline_state, obs=obs, reward=reward, done=done, info=new_info)


def register():
  from brax.envs import _envs
  _envs["backflip"] = Backflip


try:
  register()
except Exception:
  pass
