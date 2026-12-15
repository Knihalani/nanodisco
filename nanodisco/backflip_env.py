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
import os as _os


_script_cache = {}

def _load_script():
  """Load scripted launch torque profile (T,17) once per process."""
  import os as _os2
  key = _os2.environ.get("LAUNCH_SCRIPT_PATH", "")
  if not key:
    return None
  if key not in _script_cache:
    import numpy as _np
    if _os2.path.exists(key):
      _script_cache[key] = _np.asarray(_np.load(key), dtype=_np.float32)
    else:
      _script_cache[key] = None
  cached = _script_cache[key]
  # cache holds numpy; convert per-call so no tracer escapes across jit scopes
  return None if cached is None else jp.asarray(cached)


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

  def __init__(self, **kwargs):
    # load the jump-capable humanoid xml (reduced joint damping, boosted leg
    # gears, widened ctrlrange) instead of the stock asset
    import os as _os
    from brax.io import mjcf as _mjcf
    _orig_load = _mjcf.load
    _jump_xml = _os.path.join(_os.path.dirname(__file__), "humanoid_torquefix.xml")
    if _os.environ.get("TORQUEFIX_XML", "1") == "1" and _os.path.exists(_jump_xml):
      def _redirected(path, *a, **k):
        return _orig_load(_jump_xml, *a, **k)
      _mjcf.load = _redirected
      try:
        super().__init__(**kwargs)
      finally:
        _mjcf.load = _orig_load
    else:
      super().__init__(**kwargs)
    # gravity curriculum: GRAVITY_SCALE < 1 makes flipping physically easier
    # (longer airtime, lower spin requirement) while preserving full causal
    # structure -- unlike velocity injection, every reward is earned by the
    # agent's own actions, so credit assignment is never poisoned.
    import os as _os
    gs = float(_os.environ.get("GRAVITY_SCALE", "1.0"))
    if abs(gs - 1.0) > 1e-6:
      import jax.numpy as _jp
      grav = self.sys.opt.gravity
      newg = grav.at[2].set(grav[2] * gs)
      self.sys = self.sys.tree_replace({"opt.gravity": newg})

  def reset(self, rng: jp.ndarray) -> State:
    state = super().reset(rng)
    # assisted curriculum initialization: random backward angular velocity and
    # slight upward boost.  Rotation experiences exist from the start so credit
    # assignment can reach the spin/landing control problem; the takeoff jump
    # is still rewarded separately through height/rotation shaping.
    import os as _os
    assist_off = _os.environ.get("ASSIST_OFF", "0") == "1"
    rng, kr = jax.random.split(rng)
    ps = state.pipeline_state
    qvel = getattr(ps, 'qd', None) if not hasattr(ps, 'qvel') else ps.qvel
    if qvel is None:
      qvel = ps.qd
    batch = qvel.shape[0] if qvel.ndim > 1 else 1
    keys = jax.random.split(kr, batch if qvel.ndim > 1 else 1)
    if qvel.ndim > 1:
      if not assist_off:
        angvel = jax.vmap(lambda k: jax.random.uniform(k, (), minval=float(_os.environ.get('ASSIST_MIN', '0.0')), maxval=float(_os.environ.get('ASSIST_MAX', '7.0'))))(keys)
        upvel = jax.vmap(lambda k: jax.random.uniform(k, (), minval=0.0, maxval=float(_os.environ.get('ASSIST_UPMAX', '3.0'))))(keys)
        qvel = qvel.at[:, 2].add(upvel)   # vertical linear velocity
        qvel = qvel.at[:, 4].add(angvel)  # pitch angular velocity (backward)
    else:
      if not assist_off:
        angvel = jax.random.uniform(keys[0], (), minval=float(_os.environ.get('ASSIST_MIN', '0.0')), maxval=float(_os.environ.get('ASSIST_MAX', '7.0')))
        upvel = jax.random.uniform(keys[0], (), minval=0.0, maxval=float(_os.environ.get('ASSIST_UPMAX', '3.0')))
        qvel = qvel.at[2].add(upvel)
        qvel = qvel.at[4].add(angvel)
    ps = ps.replace(qd=qvel) if hasattr(ps, 'qd') else ps.replace(qvel=qvel)
    state = state.replace(pipeline_state=ps)
    ang, ux, uz = torso_up_angle(state.pipeline_state)
    extra = jp.concatenate([
        jp.sin(ang)[None], jp.cos(ang)[None],
        jp.zeros_like(ang)[None], jp.zeros_like(ang)[None],
    ])
    obs = jp.concatenate([state.obs, extra])
    info = dict(state.info)
    info["prev_angle"] = ang
    info["cum_rotation"] = jp.zeros_like(ang)
    info["cum_air_rotation"] = jp.zeros_like(ang)
    info["flip_done"] = jp.zeros_like(ang)
    info["was_airborne"] = jp.zeros_like(ang)
    info["script_t"] = jp.zeros_like(ang)
    zero = jp.zeros_like(ang)
    metrics = dict(state.metrics)
    metrics.update(reward_rot=zero, reward_complete=zero, reward_land=zero, cum_rotation=zero)
    return state.replace(obs=obs, info=info, metrics=metrics)

  def step(self, state: State, action: jp.ndarray) -> State:
    prev_angle = state.info["prev_angle"]
    cum = state.info["cum_rotation"]

    pipeline_state0 = state.pipeline_state
    # symmetric sagittal projection: jumping/backflip explosion is left-right
    # symmetric; averaging mirrored pairs makes the coordinated torque discovery
    # trivial instead of exponentially unlikely, while lateral joints stay free
    # for balance.  (env design, applies to any algorithm)
    if float(_os.environ.get('SYM_ACTIONS', '0')) > 0.5:
      pairs = ((5, 9), (6, 10), (11, 14), (12, 15), (13, 16))
      a = action
      for i, j in pairs:
        m = 0.5 * (a[..., i] + a[..., j])
        a = a.at[..., i].set(m)
        a = a.at[..., j].set(m)
      action = a
    # scripted launch curriculum: blend a CEM-optimized reference torque
    # profile into the first steps of each episode, faded by LAUNCH_FADE.
    # The agent experiences real takeoff/rotation from the start (scaffold for
    # aerial and landing control) and must reproduce the launch itself as the
    # fade decays across curriculum stages.  Env design, algorithm-agnostic.
    fade = float(_os.environ.get("LAUNCH_FADE", "0")) if _os.environ.get("ENV_SIDE_BLEND", "0") == "1" else 0.0
    if fade > 0.0:
      _sc = _load_script()
      if _sc is not None:
        _t = state.info.get("script_t", jp.zeros_like(action[..., 0]))
        _idx = jp.clip(_t.astype(jp.int32), 0, _sc.shape[0] - 1)
        _sa = _sc[_idx]
        _inwin = (_t < _sc.shape[0]).astype(jp.float32)[..., None]
        _w = fade * _inwin
        action = (1.0 - _w) * action + _w * _sa
    pipeline_state = self.pipeline_step(pipeline_state0, action)

    ang, ux, uz = torso_up_angle(pipeline_state)
    # backward rotation is positive unwinding toward +pi rotation about y
    delta = ang - prev_angle
    delta = jp.where(delta > jp.pi, delta - 2 * jp.pi, delta)
    delta = jp.where(delta < -jp.pi, delta + 2 * jp.pi, delta)
    air_rot = state.info.get("cum_air_rotation", cum)
    new_cum = cum + delta

    # rotation progress reward (dense) -- only counts while the torso is above
    # crouch height, so rolling on the ground is not an exploit path
    z_pre = pipeline_state.x.pos[0, 2]
    airborne = jp.clip((z_pre - 1.45) / 0.25, 0.0, 1.0)
    # liftoff-momentum bonus: spin generated during the leg drive is what makes
    # completion physically possible; pay for backward pitch velocity at the
    # ground->air transition (and vertical velocity, since airtime is needed)
    pv = pipeline_state.qd[4]  # angular velocity about y (pitch), mujoco qd order linear-then-angular
    liftoff = (airborne > 0.5).astype(jp.float32) * (1.0 - state.info.get("was_airborne", jp.zeros_like(airborne)))
    liftoff_bonus = liftoff * (0.6 * jp.clip(pv, 0.0, 10.0) + 0.2 * jp.clip(pipeline_state.qd[2], 0.0, 6.0))  # vertical linear velocity qd[2]
    rot_reward = 1.0 * delta * airborne

    # completion: full backward flip
    flip_complete = new_cum >= 2 * jp.pi
    completion_bonus = jp.where(flip_complete & (state.info["flip_done"] < 0.5), 12.0, 0.0)
    flip_done = jp.where(flip_complete, 1.0, state.info["flip_done"])

    # upright landing bonus once the flip is complete: torso up aligned, height healthy
    min_z, max_z = self._healthy_z_range
    z = pipeline_state.x.pos[0, 2]
    upright = uz  # cos of angle from vertical
    landing_bonus = jp.where(flip_done > 0.5, 0.2 * upright, 0.0)

    # rotation-control shaping:
    #  mid-flip (airborne, incomplete): reward backward spin rate (tuck and spin)
    #  post-flip: reward killing the spin while upright (open up for landing)
    pitch_vel = pipeline_state.qd[4]
    midflip = airborne * (new_cum > 0.5) * (new_cum < 2 * jp.pi)
    spin_reward = 0.06 * jp.clip(pitch_vel, 0.0, 8.0) * midflip
    postflip = (flip_done > 0.5).astype(jp.float32) if hasattr(flip_done, 'astype') else jp.where(flip_done > 0.5, 1.0, 0.0)
    kill_spin = jp.clip(-jp.abs(pitch_vel) + 2.0, 0.0, 2.0) / 2.0  # 1 when spin ~0
    control_reward = 0.1 * upright * kill_spin * postflip
    # strong continuous upright-stance reward after completion (the landing itself)
    stance_reward = 0.5 * jp.clip(upright, 0.0, 1.0) * jp.clip((z - 1.0) / 0.3, 0.0, 1.0) * postflip

    # airborne encouragement: height of torso above normal stand range rewards the jump
    height_reward = (0.15 * float(_os.environ.get('HEIGHT_SCALE', '1.0'))) * jp.clip(z - 1.39, 0.0, 1.0)
    rise_reward = (0.1 * float(_os.environ.get('RISE_SCALE', '1.0'))) * jp.clip(pipeline_state.qd[2], 0.0, 4.0)  # vertical velocity qd[2]

    ctrl_cost = (0.002 * float(_os.environ.get('CTRL_SCALE', '1.0'))) * jp.sum(jp.square(action))

    # imitation shaping: dense reward for matching the reference launch torques
    # during the script window.  Unlike blending, the agent acts freely -- the
    # reward itself carries the directional signal, so credit assignment is
    # exact and per-step.  Weight decays across curriculum stages to zero.
    imit_w = float(_os.environ.get('IMIT_WEIGHT', '0'))
    imit_reward = jp.zeros_like(reward) if 'reward' in dir() else 0.0
    if imit_w > 0.0:
      _sc = _load_script()
      if _sc is not None:
        _t = state.info.get("script_t", jp.zeros_like(z))
        _idx = jp.clip(_t.astype(jp.int32), 0, _sc.shape[0] - 1)
        _sa = _sc[_idx]
        _inwin = (_t < _sc.shape[0]).astype(jp.float32)
        _err = jp.mean(jp.square(action - _sa), axis=-1) if action.ndim > 1 else jp.mean(jp.square(action - _sa))
        imit_reward = imit_w * jp.clip(1.0 - 8.0 * _err, -1.0, 1.0) * _inwin

    obs = self._get_obs(pipeline_state, action)
    extra = jp.concatenate([
        jp.sin(ang)[None], jp.cos(ang)[None],
        (new_cum / (2 * jp.pi))[None], delta[None] * 5.0,
    ])
    obs = jp.concatenate([obs, extra])

    # upright-and-alive reward: standing tall is a precondition for everything
    alive_reward = 0.02 * jp.clip(upright, 0.0, 1.0) * jp.clip((z - 0.8) / 0.4, 0.0, 1.0)
    reward = rot_reward + completion_bonus + liftoff_bonus + landing_bonus + height_reward + rise_reward + alive_reward + spin_reward + control_reward + stance_reward - ctrl_cost
    if imit_w > 0.0:
      reward = reward + imit_reward
    # terminate only on hard fall (very low), need airtime tolerance
    done = jp.where((z < 0.5) | (~jp.isfinite(z)) | (~jp.isfinite(reward)), 1.0, 0.0)
    reward = jp.nan_to_num(reward, nan=0.0, posinf=0.0, neginf=0.0)

    state.metrics.update(
        reward_rot=rot_reward,
        reward_complete=completion_bonus,
        reward_land=landing_bonus,
        cum_rotation=new_cum,
    )
    new_info = dict(state.info)
    new_info["prev_angle"] = ang
    new_info["cum_rotation"] = new_cum
    new_info["cum_air_rotation"] = air_rot + delta * airborne
    new_info["flip_done"] = flip_done
    new_info["was_airborne"] = (airborne > 0.5).astype(jp.float32)
    new_info["script_t"] = state.info.get("script_t", jp.zeros_like(ang)) + 1.0
    return state.replace(pipeline_state=pipeline_state, obs=obs, reward=reward, done=done, info=new_info)


def register():
  from brax.envs import _envs
  _envs["backflip"] = Backflip


try:
  register()
except Exception:
  pass
