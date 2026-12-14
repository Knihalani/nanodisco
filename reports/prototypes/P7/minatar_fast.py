"""Batch-native, bit-exact rewrites of gymnax MinAtar Freeway / Asterix / SpaceInvaders / Breakout.

Drop-in replacements for ``pixelenvs.make_env(name, batch, horizon)`` (same dict interface, same
gymnax ``EnvState`` carry, same RNG key derivation).  gymnax MinAtar is scalar per-entity Python logic that is
then vmapped (Freeway ~270 XLA kernels / ~195 KB per env step on the T4-proxy count); these rewrites operate on
[B] arrays directly (Freeway ~33 kernels / ~3.5 KB).  Outputs (obs, reward, done, full state incl. auto-reset)
are bitwise identical to ``gymnax==0.0.9`` (verified by bench/minatar_fast_check.py: trajectories + one-step
fuzz over random reachable states + end-to-end pixel fitness terms).

Exactness relies on invariants that hold for every state reachable from reset (e.g. Freeway car i is on row
i+1; an Asterix entity in slot i has y=i+1).  Hand-built unreachable states may differ.

Use via pixelenvs.make_env (env var ND_FAST_MINATAR); see pixelenvs.fast_minatar_mode().
"""
from __future__ import annotations

import jax
import jax.numpy as jnp
from gymnax.environments.minatar.freeway import EnvState as _fw_EnvState
from gymnax.environments.minatar.asterix import EnvState as _ax_EnvState
from gymnax.environments.minatar.space_invaders import EnvState as _si_EnvState
from gymnax.environments.minatar.breakout import EnvState as _bo_EnvState

VERIFIED_GYMNAX = "0.0.9"


# ====================================================================================================
# Freeway-MinAtar
# ====================================================================================================
_fw_SPEED, _fw_MAXT = 3, 2500
_fw_ACT = jnp.array([0, 2, 4])

def _fw_sample_cars(k):
  # identical RNG to gymnax: split -> randint(1,6) ; choice([-1,1]) == take(randint(0,2))
  ks, kd = jax.random.split(k)
  sp = jax.random.randint(ks, (8,), 1, 6)
  d = jnp.array([-1, 1])[jax.random.randint(kd, (8,), 0, 2)]
  return d * sp  # signed speed

def _fw_reset_state(sv):  # sv [B,8] signed speeds
  B = sv.shape[0]
  rows = jnp.broadcast_to(jnp.arange(1, 9, dtype=jnp.int32), (B, 8))
  cars = jnp.stack([jnp.zeros_like(sv), rows, jnp.abs(sv), sv], -1)
  z = jnp.zeros((B,), jnp.int32)
  return _fw_EnvState(pos=z + 9, cars=cars, move_timer=z + _fw_SPEED, time=z, terminal=jnp.zeros((B,), bool))

def _fw_render(s):
  c0, c1, c3 = s.cars[..., 0], s.cars[..., 1], s.cars[..., 3]
  pos3 = c3 > 0
  bx = pos3 * (c0 - 1) + (1 - pos3) * (c0 + 1)
  lo = bx < 0; hi = bx > 9
  bx = lo * 9 + (1 - lo) * bx
  bx = hi * 0 + (1 - hi) * bx
  a = jnp.abs(c3)
  tc = 2 * (a == 1) + 3 * (a == 2) + 4 * (a == 3) + 5 * (a == 4) + 6 * (a == 5)
  r = jnp.arange(10)[None, None, :, None, None]
  c = jnp.arange(10)[None, None, None, :, None]
  ch = jnp.arange(7)[None, None, None, None, :]
  e = lambda x: x[:, :, None, None, None]
  car = (r == e(c1)) & (c == e(c0)) & (ch == 1)
  trail = (r == e(c1)) & (c == e(bx)) & (ch == e(tc))
  obs = jnp.any(car | trail, axis=1)
  chick = (r[:, 0] == s.pos[:, None, None, None]) & (c[:, 0] == 4) & (ch[:, 0] == 0)
  return (obs | chick).astype(jnp.float32)

def _fw_step_batch(keys, s, action):
  ksr = jax.vmap(jax.random.split)(keys)           # [B,2,key]
  kstep, kreset = ksr[:, 0], ksr[:, 1]
  sv_win = jax.vmap(_fw_sample_cars)(kstep)
  sv_rst = jax.vmap(_fw_sample_cars)(kreset)
  # agent
  a = _fw_ACT[action]
  t0 = s.move_timer == 0
  up = (a == 2) & t0; dn = (a == 4) & t0; anyc = up | dn
  pos = (1 - anyc) * s.pos + up * jnp.maximum(0, s.pos - 1) + dn * jnp.minimum(9, s.pos + 1)
  mt = jnp.where(anyc, _fw_SPEED, s.move_timer)
  win = pos == 0
  reward = win.astype(jnp.float32)
  pos = jnp.where(win, 9, pos)
  cars = s.cars
  wc = cars.at[..., 2].set(jnp.abs(sv_win)).at[..., 3].set(sv_win)  # fuses
  cars = jnp.where(win[:, None, None], wc, cars)
  # cars (all 8 at once; car rows are distinct in 1..8 and pos reset is to 9, so
  # the sequential pos dependency collapses to an any())
  c0, c1, c2, c3 = cars[..., 0], cars[..., 1], cars[..., 2], cars[..., 3]
  P = pos[:, None]
  col1 = (c0 == 4) & (c1 == P)
  cc = c2 == 0
  g = c3 > 0
  n0 = jnp.where(cc, c0 + 1 * g - 1 * (1 - g), c0)
  n0 = jnp.where(cc & (n0 < 0), 9, n0)
  n0 = jnp.where(cc & (n0 > 9), 0, n0)
  col2 = cc & (n0 == 4) & (c1 == P)
  n2 = jnp.where(cc, jnp.abs(c3), c2 - 1)
  pos = jnp.where(jnp.any(col1 | col2, axis=1), 9, pos)
  cars = jnp.stack([n0, c1, n2, c3], -1)
  mt = mt - (mt > 0)
  time = s.time + 1
  done = time >= _fw_MAXT
  st = _fw_EnvState(pos=pos, cars=cars, move_timer=mt, time=time, terminal=done)
  rs = _fw_reset_state(sv_rst)
  ns = jax.tree.map(lambda x, y: jnp.where(done.reshape(done.shape + (1,) * (x.ndim - 1)), x, y), rs, st)
  return _fw_render(ns), ns, reward, done

def _fw_make_env(batch, horizon=20):
  def augment(obs, phase):
    return jnp.concatenate([obs.reshape((batch, -1)), phase[:, None]], axis=-1)
  def reset(rng):
    keys = jax.random.split(rng, batch)
    s = _fw_reset_state(jax.vmap(_fw_sample_cars)(keys))
    phase = jnp.zeros((batch,), jnp.float32)
    return (s, phase), augment(_fw_render(s), phase)
  def step(rng, carry, action):
    s, phase = carry
    obs, ns, r, done = _fw_step_batch(jax.random.split(rng, batch), s, action)
    nph = jnp.mod(phase + 1.0 / horizon, 1.0)
    nph = jnp.where(done, jnp.zeros_like(phase), nph)
    return (ns, nph), augment(obs, nph), r, done
  return {"name": "Freeway-MinAtar", "batch_size": batch, "num_actions": 3, "obs_dim": 701,
          "horizon": horizon, "reset": reset, "step": step}


# ====================================================================================================
# Asterix-MinAtar
# ====================================================================================================
_ax_RAMP_INT, _ax_SPAWN0, _ax_MOVE0, _ax_MAXT = 100, 10, 5, 1000

def _ax_spawn_draws(key):
  # identical to gymnax spawn_entity's RNG use (per lane, vmapped)
  k_lr, k_gold, k_slot = jax.random.split(key, 3)
  lr = jax.random.choice(k_lr, jnp.array([1, 0]))
  # == jax.random.choice(k_gold, [1,0], p=[1/3,2/3]) without the searchsorted while-loop:
  # same cumsum/uniform/r; searchsorted(side='left') == count(p_cuml < r)
  p_cuml = jnp.cumsum(jnp.array([1 / 3, 2 / 3], jnp.float32))
  r = p_cuml[-1] * (1 - jax.random.uniform(k_gold, (), dtype=p_cuml.dtype))
  gold = jnp.array([1, 0])[jnp.sum(p_cuml < r).astype(int)]
  order = jax.random.permutation(k_slot, jnp.arange(8))
  return lr, gold, order

def _ax_reset_state(B):
  z = jnp.zeros((B,), jnp.int32)
  return _ax_EnvState(player_x=z + 5, player_y=z + 5, shot_timer=z, spawn_speed=z + _ax_SPAWN0, spawn_timer=z + _ax_SPAWN0,
                  move_speed=z + _ax_MOVE0, move_timer=z + _ax_MOVE0, ramp_timer=z + _ax_RAMP_INT, ramp_index=z,
                  entities=jnp.zeros((B, 8, 5), jnp.int32), time=z, terminal=jnp.zeros((B,), bool))

def _ax_render(s):
  E = s.entities
  x0, x1, x2, x3, x4 = (E[..., i] for i in range(5))
  c = 3 * x3 + 1 * (1 - x3)
  ceff = c * x4 + 4 * (1 - x4)
  bx = (x0 - 1) * x2 + (x0 + 1) * (1 - x2)
  trail_ok = (bx >= 0) & (bx <= 9) & (x4 == 1)       # ch 4 is discarded; bx=-1 writes False (no-op)
  r = jnp.arange(10)[None, None, :, None, None]
  col = jnp.arange(10)[None, None, None, :, None]
  ch = jnp.arange(4)[None, None, None, None, :]
  e = lambda v: v[:, :, None, None, None]
  body = (r == e(x1)) & (col == e(x0)) & (ch == e(ceff))
  trail = (r == e(x1)) & (col == e(bx)) & (ch == 2) & e(trail_ok)
  obs = jnp.any(body | trail, axis=1)
  pl = (r[:, 0] == s.player_y[:, None, None, None]) & (col[:, 0] == s.player_x[:, None, None, None]) & (ch[:, 0] == 0)
  return (obs | pl).astype(jnp.float32)

def _ax_step_batch(keys, s, action):
  B = action.shape[0]
  kk = jax.vmap(jax.random.split)(keys)
  lr, gold, order = jax.vmap(_ax_spawn_draws)(kk[:, 0])     # key_reset unused: Asterix reset is deterministic
  # --- spawn (closed form of while_sample_slots: checks perm idx 1..7, never 0) ---
  perm_free = jnp.take_along_axis(s.entities[..., 4], order, axis=1)[:, 1:] == 0   # [B,7]
  anyf = jnp.any(perm_free, axis=1)
  j = jnp.where(anyf, jnp.argmax(perm_free, axis=1) + 1, 7)
  slot = jnp.take_along_axis(order, j[:, None], axis=1)[:, 0]
  free = anyf.astype(jnp.int32)
  ent = jnp.stack([(1 - lr) * 9, slot + 1, lr, gold, free], -1)                  # [B,5]
  now = s.spawn_timer == 0
  put = (jnp.arange(8)[None, :] == slot[:, None]) & now[:, None]
  E = jnp.where(put[..., None], ent[:, None, :], s.entities)
  spawn_timer = jnp.where(now, s.spawn_speed, s.spawn_timer)
  # --- agent ---
  a = action
  px = jnp.maximum(0, s.player_x - 1) * (a == 1) + jnp.minimum(9, s.player_x + 1) * (a == 3) + s.player_x * ((a != 1) & (a != 3))
  py = jnp.maximum(1, s.player_y - 1) * (a == 2) + jnp.minimum(8, s.player_y + 1) * (a == 4) + s.player_y * ((a != 2) & (a != 4))
  # --- entities: pass 1 collisions ---
  x0, x1, x3, x4 = E[..., 0], E[..., 1], E[..., 3], E[..., 4]
  P, Q = px[:, None], py[:, None]
  coll = (x0 == P) & (x1 == Q) & (x4 != 0)
  cg = coll & (x3 != 0)
  ce = coll & ((1 - x3) != 0)
  E = E * (1 - cg[..., None])
  reward = jnp.sum(cg, axis=1, dtype=jnp.int32)
  done = jnp.sum(ce, axis=1, dtype=jnp.int32)
  # --- pass 2 movement ---
  ttm = s.move_timer == 0
  move_timer = jnp.where(ttm, s.move_speed, s.move_timer)
  x0, x1, x2, x3, x4 = (E[..., i] for i in range(5))
  filled = x4 != 0
  m0 = jnp.where(filled, x0 + 1 * x2 - 1 * (1 - x2), x0)
  out = (m0 < 0) | (m0 > 9)
  xm = jnp.stack([m0, x1, x2, x3, x4], -1)
  row = xm * filled[..., None] * (1 - out[..., None])
  coll = (m0 == P) & (x1 == Q) & filled
  cg = coll & (x3 != 0)
  ce = coll & ((1 - x3) != 0)
  row = row * (1 - cg[..., None])
  T = ttm[:, None]
  E = jnp.where(T[..., None], row, E)
  reward = reward + jnp.sum(cg & T, axis=1, dtype=jnp.int32)
  done = done + jnp.sum(ce & T, axis=1, dtype=jnp.int32)
  term = done > 0
  # --- timers (verbatim elementwise) ---
  spawn_speed, move_speed, ramp_timer, ramp_index = s.spawn_speed, s.move_speed, s.ramp_timer, s.ramp_index
  spawn_timer = spawn_timer - 1
  move_timer = move_timer - 1
  ramp_cond = (spawn_speed > 1) | (move_speed > 1)
  timer_cond = ramp_cond & (ramp_timer >= 0)
  nramp_timer = jnp.where(timer_cond, ramp_timer - 1, _ax_RAMP_INT)
  adv = ramp_cond & jnp.logical_not(timer_cond)
  ms_cond = adv & (move_speed != 0) & ((ramp_index % 2) != 0)
  nmove_speed = move_speed - ms_cond
  nspawn_speed = spawn_speed - (adv & (spawn_speed > 1))
  nramp_index = ramp_index + adv
  time = s.time + 1
  d = (time >= _ax_MAXT) | term
  st = _ax_EnvState(player_x=px, player_y=py, shot_timer=s.shot_timer, spawn_speed=nspawn_speed, spawn_timer=spawn_timer,
                move_speed=nmove_speed, move_timer=move_timer, ramp_timer=nramp_timer, ramp_index=nramp_index,
                entities=E, time=time, terminal=term)
  rs = _ax_reset_state(B)
  ns = jax.tree.map(lambda x, y: jnp.where(d.reshape(d.shape + (1,) * (x.ndim - 1)), x, y), rs, st)
  return _ax_render(ns), ns, reward.astype(jnp.float32), d

def _ax_make_env(batch, horizon=20):
  def augment(obs, phase):
    return jnp.concatenate([obs.reshape((batch, -1)), phase[:, None]], axis=-1)
  def reset(rng):
    s = _ax_reset_state(batch); phase = jnp.zeros((batch,), jnp.float32)
    return (s, phase), augment(_ax_render(s), phase)
  def step(rng, carry, action):
    s, phase = carry
    obs, ns, r, done = _ax_step_batch(jax.random.split(rng, batch), s, action)
    nph = jnp.mod(phase + 1.0 / horizon, 1.0)
    nph = jnp.where(done, jnp.zeros_like(phase), nph)
    return (ns, nph), augment(obs, nph), r, done
  return {"name": "Asterix-MinAtar", "batch_size": batch, "num_actions": 5, "obs_dim": 401,
          "horizon": horizon, "reset": reset, "step": step}


# ====================================================================================================
# SpaceInvaders-MinAtar
# ====================================================================================================
_si_COOL, _si_MOVE_INT, _si_SHOT_INT, _si_MAXT = 5, 12, 10, 1000
_si_ACT = jnp.array([0, 1, 3, 5])
_si_R10 = jnp.arange(10)

def _si_reset_state(B):
  z = jnp.zeros((B,), jnp.int32); zm = jnp.zeros((B, 10, 10), jnp.float32)
  am = zm.at[:, 0:4, 2:9].set(1)
  return _si_EnvState(pos=z + 5, f_bullet_map=zm, e_bullet_map=zm, alien_map=am, alien_dir=z - 1,
                  enemy_move_interval=z + _si_MOVE_INT, alien_move_timer=z + _si_MOVE_INT, alien_shot_timer=z + _si_SHOT_INT,
                  ramp_index=z, shot_timer=z, ramping=jnp.ones((B,), bool), time=z, terminal=jnp.zeros((B,), bool))

def _si_render(s):
  B = s.pos.shape[0]
  am = s.alien_map != 0
  left = (s.alien_dir < 0)[:, None, None]
  can = (_si_R10[None, :, None] == 9) & (_si_R10[None, None, :] == s.pos[:, None, None])
  obs = jnp.stack([can, am, am & left, am & ~left, s.f_bullet_map != 0, s.e_bullet_map != 0], -1)
  return obs.astype(jnp.float32)

def _si_row9_at(m, pos):  # m[:, 9, pos]
  return jnp.sum(jnp.where(_si_R10[None, :] == pos[:, None], m[:, 9, :], 0), axis=1)

def _si_step_batch(keys, s, action):
  B = action.shape[0]
  a = _si_ACT[action]
  pos_c = lambda p: (_si_R10[None, :] == p[:, None])           # [B,10] one-hot over columns
  # --- agent ---
  fire = (a == 5) & (s.shot_timer == 0)
  fb = jnp.where((fire[:, None] & pos_c(s.pos))[:, None, :] & (_si_R10[None, :, None] == 9), 1.0, s.f_bullet_map)
  shot_timer = jnp.where(fire, _si_COOL, s.shot_timer)
  pos = jnp.where(a == 1, jnp.maximum(0, s.pos - 1), s.pos)
  pos = jnp.where(a == 3, jnp.minimum(9, pos + 1), pos)
  fb = jnp.roll(fb, -1, axis=1).at[:, 9, :].set(0)
  eb = jnp.roll(s.e_bullet_map, 1, axis=1).at[:, 0, :].set(0)
  terminal = s.terminal | (_si_row9_at(eb, s.pos) != 0)
  # --- aliens ---
  am = s.alien_map
  t1 = _si_row9_at(am, pos)
  move = s.alien_move_timer == 0
  nz = jnp.sum(am != 0, axis=(1, 2)).astype(jnp.int32)
  alien_move_timer = jnp.where(move, jnp.minimum(nz, s.enemy_move_interval), s.alien_move_timer)
  c1 = (jnp.sum(am[:, :, 0], axis=1) > 0) & (s.alien_dir < 0)
  c2 = (jnp.sum(am[:, :, 9], axis=1) > 0) & (s.alien_dir > 0)
  border = move & (c1 | c2)
  alien_dir = jnp.where(border, -1 * s.alien_dir, s.alien_dir)
  t2 = border & (jnp.sum(am[:, 9, :], axis=1) > 0)
  side = jnp.where((alien_dir < 0)[:, None, None], jnp.roll(am, -1, axis=2), jnp.roll(am, 1, axis=2))  # alien_dir in {-1,1}
  mv = jnp.where(border[:, None, None], jnp.roll(am, 1, axis=1), side)
  am = jnp.where(move[:, None, None], mv, am)
  t3 = move & (_si_row9_at(am, pos) != 0)
  terminal = terminal | ((t1 + t2 + t3) > 0)
  # --- shoot ---
  shot = s.alien_shot_timer == 0
  alien_shot_timer = jnp.where(shot, _si_SHOT_INT, s.alien_shot_timer)
  exist = jnp.sum(am, axis=1) > 0                                   # [B,10] per column
  rank = jnp.abs(_si_R10[None, :] - pos[:, None]) * 16 + _si_R10[None, :]     # stable argsort order of |j-pos|
  rank = jnp.where(exist, rank, 1 << 20)
  idx = jnp.argmin(rank, axis=1)
  anyex = jnp.any(exist, axis=1)
  colv = jnp.sum(jnp.where(_si_R10[None, None, :] == idx[:, None, None], am, 0.0), axis=2)   # am[:, :, idx]
  loc = jnp.max(colv * _si_R10[None, :].astype(jnp.float32), axis=1).astype(jnp.int32)
  loc = jnp.where(anyex, loc, 0); idx = jnp.where(anyex, idx, 0)
  upd = shot & anyex
  hit = upd[:, None, None] & (_si_R10[None, :, None] == loc[:, None, None]) & (_si_R10[None, None, :] == idx[:, None, None])
  eb = jnp.where(hit, 1.0, eb)
  kill = (am != 0) & (am == fb)
  reward = jnp.sum(kill, axis=(1, 2))
  am = am * (1 - kill)
  fb = fb * (1 - kill)
  # --- timers ---
  shot_timer = shot_timer - (shot_timer > 0)
  alien_move_timer = alien_move_timer - 1
  alien_shot_timer = alien_shot_timer - 1
  reset_map = jnp.sum(am != 0, axis=(1, 2)) == 0
  rr = reset_map & (s.enemy_move_interval > 6) & s.ramping
  emi = s.enemy_move_interval - rr
  ramp_index = s.ramp_index + rr
  am = jnp.where(reset_map[:, None, None], am.at[:, 0:4, 2:8].set(1), am)
  time = s.time + 1
  done = (time >= _si_MAXT) | terminal
  st = _si_EnvState(pos=pos, f_bullet_map=fb, e_bullet_map=eb, alien_map=am, alien_dir=alien_dir, enemy_move_interval=emi,
                alien_move_timer=alien_move_timer, alien_shot_timer=alien_shot_timer, ramp_index=ramp_index,
                shot_timer=shot_timer, ramping=s.ramping, time=time, terminal=done)
  rs = _si_reset_state(B)
  ns = jax.tree.map(lambda x, y: jnp.where(done.reshape(done.shape + (1,) * (x.ndim - 1)), x, y), rs, st)
  return _si_render(ns), ns, reward.astype(jnp.float32), done

def _si_make_env(batch, horizon=20):
  def augment(obs, phase):
    return jnp.concatenate([obs.reshape((batch, -1)), phase[:, None]], axis=-1)
  def reset(rng):
    s = _si_reset_state(batch); phase = jnp.zeros((batch,), jnp.float32)
    return (s, phase), augment(_si_render(s), phase)
  def step(rng, carry, action):
    s, phase = carry
    obs, ns, r, done = _si_step_batch(None, s, action)
    nph = jnp.mod(phase + 1.0 / horizon, 1.0)
    nph = jnp.where(done, jnp.zeros_like(phase), nph)
    return (ns, nph), augment(obs, nph), r, done
  return {"name": "SpaceInvaders-MinAtar", "batch_size": batch, "num_actions": 4, "obs_dim": 601,
          "horizon": horizon, "reset": reset, "step": step}


# ====================================================================================================
# Breakout-MinAtar
# ====================================================================================================
_bo_MAXT = 1000
_bo_ACT = jnp.array([0, 1, 3])
_bo_R10 = jnp.arange(10)
_bo_FLIP_Y = jnp.array([3, 2, 1, 0]); _bo_FLIP_X = jnp.array([1, 0, 3, 2]); _bo_FLIP_P = jnp.array([2, 3, 0, 1])

def _bo_tab(t, i):  # t[i] for small static table, as a select chain (no gather)
  out = jnp.zeros_like(i)
  for k in range(t.shape[0]):
    out = jnp.where(i == k, t[k], out)
  return out

def _bo_reset_state(keys):
  B = keys.shape[0]
  bs = jax.vmap(lambda k: jax.random.randint(k, (), 0, 2))(keys)   # == choice(key, [0,1], shape=())
  z = jnp.zeros((B,), jnp.int32)
  bx = jnp.where(bs == 0, 0, 9); bd = jnp.where(bs == 0, 2, 3)
  bm = jnp.zeros((B, 10, 10), jnp.float32).at[:, 1:4, :].set(1)
  return _bo_EnvState(ball_y=z + 3, ball_x=bx, ball_dir=bd, pos=z + 4, brick_map=bm, strike=jnp.zeros((B,), bool),
                  last_y=z + 3, last_x=bx, time=z, terminal=jnp.zeros((B,), bool))

def _bo_render(s):
  r = _bo_R10[None, :, None]; c = _bo_R10[None, None, :]
  e = lambda v: v[:, None, None]
  ch0 = (r == 9) & (c == e(s.pos))
  ch1 = (r == e(s.ball_y)) & (c == e(s.ball_x))
  ch2 = (r == e(s.last_y)) & (c == e(s.last_x))
  return jnp.stack([ch0, ch1, ch2, s.brick_map != 0], -1).astype(jnp.float32)

def _bo_step_batch(keys, s, action):
  B = action.shape[0]
  kk = jax.vmap(jax.random.split)(keys)
  rs = _bo_reset_state(kk[:, 1])
  a = _bo_ACT[action]
  pos = jnp.maximum(0, s.pos - 1) * (a == 1) + jnp.minimum(9, s.pos + 1) * (a == 3) + s.pos * ((a != 1) & (a != 3))
  last_x, last_y = s.ball_x, s.ball_y
  d = s.ball_dir
  nx = (s.ball_x - 1) * (d == 0) + (s.ball_x + 1) * (d == 1) + (s.ball_x + 1) * (d == 2) + (s.ball_x - 1) * (d == 3)
  ny = (s.ball_y - 1) * (d == 0) + (s.ball_y - 1) * (d == 1) + (s.ball_y + 1) * (d == 2) + (s.ball_y + 1) * (d == 3)
  bcx = (nx < 0) | (nx > 9)
  nx = jnp.where(bcx, 0 * (nx < 0) + 9 * (nx > 9), nx)
  d = jnp.where(bcx, _bo_tab(_bo_FLIP_X, s.ball_dir), s.ball_dir)
  # ball / brick
  reward = jnp.zeros((B,), jnp.float32)
  b1 = ny < 0
  ny = jnp.where(b1, 0, ny)
  d = jnp.where(b1, _bo_tab(_bo_FLIP_Y, d), d)   # gymnax reads the x-reflected dir here (state was replaced)
  bm = s.brick_map
  cell = (_bo_R10[None, :, None] == ny[:, None, None]) & (_bo_R10[None, None, :] == nx[:, None, None])        # scatter target (OOB row dropped)
  rcell = (_bo_R10[None, :, None] == jnp.clip(ny, 0, 9)[:, None, None]) & (_bo_R10[None, None, :] == nx[:, None, None])  # gather (clamped)
  val = jnp.sum(jnp.where(rcell, bm, 0.0), axis=(1, 2))
  toggle = (~b1) & (val == 1)
  sb = (~s.strike) & toggle
  reward = reward + sb * 1.0
  bm = jnp.where(sb[:, None, None] & cell, 0.0, bm)
  ny = jnp.where(sb, last_y, ny)
  d = jnp.where(sb, _bo_tab(_bo_FLIP_Y, d), d)
  bc = (~toggle) & (ny == 9)
  spawn = bc & (jnp.sum(bm != 0, axis=(1, 2)) == 0)
  bm = jnp.where(spawn[:, None, None], bm.at[:, 1:4, :].set(1), bm)
  r1 = bc & (s.ball_x == pos)
  d = jnp.where(r1, _bo_tab(_bo_FLIP_Y, d), d)
  ny = jnp.where(r1, last_y, ny)
  r2 = bc & (~r1) & (nx == pos)
  d = jnp.where(r2, _bo_tab(_bo_FLIP_P, d), d)
  ny = jnp.where(r2, last_y, ny)
  term = bc & (~r1) & (~r2)
  time = s.time + 1
  done = (time >= _bo_MAXT) | term
  st = _bo_EnvState(ball_y=ny, ball_x=nx, ball_dir=d, pos=pos, brick_map=bm, strike=toggle, last_y=last_y, last_x=last_x,
                time=time, terminal=done)
  ns = jax.tree.map(lambda x, y: jnp.where(done.reshape(done.shape + (1,) * (x.ndim - 1)), x, y), rs, st)
  return _bo_render(ns), ns, reward, done

def _bo_make_env(batch, horizon=20):
  def augment(obs, phase):
    return jnp.concatenate([obs.reshape((batch, -1)), phase[:, None]], axis=-1)
  def reset(rng):
    s = _bo_reset_state(jax.random.split(rng, batch)); phase = jnp.zeros((batch,), jnp.float32)
    return (s, phase), augment(_bo_render(s), phase)
  def step(rng, carry, action):
    s, phase = carry
    obs, ns, r, done = _bo_step_batch(jax.random.split(rng, batch), s, action)
    nph = jnp.mod(phase + 1.0 / horizon, 1.0)
    nph = jnp.where(done, jnp.zeros_like(phase), nph)
    return (ns, nph), augment(obs, nph), r, done
  return {"name": "Breakout-MinAtar", "batch_size": batch, "num_actions": 3, "obs_dim": 401,
          "horizon": horizon, "reset": reset, "step": step}


# ====================================================================================================
# registry + packed-carry wrapper
# ====================================================================================================
FAST_ENVS = {"Freeway-MinAtar": _fw_make_env, "Asterix-MinAtar": _ax_make_env,
             "SpaceInvaders-MinAtar": _si_make_env, "Breakout-MinAtar": _bo_make_env}
# batched one-step functions (keys[B], EnvState[B], action[B]) -> (obs, state, reward, done); for tests
STEP_BATCH = {"Freeway-MinAtar": _fw_step_batch, "Asterix-MinAtar": _ax_step_batch,
              "SpaceInvaders-MinAtar": _si_step_batch, "Breakout-MinAtar": _bo_step_batch}


def _packed(make_env):
  """Carry all [B] int/bool state fields as one int32 [B,n] array (fewer while-loop carry copies,
  ~4-8 fewer kernels/step).  unpack(pack(s)) == s exactly.  Changes the carry pytree (env['unpack']
  recovers the gymnax EnvState), so it is opt-in."""
  def split(s):
    leaves, tdef = jax.tree.flatten(s)
    return leaves, tdef, [i for i, x in enumerate(leaves) if x.ndim == 1]

  def pack(s):
    leaves, _, small = split(s)
    return (jnp.stack([leaves[i].astype(jnp.int32) for i in small], -1),
            [x for i, x in enumerate(leaves) if i not in small])

  def wrapped(batch, horizon=20):
    base = make_env(batch, horizon)
    (s0, _), _ = jax.eval_shape(base["reset"], jax.random.PRNGKey(0))
    leaves0, tdef, small = split(s0)
    dts = [x.dtype for x in leaves0]

    def unpack(p):
      P, big = p
      bi = iter(big)
      return jax.tree.unflatten(tdef, [P[:, small.index(i)].astype(dts[i]) if i in small else next(bi)
                                       for i in range(len(leaves0))])

    def reset(rng):
      (s, ph), o = base["reset"](rng)
      return (pack(s), ph), o

    def step(rng, carry, action):
      p, ph = carry
      (ns, nph), o, r, d = base["step"](rng, (unpack(p), ph), action)
      return (pack(ns), nph), o, r, d

    e = dict(base)
    e.update(reset=reset, step=step, unpack=unpack)
    return e
  return wrapped


def make_fast_env(name: str, batch: int, horizon: int = 20, packed: bool = False):
  mk = FAST_ENVS[name]
  return (_packed(mk) if packed else mk)(batch, horizon)
