"""Render LeapHand cube-manipulation rollouts (nano agent artifact) to mp4."""
import os, sys, pickle
sys.path.insert(0, "/home/ubuntu/repos/nanodisco")
import numpy as np
import jax, jax.numpy as jnp


def main():
  pkl_path, out_mp4 = sys.argv[1], sys.argv[2]
  steps = int(sys.argv[3]) if len(sys.argv) > 3 else 400
  seed = int(sys.argv[4]) if len(sys.argv) > 4 else 0
  import mujoco_playground
  from mujoco_playground import manipulation
  from mujoco_playground._src import mjx_env
  from nanodisco import agent_cont

  import os as _os
  envname = _os.environ.get("VIDEO_ENV", "LeapCubeRotateZAxis")
  try:
    env = manipulation.load(envname, config_overrides={"impl": "jax"})
  except Exception:
    from mujoco_playground import locomotion
    env = locomotion.load(envname, config_overrides={"impl": "jax"})
  art = pickle.load(open(pkl_path, "rb"))
  params = art["agent"] if isinstance(art, dict) and "agent" in art else art
  act_dim = env.action_size

  def step_fn(carry, r):
    s, h, phase = carry
    obs = s.obs["state"] if isinstance(s.obs, dict) else s.obs
    obs = jnp.concatenate([obs.reshape((1, -1)), jnp.full((1, 1), phase, dtype=jnp.float32)], axis=-1)
    out, nh = agent_cont.forward(params, h, obs, act_dim)
    a = out["mu"][0]
    ns = env.step(s, a)
    reward = ns.reward
    return (ns, nh, phase + 1.0 / 20), (ns, reward)

  s0 = env.reset(jax.random.PRNGKey(seed))
  h0 = agent_cont.initial_state(1, 96)
  _, (states, rews) = jax.jit(lambda c, rs: jax.lax.scan(step_fn, c, rs))(
      (s0, h0, 0.0), jax.random.split(jax.random.PRNGKey(1), steps))

  traj = [jax.tree.map(lambda x: np.asarray(x)[i] if isinstance(x, jnp.ndarray) and x.ndim > 0 else x, states) for i in range(steps)]
  # states is a batched-by-scan pytree: extract per-step State objects
  import mujoco
  frames = []
  try:
    renderer = mujoco.Renderer(env.mj_model, height=480, width=640)
    cam = mujoco.MjvCamera()
    cam.type = mujoco.mjtCamera.mjCAMERA_FIXED
    camname = _os.environ.get("VIDEO_CAM", "side")
    camid = mujoco.mj_name2id(env.mj_model, mujoco.mjtObj.mjOBJ_CAMERA, camname)
    if camid >= 0:
      cam.fixedcamid = camid
    else:
      cam.type = mujoco.mjtCamera.mjCAMERA_FREE
    for i in range(steps):
      st_i = jax.tree.map(lambda x: np.asarray(x[i]) if hasattr(x, 'ndim') and isinstance(x, (np.ndarray, jnp.ndarray)) and x.ndim >= 1 else x, states)
      d = mujoco.MjData(env.mj_model)
      d.qpos, d.qvel = np.asarray(states.data.qpos[i]), np.asarray(states.data.qvel[i])
      try:
        d.mocap_pos, d.mocap_quat = np.asarray(states.data.mocap_pos[i]), np.asarray(states.data.mocap_quat[i])
      except Exception:
        pass
      mujoco.mj_forward(env.mj_model, d)
      renderer.update_scene(d, camera=cam)
      frame = renderer.render().copy()
      # reward overlay
      import PIL.Image, PIL.ImageDraw, PIL.ImageFont
      img = PIL.Image.fromarray(frame)
      dr = PIL.ImageDraw.Draw(img)
      try:
        fnt = PIL.ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", 22)
        fsm = PIL.ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", 15)
      except Exception:
        fnt = fsm = PIL.ImageFont.load_default()
      dr.rectangle([0, 480-58, 250, 480], fill=(10,10,14))
      dr.text((8, 480-54), f"reward: {float(np.asarray(rews[i])):+.3f}", font=fnt, fill=(255,200,60))
      frames.append(np.asarray(img))
    renderer.close()
  except Exception as e:
    print("render failed:", e)
    raise
  import imageio
  imageio.mimsave(out_mp4, frames, fps=30)
  print(f"rendered {out_mp4}: {len(frames)} frames, mean reward {float(np.asarray(rews).mean()):.3f}/step")


if __name__ == "__main__":
  main()
