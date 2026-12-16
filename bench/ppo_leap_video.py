"""Render trained PPO leap policy rollout to mp4."""
import sys, pickle
import numpy as np
import jax, jax.numpy as jnp
sys.path.insert(0, "/home/ubuntu/repos/mujoco_playground")
from mujoco_playground import manipulation
import mujoco
import imageio.v2 as imageio

def apply_net(ps, x):
  for p in ps[:-1]:
    x = jnp.tanh(x @ jnp.asarray(p["w"]) + jnp.asarray(p["b"]))
  return x @ jnp.asarray(ps[-1]["w"]) + jnp.asarray(ps[-1]["b"])

def main():
  ckpt = sys.argv[1]
  out = sys.argv[2]
  steps = int(sys.argv[3]) if len(sys.argv) > 3 else 400
  seed = int(sys.argv[4]) if len(sys.argv) > 4 else 0
  wa = pickle.load(open(ckpt, "rb"))
  params = jax.tree.map(jnp.asarray, wa["params"])
  nrm = jax.tree.map(jnp.asarray, wa["nrm"])
  env = manipulation.load("LeapCubeRotateZAxis", config_overrides={"impl": "jax"})
  act_dim = env.action_size
  rng = jax.random.PRNGKey(seed)
  state = env.reset(rng)
  renderer = mujoco.Renderer(env.mj_model, height=480, width=640)
  cam = mujoco.MjvCamera()
  cam.type = mujoco.mjtCamera.mjCAMERA_FIXED
  cam.fixedcamid = mujoco.mj_name2id(env.mj_model, mujoco.mjtObj.mjOBJ_CAMERA, "side")
  import PIL.Image, PIL.ImageDraw, PIL.ImageFont
  try:
    font = PIL.ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSansMono-Bold.ttf", 22)
  except Exception:
    font = PIL.ImageFont.load_default()
  def step_fn(carry, r):
    st, ph = carry
    obs = (st.obs["privileged_state"] if "privileged_state" in st.obs else st.obs["state"]) if isinstance(st.obs, dict) else st.obs
    nobs = jnp.clip((obs - nrm["mean"]) / jnp.sqrt(nrm["var"] + 1e-6), -10.0, 10.0)
    mean = apply_net(params["pi"], nobs[None])[:, :act_dim][0]
    a = jnp.clip(mean, -1.0, 1.0)
    ns = env.step(st, a)
    done = ns.done > 0.5
    fresh = env.reset(r)
    ns = jax.tree.map(lambda f, c: jnp.where(done, f, c) if isinstance(f, jnp.ndarray) else c, fresh, ns)
    return (ns, ph), (ns, ns.reward)
  _, (states, rews) = jax.jit(lambda c, rs: jax.lax.scan(step_fn, c, rs))((state, 0.0), jax.random.split(jax.random.PRNGKey(1), steps))
  frames = []
  tot_r = 0.0
  for i in range(steps):
    tot_r += float(np.asarray(rews[i]))
    d = mujoco.MjData(env.mj_model)
    d.qpos = np.asarray(states.data.qpos[i]); d.qvel = np.asarray(states.data.qvel[i])
    mujoco.mj_forward(env.mj_model, d)
    renderer.update_scene(d, camera=cam)
    img = renderer.render()
    im = PIL.Image.fromarray(img)
    dr = PIL.ImageDraw.Draw(im)
    dr.rectangle([0, 440, 300, 480], fill=(0, 0, 0))
    dr.text((8, 448), f"reward: {tot_r:+.3f}", font=font, fill=(255, 200, 40))
    frames.append(np.asarray(im))
  imageio.mimsave(out, frames, fps=30)
  print(f"rendered {out}: {len(frames)} frames, total reward {tot_r:+.2f}", flush=True)

if __name__ == "__main__":
  main()
