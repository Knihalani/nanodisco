"""Polished mujoco rendering: tracking camera, nicer lighting/frame composition."""
from __future__ import annotations

import numpy as np
import mujoco
import imageio


def make_renderer(sys, width=640, height=480):
  return mujoco.Renderer(sys.mj_model, height=height, width=width)


def render_tracked(sys, q_qd_list, out_mp4, width=640, height=480, fps=30, slowmo=1):
  """Render trajectory with a camera that tracks the torso.

  q_qd_list: list of (q, qd) arrays.  Camera follows torso x/z smoothly.
  """
  import os as _os
  pretty = "/home/ubuntu/repos/nanodisco/nanodisco/humanoid_render.xml"
  if _os.path.exists(pretty):
    model = mujoco.MjModel.from_xml_path(pretty)
    print("using pretty render model")
  else:
    model = sys.mj_model
  renderer = mujoco.Renderer(model, height=height, width=width)
  frames = []
  cam = mujoco.MjvCamera()
  cam.type = mujoco.mjtCamera.mjCAMERA_FREE
  smooth_x, smooth_z = 0.0, 1.4
  for q, qd in q_qd_list:
    d = mujoco.MjData(model)
    d.qpos, d.qvel = np.asarray(q), np.asarray(qd)
    mujoco.mj_forward(model, d)
    # torso position: body 1 xpos
    torso = d.xpos[1]
    smooth_x = 0.85 * smooth_x + 0.15 * torso[0]
    smooth_z = 0.85 * smooth_z + 0.15 * max(torso[2], 0.8)
    # camera: side-on, slightly elevated, tracking
    dist = 4.2
    cam.lookat = np.array([smooth_x, 0.0, smooth_z])
    cam.azimuth = 90.0  # side view
    cam.elevation = -8.0
    cam.distance = dist
    renderer.update_scene(d, camera=cam)
    frames.append(renderer.render())
  if slowmo > 1:
    frames = [f for f in frames for _ in range(slowmo)]
  imageio.mimwrite(out_mp4, frames, fps=fps, quality=8)
  return len(frames)
