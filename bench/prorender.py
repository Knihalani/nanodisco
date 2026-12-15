"""Polished mujoco rendering: tracking camera, nicer lighting/frame composition."""
from __future__ import annotations

import numpy as np
import mujoco
import imageio


def make_renderer(sys, width=640, height=480):
  return mujoco.Renderer(sys.mj_model, height=height, width=width)


def render_tracked(sys, q_qd_list, out_mp4, width=640, height=480, fps=30, slowmo=1, slowmo_center=None, slowmo_width=60, slowmo_factor=3, overlay=None, cam_dist=4.2, cam_elev=-8.0):
  """Render trajectory with a camera that tracks the torso.

  q_qd_list: list of (q, qd) arrays.  Camera follows torso x/z smoothly.
  """
  import os as _os
  pretty = _os.environ.get("PRETTY_XML", "")
  if pretty and _os.path.exists(pretty):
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
    smooth_z = 0.85 * smooth_z + 0.15 * max(torso[2], 0.5)
    # camera: side-on, slightly elevated, tracking
    dist = cam_dist
    cam.lookat = np.array([smooth_x, 0.0, smooth_z])
    cam.azimuth = 90.0  # side view
    cam.elevation = cam_elev
    cam.distance = dist
    renderer.update_scene(d, camera=cam)
    frames.append(renderer.render())
  if overlay is not None:
    # burn live stats into each frame: overlay = list of dicts per frame
    from PIL import Image, ImageDraw, ImageFont
    try:
      font = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", 22)
      font2 = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", 16)
    except Exception:
      font = font2 = None
    out_frames = []
    for i, fr in enumerate(frames):
      im = Image.fromarray(fr)
      dr = ImageDraw.Draw(im)
      ov = overlay[min(i, len(overlay) - 1)]
      rot = ov.get("rot", 0.0)
      rew = ov.get("rew", 0.0)
      dr.rectangle([8, height - 88, 260, height - 8], fill=(0, 0, 0, 160))
      if "dist" in ov:
        dr.text((16, height - 82), f"speed: {ov['rot']:.1f} m/s", fill=(80, 255, 100) if ov['rot'] > 3.0 else (255, 200, 60), font=font)
        dr.text((16, height - 52), f"distance: {ov['dist']:.0f} m", fill=(230, 230, 230), font=font2)
        dr.text((16, height - 28), f"step reward: {rew:+.3f}", fill=(230, 230, 230), font=font2)
      else:
        dr.text((16, height - 60), f"rotation: {rot*100:.0f}%", fill=(255, 200, 60) if rot < 1.0 else (80, 255, 100), font=font)
        dr.text((16, height - 30), f"step reward: {rew:+.3f}", fill=(230, 230, 230), font=font2)
      out_frames.append(np.asarray(im))
    frames = [f.copy() for f in out_frames]
  if slowmo > 1:
    frames = [f for f in frames for _ in range(slowmo)]
  if slowmo_center is not None:
    # slow motion window around the peak moment (e.g. apex of rotation)
    c, w, f_ = int(slowmo_center), int(slowmo_width), int(slowmo_factor)
    out = []
    for i, fr in enumerate(frames):
      reps = f_ if abs(i - c) <= w // 2 else 1
      out.extend([fr] * reps)
    frames = out
  imageio.mimwrite(out_mp4, frames, fps=fps, quality=8)
  return len(frames)
