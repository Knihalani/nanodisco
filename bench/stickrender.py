"""Minimal stick-figure renderer for brax positional humanoid states.
Side-view (x-z plane) projection -- exactly the plane a backflip rotates in.
Fast pure-numpy PIL rendering, no external rendering dependencies.
"""
from __future__ import annotations

import numpy as np
from PIL import Image, ImageDraw

# humanoid body connectivity (brax humanoid link order):
# 0 torso, 1 lwaist, 2 uwaist?, ... -- generic fallback: connect each body to torso
# plus kinematic-chain neighbors by proximity.  We draw all body positions as joints
# and connect consecutive indices, which reads well for humanoid layouts.
CHAIN = [(0, 1), (1, 2), (0, 3), (3, 4), (4, 5), (0, 6), (6, 7), (7, 8), (2, 9), (9, 10)]


def render_frame(pos, width=480, height=360, scale=70.0, center_x=0.0):
  """pos: (nbodies, 3) numpy array.  Returns PIL image (side view: x right, z up)."""
  img = Image.new("RGB", (width, height), (18, 18, 24))
  dr = ImageDraw.Draw(img)
  # ground line at z=0
  gz = height - 40
  dr.line([(0, gz), (width, gz)], fill=(80, 80, 80), width=2)

  def proj(p):
    px = width // 2 + int((p[0] - center_x) * scale)
    pz = gz - int(p[2] * scale)
    return (px, pz)

  pts = [proj(pos[i]) for i in range(pos.shape[0])]
  for a, b in CHAIN:
    if a < len(pts) and b < len(pts):
      dr.line([pts[a], pts[b]], fill=(240, 200, 80), width=4)
  for p in pts:
    dr.ellipse([p[0] - 4, p[1] - 4, p[0] + 4, p[1] + 4], fill=(255, 255, 255))
  # head marker
  dr.ellipse([pts[0][0] - 6, pts[0][1] - 6, pts[0][0] + 6, pts[0][1] + 6], outline=(120, 220, 255), width=3)
  return img


def render_video(list_of_pos, out_mp4, fps=30, width=480, height=360):
  import imageio
  frames = [np.asarray(render_frame(np.asarray(p), width, height)) for p in list_of_pos]
  imageio.mimwrite(out_mp4, frames, fps=fps, quality=7)
  return len(frames)
