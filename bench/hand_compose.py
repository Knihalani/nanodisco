"""Compose side-by-side nano vs PPO leap-hand comparison video with labels and stats."""
import sys, subprocess, os

def label_overlay(inp, outp, label, sublabel, duration=None):
  drawtext = (
    f"drawtext=fontfile=/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf:"
    f"text='{label}':fontcolor=white:fontsize=30:x=20:y=20:"
    f"box=1:boxcolor=black@0.65:boxborderw=10,"
    f"drawtext=fontfile=/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf:"
    f"text='{sublabel}':fontcolor=0xCCCCCC:fontsize=20:x=20:y=62:"
    f"box=1:boxcolor=black@0.65:boxborderw=8"
  )
  cmd = ["ffmpeg", "-y", "-i", inp, "-vf", drawtext, "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "20", outp]
  subprocess.run(cmd, check=True, capture_output=True)

def side_by_side(left, right, out):
  cmd = ["ffmpeg", "-y", "-i", left, "-i", right,
         "-filter_complex", "[0:v][1:v]hstack=inputs=2[v]",
         "-map", "[v]", "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "20", out]
  subprocess.run(cmd, check=True, capture_output=True)

def concat(parts, out):
  lst = "/tmp/concat_list.txt"
  with open(lst, "w") as f:
    for p in parts:
      f.write(f"file '{os.path.abspath(p)}'\n")
  subprocess.run(["ffmpeg", "-y", "-f", "concat", "-safe", "0", "-i", lst, "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "20", out], check=True, capture_output=True)

if __name__ == "__main__":
  # args: nano.mp4 ppo.mp4 nano_label nano_sub ppo_label ppo_sub out.mp4
  nano, ppo, nl, ns, pl, ps, out = sys.argv[1:8]
  label_overlay(nano, "/tmp/nano_labeled.mp4", nl, ns)
  label_overlay(ppo, "/tmp/ppo_labeled.mp4", pl, ps)
  side_by_side("/tmp/nano_labeled.mp4", "/tmp/ppo_labeled.mp4", out)
  print("composed", out)
