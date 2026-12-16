"""Full leap-hand demo assembly: progression renders + side-by-side vs PPO + stats card."""
import sys, subprocess, os

def run(cmd):
  subprocess.run(cmd, check=True, capture_output=True)

def text_card(out, lines, dur=4, w=1280, h=480):
  filters = []
  y = 140
  for i, (txt, size) in enumerate(lines):
    filters.append(
      f"drawtext=fontfile=/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf:"
      f"text='{txt}':fontcolor=white:fontsize={size}:x=(w-text_w)/2:y={y}")
    y += size + 30
  vf = ",".join(filters)
  run(["ffmpeg", "-y", "-f", "lavfi", "-i", f"color=c=black:s={w}x{h}:d={dur}",
       "-vf", vf, "-c:v", "libx264", "-pix_fmt", "yuv420p", out])

def label(inp, outp, top, sub):
  vf = (
    f"drawtext=fontfile=/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf:"
    f"text='{top}':fontcolor=white:fontsize=26:x=16:y=14:box=1:boxcolor=black@0.65:boxborderw=8,"
    f"drawtext=fontfile=/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf:"
    f"text='{sub}':fontcolor=0xCCCCCC:fontsize=18:x=16:y=52:box=1:boxcolor=black@0.65:boxborderw=6")
  run(["ffmpeg", "-y", "-i", inp, "-vf", vf, "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "20", outp])

def hstack(left, right, out):
  run(["ffmpeg", "-y", "-i", left, "-i", right, "-filter_complex",
       "[0:v][1:v]hstack=inputs=2[v]", "-map", "[v]", "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "20", out])

def concat(parts, out):
  lst = "/tmp/demo_concat.txt"
  with open(lst, "w") as f:
    for p in parts:
      f.write(f"file '{os.path.abspath(p)}'\n")
  run(["ffmpeg", "-y", "-f", "concat", "-safe", "0", "-i", lst, "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "20", out])

if __name__ == "__main__":
  print("usage: import and compose", flush=True)
