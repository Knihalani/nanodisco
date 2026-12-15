#!/bin/bash
# compose side-by-side comparison video with labels
# usage: bash bench/compose_sidebyside.sh left.mp4 right.mp4 out.mp4 LEFT_LABEL RIGHT_LABEL
L=${4:-NanoDisco}
R=${5:-PPO}
ffmpeg -y -i "$1" -i "$2" -filter_complex \
  "[0:v]drawtext=text='$L':fontsize=28:fontcolor=white:x=20:y=20:box=1:boxcolor=black@0.5:boxborderw=8[lv];[1:v]drawtext=text='$R':fontsize=28:fontcolor=white:x=20:y=20:box=1:boxcolor=black@0.5:boxborderw=8[rv];[lv][rv]hstack=inputs=2" \
  -c:v libx264 -pix_fmt yuv420p "$3" 2>/dev/null
echo "composed -> $3"
