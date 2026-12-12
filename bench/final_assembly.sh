#!/bin/bash
# final assembly: consolidate -> regenerate rows -> restore clean body -> inject -> compile -> commit
set -e
cd /home/ubuntu/repos/nanodisco
python3 bench/consolidate_full.py > logs/consolidate_final.log 2>&1
python3 bench/gen_fullbench_section.py > /dev/null
cp reports/.body_backup_preinjection.html reports/nanodisco_report_body.html
python3 bench/inject_fullbench.py
echo "ASSEMBLY DONE - now write verdict, compile, push"
