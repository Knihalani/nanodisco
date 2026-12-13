#!/bin/bash
# Morning assembly: collate all rounds, package best, measure throughput.
cd /home/ubuntu/repos/nanodisco
PY=/home/ubuntu/venvs/discorl/bin/python
export XLA_PYTHON_CLIENT_MEM_FRACTION=0.3
echo "=== ROUND COLLATION ==="
$PY bench/collate_rounds.py 2>/dev/null | grep -v Warn
echo "=== CONTROL PROBES ==="
for f in bench/control_v4.json bench/control_round9.json bench/control_round10.json; do
  [ -f "$f" ] && echo "--- $f" && python3 -c "
import json
d = json.load(open('$f'))
for k in sorted(d):
    if 'error' not in d[k]:
        print(f'  {k}: final {d[k][\"final\"]:.4f} peak {d[k][\"peak\"]:.4f}')"
done
