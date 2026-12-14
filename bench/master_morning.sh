#!/bin/bash
# waits for unified validation to complete, then runs morning assembly + report regeneration
cd /home/ubuntu/repos/nanodisco
while ! grep -q "validation+control done" logs/unified_watch.log 2>/dev/null; do sleep 60; done
echo "[$(date -u +%H:%M)] master: validation done, starting assembly" >> logs/unified_watch.log
bash bench/morning2_assembly.sh > logs/morning2_run.log 2>&1
echo "[$(date -u +%H:%M)] master: assembly done" >> logs/unified_watch.log
