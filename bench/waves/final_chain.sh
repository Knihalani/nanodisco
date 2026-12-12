#!/bin/bash
# Chain: wait for final_wave gen-20 snapshot or completion, then validate + package + compile report.
cd /home/ubuntu/repos/nanodisco
# wait for snapshot to exist
while [ ! -f checkpoints/final_wave.pkl ]; do sleep 30; done
sleep 5
echo "[chain] snapshot detected at $(date -u +%H:%M)" 
