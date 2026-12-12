#!/bin/bash
# after accum wave: full validation + pixel rebench of accum artifact, serially
while ! grep -q "ACCUM WAVE DONE\|Traceback" /home/ubuntu/repos/nanodisco/logs/accumwave.log 2>/dev/null; do sleep 120; done
sleep 5
cd /home/ubuntu/repos/nanodisco
echo "=== accum wave finished $(date -u) ===" >> logs/chain5.log
python3 -c "
import pickle, os
if os.path.exists('checkpoints/accum_wave.pkl'):
    d = pickle.load(open('checkpoints/accum_wave.pkl','rb'))
    out = dict(d); out['rule'] = d['best_rule']
    pickle.dump(out, open('checkpoints/accum_best.pkl','wb'))
    print('accum_best written')" >> logs/chain5.log 2>&1
XLA_PYTHON_CLIENT_MEM_FRACTION=0.45 /home/ubuntu/venvs/discorl/bin/python bench/final_validation.py checkpoints/accum_best.pkl accum >> logs/chain5.log 2>&1
XLA_PYTHON_CLIENT_MEM_FRACTION=0.45 /home/ubuntu/venvs/discorl/bin/python bench/regression_eval_groups.py checkpoints/accum_best.pkl 50001 > logs/breadth_accum.log 2>&1
XLA_PYTHON_CLIENT_MEM_FRACTION=0.45 /home/ubuntu/venvs/discorl/bin/python bench/waves/pixel_rebench.py checkpoints/accum_best.pkl accum > logs/pxaccum.log 2>&1
echo "=== chain5 complete $(date -u) ===" >> logs/chain5.log
