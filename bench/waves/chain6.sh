#!/bin/bash
# after polish wave: full validation chain on polish-best
while ! grep -q "POLISH WAVE DONE\|Traceback" /home/ubuntu/repos/nanodisco/logs/polishwave.log 2>/dev/null; do sleep 120; done
sleep 5
cd /home/ubuntu/repos/nanodisco
echo "=== polish wave finished $(date -u) ===" >> logs/chain6.log
python3 -c "
import pickle, os
if os.path.exists('checkpoints/polish_wave.pkl'):
    d = pickle.load(open('checkpoints/polish_wave.pkl','rb'))
    out = dict(d); out['rule'] = d['best_rule']
    pickle.dump(out, open('checkpoints/polish_best.pkl','wb'))
    print('polish_best written')" >> logs/chain6.log 2>&1
XLA_PYTHON_CLIENT_MEM_FRACTION=0.45 /home/ubuntu/venvs/discorl/bin/python bench/final_validation.py checkpoints/polish_best.pkl polish >> logs/chain6.log 2>&1
XLA_PYTHON_CLIENT_MEM_FRACTION=0.45 /home/ubuntu/venvs/discorl/bin/python bench/regression_eval_groups.py checkpoints/polish_best.pkl 50001 > logs/breadth_polish.log 2>&1
XLA_PYTHON_CLIENT_MEM_FRACTION=0.45 /home/ubuntu/venvs/discorl/bin/python bench/waves/pixel_rebench.py checkpoints/polish_best.pkl polish > logs/pxpolish.log 2>&1
echo "=== chain6 complete $(date -u) ===" >> logs/chain6.log
