# R34 scripts

R34 SCRIPTS (full text; originals live in ~/exp/R34, which is ephemeral)
Environment: scratch venv `python -m venv venv && venv/bin/pip install "jax[cpu]==0.12.1" numpy`; repo at /home/user/nanodisco, 5906f22.
Run order:
1. `./queue.sh 30` runs the search: 5 seeds, OFF then FIX3 per seed.
2. `./truthq.sh` waits for the search queue, then runs the CE-on pass and the CE-off pass.
3. `venv/bin/python analyze.py res/truth_on.pkl res/truth_off.pkl` writes res/analysis.txt.
