"""Does slots-2048 help pixel deployment too?"""
import sys
import numpy as np
sys.path.insert(0, "/home/ubuntu/repos/nanodisco")
sys.path.insert(0, "/home/ubuntu/repos/nanodisco/bench")
import nanodisco.compilecache as _cc
_cc.enable()
import nanodisco_pixel_bench as npb
import pickle
from nanodisco import rule_episodic, agent as compact_agent

# monkeypatch initial memory slots for this test
orig = rule_episodic.initial_memory
def init2048(memory, batch_size, key_dim, value_dim, slots):
  return orig(memory=memory, batch_size=batch_size, key_dim=key_dim, value_dim=value_dim, slots=2048)
rule_episodic.initial_memory = init2048

for env_name in ("Breakout-MinAtar", "MemoryChain-bsuite"):
  finals, peaks = [], []
  for seed in range(4):
    r = npb.run_bench(env_name, artifact="artifacts/nanodisco_rule_v3_adv.pkl", inner_steps=400, seed=seed)
    finals.append(r["final_greedy"])
    peaks.append(max((v for _, v, _ in r["curve_interactions_greedyreturn"]), default=0.0))
  print(f"{env_name} slots2048: final {np.mean(finals):.4f} {np.round(finals,3)} peak {np.mean(peaks):.4f}", flush=True)
