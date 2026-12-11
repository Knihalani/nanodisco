"""Does iterative readout help?  BPTT-refine qrefine only, measure validation fitness."""
import sys, pickle, time
import numpy as np
sys.path.insert(0, "/home/ubuntu/repos/nanodisco")
import jax, jax.numpy as jnp
from nanodisco import rule_episodic

rule_episodic.ITER_READS = 2  # before any tracing

sys.path.insert(0, "/home/ubuntu/repos/nanodisco/bench")
import bptt_refine as br

d = pickle.load(open("artifacts/nanodisco_rule_v2.pkl", "rb"))
rp = dict(d["rule"])
memconfig = {"value_dim": 64, "slots": 1024}

# add zero-init qrefine
key_dim, value_dim = 64, 64
rp["qrefine"] = {"w": jnp.zeros((key_dim + value_dim + 1, key_dim), dtype=jnp.float32),
                 "b": jnp.zeros((key_dim,), dtype=jnp.float32)}

t0 = time.time()
# correctness: valfit with zero qrefine should match non-iterative behaviour closely
cur, base, hist = br.run(rp, memconfig, K=60, TB=2, B=12, steps=40, lr=0.005, log=True)
print("ITER-TEST baseline", round(base, 4), "hist", [round(h, 4) for h in hist], "time", round(time.time()-t0))
# now evaluate final on heldout-style regression quickly: use br's own eval but different seed
