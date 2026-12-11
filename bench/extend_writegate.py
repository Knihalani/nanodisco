"""Extend a packaged artifact rule with the near-open write gate for continued polish."""
import sys, pickle
sys.path.insert(0, "/home/ubuntu/repos/nanodisco")
import jax, jax.numpy as jnp
from nanodisco.core import init_dense

inp, out = sys.argv[1], sys.argv[2]
d = pickle.load(open(inp, "rb"))
rp = dict(d["rule"])
if "write_gate" not in rp:
    rank = rp["mix_u"]["w"].shape[1]
    wg = init_dense(jax.random.PRNGKey(77), rank + 4, 1, scale=0.02)
    wg = {"w": wg["w"], "b": jnp.full((1,), 4.0, dtype=jnp.float32)}
    rp["write_gate"] = wg
d["rule"] = rp
pickle.dump(d, open(out, "wb"))
print("extended ->", out)
