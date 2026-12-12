"""Package v4 artifact from wave checkpoint: whitened keys (+ optional iterative readout)."""
import sys, pickle, time
sys.path.insert(0, "/home/ubuntu/repos/nanodisco")
import numpy as np
import jax, jax.numpy as jnp
from nanodisco import agent as compact_agent

def nparams(x):
    return sum(int(np.prod(v.shape)) for v in jax.tree.leaves(x) if hasattr(v, "shape"))

src = sys.argv[1] if len(sys.argv) > 1 else "checkpoints/iterread_wave.pkl"
outp = sys.argv[2] if len(sys.argv) > 2 else "artifacts/nanodisco_rule_v4.pkl"
ck = pickle.load(open(src, "rb"))
rp = ck.get("best_rule", ck.get("rule"))
KC = 0  # rule-side KEY_EMA supersedes agent-side centering
agents = {
    "default": compact_agent.init_params(jax.random.PRNGKey(100), 17, 4, hidden=64, latent=8, rank=8,
                                         torso=(48,), key_dim=32, key_mode=3, key_center=KC),
    "catch": compact_agent.init_params(jax.random.PRNGKey(300), 64, 3, hidden=64, latent=8, rank=8,
                                       torso=(48,), key_dim=32, key_mode=3, key_center=KC),
    "h128": compact_agent.init_params(jax.random.PRNGKey(101), 17, 4, hidden=128, latent=8, rank=8,
                                      torso=(48,), key_dim=32, key_mode=3, key_center=KC),
    "hidim": compact_agent.init_params(jax.random.PRNGKey(102), 161, 4, hidden=64, latent=8, rank=8,
                                       torso=(48,), key_dim=32, key_mode=3, key_center=KC),
}
art = {
    "format": "nanodisco-rule-v1",
    "rule": rp,
    "rule_module": "nanodisco.rule_episodic",
    "agents": agents,
    "memconfig": {"value_dim": 64, "slots": 1024},
    "provenance": {
        "source_checkpoint": src,
        "packaged": time.strftime("%Y-%m-%d %H:%M:%S UTC", time.gmtime()),
        "note": "v4: batch-centered key pathway trained through high-dimensional concentrated-observation groups (whitening fix for key measure-concentration) + iterative-inference readout shaped by random-subspace CMA",
        "key_center": KC,
        "iter_reads": 2 if "qrefine" in rp else 1,
        "rule_params": nparams(rp),
        "agent_params": {k: nparams(a) for k, a in agents.items()},
    },
}
pickle.dump(art, open(outp, "wb"))
print("packaged", outp, "rule_params", art["provenance"]["rule_params"], "iter", art["provenance"]["iter_reads"])
