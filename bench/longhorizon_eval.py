"""Long-horizon stability evaluation: K300 modal regret on narrow families."""
import sys, pickle, time
import numpy as np
sys.path.insert(0, "/home/ubuntu/repos/nanodisco")
import jax.numpy as jnp
from nanodisco import mdps, rule_episodic
from nanodisco.discovery.evaluate import make_env, eval_discovered, eval_pg

art = sys.argv[1] if len(sys.argv) > 1 else "artifacts/nanodisco_rule_v2.pkl"
seed = int(sys.argv[2]) if len(sys.argv) > 2 else 50001
d = pickle.load(open(art, "rb"))
rp, agent = d["rule"], d["agents"]["default"]
memconfig = d.get("memconfig", {"value_dim": 64, "slots": 512})
t0 = time.time()
for kind in ("det", "stoch", "noisy"):
    env = make_env(kind, seed)
    qtab, vtab = mdps.q_tables(env, gamma=0.99)
    qtab, vtab = jnp.array(qtab), jnp.array(vtab)
    mem = rule_episodic.initial_memory(memory=12, batch_size=env["batch_size"], key_dim=64,
                                       value_dim=memconfig.get("value_dim", 64),
                                       slots=memconfig.get("slots", 512),
                                       storage_dtype=memconfig.get("storage_dtype", jnp.float32))
    vals, _ = eval_discovered(rp, mem, agent, env, qtab, vtab, rule_episodic,
                              inner_steps=300, seed=seed % 1000)
    curve = vals[:, 2]
    finite = curve[np.isfinite(curve)]
    print(f"{kind}: K300 modal regret final {finite[-1]:.2f} mid {finite[len(finite)//2]:.2f} | pg reference needed separately", flush=True)
print(f"total {time.time()-t0:.0f}s")
