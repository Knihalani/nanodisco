"""Random-policy reward-rate baselines for all bench envs."""
import sys, json
sys.path.insert(0, "/home/ubuntu/repos/nanodisco")
sys.path.insert(0, "/home/ubuntu/repos/nanodisco/bench")
import nanodisco.compilecache as _cc
_cc.enable()
import jax, jax.numpy as jnp
import numpy as np
from nanodisco import pixelenvs

ENVS = ["Seaquest-MinAtar", "Catch-bsuite", "UmbrellaChain-bsuite", "DiscountingChain-bsuite",
        "MNISTBandit-bsuite", "SimpleBandit-bsuite", "CartPole-v1", "Acrobot-v1", "MountainCar-v0",
        "FourRooms-misc", "FrozenLake-misc"]
out = {}
for name in ENVS:
    env = pixelenvs.make_env(name, 64, 20)
    carry, obs = env["reset"](jax.random.PRNGKey(0))
    rngs = jax.random.split(jax.random.PRNGKey(1), 200)
    def step_fn(c, rng):
        carry = c
        a = jax.random.randint(rng, (64,), 0, env["num_actions"])
        ncarry, nobs, r, term = env["step"](rng, carry, a)
        return ncarry, r
    _, rs = jax.lax.scan(step_fn, carry, rngs)
    out[name] = float(np.mean(np.array(rs)))
    print(name, round(out[name], 5), flush=True)
json.dump(out, open("bench/random_baselines_full.json", "w"))
print("DONE")
