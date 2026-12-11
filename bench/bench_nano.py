import time, sys
import numpy as np
import jax, jax.numpy as jnp
sys.path.insert(0,'/home/ubuntu/repos/nanodisco')
from nanodisco import catch, agent as compact_agent, rule as nano_rule
from nanodisco.runtime import make_train_step, make_eval_rollout
from nanodisco.core import Adam

B=64; T=29; ROWS=8; COLS=8; A=3; LAT=16; HID=96
env=catch.init(B,ROWS,COLS)
obs_dim=ROWS*COLS

def env_step(rng,state,action):
  return catch.step(rng,state,action,env)

rng=jax.random.PRNGKey(0)
rng,er,ar,rr=jax.random.split(rng,4)
env_state,obs,_,_=catch.reset(er,env)
ap=compact_agent.init_params(ar,obs_dim,A,hidden=HID,latent=LAT)
ast=compact_agent.initial_state(B,HID)
fd=nano_rule.feature_dim(A,LAT)
rp=nano_rule.init_params(rr,fd,A,latent=LAT)
rm=nano_rule.initial_memory()
carry=dict(env_state=env_state,obs=obs,agent_state=ast,agent_params=ap,opt_state=Adam.init(ap),rule_params=rp,rule_memory=rm)
print('agent params',sum(x.size for x in jax.tree.leaves(ap)))
print('rule params',sum(x.size for x in jax.tree.leaves(rp)),'feature_dim',fd)
train=jax.jit(make_train_step(env_step,A,T,lr=3e-3))

def bench(fn,args,n=30):
  t0=time.time(); out=fn(*args); jax.block_until_ready(out); ct=time.time()-t0
  ts=[]
  for _ in range(n):
    t0=time.time(); out=fn(*args); jax.block_until_ready(out); ts.append(time.time()-t0)
  return ct,min(ts),float(np.mean(ts)),out

rng,tr=jax.random.split(rng)
ct,mn,av,(carry2,logs)=bench(train,(carry,tr))
print('fused train compile',ct,'min',mn,'mean',av,'env+learn transitions/s',T*B/mn,'updates/s',1/mn)
print('logs',jax.device_get(logs))
