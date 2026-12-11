import time, sys
import numpy as np
import jax, jax.numpy as jnp
sys.path.insert(0,'/home/ubuntu/repos/nanodisco')
from nanodisco import catch, agent as compact_agent, rule as nano_rule, meta_train
from nanodisco.core import Adam

B=64; T=16; ROWS=8; COLS=8; A=3; LAT=8; HID=48; TORSO=(64,)
env=catch.init(B,ROWS,COLS)
obs_dim=ROWS*COLS

def env_step(rng,state,action): return catch.step(rng,state,action,env)

def collect(rng):
  rng,er=jax.random.split(rng)
  es,obs,_,_=catch.reset(er,env)
  def step(carry,k):
    es,obs=carry
    act=jax.random.randint(k,(B,),0,A,dtype=jnp.int32)
    es2,obs2,r,term=env_step(k,es,act)
    return (es2,obs2), (obs,act,r,term)
  _,xs=jax.lax.scan(step,(es,obs),jax.random.split(rng,T))
  obs,act,r,term=xs
  return dict(observations=obs,actions=act,rewards=r,terminal=term)
collect=jax.jit(collect)

rng=jax.random.PRNGKey(0)
rng,ar,rr=jax.random.split(rng,3)
ap=compact_agent.init_params(ar,obs_dim,A,hidden=HID,latent=LAT,torso=TORSO)
fd=nano_rule.feature_dim(A,LAT)
rp=nano_rule.init_params(rr,fd,A,latent=LAT,hidden=48,memory=16)
rm=nano_rule.initial_memory(16)
opt=Adam.init(rp)
keys=jax.random.split(rng,8)
train_batches=[collect(keys[0]),collect(keys[1])]
valid=collect(keys[2])
print('agent params',sum(x.size for x in jax.tree.leaves(ap)),'rule params',sum(x.size for x in jax.tree.leaves(rp)))
ms=jax.jit(lambda rp,opt: meta_train.meta_step(rp,opt,ap,rm,train_batches,valid,A,HID,inner_lr=1e-2,meta_lr=3e-3))
print('compiling...')
t0=time.time(); rp2,opt2,loss=ms(rp,opt); jax.block_until_ready(loss); print('compile+first',time.time()-t0,'loss',loss)
ts=[]
for i in range(10):
 t0=time.time(); rp2,opt2,loss=ms(rp2,opt2); jax.block_until_ready(loss); ts.append(time.time()-t0); print(i,float(loss),ts[-1])
print('meta step min/mean',min(ts),float(np.mean(ts)))
