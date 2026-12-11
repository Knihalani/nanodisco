import time, sys
import numpy as np
import jax, jax.numpy as jnp
sys.path.insert(0,'/home/ubuntu/repos/nanodisco')
from nanodisco import catch, agent as compact_agent, rule as nano_rule, meta_train
from nanodisco.runtime import make_train_step, make_eval_rollout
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
init_ap=compact_agent.init_params(ar,obs_dim,A,hidden=HID,latent=LAT,torso=TORSO)
fd=nano_rule.feature_dim(A,LAT)
rp=nano_rule.init_params(rr,fd,A,latent=LAT,hidden=48,memory=16)
rm=nano_rule.initial_memory(16)
opt=Adam.init(rp)

ms=jax.jit(lambda rp,opt,b0,b1,v: meta_train.meta_step(
    rp,opt,init_ap,rm,[b0,b1],v,A,HID,inner_lr=1e-2,meta_lr=3e-3))

print('meta-training')
t0=time.time()
losses=[]
for i in range(1000):
  rng,k0,k1,kv=jax.random.split(rng,4)
  rp,opt,loss=ms(rp,opt,collect(k0),collect(k1),collect(kv))
  losses.append(float(loss))
  if i in (0,1,10,100,500,999): print(i,float(loss),'elapsed',time.time()-t0)
print('meta seconds',time.time()-t0,'loss first/last',losses[0],losses[-1],'best',min(losses))

# Train fresh agents online with the meta-learned rule and, as a control, the random initial rule.
def run_agent(rule_params,label):
  rng2,er=jax.random.split(jax.random.PRNGKey(123))
  es,obs,_,_=catch.reset(er,env)
  ast=compact_agent.initial_state(B,HID)
  ap=init_ap
  carry=dict(env_state=es,obs=obs,agent_state=ast,agent_params=ap,opt_state=Adam.init(ap),rule_params=rule_params,rule_memory=rm)
  train=jax.jit(make_train_step(env_step,A,T,lr=3e-3))
  evalr=jax.jit(make_eval_rollout(env_step,A,256))
  print('compiling',label)
  out=train(carry,rng2); jax.block_until_ready(out)
  rewards=[]
  t0=time.time()
  for i in range(500):
    rng2,tr=jax.random.split(rng2)
    carry,logs=train(carry,tr)
    if (i+1)%100==0:
      (ees,eobs,eh),xs=evalr(carry['agent_params'],carry['agent_state'],carry['env_state'],carry['obs'],tr)
      mr=float(jnp.mean(xs[0])); rewards.append(mr)
      print(label,'iter',i+1,'train_reward',float(logs['reward']),'eval_mean_reward',mr,'entropy',float(logs['entropy']))
  print(label,'seconds',time.time()-t0,'eval rewards',rewards)
  return rewards,carry
r_random,_=run_agent(rp if False else nano_rule.init_params(rr,fd,A,latent=LAT,hidden=48,memory=16),'random-rule')
r_learned,_=run_agent(rp,'meta-learned-rule')
print('SUMMARY random',r_random,'learned',r_learned)
