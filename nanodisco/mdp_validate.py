"""Validation utilities for procedural finite-MDP discovery."""
import sys
import numpy as np
import jax,jax.numpy as jnp
from nanodisco import agent as compact_agent


def zero_hidden_regret(agent_params, env, qtab, vtab, num_actions, hidden, stride=1):
  """Mean exact optimal-policy regret over every state and time index.

  The recurrent state is zeroed, so this is a dense representation/policy-quality
  probe rather than a full episodic evaluation.  It is smooth in logits and
  weights all optimal actions correctly through action-value regret.
  """
  B=env['batch_size'];S=env['num_states'];H=env['horizon']
  states=[]
  for t in range(H):
    for s in range(S):states.append((s,t))
  states=states[::stride]
  st=jnp.array(states,dtype=jnp.int32)  # [N,2]
  # evaluate independently for every MDP lane: [B*N,2]
  n=len(states)
  stb=jnp.repeat(st[None,:,:],B,axis=0).reshape((-1,2))
  lane=jnp.repeat(jnp.arange(B),n)
  emb=env['embed'][lane,stb[:,0]]
  timefeat=(stb[:,1:2].astype(jnp.float32)/jnp.maximum(1,H-1))
  obs=jnp.concatenate([emb,timefeat],axis=-1)
  h=compact_agent.initial_state(stb.shape[0],hidden)
  out,_=compact_agent.forward(agent_params,h,obs,num_actions)
  probs=jax.nn.softmax(out['logits'],axis=-1)
  q=jnp.array(qtab)[lane,stb[:,1],stb[:,0]]
  v=jnp.array(vtab)[lane,stb[:,1],stb[:,0]]
  regret=jnp.sum(probs*(v[:,None]-q),axis=-1)
  return jnp.mean(regret)


def zero_hidden_regret_soft_hard(agent_params, env, qtab, vtab, num_actions, hidden, stride=1):
  """Soft and modal zero-hidden exact action-value regrets."""
  B=env['batch_size'];S=env['num_states'];H=env['horizon']
  states=[]
  for t in range(H):
    for s in range(S):states.append((s,t))
  states=states[::stride]
  st=jnp.array(states,dtype=jnp.int32)
  n=len(states)
  stb=jnp.repeat(st[None,:,:],B,axis=0).reshape((-1,2))
  lane=jnp.repeat(jnp.arange(B),n)
  emb=env['embed'][lane,stb[:,0]]
  timefeat=(stb[:,1:2].astype(jnp.float32)/jnp.maximum(1,H-1))
  obs=jnp.concatenate([emb,timefeat],axis=-1)
  h=compact_agent.initial_state(stb.shape[0],hidden)
  out,_=compact_agent.forward(agent_params,h,obs,num_actions)
  probs=jax.nn.softmax(out['logits'],axis=-1)
  q=jnp.array(qtab)[lane,stb[:,1],stb[:,0]]
  v=jnp.array(vtab)[lane,stb[:,1],stb[:,0]]
  soft=jnp.sum(probs*(v[:,None]-q),axis=-1)
  greedy=jnp.argmax(probs,axis=-1)
  hard=(v-jnp.take_along_axis(q,greedy[:,None],axis=-1)[:,0])
  return jnp.mean(soft),jnp.mean(hard)


def modal_returns(agent_params, env, num_actions, hidden, gamma=0.99, rng=None):
  """Exact greedy finite-horizon returns for every initial state in every lane."""
  B=env['batch_size'];S=env['num_states'];H=env['horizon']
  lane=jnp.repeat(jnp.arange(B),S)
  state=jnp.stack([jnp.tile(jnp.arange(S,dtype=jnp.int32),B),jnp.zeros(B*S,dtype=jnp.int32)],axis=-1)
  h=compact_agent.initial_state(B*S,hidden)
  total=jnp.zeros((B*S,),dtype=jnp.float32)
  idx=jnp.arange(B*S)
  for t in range(H):
    emb=env['embed'][lane,state[:,0]]
    obs=jnp.concatenate([emb,state[:,1:2].astype(jnp.float32)/jnp.maximum(1,H-1)],axis=-1)
    out,h=compact_agent.forward(agent_params,h,obs,num_actions)
    action=jnp.argmax(out['logits'],axis=-1).astype(jnp.int32)
    rew=env['reward'][lane,state[:,0],action]
    if env["transition_probs"] is None:
      ns=env["transition"][lane,state[:,0],action]
    else:
      key=jax.random.PRNGKey(t+0 if rng is None else 0) if rng is None else jax.random.fold_in(rng,t)
      logits=jnp.log(env["transition_probs"]+1e-12)
      ns=jax.random.categorical(key,logits[lane,state[:,0],action],axis=-1).astype(jnp.int32)
    total=total+(gamma**t)*rew
    state=jnp.stack([ns,state[:,1]+1],axis=-1)
  return total.reshape((B,S))
