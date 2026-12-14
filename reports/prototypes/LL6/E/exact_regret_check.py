"""Reference check for mdp_validate.exact_policy_regret (ND_FITNESS=exact_auc).

Compares the vectorized zero-hidden policy, V^pi and regret against a per-(s,t) full
forward() and a float64 loop backward induction; also checks the optimal greedy policy
gives zero regret (q/v table convention).  Pass: every WORST entry < 1e-5 (minregret >= 0).
Usage: JAX_PLATFORMS=cpu python bench/exact_regret_check.py
"""
import os, sys, numpy as np
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import jax, jax.numpy as jnp
jax.config.update('jax_default_matmul_precision', 'highest')
from nanodisco import agent as ca
from nanodisco.envgroups import GROUP_CONFIGS, HIGHDIM_GROUPS, make_group_batch, init_agent_for_group
from nanodisco.mdp_validate import (zero_hidden_policy_all, policy_values, exact_policy_regret,
                                    all_states_soft_hard)
fams = ("det","stoch","noisy","sparse","chain_easy","det_dense","chain","chain_hard")
worst = {}
for g in [GROUP_CONFIGS[2], GROUP_CONFIGS[0], GROUP_CONFIGS[4], HIGHDIM_GROUPS[1]]:
  B=4; S,A,H=g['num_states'],g['num_actions'],g['horizon']
  arrays,qtab,vtab,_=make_group_batch(123, g, 8, B, families=fams)
  ap = init_agent_for_group(g, seed=5, hidden=64, obs_dim=17)
  # make the policy sharp/non-uniform
  ap = jax.tree.map(lambda x: x*3.0 if x.dtype==jnp.float32 else x, ap)
  for sc in range(8):
    env = {k: arrays[k][sc] for k in ('transition_probs','reward','embed')}
    env.update(batch_size=B,num_states=S,num_actions=A,horizon=H)
    qt=np.array(qtab[sc]); vt=np.array(vtab[sc])
    probs = np.array(jax.jit(lambda p: zero_hidden_policy_all(p, env, A, 64))(ap))
    # reference policy: full forward(), one (s,t) at a time
    pref = np.zeros_like(probs)
    for b in range(B):
      obs = np.concatenate([np.repeat(np.array(env['embed'][b])[None],H,0),
                            np.broadcast_to((np.arange(H)/max(1,H-1))[:,None,None],(H,S,1))],-1).reshape(H*S,-1)
      out,_ = ca.forward(ap, ca.initial_state(H*S,64), jnp.array(obs,jnp.float32), A)
      pref[b] = np.array(jax.nn.softmax(out['logits'],-1)).reshape(H,S,A)
    # reference backward induction (float64 loops)
    P=np.array(env['transition_probs'],np.float64); R=np.array(env['reward'],np.float64)
    V=np.zeros((B,H+1,S))
    for b in range(B):
      for t in range(H-1,-1,-1):
        for s in range(S):
          V[b,t,s]=sum(pref[b,t,s,a]*(R[b,s,a]+0.99*P[b,s,a]@V[b,t+1]) for a in range(A))
    reg_ref = np.mean((vt - V[:,:H]) / (H-np.arange(H))[None,:,None])
    vpi = np.array(policy_values(jnp.array(probs), env['transition_probs'], env['reward']))
    reg = float(jax.jit(lambda p: exact_policy_regret(p, env, vt, A, 64))(ap))
    # optimal greedy policy must give ~0 regret (checks q/v table convention)
    opt = np.eye(A)[np.argmax(qt,-1)]
    reg_opt = float(np.mean((vt-np.array(policy_values(jnp.array(opt,jnp.float32),env['transition_probs'],env['reward'])))))
    soft,hard = all_states_soft_hard(jnp.array(probs),qt,vt)
    soft_ref = np.mean(np.sum(pref*(vt[...,None]-qt),-1))
    d = dict(probs=np.abs(probs-pref).max(), vpi=np.abs(vpi-V[:,:H]).max(), reg=abs(reg-reg_ref),
             reg_opt=abs(reg_opt), soft=abs(float(soft)-soft_ref), minregret=float(np.min(vt-V[:,:H])))
    for k,v in d.items(): worst[k]=max(worst.get(k,-1e9), v) if k!='minregret' else min(worst.get(k,1e9),v)
  print(g['name'], 'reg', reg, 'reg_ref', reg_ref, flush=True)
print('WORST', worst)
bad = {k: v for k, v in worst.items() if (v < -1e-6 if k == 'minregret' else v > 1e-5)}
print('EXACT_REGRET_CHECK', 'FAIL' if bad else 'PASS', bad)
sys.exit(1 if bad else 0)
