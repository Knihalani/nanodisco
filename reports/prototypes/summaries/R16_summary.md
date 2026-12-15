# R16 inversion leading indicator + clock (MemoryChain)
- Target-direction decay is NOT a leading indicator: flat until onset update; leads behaviour by 1-2 updates only. Hazard AUC 0.64-0.70 vs zero-cost rollout reward 0.61-0.65 (+0.02-0.05, CI lb ~0). Hold-probe from snapshots: REFUTED on replication (AUC 0.52-0.67); fate mostly RNG.
- Collapse = memoryless RNG-triggered exit from saturated state, to cue-blind (return ~0), not full inversion.
- Clock: per-lane updates x T (memory writes per lane), independent of B. a(B)=-0.28[-0.65,0.06], b(T)=+0.75[0.11,1.44]. Baseline hazard ~1.5/1k at-opt updates at B32/T20.
- Implication: small-B (B16) long-horizon stability term is cheap (half/quarter interactions per detected collapse). 30-100x horizon compression via hold-probe NOT supported.
- Det-MDP late degradation K150->K599: +0.12-0.13 regret, CI includes 0 (headline 1.70->2.08 was single-seed v3_adv).
