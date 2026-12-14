# R6: native MinAtar rewrites. Verdict: SUPPORTED (bit-exact)

Full prototype source is in the cross-session message, and in the cloud session's ~/exp/R6. That session is
session_01YBqayZNr7EDixY7Bty1L54.

## What was built
- Bit-exact batch-native rewrites of Freeway, Asterix, SpaceInvaders and Breakout.
- Verification:
  - 312k trajectory lane-steps per env;
  - a 200k-state one-step fuzz;
  - an end-to-end pixel fitness term, bitwise identical.
- A Breakout corner bug was found only by the fuzz, so trajectory tests alone are insufficient.

## T4-proxy kernels per env step (B32), gymnax -> fast (packed)
| env | gymnax | fast (packed) | ratio |
|---|---|---|---|
| Freeway | 270 | 33 (29) | 8-9x |
| Asterix | 203 (undercounted: while loop, host syncs) | 55 (47) | ≥3.7x |
| SpaceInvaders | 90 | 53 (46) | 1.7-2x |
| Breakout | 58 | 33 (29) | 1.75-2x |

Freeway bytes per lane fall from 195 KB to 3.5 KB.

## Projected pixel fitness term on T4 (train + probe, model e = 1.6 us/kernel)
- Freeway 5.3x (packed 5.6x).
- Asterix 2.9x (3.2x).
- SpaceInvaders 1.5x (1.6x).
- Breakout 1.46x (1.53x).
- If learner kernels cost 2x: Freeway ~4.1x, Asterix 2.5x, SpaceInvaders 1.4x, Breakout 1.3x.

## Measured on CPU
- Train tps: Freeway 1.43x, the others 1.04-1.11x.
- Freeway pixel term including the probe: 1.74x.

## Notes
- Learner kernels are ≈35 per env step.
- Seaquest is not registered in gymnax 0.0.9, yet requirements leave gymnax unpinned while PIXREF and the bench
  scripts reference Seaquest. A latent bug.
- Exactness relies on reachable-state invariants: Freeway car i stays on row i+1, plus the Asterix slot layout.
