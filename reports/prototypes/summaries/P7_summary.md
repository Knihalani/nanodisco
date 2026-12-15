# P7: MinAtar fast-path integration (from the R6 session). Ready to implement.
- New: nanodisco/minatar_fast.py (493 lines; 4 rewrites + registry + packed wrapper) and bench/minatar_fast_check.py.
- Changed: pixelenvs.make_env dispatches by name. requirements.txt pins gymnax==0.0.9.
- Flag ND_FAST_MINATAR:
  - auto (default): fast iff gymnax==0.0.9 and no x64;
  - 1: forced fast;
  - packed: opt-in, different carry pytree;
  - 0: gymnax.
- Check: all bitwise (np.array_equal) across trajectories, a 30k-state fuzz, the e2e pixel term (agent params, Adam, memory), cma_refine_groups and run_bench. Quick check 2m15s, full 4m46s, PASS.
- Integrated CPU / T4-model speedups (T4-model: Freeway 270→33 kernels):

  | env | CPU | T4-model |
  |---|---|---|
  | Freeway | 1.69x | 5.3x |
  | Asterix | 1.12x | 2.96x |
  | SpaceInvaders | 1.14x | 1.48x |
  | Breakout | 1.05x | 1.46x |

- Seaquest gives a clear error. Disco103 adapter left on gymnax.
- Full diff (~40 KB) requested as PROTOTYPE P7 PATCH k/n messages.
