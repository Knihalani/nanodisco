"""Write a copy of a checkpoint whose rule/best_rule is one of its other rule keys.

  python bench/pick_rule.py checkpoints/r12_new_interp.pkl interp_0.2 checkpoints/r12_new_t02.pkl

Every consumer reads `best_rule` or `rule` (gate_adopt, wave_gate, scoreboard, protocol A through
suite, wave_pixel_probe), so this makes an interpolated rule usable everywhere without new flags.
`initial_rule` (the incumbent the gate compares against) and all other keys are kept.  The source
key is recorded in `picked_from`.
"""
import pickle
import sys


def pick(d, key):
  if key not in d:
    raise KeyError(f"{key!r} not in checkpoint; rule keys: {[k for k in d if 'rule' in k or k.startswith('interp_')]}")
  out = dict(d)
  out["rule"] = out["best_rule"] = d[key]
  out["picked_from"] = key
  return out


if __name__ == "__main__":
  src, key, dst = sys.argv[1:4]
  d = pickle.load(open(src, "rb"))
  pickle.dump(pick(d, key), open(dst, "wb"))
  print(f"{dst}: rule = best_rule = {src}[{key}]; initial_rule kept: {'initial_rule' in d}")
