"""Package a final NanoDisco artifact with provenance."""
from __future__ import annotations

import time
import pickle
import numpy as np
import jax


def nparams(x):
  return sum(int(np.prod(v.shape)) for v in jax.tree.leaves(x) if hasattr(v, "shape"))


def package(ckpt, out, agent_paths=None, note=""):
  d = pickle.load(open(ckpt, "rb"))
  rp = d.get("best_rule", d.get("rule"))
  agents = {name: pickle.load(open(p, "rb")) for name, p in (agent_paths or {}).items()}
  if "agent" in d and "default" not in agents:
    agents["default"] = d["agent"]
  if "agent_catch" in d:
    agents["catch"] = d["agent_catch"]
  art = {
      "format": "nanodisco-rule-v1",
      "rule": rp,
      "rule_module": "nanodisco.rule_episodic",
      "agents": agents,
      "memconfig": d.get("memconfig", {"value_dim": 64, "slots": 512}),
      "provenance": {
          "source_checkpoint": ckpt,
          "packaged": time.strftime("%Y-%m-%d %H:%M:%S UTC", time.gmtime()),
          "note": note,
          "rule_params": nparams(rp),
          "agent_params": {k: nparams(a) for k, a in agents.items()},
      },
  }
  pickle.dump(art, open(out, "wb"))
  print("packaged", out, "rule_params", art["provenance"]["rule_params"],
        "agents", art["provenance"]["agent_params"])
  return art
