"""Lineage provenance for discovery checkpoints (S3-2).

Wave snapshots written by ``cma_refine_groups`` / ``cma_refine`` can carry a
``meta`` dict (opt-in: ``snapshot_meta=True`` or ``ND_SNAPSHOT_META=1``) that
records everything needed to re-trace the rule exactly: the rule module's
compile-time switches (KEY_EMA, ITER_READS, CONTRAST_DIR, TOPK, ACCUM_WRITE,
the ND_* kernel-layout constants), every ND_* environment variable (ND_DIRSCALE
...), the trained head keys, the call's kwargs and seed, jax/jaxlib versions,
the git commit, the parent rule's hash and gate verdict, and timestamps.

``load_parent`` is the gated, self-describing replacement for the ad-hoc
``d.get("best_rule") or d["rule"]`` loaders: it refuses parents without an
accepted gate verdict (``<ckpt>.gate.json``, written by the S3-1 gate) unless
``allow_ungated``, applies the parent's module flags to the current process and
returns the requested rule.

Nothing in this module runs unless called; the CMA trajectory never depends on
it (meta is built host-side from values that already exist).
"""
from __future__ import annotations

import datetime as _dt
import functools
import hashlib
import json
import os
import pickle
import subprocess
import sys
import warnings

import numpy as np

META_VERSION = 1
SNAPSHOT_META_ENV = "ND_SNAPSHOT_META"
# ND_* variables that do not change what a rule computes; recorded but never
# applied/cleared by apply_flags (persistent compile cache switches included:
# they change only whether programs are reloaded from disk, never their values).
NON_SEMANTIC_ENV = frozenset({SNAPSHOT_META_ENV, "ND_COMPILE_CACHE", "ND_INIT_JIT", "ND_COMPILE_CACHE_DIR",
                              "ND_PREWARM_THREADS", "ND_TERM_THREADS"})
GATE_SUFFIX = ".gate.json"


class LineageError(RuntimeError):
  """A parent checkpoint cannot be used as requested (ungated, rejected, or legacy without flags)."""


def snapshot_meta_enabled(flag=None):
  """Resolve the snapshot_meta kwarg: None -> env ND_SNAPSHOT_META ("0" default = HEAD behaviour)."""
  if flag is None:
    return os.environ.get(SNAPSHOT_META_ENV, "0") == "1"
  return bool(flag)


# ----------------------------------------------------------------------------- hashing / sanitizing

def _leaves(tree, prefix=""):
  if isinstance(tree, dict):
    for k in sorted(tree, key=str):
      yield from _leaves(tree[k], f"{prefix}/{k}")
  elif isinstance(tree, (list, tuple)):
    for i, v in enumerate(tree):
      yield from _leaves(v, f"{prefix}[{i}]")
  else:
    yield prefix, tree


def rule_sha256(rule):
  """Content hash of a rule pytree: sorted key paths + dtype + shape + raw bytes of every leaf."""
  h = hashlib.sha256()
  for path, v in _leaves(rule):
    h.update(path.encode())
    if v is None or isinstance(v, (bool, int, float, str)):
      h.update(repr(v).encode())
      continue
    a = np.asarray(v)
    h.update(str(a.dtype).encode()); h.update(str(a.shape).encode())
    h.update(np.ascontiguousarray(a).tobytes())
  return h.hexdigest()


def sanitize(v, _depth=0):
  """JSON-able, pickle-cheap summary of a call argument (arrays/modules/pytrees are summarised)."""
  if _depth > 6:
    return repr(v)[:200]
  if v is None or isinstance(v, (bool, int, float, str)):
    return v
  if isinstance(v, np.generic):
    return v.item()
  if type(v).__name__ == "module":
    return {"module": v.__name__}
  if isinstance(v, dict):
    if v and all(hasattr(x, "shape") or isinstance(x, dict) for x in v.values()) and \
       any(hasattr(x, "shape") for _, x in _leaves(v)):
      return {"pytree_sha256": rule_sha256(v)}
    return {str(k): sanitize(x, _depth + 1) for k, x in v.items()}
  if isinstance(v, (set, frozenset)):
    return sorted((sanitize(x, _depth + 1) for x in v), key=repr)
  if isinstance(v, (list, tuple)):
    return [sanitize(x, _depth + 1) for x in v]
  if hasattr(v, "shape") and hasattr(v, "dtype"):
    a = np.asarray(v)
    if a.size <= 64:
      return {"array": a.tolist(), "dtype": str(a.dtype)}
    return {"array_sha256": hashlib.sha256(np.ascontiguousarray(a).tobytes()).hexdigest(),
            "shape": list(a.shape), "dtype": str(a.dtype)}
  return repr(v)[:200]


# ----------------------------------------------------------------------------- flags / environment

def _flag_value(x):
  return isinstance(x, (bool, int, float, str)) and not isinstance(x, type)


def rule_module_flags(rule_impl):
  """Module-level UPPERCASE scalar switches of the rule module (KEY_EMA, ITER_READS, CONTRAST_DIR, ...)."""
  if rule_impl is None:
    return {}
  return {k: getattr(rule_impl, k) for k in sorted(dir(rule_impl))
          if k.isupper() and not k.startswith("_") and _flag_value(getattr(rule_impl, k))}


def nd_env():
  return {k: v for k, v in sorted(os.environ.items()) if k.startswith("ND_")}


@functools.lru_cache(maxsize=None)
def git_info(repo_dir=None):
  repo_dir = repo_dir or os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
  def run(*args):
    try:
      return subprocess.run(["git", "-C", repo_dir, *args], capture_output=True, text=True,
                            timeout=10).stdout.strip() or None
    except Exception:
      return None
  commit = run("rev-parse", "HEAD")
  dirty = run("status", "--porcelain", "--untracked-files=no")
  return {"commit": commit, "dirty": bool(dirty) if commit else None}


def versions():
  out = {"python": sys.version.split()[0], "numpy": np.__version__}
  try:
    import jax, jaxlib
    out["jax"] = jax.__version__; out["jaxlib"] = jaxlib.__version__
    out["backend"] = jax.default_backend()
  except Exception:
    pass
  return out


def module_flags(rule_impl=None, head_keys=None):
  """Everything that changes what a rule computes but is not stored in the rule pytree."""
  env = nd_env()
  mod = rule_module_flags(rule_impl)
  ds = env.get("ND_DIRSCALE")
  return {
      "rule_impl": getattr(rule_impl, "__name__", None),
      "module": mod,
      "env": env,
      "head_keys": list(head_keys) if head_keys is not None else None,
      # top-level copies read by rule_episodic.apply_artifact_arch (meta.contrast_dir / meta.dirscale)
      "contrast_dir": bool(mod.get("CONTRAST_DIR", False)),
      "dirscale": float(ds) if ds is not None else None,
  }


def _parse_flag_string(s):
  """'KEY_EMA=1,CONTRAST_DIR=1,ITER_READS=1,ND_DIRSCALE=0.5' -> {"module": {...}, "env": {...}}."""
  mod, env = {}, {}
  for part in [p.strip() for p in s.split(",") if p.strip()]:
    k, _, v = part.partition("=")
    k, v = k.strip(), v.strip()
    if k.startswith("ND_"):
      env[k] = v
      continue
    lv = v.lower()
    if lv in ("1", "true", "on", "yes") and k not in ("ITER_READS", "TOPK"):
      val = True
    elif lv in ("0", "false", "off", "no") and k not in ("ITER_READS", "TOPK"):
      val = False
    else:
      try:
        val = int(v)
      except ValueError:
        try:
          val = float(v)
        except ValueError:
          val = v
    mod[k] = val
  return {"module": mod, "env": env}


def _normalize_flags(flags):
  if flags is None:
    return None
  if isinstance(flags, str):
    return _parse_flag_string(flags)
  if "module" in flags or "env" in flags:
    return {"module": dict(flags.get("module") or {}), "env": dict(flags.get("env") or {})}
  mod = {k: v for k, v in flags.items() if not k.startswith("ND_")}
  env = {k: str(v) for k, v in flags.items() if k.startswith("ND_")}
  return {"module": mod, "env": env}


def apply_flags(flags, rule_impl=None, clear_env=True):
  """Set the rule module's switches and ND_* env vars from recorded/explicit flags.

  Module switches are compile-time constants read at trace time, so call this
  before anything is traced with the rule.  Env-backed constants that are read
  at import time (rule_episodic.NORM_AFTER_AV etc.) are restored through the
  module dict, which is recorded alongside the env.  With clear_env, semantic
  ND_* variables absent from the record are removed (e.g. a stray ND_DIRSCALE).
  Returns {"module": {name: (old, new)}, "env": {name: (old, new)}} for changed entries.
  """
  flags = _normalize_flags(flags) or {"module": {}, "env": {}}
  if rule_impl is None:
    from nanodisco import rule_episodic as rule_impl
  changed = {"module": {}, "env": {}}
  for k, v in flags["module"].items():
    if not hasattr(rule_impl, k):
      raise LineageError(f"flag {k} not defined in {rule_impl.__name__}")
    old = getattr(rule_impl, k)
    if old != v or type(old) is not type(v):
      setattr(rule_impl, k, v)
      changed["module"][k] = (old, v)
  rec_env = {k: str(v) for k, v in flags["env"].items() if k not in NON_SEMANTIC_ENV}
  if clear_env:
    for k in [k for k in os.environ if k.startswith("ND_") and k not in NON_SEMANTIC_ENV and k not in rec_env]:
      changed["env"][k] = (os.environ.pop(k), None)
  for k, v in rec_env.items():
    if os.environ.get(k) != v:
      changed["env"][k] = (os.environ.get(k), v)
      os.environ[k] = v
  return changed


# ----------------------------------------------------------------------------- snapshot meta

def now_iso():
  return _dt.datetime.now(_dt.timezone.utc).isoformat(timespec="seconds")


def start_meta(fn_name, call_args, rule_impl=None, head_keys=None, parent_info=None, base_rule=None,
               drop=("trace",)):
  """Meta fields fixed at call start (before tracing): flags, kwargs, versions, git, parent."""
  kwargs = {k: sanitize(v) for k, v in call_args.items()
            if k not in drop and k not in ("rule_impl", "base_rule", "parent_info", "snapshot_meta")}
  parent = dict(parent_info) if parent_info else {}
  if base_rule is not None:
    parent.setdefault("sha256", rule_sha256(base_rule))
  parent.setdefault("path", None)
  parent.setdefault("gate_verdict", None)
  flags = module_flags(rule_impl, head_keys)
  return {
      "meta_version": META_VERSION,
      "fn": fn_name,
      "flags": flags,
      "contrast_dir": flags["contrast_dir"],  # rule_episodic.apply_artifact_arch reads these two
      "dirscale": flags["dirscale"],
      "kwargs": kwargs,
      "seed": call_args.get("seed"),
      "parent": parent,
      "git": git_info(),
      "versions": versions(),
      "host": os.uname().nodename if hasattr(os, "uname") else None,
      "pid": os.getpid(),
      "argv": list(sys.argv),
      "t_start": now_iso(),
  }


def snapshot_meta(meta0, gen, hist, best, rule, seconds, final):
  """Per-write meta: start meta + progress fields and the child's own rule hash."""
  m = dict(meta0)
  m.update({"gen": int(gen), "final": bool(final), "hist_center": [float(h) for h in hist],
            "best": float(best), "seconds": float(seconds), "t_write": now_iso(),
            "rule_sha256": rule_sha256(rule)})
  return m


# ----------------------------------------------------------------------------- gated loading

def gate_path(path):
  return str(path) + GATE_SUFFIX


def read_gate(path):
  gp = gate_path(path)
  if not os.path.exists(gp):
    return None
  with open(gp) as f:
    return json.load(f)


PICK_KEYS = {"center": "rule", "rule": "rule", "best": "best_rule", "best_rule": "best_rule",
             "initial": "initial_rule", "parent": "initial_rule"}


def load_parent(path, require=("ACCEPT",), pick="center", allow_ungated=False, flags=None,
                rule_impl=None, apply=True, clear_env=True, return_info=False, log=True):
  """Load a parent checkpoint for chaining, refusing ungated/rejected parents.

  require       verdicts accepted from <path>.gate.json (str or tuple; e.g. ("ACCEPT", "NULL")).
  pick          "center" (CMA mean, `rule`) | "best" (`best_rule`) | "initial" (`initial_rule`).
  allow_ungated exploratory override: a missing gate file or a verdict outside `require`
                only warns (logged to stderr and returned in info["warnings"]).
  flags         explicit flags ("KEY_EMA=1,CONTRAST_DIR=1,..." or dict); REQUIRED for legacy
                checkpoints without meta, overrides meta entries otherwise.
  apply         set the module switches/env of the parent in this process (before tracing).
  Returns the rule dict, or (rule, info) with return_info.
  """
  if isinstance(require, str):
    require = (require,)
  require = tuple(require)
  warn = []
  gate = read_gate(path)
  verdict = None if gate is None else gate.get("verdict")
  if gate is None:
    msg = f"{path}: no gate verdict ({gate_path(path)} missing)"
    if not allow_ungated:
      raise LineageError(msg + "; run the S3-1 gate or pass allow_ungated=True (exploratory chain)")
    warn.append(msg + " [allow_ungated]")
  elif verdict not in require:
    msg = f"{path}: gate verdict {verdict!r} not in {require}"
    if not allow_ungated:
      raise LineageError(msg + "; pass require=(..., 'NULL') or allow_ungated=True to chain anyway")
    warn.append(msg + " [allow_ungated]")
  with open(path, "rb") as f:
    d = pickle.load(f)
  if pick not in PICK_KEYS:
    raise ValueError(f"pick must be one of {sorted(PICK_KEYS)}")
  key = PICK_KEYS[pick]
  if key not in d:
    raise LineageError(f"{path}: has no {key!r} (pick={pick!r}); keys {sorted(d)}")
  meta = d.get("meta")
  explicit = _normalize_flags(flags)
  if meta is None and explicit is None:
    raise LineageError(f"{path}: legacy checkpoint without meta; pass flags='KEY_EMA=1,ITER_READS=1,"
                       "CONTRAST_DIR=0,...' (the flags the wave was traced with)")
  eff = {"module": {}, "env": {}}
  if meta is not None:
    mf = meta.get("flags", {})
    eff["module"].update(mf.get("module") or {})
    eff["env"].update(mf.get("env") or {})
  if explicit is not None:
    if meta is not None:
      clash = {k: (eff["module"][k], v) for k, v in explicit["module"].items()
               if k in eff["module"] and eff["module"][k] != v}
      if clash:
        warn.append(f"{path}: explicit flags override meta {clash}")
    eff["module"].update(explicit["module"]); eff["env"].update(explicit["env"])
  if rule_impl is None:
    from nanodisco import rule_episodic as rule_impl
  changed = apply_flags(eff, rule_impl, clear_env=clear_env) if apply else {}
  for w in warn:
    if log:
      print("[lineage] WARNING", w, file=sys.stderr, flush=True)
    warnings.warn(w)
  rule = dict(d[key])
  if not return_info:
    return rule
  info = {"path": str(path), "pick": pick, "key": key, "verdict": verdict, "gate": gate,
          "flags": eff, "changed": changed, "warnings": warn, "meta": meta,
          "parent_info": {"path": os.path.abspath(str(path)), "sha256": rule_sha256(d[key]),
                          "gate_verdict": verdict, "pick": pick}}
  return rule, info


def append_edge(log_path, **edge):
  """Append one lineage edge ({child, parent, verdict, ...}) to logs/lineage.jsonl."""
  edge.setdefault("t", now_iso())
  os.makedirs(os.path.dirname(os.path.abspath(log_path)), exist_ok=True)
  with open(log_path, "a") as f:
    f.write(json.dumps(sanitize(edge)) + "\n")
