"""S3-2 load_parent round-trip test (run in a FRESH process: module flags start at defaults).

usage: python roundtrip_test.py TREE SNAP.pkl LEGACY.pkl WORKDIR [replay OUT.pkl [noapply]]
  unit part: gate refusal/acceptance, pick, legacy refusal + --flags, env restore/clear,
             apply_artifact_arch compatibility.
  replay   : load_parent(SNAP, pick='initial') applies the recorded flags, then reruns
             cma_refine_groups with meta.kwargs; OUT.pkl is in harness format, compare it
             bitwise against the run that wrote SNAP.  'noapply' = negative control
             (apply=False: default module flags) which must DIFFER.
"""
import sys, os, json, pickle, shutil, time, hashlib
tree, snap, legacy, work = sys.argv[1:5]
sys.path.insert(0, tree)
os.chdir(tree)
import numpy as np
from nanodisco import rule_episodic as re_
from nanodisco import lineage as L  # alias module
from nanodisco.discovery.lineage import load_parent, LineageError, rule_sha256

os.makedirs(work, exist_ok=True)
replay = len(sys.argv) > 5 and sys.argv[5] == "replay"
noapply = len(sys.argv) > 7 and sys.argv[7] == "noapply"

def check(name, cond):
  print(("PASS " if cond else "FAIL ") + name, flush=True)
  if not cond:
    sys.exit(1)

def raises(fn):
  try:
    fn(); return None
  except LineageError as e:
    return str(e)

def set_gate(p, verdict):
  if verdict is None:
    if os.path.exists(p + ".gate.json"): os.remove(p + ".gate.json")
  else:
    json.dump({"verdict": verdict, "delta": 0.01}, open(p + ".gate.json", "w"))

print("fresh-process flags:", dict(KEY_EMA=re_.KEY_EMA, ITER_READS=re_.ITER_READS, CONTRAST_DIR=re_.CONTRAST_DIR),
      "ND env:", {k: v for k, v in os.environ.items() if k.startswith("ND_")}, flush=True)
d = pickle.load(open(snap, "rb"))
meta = d["meta"]
child = os.path.join(work, "child.pkl"); shutil.copy(snap, child)

if not replay:
  check("fresh process starts with KEY_EMA=False, CONTRAST_DIR=False", re_.KEY_EMA is False and re_.CONTRAST_DIR is False)
  set_gate(child, None)
  e = raises(lambda: load_parent(child)); print("   ", e); check("missing gate -> LineageError", e is not None and "no gate verdict" in e)
  check("refusal applied no flags", re_.KEY_EMA is False and re_.CONTRAST_DIR is False)
  set_gate(child, "REJECT")
  e = raises(lambda: load_parent(child)); print("   ", e); check("REJECT verdict -> LineageError", e is not None and "REJECT" in e)
  set_gate(child, "NULL")
  check("NULL refused by default", raises(lambda: load_parent(child)) is not None)
  r, info = load_parent(child, require=("ACCEPT", "NULL"), return_info=True, log=False)
  check("NULL accepted with require=('ACCEPT','NULL')", info["verdict"] == "NULL")
  re_.KEY_EMA = False; re_.CONTRAST_DIR = False  # reset for the next check
  set_gate(child, None)
  r, info = load_parent(child, allow_ungated=True, return_info=True, log=False)
  check("allow_ungated: loads with warning", len(info["warnings"]) == 1 and "allow_ungated" in info["warnings"][0])
  re_.KEY_EMA = False; re_.CONTRAST_DIR = False
  os.environ["ND_DIRSCALE"] = "0.25"  # stray env from the shell: must be cleared (parent had none)
  set_gate(child, "ACCEPT")
  r, info_c = load_parent(child, return_info=True)
  print("    changed:", info_c["changed"])
  check("ACCEPT: flags applied KEY_EMA=True CONTRAST_DIR=True ITER_READS=1",
        re_.KEY_EMA is True and re_.CONTRAST_DIR is True and re_.ITER_READS == 1)
  check("all recorded module flags equal", all(getattr(re_, k) == v for k, v in meta["flags"]["module"].items()))
  check("stray ND_DIRSCALE cleared", "ND_DIRSCALE" not in os.environ)
  check("pick=center returns rule bitwise", rule_sha256(r) == rule_sha256(d["rule"]) == meta["rule_sha256"])
  rb = load_parent(child, pick="best", log=False)
  check("pick=best returns best_rule", rule_sha256(rb) == rule_sha256(d["best_rule"]))
  ri, info = load_parent(child, pick="initial", return_info=True, log=False)
  check("pick=initial hash == meta.parent.sha256", rule_sha256(ri) == meta["parent"]["sha256"])
  check("parent_info (center) for the next child", info_c["parent_info"]["gate_verdict"] == "ACCEPT" and info_c["parent_info"]["sha256"] == meta["rule_sha256"])
  # recorded env restore: synthetic copy whose meta records ND_DIRSCALE=0.5
  d2 = dict(d); m2 = json.loads(json.dumps(meta)); m2["flags"]["env"] = {"ND_DIRSCALE": "0.5"}; m2["dirscale"] = 0.5
  d2["meta"] = m2; c2 = os.path.join(work, "child_ds.pkl"); pickle.dump(d2, open(c2, "wb")); set_gate(c2, "ACCEPT")
  load_parent(c2, log=False)
  check("recorded ND_DIRSCALE=0.5 restored", os.environ.get("ND_DIRSCALE") == "0.5")
  # existing apply_artifact_arch reads meta.contrast_dir / meta.dirscale
  re_.CONTRAST_DIR = False
  cd, ds = re_.apply_artifact_arch(d2)
  check("rule_episodic.apply_artifact_arch reads meta.contrast_dir/dirscale", cd is True and ds == 0.5 and re_.CONTRAST_DIR is True)
  # legacy checkpoint: no meta
  os.environ.pop("ND_DIRSCALE", None)
  leg = os.path.join(work, "legacy.pkl"); shutil.copy(legacy, leg); set_gate(leg, "ACCEPT")
  re_.KEY_EMA = False; re_.CONTRAST_DIR = False
  e = raises(lambda: load_parent(leg)); print("   ", e); check("legacy without flags -> LineageError", e is not None and "legacy" in e)
  r = load_parent(leg, flags="KEY_EMA=1,ITER_READS=1,CONTRAST_DIR=1,ND_DIRSCALE=1.0", log=False)
  check("legacy with --flags applies them", re_.KEY_EMA is True and re_.CONTRAST_DIR is True and re_.ITER_READS == 1
        and os.environ.get("ND_DIRSCALE") == "1.0")
  e = raises(lambda: load_parent(leg, flags="NOT_A_FLAG=1"))
  check("unknown flag name refused", e is not None and "NOT_A_FLAG" in e)
  print("UNIT ALL PASS")
else:
  out = os.path.abspath(sys.argv[6])
  set_gate(child, "ACCEPT")
  base_rule, info = load_parent(child, pick="initial", return_info=True, apply=not noapply)
  print("applied:", info["changed"], flush=True)
  print("flags now:", dict(KEY_EMA=re_.KEY_EMA, ITER_READS=re_.ITER_READS, CONTRAST_DIR=re_.CONTRAST_DIR), flush=True)
  from nanodisco.discovery.blackbox_groups import cma_refine_groups
  kw = dict(meta["kwargs"]); memconfig = kw.pop("memconfig")
  kw["out_path"] = out + ".snap"
  for k in ("families", "pixel_envs", "pi_scale_pieces"):
    if isinstance(kw.get(k), list) and k != "pi_scale_pieces":
      kw[k] = tuple(kw[k])
  trace = []; t0 = time.time()
  snap2, info2 = cma_refine_groups(re_, base_rule, memconfig, trace=trace, **kw)
  fb = open(kw["out_path"], "rb").read(); written = pickle.loads(fb)
  pickle.dump({"trace": trace, "hist": info2["hist"], "best": info2["best"], "wall": time.time() - t0, "kw": {}, "mode": "groups",
               "ret": {k: v for k, v in snap2.items() if k != "meta"}, "ret_meta": snap2.get("meta"),
               "file": {k: v for k, v in written.items() if k != "meta"}, "file_meta": written.get("meta"),
               "file_sha256": hashlib.sha256(fb).hexdigest(), "file_keys": sorted(written)}, open(out, "wb"))
  print("replay done", out, "hist", info2["hist"], flush=True)
