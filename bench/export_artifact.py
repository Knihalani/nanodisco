"""Package a checkpoint's rule as a deployable artifact {rule, memconfig, meta}.

  python bench/export_artifact.py checkpoints/r12_new_t02.pkl artifacts/nanodisco_rule_r12w.pkl

The rule is the checkpoint's best_rule (else rule).  If it carries a CE record (`_ce_plan` True,
written by discovery), the record's sweeps/warm/alpha are set to the deployment constants
(decisions.md: alpha 3, 20 sweeps, no warm, default (non-FAST) planner), so apply_artifact_arch's auto-enable deploys the
rule exactly as the gate, scoreboard and protocol A evaluated it.  Without a CE record the rule is
copied unchanged.  meta records the source and any gate decision; it does not change behaviour.
"""
import pickle
import sys

DEPLOY_CE = {"_ce_sweeps": 20, "_ce_warm": False, "_ce_alpha0": 3.0, "_ce_fast": False}


def export(d, source):
  rule = dict(d.get("best_rule") or d["rule"])
  if rule.get("_ce_plan") is True:
    rule.update(DEPLOY_CE)
  meta = {"source": source}
  for k in ("picked_from", "gate"):
    if k in d:
      meta[k] = d[k]
  return {"rule": rule, "memconfig": d["memconfig"], "meta": meta}


if __name__ == "__main__":
  src, dst = sys.argv[1:3]
  art = export(pickle.load(open(src, "rb")), src)
  pickle.dump(art, open(dst, "wb"))
  r = art["rule"]
  print(f"{dst}: rule from {src} ({art['meta'].get('picked_from', 'best_rule')}); "
        f"CE record: {({k: r[k] for k in sorted(r) if k.startswith('_ce_')}) or 'none'}")
