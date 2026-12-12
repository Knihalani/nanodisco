import sys, pickle
src, dst = sys.argv[1], sys.argv[2]
d = pickle.load(open(src, "rb"))
rule = d["best_rule"] if "best_rule" in d else d.get("rule")
if rule is None and "best" in d: rule = d["best"]
out = {"rule": rule}
pickle.dump(out, open(dst, "wb"))
print("extracted keys:", list(out.keys()), "rule keys:", len(rule) if hasattr(rule, "__len__") else "?")
