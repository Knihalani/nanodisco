"""Package the best-validated overnight artifact as v5.
Usage: python bench/package_v5.py <checkpoint.pkl> <version_tag>
Copies rule + memconfig into artifacts/nanodisco_rule_<tag>.pkl with metadata."""
import sys, pickle, time

src = sys.argv[1]
tag = sys.argv[2] if len(sys.argv) > 2 else "v5"
d = pickle.load(open(src, "rb"))
rule = d.get("best_rule") or d["rule"]
out = {
    "rule": rule,
    "memconfig": {"value_dim": 64, "slots": 1024},
    "meta": {
        "source": src,
        "packaged": time.strftime("%Y-%m-%d %H:%M UTC"),
        "keyema": True, "iter_reads": 1,
        "notes": "overnight rounds 6-8: substrate shaping + confidence gain + needle mixture",
    },
}
dst = f"artifacts/nanodisco_rule_{tag}.pkl"
pickle.dump(out, open(dst, "wb"))
print("packaged", dst)
