"""Package the final artifact with architecture flags baked in. Usage: python bench/package_final.py <ckpt.pkl> <outname>"""
import sys, pickle, time
src = sys.argv[1]
out = sys.argv[2]
d = pickle.load(open(src, "rb"))
rule = dict(d.get("rule") or d.get("best_rule"))
rule["_contrast_dir"] = True
rule["_dirscale"] = 4.0
meta = {"packaged": time.strftime("%Y-%m-%d %H:%M UTC"), "keyema": True, "iter_reads": 1,
        "contrast_dir": True, "dirscale": 4.0, "source": src}
pickle.dump({"rule": rule, "memconfig": {"value_dim": 64, "slots": 1024}, "meta": meta},
            open(out, "wb"))
print("packaged", out)
