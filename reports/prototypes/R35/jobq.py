"""Run cells in parallel: python jobq.py JOBS.txt NPAR.  Each line: OUTNAME ENV ART NSEEDS VAR=VAL ...
Skips cells whose OUT json exists.  Logs to out/OUTNAME.log."""
import sys, os, subprocess, time
D = os.path.dirname(os.path.abspath(__file__))
PY = os.path.join(os.path.dirname(D), "venv/bin/python")
jobs = [l.split() for l in open(sys.argv[1]) if l.strip() and not l.startswith("#")]
npar = int(sys.argv[2])
running = []
def launch(j):
  name, env, art, ns, *kv = j
  out = f"{D}/out/{name}.json"
  if os.path.exists(out):
    return None
  e = dict(os.environ, XLA_PYTHON_CLIENT_MEM_FRACTION="0.1", JAX_PLATFORMS="cpu")
  for x in kv:
    k, v = x.split("=", 1); e[k] = v
  return subprocess.Popen([PY, f"{D}/run_one.py", env, art, ns, out], env=e,
                          stdout=open(f"{D}/out/{name}.log", "w"), stderr=subprocess.STDOUT)
q = list(jobs)
while q or running:
  running = [p for p in running if p.poll() is None]
  while q and len(running) < npar:
    p = launch(q.pop(0))
    if p: running.append(p)
  time.sleep(2)
print("QUEUE DONE", flush=True)
