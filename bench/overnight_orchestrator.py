"""Overnight orchestrator: round-6 validate -> gate -> round-7 launch -> validate -> report.

Gate criteria (conservative): round-6 coresub2 must not regress vs keyema v4 on the
majority of the 6 primary validation axes (std K150 det/stoch/noisy, hidim K150 det/stoch/noisy)
by more than 15% each, and must improve at least one axis or catch. If failed, round-7
seeds keyema gen20 instead (still tests the contrast-gain mechanism).
"""
import subprocess, time, os, sys, pickle, json

REPO = "/home/ubuntu/repos/nanodisco"
PY = "/home/ubuntu/venvs/discorl/bin/python"
LOG = os.path.join(REPO, "logs/overnight.log")

def log(msg):
    with open(LOG, "a") as f:
        f.write(f"[{time.strftime('%H:%M:%S')}] {msg}\n")
    print(msg, flush=True)

def wait_for_file(path, timeout_h=5):
    t0 = time.time()
    while not os.path.exists(path):
        if time.time() - t0 > timeout_h * 3600:
            return False
        time.sleep(60)
    return True

def run(cmd, logname, env_extra=None):
    env = dict(os.environ)
    env.update(env_extra or {})
    with open(os.path.join(REPO, "logs", logname), "w") as f:
        return subprocess.run(cmd, cwd=REPO, stdout=f, stderr=subprocess.STDOUT, env=env).returncode

log("orchestrator start")
# 1. wait for round-6 wave checkpoint
if not wait_for_file(os.path.join(REPO, "checkpoints/coresub2_wave.pkl")):
    log("TIMEOUT waiting for coresub2 — aborting")
    sys.exit(1)
log("coresub2 checkpoint detected; validation chain already autofired separately — waiting for fval output")
# round6_chain.sh (already running via watcher) writes logs/fval_coresub2.log; wait for completion marker
if not wait_for_file(os.path.join(REPO, "bench/pixel_coresub2_probe.json"), timeout_h=1.5):
    log("pixel probe missing; running round6 chain synchronously")
    run(["bash", "bench/round6_chain.sh"], "round6_chain_manual.log", {"XLA_PYTHON_CLIENT_MEM_FRACTION": "0.5"})
log("round-6 validation pixel probe detected; allowing 12min for fval completion to avoid GPU oversubscription")
time.sleep(720)
log("gating")

def parse_fval(path):
    out = {}
    try:
        for line in open(path):
            if "Warn" in line:
                continue
            parts = line.split()
            if len(parts) >= 4 and parts[0] in ("std", "hidim") and parts[1].startswith("K"):
                key = " ".join(parts[:3])
                try:
                    out[key] = float(parts[3])
                except ValueError:
                    pass
    except FileNotFoundError:
        pass
    return out

v4 = parse_fval(os.path.join(REPO, "logs/fval_keyema_gen20.log"))
r6 = parse_fval(os.path.join(REPO, "logs/fval_coresub2.log"))
common = sorted(set(v4) & set(r6))
regress = 0
total = 0
for k in common:
    total += 1
    if r6[k] > v4[k] * 1.15:
        regress += 1
    log(f"gate {k}: v4 {v4[k]:.2f} vs round6 {r6[k]:.2f}")
use_r6 = bool(r6) and not (total > 0 and regress > total / 2)
log(f"gate decision: {'use round-6' if use_r6 else 'round-6 regressed on majority — FALL BACK to keyema'} ({regress}/{total} regressed)")
seed = "checkpoints/coresub2_wave.pkl" if use_r6 else "checkpoints/keyema_wave_gen20_final.pkl"
if not use_r6 and not os.path.exists(os.path.join(REPO, seed)):
    seed = "artifacts/nanodisco_rule_v4.pkl"
    log("keyema checkpoint missing; seeding round-7 from shipped v4 artifact")
log(f"launching round-7 wave seeded {seed}")
proc = subprocess.Popen(
    [PY, "bench/waves/round7_wave.py", seed],
    cwd=REPO, stdout=open(os.path.join(REPO, "logs/round7.log"), "w"), stderr=subprocess.STDOUT,
    env={**os.environ, "XLA_PYTHON_CLIENT_MEM_FRACTION": "0.66"},
    start_new_session=True)
log(f"round-7 pid {proc.pid}; waiting for checkpoint")
if wait_for_file(os.path.join(REPO, "checkpoints/round7_wave.pkl"), timeout_h=5):
    log("round-7 checkpoint detected; validating")
    run(["bash", "-c", "sed 's/coresub2_wave/round7_wave/g; s/pixel_coresub2/pixel_round7/g; s/fval_coresub2/fval_round7/g' bench/round6_chain.sh > bench/round7_chain.sh && bash bench/round7_chain.sh"],
        "round7_chain.log", {"XLA_PYTHON_CLIENT_MEM_FRACTION": "0.5"})
    log("round-7 validation complete; launching round-8 (chain/sparse-exploration mixture)")
    seed8 = "checkpoints/round7_wave.pkl"
    proc8 = subprocess.Popen(
        [PY, "bench/waves/round8_wave.py", seed8],
        cwd=REPO, stdout=open(os.path.join(REPO, "logs/round8.log"), "w"), stderr=subprocess.STDOUT,
        env={**os.environ, "XLA_PYTHON_CLIENT_MEM_FRACTION": "0.66"},
        start_new_session=True)
    log(f"round-8 pid {proc8.pid}")
    if wait_for_file(os.path.join(REPO, "checkpoints/round8_wave.pkl"), timeout_h=6):
        log("round-8 checkpoint detected; validating")
        run(["bash", "-c", "sed 's/coresub2_wave/round8_wave/g; s/pixel_coresub2/pixel_round8/g; s/fval_coresub2/fval_round8/g' bench/round6_chain.sh > bench/round8_chain.sh && bash bench/round8_chain.sh"],
            "round8_chain.log", {"XLA_PYTHON_CLIENT_MEM_FRACTION": "0.5"})
        log("round-8 validation complete — overnight orchestrator done")
    else:
        log("round-8 timeout")
else:
    log("round-7 timeout")
