"""R36 job lists: main.txt (7 arms x 11 envs, 16 seeds), a0.txt (pure compute, ND_CE_ALPHA=0, 4 seeds, 2 reps).
Run: python jobq.py main.txt 2 ; python jobq.py a0.txt 1 (nothing else running)."""
envs = ["Seaquest-MinAtar", "SimpleBandit-bsuite", "Asterix-MinAtar", "SpaceInvaders-MinAtar", "Breakout-MinAtar",
        "Catch-bsuite", "Freeway-MinAtar", "DeepSea-bsuite", "DiscountingChain-bsuite", "FourRooms-misc", "MemoryChain-bsuite"]
X = "ND_CE_PLAN=1 ND_CE_DESC=exact ND_CE_WARM=1 ND_CE_FAST=1"
arms = [("off", "ND_CE_PLAN=0"), ("ce64", "ND_CE_PLAN=1"), ("ex128w2", X + " ND_CE_SLOTS=128 ND_CE_SWEEPS=2"),
        ("ex256w2", X + " ND_CE_SLOTS=256 ND_CE_SWEEPS=2"), ("orc256", "ND_CE_PLAN=1 ND_CE_DESC=oracle ND_CE_SLOTS=256"),
        ("ce64w2", "ND_CE_PLAN=1 ND_CE_WARM=1 ND_CE_SWEEPS=2 ND_CE_FAST=1"), ("ex256w5", X + " ND_CE_SLOTS=256 ND_CE_SWEEPS=5")]
with open("main.txt", "w") as f:
  for a, fl in arms:
    for e in envs: f.write(f"v2_{a}_{e} {e} v2 16 {fl}\n")
with open("a0.txt", "w") as f:
  for r in (1, 2):
    for e in ("Asterix-MinAtar", "Catch-bsuite"):
      for a, fl in arms: f.write(f"a0r{r}_{a}_{e} {e} v2 4 ND_CE_ALPHA=0 {fl}\n")
# same-host ce64 baseline after the container restart (cal.txt / cal2.txt):
with open("cal.txt", "w") as f:
  for e in envs: f.write(f"cal_ce64_{e} {e} v2 16 ND_CE_PLAN=1\n")
