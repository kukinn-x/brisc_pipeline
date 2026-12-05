"""Run the tuning grid for all three backbones (calls 02_train_cv.py once per config).

  python run_grid.py            # full grid: 3 archs x 2 lr x 2 aug = 12 runs
  python run_grid.py --quick    # smoke test: 1 config per arch, 2 epochs
Finished runs (runs/<tag>/metrics.json exists) are skipped, so the script can be restarted.
"""
import argparse
import itertools
import subprocess
import sys
from pathlib import Path

BASE = Path(__file__).resolve().parent
SHORT = {"mobilenet_v3_small": "mnv3", "efficientnet_b0": "eff", "shufflenet_v2_x1_0": "shuf"}

ap = argparse.ArgumentParser()
ap.add_argument("--splits", default=str(BASE / "outputs" / "splits.csv"))
ap.add_argument("--out", default=str(BASE / "runs"))
ap.add_argument("--img_size", type=int, default=224)
ap.add_argument("--quick", action="store_true")
a = ap.parse_args()

lrs, augs, epochs = ([1e-3], [1], 2) if a.quick else ([1e-3, 3e-4], [0, 1], 15)
for arch, lr, aug in itertools.product(SHORT, lrs, augs):
    tag = f"{SHORT[arch]}_lr{lr:g}_aug{aug}" + ("_quick" if a.quick else "")
    if (Path(a.out) / tag / "metrics.json").exists():
        print("skip", tag)
        continue
    cmd = [sys.executable, str(BASE / "02_train_cv.py"), "--splits", a.splits, "--arch", arch, "--lr", str(lr),
           "--aug", str(aug), "--epochs", str(epochs), "--img_size", str(a.img_size),
           "--tag", tag, "--out", a.out]
    print("\n>>>", " ".join(cmd), flush=True)
    subprocess.run(cmd, check=True)
