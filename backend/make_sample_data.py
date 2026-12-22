"""Write the simulated demo spectra to disk in three layouts, to try the different upload paths.

    python make_sample_data.py            -> ../sample_data/
"""
import os
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
from app.demo import generate  # noqa: E402

root = Path(__file__).resolve().parent.parent / "sample_data"
spectra = generate()
x = spectra[0]["x"]

# 1) one file per spectrum, one sub-folder per class  -> upload the folder, classes are detected
for s in spectra:
    d = root / "by_folder" / s["class"]
    d.mkdir(parents=True, exist_ok=True)
    with open(d / f"{s['name']}.txt", "w") as f:
        f.write("# Simulated Raman spectrum (demo data)\nRaman shift (cm-1)\tIntensity\n")
        f.writelines(f"{a:.2f}\t{b:.3f}\n" for a, b in zip(s["x"], s["y"]))

# 2) a table with one spectrum per row and a class column  -> "By label"
with open(root / "labelled_rows.csv", "w") as f:
    f.write("name,class," + ",".join(f"{v:.2f}" for v in x) + "\n")
    for s in spectra:
        f.write(f"{s['name']},{s['class']}," + ",".join(f"{v:.3f}" for v in s["y"]) + "\n")

# 3) spectra in columns without labels  -> drag & drop into classes
rng = np.random.default_rng(1)
pick = rng.choice(len(spectra), 24, replace=False)
with open(root / "unlabelled_columns.csv", "w") as f:
    f.write("wavenumber," + ",".join(f"unknown_{i + 1:02d}" for i in range(len(pick))) + "\n")
    for j, v in enumerate(x):
        f.write(f"{v:.2f}," + ",".join(f"{spectra[k]['y'][j]:.3f}" for k in pick) + "\n")

print(f"Wrote {len(spectra)} spectra to {root}")
