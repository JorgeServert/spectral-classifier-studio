"""Synthetic Raman-like demo dataset (clearly labelled as simulated in the UI)."""
from __future__ import annotations

import numpy as np

# (centre cm-1, width) of typical biological Raman bands
BANDS = [(621, 8), (643, 8), (720, 10), (783, 10), (853, 12), (935, 14), (1003, 6), (1031, 8), (1090, 14),
         (1125, 12), (1160, 10), (1250, 22), (1340, 16), (1450, 18), (1520, 10), (1580, 12), (1655, 20), (1745, 12)]

# relative band amplitudes per class (shared base + class-specific modulations)
BASE = np.array([.25, .2, .45, .55, .35, .3, 1.0, .35, .5, .45, .3, .55, .7, .85, .2, .4, .9, .15])
CLASS_MODS = {
    "Group A": np.ones(len(BANDS)),
    "Group B": np.array([1, 1, 1.24, 1.17, 1, 1, 1, 1, 1.1, 1, 1, .93, 1.07, 1, 1, 1, .91, 1]),
    "Group C": np.array([1, 1.14, 1, 1, 1.09, 1, .93, 1, 1, 1.1, 1.17, 1, 1, 1.07, 1.2, 1.13, 1, 1.25]),
}


def _lorentz(x, c, w):
    return 1.0 / (1.0 + ((x - c) / (w / 2)) ** 2)


def generate(n_per_class: int = 40, n_points: int = 900, seed: int = 7, samples_per_class: int = 4):
    rng = np.random.default_rng(seed)
    x = np.linspace(600, 1800, n_points)
    peaks = np.array([_lorentz(x, c, w) for c, w in BANDS])  # (bands, points)
    out = []
    for cname, mod in CLASS_MODS.items():
        for i in range(n_per_class):
            sample = i % samples_per_class + 1
            amp = BASE * mod * rng.normal(1, 0.08, len(BANDS))
            shift = rng.normal(0, 0.8)
            pk = np.array([_lorentz(x, c + shift, w) for c, w in BANDS]) if abs(shift) > 0.3 else peaks
            signal = amp @ pk
            # fluorescence background: broad, sloped, varies a lot between spectra
            t = (x - x.min()) / np.ptp(x)
            bg = rng.uniform(1.5, 5) * np.exp(-rng.uniform(0.5, 2) * t) + rng.uniform(0, 1.5) * t + rng.uniform(0.5, 2)
            scale = rng.uniform(300, 900)
            y = scale * (signal + bg) + rng.normal(0, 0.015 * scale, n_points)
            if rng.random() < 0.15:  # cosmic ray
                j = rng.integers(10, n_points - 10)
                y[j] += scale * rng.uniform(1.5, 4)
            out.append({"name": f"{cname.split()[-1]}_{sample}_{i // samples_per_class + 1:02d}",
                        "class": cname, "group": f"{cname} – sample {sample}", "x": x, "y": y})
    return out
