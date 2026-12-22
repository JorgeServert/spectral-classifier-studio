"""Spectral preprocessing: common axis, cropping, despiking, smoothing, baseline, normalisation."""
from __future__ import annotations

import numpy as np
from scipy.linalg import solveh_banded
from scipy.signal import savgol_filter

_trapz = getattr(np, "trapezoid", None) or np.trapz  # numpy >= 2 renamed trapz

DEFAULT_CONFIG = {
    "crop": {"enabled": False, "min": None, "max": None},
    "despike": {"enabled": False, "threshold": 7.0, "window": 3},
    "smooth": {"enabled": True, "window": 11, "polyorder": 3},
    "baseline": {"enabled": True, "method": "als", "lam": 1e5, "p": 0.01, "degree": 5, "iterations": 100},
    "normalize": {"enabled": True, "method": "snv", "peak": None},
    "derivative": {"enabled": False, "order": 1, "window": 15, "polyorder": 3},
    "binning": {"enabled": False, "factor": 2},
}


def merge_config(cfg: dict | None) -> dict:
    out = {k: dict(v) for k, v in DEFAULT_CONFIG.items()}
    for k, v in (cfg or {}).items():
        if k in out and isinstance(v, dict):
            out[k].update(v)
    return out


# --------------------------------------------------------------------------- common axis
def common_axis(xs: list[np.ndarray], ys: list[np.ndarray]) -> tuple[np.ndarray, np.ndarray]:
    """Put all spectra on one ascending wavenumber axis (interpolating when grids differ)."""
    xs_sorted, ys_sorted = [], []
    for x, y in zip(xs, ys):
        o = np.argsort(x)
        xs_sorted.append(np.asarray(x, float)[o])
        ys_sorted.append(np.asarray(y, float)[o])
    ref = xs_sorted[0]
    same = all(x.shape == ref.shape and np.allclose(x, ref, rtol=0, atol=1e-6 * max(1.0, np.ptp(ref))) for x in xs_sorted)
    if same:
        return ref.copy(), np.vstack(ys_sorted)
    lo = max(x[0] for x in xs_sorted)
    hi = min(x[-1] for x in xs_sorted)
    if hi <= lo:
        raise ValueError("The spectra do not share an overlapping spectral range.")
    n = int(np.median([np.sum((x >= lo) & (x <= hi)) for x in xs_sorted]))
    n = max(n, 10)
    axis = np.linspace(lo, hi, n)
    Y = np.vstack([np.interp(axis, x, y) for x, y in zip(xs_sorted, ys_sorted)])
    return axis, Y


# --------------------------------------------------------------------------- individual steps
def despike(Y: np.ndarray, threshold: float = 7.0, window: int = 3) -> np.ndarray:
    """Whitaker-Hayes cosmic ray removal using modified z-scores of the first difference."""
    Y = Y.copy()
    dY = np.diff(Y, axis=1)
    med = np.median(dY, axis=1, keepdims=True)
    mad = np.median(np.abs(dY - med), axis=1, keepdims=True)
    mad[mad == 0] = 1e-12
    z = 0.6745 * (dY - med) / mad
    spikes = np.zeros_like(Y, dtype=bool)
    spikes[:, 1:] = np.abs(z) > threshold
    n = Y.shape[1]
    for i in np.where(spikes.any(axis=1))[0]:
        idx = np.where(spikes[i])[0]
        for j in idx:
            lo, hi = max(0, j - window), min(n, j + window + 1)
            neigh = [k for k in range(lo, hi) if not spikes[i, k]]
            if neigh:
                Y[i, j] = Y[i, neigh].mean()
    return Y


def _odd_window(window: int, n: int, polyorder: int) -> int:
    w = int(window)
    if w % 2 == 0:
        w += 1
    w = min(w, n if n % 2 == 1 else n - 1)
    w = max(w, polyorder + 2 + (polyorder % 2 == 0))
    if w % 2 == 0:
        w += 1
    return w


def smooth(Y, window=11, polyorder=3):
    polyorder = int(polyorder)
    w = _odd_window(window, Y.shape[1], polyorder)
    return savgol_filter(Y, w, min(polyorder, w - 1), axis=1)


def baseline_als(Y, lam=1e5, p=0.01, niter=10):
    """Asymmetric least squares (Eilers & Boelens 2005), banded solver for speed."""
    n = Y.shape[1]
    # D'D for second differences as symmetric banded (upper form, 3 rows)
    d0 = np.full(n, 6.0); d0[[0, -1]] = 1; d0[[1, -2]] = 5
    d1 = np.full(n - 1, -4.0); d1[[0, -1]] = -2
    d2 = np.ones(n - 2)
    ab_base = np.zeros((3, n))
    ab_base[0, 2:] = lam * d2
    ab_base[1, 1:] = lam * d1
    ab_base[2, :] = lam * d0
    B = np.empty_like(Y)
    for i, y in enumerate(Y):
        w = np.ones(n)
        z = y
        for _ in range(int(niter)):
            ab = ab_base.copy()
            ab[2] += w
            z = solveh_banded(ab, w * y, check_finite=False)
            w = p * (y > z) + (1 - p) * (y < z)
        B[i] = z
    return B


def baseline_modpoly(Y, degree=5, iterations=100):
    """Iterative modified polynomial fit (Lieber & Mahadevan-Jansen 2003), vectorised."""
    n = Y.shape[1]
    t = np.linspace(-1, 1, n)
    V = np.vander(t, int(degree) + 1)
    P = np.linalg.pinv(V)
    work = Y.copy()
    base = work
    for _ in range(int(iterations)):
        base = (work @ P.T) @ V.T
        new = np.minimum(work, base)
        if np.allclose(new, work):
            break
        work = new
    return base


def _lower_hull(x: np.ndarray, y: np.ndarray) -> list[int]:
    """Indices of the lower convex hull (Andrew's monotone chain); x must be ascending."""
    hull: list[int] = []
    for i in range(len(x)):
        while len(hull) >= 2:
            a, b = hull[-2], hull[-1]
            if (x[b] - x[a]) * (y[i] - y[a]) - (y[b] - y[a]) * (x[i] - x[a]) <= 0:
                hull.pop()
            else:
                break
        hull.append(i)
    return hull


def baseline_rubberband(Y, x):
    """Rubberband baseline: linear interpolation through the lower convex hull."""
    B = np.empty_like(Y)
    xl = x.tolist()
    for i, y in enumerate(Y):
        h = _lower_hull(xl, y.tolist())
        B[i] = np.interp(x, x[h], y[h])
    return B


def normalize(Y, x, method="snv", peak=None):
    if method == "snv":
        mu = Y.mean(axis=1, keepdims=True)
        sd = Y.std(axis=1, keepdims=True)
        sd[sd == 0] = 1
        return (Y - mu) / sd
    if method == "vector":
        nrm = np.linalg.norm(Y, axis=1, keepdims=True)
        nrm[nrm == 0] = 1
        return Y / nrm
    if method == "area":
        a = _trapz(np.abs(Y), x, axis=1)[:, None]
        a[a == 0] = 1
        return Y / np.abs(a)
    if method == "max":
        m = np.max(np.abs(Y), axis=1, keepdims=True)
        m[m == 0] = 1
        return Y / m
    if method == "minmax":
        lo = Y.min(axis=1, keepdims=True)
        rng = Y.max(axis=1, keepdims=True) - lo
        rng[rng == 0] = 1
        return (Y - lo) / rng
    if method == "peak":
        if peak is None:
            return Y
        j = int(np.argmin(np.abs(x - float(peak))))
        lo, hi = max(0, j - 2), min(len(x), j + 3)
        ref = Y[:, lo:hi].max(axis=1, keepdims=True)
        ref[ref == 0] = 1
        return Y / ref
    return Y


def derivative(Y, order=1, window=15, polyorder=3):
    polyorder = max(int(polyorder), int(order))
    w = _odd_window(window, Y.shape[1], polyorder)
    return savgol_filter(Y, w, min(polyorder, w - 1), deriv=int(order), axis=1)


def binning(Y, x, factor=2):
    f = max(1, int(factor))
    n = (Y.shape[1] // f) * f
    return x[:n].reshape(-1, f).mean(axis=1), Y[:, :n].reshape(Y.shape[0], -1, f).mean(axis=2)


# --------------------------------------------------------------------------- pipeline
def compute_baseline(Y, x, cfg):
    m = cfg.get("method", "als")
    if m == "als":
        return baseline_als(Y, lam=float(cfg.get("lam", 1e5)), p=float(cfg.get("p", 0.01)))
    if m == "modpoly":
        return baseline_modpoly(Y, degree=int(cfg.get("degree", 5)), iterations=int(cfg.get("iterations", 100)))
    if m == "rubberband":
        return baseline_rubberband(Y, x)
    return np.zeros_like(Y)


def run_pipeline(x: np.ndarray, Y: np.ndarray, config: dict, return_stages: bool = False):
    """Apply the pipeline. Returns (axis, processed) or with stages for preview."""
    cfg = merge_config(config)
    stages = {}
    x = x.copy()
    Y = Y.copy()
    steps = []

    c = cfg["crop"]
    if c["enabled"]:
        lo = c.get("min") if c.get("min") is not None else x.min()
        hi = c.get("max") if c.get("max") is not None else x.max()
        m = (x >= float(lo)) & (x <= float(hi))
        if m.sum() < 10:
            raise ValueError("Crop range leaves fewer than 10 points.")
        x, Y = x[m], Y[:, m]
        steps.append(f"Cropped to {float(lo):.0f}–{float(hi):.0f} cm⁻¹")
    stages["raw"] = Y.copy()

    c = cfg["despike"]
    if c["enabled"]:
        Y = despike(Y, float(c["threshold"]), int(c["window"]))
        steps.append(f"Cosmic-ray removal (Whitaker–Hayes, z > {float(c['threshold']):g})")

    c = cfg["smooth"]
    if c["enabled"]:
        Y = smooth(Y, int(c["window"]), int(c["polyorder"]))
        steps.append(f"Savitzky–Golay smoothing (window {int(c['window'])}, order {int(c['polyorder'])})")

    c = cfg["baseline"]
    if c["enabled"]:
        B = compute_baseline(Y, x, c)
        stages["before_baseline"] = Y.copy()
        stages["baseline"] = B
        Y = Y - B
        desc = {"als": f"Asymmetric least squares (λ={float(c['lam']):.0e}, p={float(c['p']):g})",
                "modpoly": f"Modified polynomial (degree {int(c['degree'])})",
                "rubberband": "Rubberband (convex hull)"}.get(c["method"], c["method"])
        steps.append(f"Baseline correction: {desc}")

    c = cfg["normalize"]
    if c["enabled"]:
        Y = normalize(Y, x, c["method"], c.get("peak"))
        steps.append({"snv": "Standard normal variate (SNV)", "vector": "Vector (L2) normalisation",
                      "area": "Area normalisation", "max": "Maximum-intensity normalisation",
                      "minmax": "Min–max scaling", "peak": f"Peak normalisation at {c.get('peak')} cm⁻¹"}
                     .get(c["method"], c["method"]))

    c = cfg["derivative"]
    if c["enabled"]:
        Y = derivative(Y, int(c["order"]), int(c["window"]), int(c["polyorder"]))
        steps.append(f"Savitzky–Golay {'1st' if int(c['order']) == 1 else '2nd'} derivative (window {int(c['window'])})")

    c = cfg["binning"]
    if c["enabled"] and int(c["factor"]) > 1:
        x, Y = binning(Y, x, int(c["factor"]))
        steps.append(f"Spectral binning (factor {int(c['factor'])})")

    if not np.all(np.isfinite(Y)):
        Y = np.nan_to_num(Y)
    if return_stages:
        return x, Y, stages, steps
    return x, Y, steps


def decimate_idx(n: int, max_points: int = 600) -> np.ndarray:
    if n <= max_points:
        return np.arange(n)
    return np.unique(np.linspace(0, n - 1, max_points).round().astype(int))
