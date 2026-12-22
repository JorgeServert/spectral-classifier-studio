"""In-memory workspace (one per browser session)."""
from __future__ import annotations

import json
import threading
import uuid
from dataclasses import dataclass, field

import numpy as np

from .preprocessing import DEFAULT_CONFIG, common_axis, merge_config, run_pipeline

MAX_CLASSES = 16


@dataclass
class Spectrum:
    id: str
    name: str
    source: str
    x: np.ndarray
    y: np.ndarray
    folder: str | None = None
    label: str | None = None
    group: str | None = None
    class_id: str | None = None

    def thumbnail(self, n: int = 64) -> list[float]:
        o = np.argsort(self.x)
        y = self.y[o]
        idx = np.linspace(0, y.size - 1, min(n, y.size)).round().astype(int)
        t = y[idx]
        lo, hi = float(np.min(t)), float(np.max(t))
        return np.round((t - lo) / (hi - lo if hi > lo else 1), 3).tolist()

    def meta(self) -> dict:
        return {"id": self.id, "name": self.name, "source": self.source, "folder": self.folder, "label": self.label,
                "group": self.group, "class_id": self.class_id, "n_points": int(self.x.size),
                "x_min": float(np.min(self.x)), "x_max": float(np.max(self.x)), "thumb": self.thumbnail()}


@dataclass
class Workspace:
    spectra: dict[str, Spectrum] = field(default_factory=dict)
    classes: list[dict] = field(default_factory=list)
    prep_config: dict = field(default_factory=lambda: merge_config(None))
    fs_config: dict = field(default_factory=lambda: {"method": "none", "k": 100, "n_components": 10, "regions": []})
    explore_last: dict | None = None
    fs_last: dict | None = None
    runs: list[dict] = field(default_factory=list)
    lock: threading.RLock = field(default_factory=threading.RLock)
    _raw_cache: tuple | None = None
    _proc_cache: tuple | None = None
    _run_counter: int = 0

    # ------------------------------------------------------------------ classes
    def ensure_classes(self, n: int = 2):
        while len(self.classes) < n:
            self.add_class()

    def add_class(self, name: str | None = None) -> dict:
        if len(self.classes) >= MAX_CLASSES:
            raise ValueError(f"At most {MAX_CLASSES} classes are supported.")
        used = {c["color"] for c in self.classes}
        color = next(i for i in range(MAX_CLASSES) if i not in used)
        c = {"id": "c" + uuid.uuid4().hex[:8], "name": name or f"Class {len(self.classes) + 1}", "color": color}
        self.classes.append(c)
        return c

    def class_by_name(self, name: str) -> dict:
        for c in self.classes:
            if c["name"].strip().lower() == name.strip().lower():
                return c
        # reuse an empty, default-named class before creating a new one
        counts = self.class_counts()
        for c in self.classes:
            if counts.get(c["id"], 0) == 0 and c["name"].startswith("Class "):
                c["name"] = name
                return c
        return self.add_class(name)

    def class_counts(self) -> dict:
        counts: dict[str, int] = {}
        for s in self.spectra.values():
            if s.class_id:
                counts[s.class_id] = counts.get(s.class_id, 0) + 1
        return counts

    # ------------------------------------------------------------------ data
    def add_spectrum(self, **kw) -> Spectrum:
        sid = "s" + uuid.uuid4().hex[:10]
        s = Spectrum(id=sid, **kw)
        self.spectra[sid] = s
        return s

    def invalidate(self):
        self._raw_cache = None
        self._proc_cache = None
        self.explore_last = None
        self.fs_last = None

    def order(self) -> list[str]:
        return list(self.spectra.keys())

    def raw_matrix(self):
        ids = tuple(self.order())
        if not ids:
            raise ValueError("No spectra loaded yet.")
        if self._raw_cache and self._raw_cache[0] == ids:
            return self._raw_cache[1], self._raw_cache[2], list(ids)
        sp = [self.spectra[i] for i in ids]
        axis, Y = common_axis([s.x for s in sp], [s.y for s in sp])
        self._raw_cache = (ids, axis, Y)
        return axis, Y, list(ids)

    def processed(self):
        """(axis, Y, ids, steps) for the current preprocessing config (cached)."""
        axis_raw, Yraw, ids = self.raw_matrix()
        key = (tuple(ids), json.dumps(self.prep_config, sort_keys=True, default=str))
        if self._proc_cache and self._proc_cache[0] == key:
            return self._proc_cache[1]
        axis, Y, steps = run_pipeline(axis_raw, Yraw, self.prep_config)
        res = (axis, Y, ids, steps)
        self._proc_cache = (key, res)
        return res

    def active_classes(self) -> list[dict]:
        counts = self.class_counts()
        return [c for c in self.classes if counts.get(c["id"], 0) > 0]

    def labels(self, ids: list[str]):
        """Integer class index per id (-1 = unassigned) over the active classes."""
        active = self.active_classes()
        index = {c["id"]: i for i, c in enumerate(active)}
        y = np.array([index.get(self.spectra[i].class_id, -1) for i in ids], int)
        return y, active

    def labelled_data(self):
        axis, Y, ids, steps = self.processed()
        y, active = self.labels(ids)
        m = y >= 0
        if len(active) < 2:
            raise ValueError("Assign spectra to at least two classes first.")
        groups = np.array([self.spectra[i].group or self.spectra[i].source for i in ids])
        return axis, Y[m], y[m], groups[m], [c["name"] for c in active], [i for i, k in zip(ids, m) if k], active

    def next_run_id(self) -> int:
        self._run_counter += 1
        return self._run_counter

    def summary(self) -> dict:
        counts = self.class_counts()
        n_points = None
        x_range = None
        if self.spectra:
            try:
                axis, _, _ = self.raw_matrix()
                n_points, x_range = int(axis.size), [float(axis[0]), float(axis[-1])]
            except ValueError:
                pass
        return {"n_spectra": len(self.spectra),
                "n_assigned": sum(counts.values()),
                "classes": [{**c, "count": counts.get(c["id"], 0)} for c in self.classes],
                "n_points": n_points, "x_range": x_range}


_WORKSPACES: dict[str, Workspace] = {}
_GLOBAL_LOCK = threading.Lock()


def get_workspace(session_id: str | None) -> Workspace:
    sid = session_id or "default"
    with _GLOBAL_LOCK:
        ws = _WORKSPACES.get(sid)
        if ws is None:
            ws = Workspace()
            ws.ensure_classes(2)
            _WORKSPACES[sid] = ws
        return ws


def reset_workspace(session_id: str | None) -> Workspace:
    sid = session_id or "default"
    with _GLOBAL_LOCK:
        ws = Workspace()
        ws.ensure_classes(2)
        _WORKSPACES[sid] = ws
        return ws


__all__ = ["Workspace", "Spectrum", "get_workspace", "reset_workspace", "DEFAULT_CONFIG", "MAX_CLASSES"]
