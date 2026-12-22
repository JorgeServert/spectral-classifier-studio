"""FastAPI backend for Miyan's Lab Spectral Classifier Studio."""
from __future__ import annotations

import asyncio
import functools
import io
import os
import re
import signal
import threading
import time
from pathlib import Path

import numpy as np
import orjson
from fastapi import FastAPI, File, Form, Header, HTTPException, Request, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import Response, StreamingResponse
from fastapi.staticfiles import StaticFiles

from . import demo
from .analysis import FS_METHODS, SCALING_LABELS, explore, explore_tsne, feature_preview
from .io_parsers import SUPPORTED_EXT, ParseError, folder_of, parse_file
from .models import MODEL_BY_KEY, MODEL_SPECS, VALIDATION_LABELS, decision_map, fit_final, run_classification
from .preprocessing import DEFAULT_CONFIG, decimate_idx, merge_config, run_pipeline
from .state import MAX_CLASSES, get_workspace, reset_workspace


def _json_default(o):
    if isinstance(o, np.ndarray):
        return np.ascontiguousarray(o).tolist()
    if isinstance(o, np.generic):
        return o.item()
    raise TypeError(f"Cannot serialise {type(o).__name__}")


class FastJSON(Response):
    media_type = "application/json"

    def render(self, content) -> bytes:
        return orjson.dumps(content, option=orjson.OPT_SERIALIZE_NUMPY | orjson.OPT_NON_STR_KEYS, default=_json_default)


def fast(fn):
    """Return values go straight to orjson (numpy-aware) instead of FastAPI's slow encoder."""
    if asyncio.iscoroutinefunction(fn):
        @functools.wraps(fn)
        async def awrap(*a, **k):
            r = await fn(*a, **k)
            return r if isinstance(r, Response) else FastJSON(r)
        return awrap

    @functools.wraps(fn)
    def wrap(*a, **k):
        r = fn(*a, **k)
        return r if isinstance(r, Response) else FastJSON(r)
    return wrap


app = FastAPI(title="Miyan's Lab Spectral Classifier Studio API", default_response_class=FastJSON)
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"],
                   expose_headers=["Content-Disposition"])


@app.exception_handler(ValueError)
async def value_error_handler(request: Request, exc: ValueError):
    return FastJSON({"detail": str(exc)}, status_code=400)


@app.exception_handler(Exception)
async def unexpected_error_handler(request: Request, exc: Exception):
    # JSON (not plain text) so the UI shows the reason instead of a bare "500"
    return FastJSON({"detail": f"Unexpected error: {exc.__class__.__name__}: {exc}"}, status_code=500)


# =========================================================================== desktop-app mode
# launcher/launcher.py sets MSCS_APP_MODE=1. There is then no terminal window to close, so the server stops itself
# when the user presses Quit in the interface, or when no browser tab has been in touch for MSCS_IDLE_MINUTES
# (open tabs check in every minute), so it never keeps running unseen after the app's tab is closed.
APP_MODE = os.environ.get("MSCS_APP_MODE") == "1"
IDLE_MINUTES = float(os.environ.get("MSCS_IDLE_MINUTES", "30"))
_last_seen = time.monotonic()  # monotonic: time asleep (laptop lid closed) does not count as idle


@app.middleware("http")
async def _note_activity(request: Request, call_next):
    global _last_seen
    if request.url.path.startswith("/api/"):
        _last_seen = time.monotonic()
    return await call_next(request)


def _stop_server(delay: float = 0.0):
    if delay:
        time.sleep(delay)
    os.kill(os.getpid(), signal.SIGTERM)  # uvicorn shuts down cleanly on SIGTERM


def _idle_watchdog():
    while True:
        time.sleep(20)
        if time.monotonic() - _last_seen > IDLE_MINUTES * 60:
            _stop_server()
            return


if APP_MODE:
    threading.Thread(target=_idle_watchdog, daemon=True, name="idle-watchdog").start()


@app.post("/api/app/quit")
@fast
def app_quit():
    if not APP_MODE:
        raise HTTPException(403, "Quit only works when the app was opened with its launcher.")
    threading.Thread(target=_stop_server, args=(0.4,), daemon=True).start()  # reply first, then stop
    return {"ok": True}


def ws_for(session: str | None):
    return get_workspace(session)


def f32(a):
    return np.ascontiguousarray(a, dtype=np.float32)


# =========================================================================== meta & dataset
@app.get("/api/health")
@fast
def health():
    return {"ok": True}


@app.get("/api/meta")
@fast
def meta():
    return {"models": MODEL_SPECS, "feature_methods": FS_METHODS, "scaling": SCALING_LABELS,
            "validation": VALIDATION_LABELS, "preprocess_defaults": DEFAULT_CONFIG, "max_classes": MAX_CLASSES,
            "extensions": sorted(e for e in SUPPORTED_EXT if e), "app_mode": APP_MODE}


def dataset_payload(ws):
    return {"summary": ws.summary(), "spectra": [s.meta() for s in ws.spectra.values()]}


@app.get("/api/dataset")
@fast
def get_dataset(x_session_id: str | None = Header(default=None)):
    ws = ws_for(x_session_id)
    with ws.lock:
        return dataset_payload(ws)


@app.post("/api/reset")
@fast
def reset(x_session_id: str | None = Header(default=None)):
    ws = reset_workspace(x_session_id)
    return dataset_payload(ws)


@app.post("/api/upload")
@fast
async def upload(files: list[UploadFile] = File(...), paths: list[str] = Form(default=[]),
                 class_id: str | None = Form(default=None), x_session_id: str | None = Header(default=None)):
    ws = ws_for(x_session_id)
    errors, added = [], []
    contents = [(f.filename or "file", await f.read()) for f in files]
    with ws.lock:
        for i, (fname, content) in enumerate(contents):
            rel = paths[i] if i < len(paths) and paths[i] else fname
            ext = os.path.splitext(fname)[1].lower()
            if ext not in SUPPORTED_EXT or os.path.basename(fname).startswith("."):
                if not os.path.basename(fname).startswith("."):
                    errors.append({"file": rel, "error": f"Skipped: unsupported type '{ext}'"})
                continue
            try:
                parsed = parse_file(fname, content)
            except (ParseError, ValueError, Exception) as e:  # noqa: BLE001 - report any parse failure
                errors.append({"file": rel, "error": str(e) or e.__class__.__name__})
                continue
            folder = folder_of(rel)
            target = class_id if class_id in {c["id"] for c in ws.classes} else None
            for p in parsed:
                s = ws.add_spectrum(name=p.name, source=rel, x=np.asarray(p.x, float), y=np.asarray(p.y, float),
                                    folder=folder, label=p.label, class_id=target,
                                    group=rel)
                added.append(s.id)
        ws.invalidate()
        new = [ws.spectra[i] for i in added]
        folders = sorted({s.folder for s in new if s.folder})
        labels = sorted({s.label for s in new if s.label})
        # sanity check: do the spectra overlap?
        warning = None
        try:
            ws.raw_matrix()
        except ValueError as e:
            warning = str(e)
        return {**dataset_payload(ws), "added": len(added), "errors": errors,
                "suggest": {"folders": folders, "labels": labels}, "warning": warning}


@app.post("/api/demo")
@fast
def load_demo(x_session_id: str | None = Header(default=None)):
    ws = reset_workspace(x_session_id)
    with ws.lock:
        ws.classes = []
        for item in demo.generate():
            c = ws.class_by_name(item["class"])
            ws.add_spectrum(name=item["name"], source=f"demo/{item['class']}/{item['name']}.txt",
                            x=item["x"], y=item["y"], folder=item["class"], group=item["group"], class_id=c["id"])
        ws.invalidate()
        return dataset_payload(ws)


# =========================================================================== classes & assignment
def _summary(ws):
    return {"summary": ws.summary(), "assignments": {s.id: s.class_id for s in ws.spectra.values()}}


@app.post("/api/classes/count")
@fast
def set_class_count(body: dict, x_session_id: str | None = Header(default=None)):
    ws = ws_for(x_session_id)
    n = int(max(1, min(MAX_CLASSES, body.get("n", 2))))
    with ws.lock:
        while len(ws.classes) < n:
            ws.add_class()
        while len(ws.classes) > n:
            gone = ws.classes.pop()
            for s in ws.spectra.values():
                if s.class_id == gone["id"]:
                    s.class_id = None
        ws.invalidate()
        return _summary(ws)


@app.post("/api/classes")
@fast
def add_class(body: dict, x_session_id: str | None = Header(default=None)):
    ws = ws_for(x_session_id)
    with ws.lock:
        ws.add_class(body.get("name"))
        return _summary(ws)


@app.patch("/api/classes/{class_id}")
@fast
def rename_class(class_id: str, body: dict, x_session_id: str | None = Header(default=None)):
    ws = ws_for(x_session_id)
    with ws.lock:
        for c in ws.classes:
            if c["id"] == class_id:
                name = str(body.get("name", "")).strip()
                if name:
                    c["name"] = name[:60]
        return _summary(ws)


@app.delete("/api/classes/{class_id}")
@fast
def delete_class(class_id: str, x_session_id: str | None = Header(default=None)):
    ws = ws_for(x_session_id)
    with ws.lock:
        ws.classes = [c for c in ws.classes if c["id"] != class_id]
        for s in ws.spectra.values():
            if s.class_id == class_id:
                s.class_id = None
        ws.invalidate()
        return _summary(ws)


@app.post("/api/assign")
@fast
def assign(body: dict, x_session_id: str | None = Header(default=None)):
    ws = ws_for(x_session_id)
    cid = body.get("class_id")
    with ws.lock:
        if cid is not None and cid not in {c["id"] for c in ws.classes}:
            raise HTTPException(404, "Unknown class")
        for i in body.get("ids", []):
            if i in ws.spectra:
                ws.spectra[i].class_id = cid
        ws.invalidate()
        return _summary(ws)


@app.post("/api/auto-assign")
@fast
def auto_assign(body: dict, x_session_id: str | None = Header(default=None)):
    ws = ws_for(x_session_id)
    mode = body.get("mode", "folder")
    only_unassigned = bool(body.get("only_unassigned", False))
    n = 0
    with ws.lock:
        if mode in ("folder", "label"):
            # create the classes in natural name order (Group 2 before Group 10), not in file order
            keys = {(s.folder if mode == "folder" else s.label) for s in ws.spectra.values()
                    if not (only_unassigned and s.class_id)}
            for key in sorted((k for k in keys if k), key=_natural_key):
                ws.class_by_name(key)
            for s in ws.spectra.values():
                key = s.folder if mode == "folder" else s.label
                if not key or (only_unassigned and s.class_id):
                    continue
                s.class_id = ws.class_by_name(key)["id"]
                n += 1
        elif mode == "pattern":
            rules = [(r["class_id"], str(r["text"]).lower()) for r in body.get("patterns", []) if str(r.get("text", "")).strip()]
            for s in ws.spectra.values():
                if only_unassigned and s.class_id:
                    continue
                hay = f"{s.name} {s.source}".lower()
                for cid, txt in rules:
                    if txt in hay:
                        s.class_id = cid
                        n += 1
                        break
        ws.invalidate()
        return {**_summary(ws), "n_assigned": n}


def _natural_key(text: str):
    return [int(t) if t.isdigit() else t.lower() for t in re.split(r"(\d+)", text)]


@app.post("/api/spectra/delete")
@fast
def delete_spectra(body: dict, x_session_id: str | None = Header(default=None)):
    ws = ws_for(x_session_id)
    with ws.lock:
        for i in body.get("ids", []):
            ws.spectra.pop(i, None)
        ws.invalidate()
        return dataset_payload(ws)


@app.post("/api/spectra/plot")
@fast
def plot_spectra(body: dict, x_session_id: str | None = Header(default=None)):
    """Raw (or processed) curves for specific spectra, decimated for plotting."""
    ws = ws_for(x_session_id)
    ids = [i for i in body.get("ids", []) if i in ws.spectra][:300]
    maxp = int(body.get("max_points", 800))
    with ws.lock:
        if body.get("processed"):
            axis, Y, order, _ = ws.processed()
            pos = {k: j for j, k in enumerate(order)}
            d = decimate_idx(axis.size, maxp)
            series = [{"id": i, "name": ws.spectra[i].name, "class_id": ws.spectra[i].class_id,
                       "x": f32(axis[d]), "y": f32(Y[pos[i], d])} for i in ids]
        else:
            series = []
            for i in ids:
                s = ws.spectra[i]
                o = np.argsort(s.x)
                d = decimate_idx(s.x.size, maxp)
                series.append({"id": i, "name": s.name, "class_id": s.class_id, "x": f32(s.x[o][d]), "y": f32(s.y[o][d])})
        return {"series": series}


# =========================================================================== preprocessing
def _class_stats(ws, axis, Y, ids):
    y, active = ws.labels(ids)
    out = []
    groups = [(c["id"], c["name"], c["color"], y == k) for k, c in enumerate(active)]
    if (y < 0).any():
        groups.append((None, "Unassigned", None, y < 0))
    for cid, name, color, m in groups:
        if m.sum() == 0:
            continue
        out.append({"class_id": cid, "name": name, "color": color, "n": int(m.sum()),
                    "mean": f32(Y[m].mean(axis=0)), "std": f32(Y[m].std(axis=0))})
    return out


@app.post("/api/preprocess")
@fast
def preprocess(body: dict, x_session_id: str | None = Header(default=None)):
    ws = ws_for(x_session_id)
    with ws.lock:
        if body.get("config") is not None:
            new_cfg = merge_config(body["config"])
            if new_cfg != ws.prep_config:
                ws.prep_config = new_cfg
                ws.explore_last = None
                ws.fs_last = None
        axis, Y, ids, steps = ws.processed()
        raw_axis, Yraw, _ = ws.raw_matrix()
        # preview of one spectrum through the stages
        pid = body.get("preview_id") if body.get("preview_id") in ws.spectra else ids[0]
        j = ids.index(pid)
        ax2, Yp, stages, _ = run_pipeline(raw_axis, Yraw[j:j + 1], ws.prep_config, return_stages=True)
        crop_axis = raw_axis
        c = ws.prep_config["crop"]
        if c["enabled"]:
            lo = c.get("min") if c.get("min") is not None else raw_axis.min()
            hi = c.get("max") if c.get("max") is not None else raw_axis.max()
            crop_axis = raw_axis[(raw_axis >= float(lo)) & (raw_axis <= float(hi))]
        d_raw = decimate_idx(crop_axis.size, 1200)
        preview = {"id": pid, "name": ws.spectra[pid].name, "raw_axis": f32(crop_axis[d_raw]),
                   "raw": f32(stages["raw"][0, d_raw]),
                   "before_baseline": f32(stages["before_baseline"][0, d_raw]) if "before_baseline" in stages else None,
                   "baseline": f32(stages["baseline"][0, d_raw]) if "baseline" in stages else None,
                   "axis": f32(ax2), "processed": f32(Yp[0])}
        # overlay: stratified sample of processed spectra
        y, _ = ws.labels(ids)
        rng = np.random.default_rng(0)
        max_overlay = int(body.get("max_overlay", 150))
        sample = []
        for k in np.unique(y):
            idx = np.where(y == k)[0]
            take = max(1, int(round(max_overlay * idx.size / len(ids))))
            sample.extend(rng.choice(idx, size=min(take, idx.size), replace=False).tolist())
        sample = sorted(sample)[:max_overlay]
        d = decimate_idx(axis.size, 700)
        overlay = {"x": f32(axis[d]), "ids": [ids[i] for i in sample],
                   "class_ids": [ws.spectra[ids[i]].class_id for i in sample], "y": f32(Y[sample][:, d])}
        return {"config": ws.prep_config, "steps": steps, "axis": f32(axis), "n_points": int(axis.size),
                "raw_range": [float(raw_axis[0]), float(raw_axis[-1])], "class_stats": _class_stats(ws, axis, Y, ids),
                "overlay": overlay, "preview": preview, "n_spectra": len(ids)}


# =========================================================================== exploration
@app.post("/api/explore")
@fast
def explore_ep(body: dict, x_session_id: str | None = Header(default=None)):
    ws = ws_for(x_session_id)
    method = body.get("method", "pca")
    with ws.lock:
        axis, Y, ids, _ = ws.processed()
        y, active = ws.labels(ids)
        t0 = time.time()
        if method == "tsne":
            res = explore_tsne(Y, int(body.get("n_components", 2)), body.get("scaling", "mean"),
                               float(body.get("perplexity", 30)), int(body.get("seed", 0)))
        else:
            res = explore(Y, y, y >= 0, method, int(body.get("n_components", 5)), body.get("scaling", "mean"),
                          body.get("params") or {}, int(body.get("seed", 0)))
        res.update(ids=ids, class_ids=[ws.spectra[i].class_id for i in ids], names=[ws.spectra[i].name for i in ids],
                   axis=f32(axis), scaling=body.get("scaling", "mean"), duration_s=round(time.time() - t0, 2),
                   n_components_requested=int(body.get("n_components", 5)))
        ws.explore_last = res
        return res


# =========================================================================== feature selection
@app.post("/api/features")
@fast
def features(body: dict, x_session_id: str | None = Header(default=None)):
    ws = ws_for(x_session_id)
    cfg = {**ws.fs_config, **(body.get("config") or {})}
    with ws.lock:
        axis, Y, ids, _ = ws.processed()
        y, active = ws.labels(ids)
        m = y >= 0
        Xl, yl = (Y[m], y[m]) if m.sum() >= 2 else (Y, np.zeros(len(ids), int))
        res = feature_preview(axis, Xl, yl, cfg, body.get("scaling", "mean"), int(body.get("seed", 0)))
        ws.fs_config = cfg
        res.update(config=cfg, axis=f32(axis), class_stats=_class_stats(ws, axis, Y, ids))
        ws.fs_last = res
        return res


# =========================================================================== classification
def run_summary(r):
    return {k: r[k] for k in ("id", "model", "model_name", "short", "params", "scaling", "feature_selection",
                              "validation", "metrics", "created", "duration_s", "n_train", "classes", "notes")}


@app.post("/api/classify")
@fast
def classify(body: dict, x_session_id: str | None = Header(default=None)):
    ws = ws_for(x_session_id)
    if body.get("model") not in MODEL_BY_KEY:
        raise HTTPException(400, "Unknown model")
    with ws.lock:
        axis, X, y, groups, class_names, ids_l, active = ws.labelled_data()
        fs_cfg = body.get("feature_selection") or ws.fs_config
        cfg = {**body, "feature_selection": fs_cfg}
        res = run_classification(X, y, groups, class_names, axis, cfg)
        ev = res.pop("evaluated_idx")
        res["points"] = [{"id": ids_l[i], "name": ws.spectra[ids_l[i]].name, "true": int(y[i]),
                          "pred": int(p), "proba": (res["proba"][k] if res["proba"] else None)}
                         for k, (i, p) in enumerate(zip(ev, res["pred"]))]
        res.pop("pred")
        res.pop("proba")
        res["class_ids"] = [c["id"] for c in active]
        res["class_colors"] = [c["color"] for c in active]
        # predict spectra that have not been assigned to a class
        all_axis, Yall, all_ids, _ = ws.processed()
        yall, _ = ws.labels(all_ids)
        unknown = np.where(yall < 0)[0]
        res["unknown_predictions"] = []
        if unknown.size:
            pipe = fit_final(X, y, axis, res)
            pu = pipe.predict(Yall[unknown])
            try:
                pr = pipe.predict_proba(Yall[unknown]).max(axis=1)
            except Exception:
                pr = [None] * len(unknown)
            res["unknown_predictions"] = [{"id": all_ids[j], "name": ws.spectra[all_ids[j]].name, "pred": int(p),
                                           "confidence": None if c is None else float(c)}
                                          for j, p, c in zip(unknown, pu, pr)]
        res["id"] = ws.next_run_id()
        res["created"] = time.strftime("%Y-%m-%d %H:%M:%S")
        ws.runs.append(res)
        return res


@app.get("/api/runs")
@fast
def list_runs(x_session_id: str | None = Header(default=None)):
    ws = ws_for(x_session_id)
    return {"runs": [run_summary(r) for r in ws.runs]}


def _get_run(ws, run_id):
    for r in ws.runs:
        if r["id"] == run_id:
            return r
    raise HTTPException(404, "Run not found")


@app.get("/api/runs/{run_id}")
@fast
def get_run(run_id: int, x_session_id: str | None = Header(default=None)):
    return _get_run(ws_for(x_session_id), run_id)


@app.delete("/api/runs/{run_id}")
@fast
def delete_run(run_id: int, x_session_id: str | None = Header(default=None)):
    ws = ws_for(x_session_id)
    ws.runs = [r for r in ws.runs if r["id"] != run_id]
    return {"runs": [run_summary(r) for r in ws.runs]}


@app.post("/api/runs/{run_id}/decision-map")
@fast
def run_decision_map(run_id: int, x_session_id: str | None = Header(default=None)):
    ws = ws_for(x_session_id)
    with ws.lock:
        run = _get_run(ws, run_id)
        axis, X, y, groups, class_names, ids_l, active = ws.labelled_data()
        dm = decision_map(X, y, run)
        dm["ids"] = ids_l
        dm["true"] = y.tolist()
        return dm


# =========================================================================== export
@app.post("/api/report/{fmt}")
@fast
def report(fmt: str, body: dict, x_session_id: str | None = Header(default=None)):
    from .report import build_docx, build_xlsx

    ws = ws_for(x_session_id)
    with ws.lock:
        if fmt == "docx":
            data = build_docx(ws, body)
            mt = "application/vnd.openxmlformats-officedocument.wordprocessingml.document"
        elif fmt == "xlsx":
            data = build_xlsx(ws, body)
            mt = "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet"
        else:
            raise HTTPException(400, "Format must be docx or xlsx")
    stamp = time.strftime("%Y%m%d_%H%M")
    return StreamingResponse(io.BytesIO(data), media_type=mt,
                             headers={"Content-Disposition": f'attachment; filename="spectral_report_{stamp}.{fmt}"'})


@app.post("/api/export/csv")
@fast
def export_csv(body: dict, x_session_id: str | None = Header(default=None)):
    ws = ws_for(x_session_id)
    with ws.lock:
        axis, Y, ids, _ = ws.processed()
        keep = set(body.get("ids") or ids)
        cls = {c["id"]: c["name"] for c in ws.classes}
        lines = ["name,class," + ",".join(f"{v:.4f}" for v in axis)]
        for j, i in enumerate(ids):
            if i in keep:
                s = ws.spectra[i]
                nm = s.name.replace(",", " ")
                lines.append(f"{nm},{cls.get(s.class_id, '')}," + ",".join(f"{v:.6g}" for v in Y[j]))
    return Response("\n".join(lines), media_type="text/csv",
                    headers={"Content-Disposition": 'attachment; filename="processed_spectra.csv"'})


# =========================================================================== static frontend (production build)
_DIST = Path(__file__).resolve().parents[2] / "frontend" / "dist"
if _DIST.exists():
    app.mount("/", StaticFiles(directory=_DIST, html=True), name="frontend")
