"""Word (.docx) and Excel (.xlsx) report generation."""
from __future__ import annotations

import io
import platform
import time

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.patches import Ellipse  # noqa: E402

from .analysis import FS_BY_KEY, SCALING_LABELS, explore, feature_preview  # noqa: E402
from .models import MODEL_BY_KEY, VALIDATION_LABELS, compute_metrics  # noqa: E402

# ---- palette (validated categorical order, light mode) ---------------------------------------
PALETTE = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
MARKERS = ["o", "s", "D", "^", "v", "P", "X", "*"]
INK, INK2, GRID, AXIS = "#191919", "#666666", "#e7e7e7", "#c2c2c2"
UNASSIGNED = "#9c9c9c"
BLUE_RAMP = ["#ffffff", "#cce3fd", "#9dc8f7", "#6aabf1", "#338ced", "#2370cd", "#1757ac", "#0e3d7e"]

plt.rcParams.update({
    "font.family": "sans-serif", "font.size": 9, "axes.edgecolor": AXIS, "axes.labelcolor": INK2,
    "axes.titlecolor": INK, "axes.titlesize": 10, "axes.titleweight": "bold", "xtick.color": INK2,
    "ytick.color": INK2, "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6, "grid.linestyle": "-",
    "axes.spines.top": False, "axes.spines.right": False, "legend.frameon": False, "legend.fontsize": 8,
    "figure.dpi": 150, "savefig.bbox": "tight", "lines.linewidth": 1.4, "axes.axisbelow": True,
})


def ccolor(i):
    return UNASSIGNED if i is None or i < 0 else PALETTE[i % 8]


def cmarker(i):
    return "o" if i is None or i < 0 else MARKERS[(i + i // 8) % 8]


def _png(fig) -> bytes:
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=170)
    plt.close(fig)
    return buf.getvalue()


# =========================================================================== context gathering
def _context(ws, body):
    axis, Y, ids, steps = ws.processed()
    yidx, active = ws.labels(ids)
    cls_by_id = {c["id"]: c for c in ws.classes}
    sel = [i for i in (body.get("selected_ids") or []) if i in ws.spectra]
    scope_sel = body.get("scope") == "selected" and len(sel) > 0
    sel_set = set(sel)
    in_scope = np.array([(i in sel_set) if scope_sel else True for i in ids])
    run_ids = body.get("run_ids")
    runs = [r for r in ws.runs if run_ids is None or r["id"] in run_ids]
    return {"axis": axis, "Y": Y, "ids": ids, "steps": steps, "yidx": yidx, "active": active, "cls": cls_by_id,
            "scope_selected": scope_sel, "selected": sel_set, "in_scope": in_scope, "runs": runs,
            "sections": {**{k: True for k in ("dataset", "preprocessing", "exploration", "features", "classification",
                                              "points", "spectra")}, **(body.get("sections") or {})}}


def _exploration(ws, ctx):
    ex = ws.explore_last
    if ex is None or ex.get("ids") != ctx["ids"]:
        try:
            ex = explore(ctx["Y"], ctx["yidx"], ctx["yidx"] >= 0, "pca", 5, "mean")
            ex.update(ids=ctx["ids"], scaling="mean")
        except ValueError:
            return None
    return ex


def _features(ws, ctx):
    fs = ws.fs_last
    if fs is not None:
        return fs
    m = ctx["yidx"] >= 0
    try:
        return feature_preview(ctx["axis"], ctx["Y"][m], ctx["yidx"][m], ws.fs_config)
    except Exception:  # noqa: BLE001
        return None


def _class_name(ws, cid):
    for c in ws.classes:
        if c["id"] == cid:
            return c["name"]
    return "Unassigned"


def _pct(v):
    return "—" if v is None else f"{100 * v:.1f} %"


def _scope_points(run, ctx):
    pts = run["points"]
    if ctx["scope_selected"]:
        pts = [p for p in pts if p["id"] in ctx["selected"]]
    return pts


def _subset_metrics(run, ctx):
    pts = _scope_points(run, ctx)
    if not ctx["scope_selected"] or not pts:
        return None
    yt = np.array([p["true"] for p in pts])
    yp = np.array([p["pred"] for p in pts])
    m, cm, pc, _ = compute_metrics(yt, yp, None, run["classes"])
    return {"n": len(pts), "metrics": m, "confusion": cm}


# =========================================================================== figures
def fig_class_means(ctx, ws):
    axis, Y, yidx = ctx["axis"], ctx["Y"], ctx["yidx"]
    fig, ax = plt.subplots(figsize=(7.2, 3.2))
    for k, c in enumerate(ctx["active"]):
        m = yidx == k
        mu, sd = Y[m].mean(axis=0), Y[m].std(axis=0)
        col = ccolor(c["color"])
        ax.fill_between(axis, mu - sd, mu + sd, color=col, alpha=0.15, lw=0)
        ax.plot(axis, mu, color=col, lw=1.4, label=f"{c['name']} (n={int(m.sum())})")
    if ctx["scope_selected"]:
        sm = ctx["in_scope"]
        for j in np.where(sm)[0][:60]:
            ax.plot(axis, Y[j], color=INK, lw=0.5, alpha=0.35)
        ax.plot([], [], color=INK, lw=0.8, alpha=0.5, label=f"Selected spectra ({int(sm.sum())})")
    ax.set_xlabel("Raman shift (cm⁻¹)")
    ax.set_ylabel("Processed intensity (a.u.)")
    ax.set_title("Class mean spectra ± 1 SD (after preprocessing)", loc="left")
    ax.legend(loc="upper left", ncol=2)
    return _png(fig)


def _ellipse(ax, pts, color):
    if len(pts) < 3:
        return
    cov = np.cov(pts.T)
    if not np.all(np.isfinite(cov)):
        return
    vals, vecs = np.linalg.eigh(cov)
    vals = np.clip(vals, 0, None)
    ang = np.degrees(np.arctan2(vecs[1, -1], vecs[0, -1]))
    w, h = 2 * np.sqrt(5.991 * vals[::-1])
    ax.add_patch(Ellipse(pts.mean(axis=0), w, h, angle=ang, fill=False, color=color, lw=1.2, alpha=0.8))


def fig_scores(ex, ctx, ws):
    S = np.asarray(ex["scores"])
    lab = ex.get("axis_label", "PC")
    ev = ex.get("explained")
    fig, ax = plt.subplots(figsize=(5.6, 4.4))
    id_pos = {i: j for j, i in enumerate(ex["ids"])}
    cls_index = {c["id"]: c for c in ws.classes}
    two_d = S.shape[1] >= 2
    ycoord = S[:, 1] if two_d else np.random.default_rng(0).uniform(-0.3, 0.3, S.shape[0])
    groups = {}
    for j, i in enumerate(ex["ids"]):
        cid = ws.spectra[i].class_id if i in ws.spectra else None
        groups.setdefault(cid, []).append(j)
    for cid, js in groups.items():
        c = cls_index.get(cid)
        col = ccolor(c["color"] if c else -1)
        mk = cmarker(c["color"] if c else -1)
        P = np.column_stack([S[js, 0], ycoord[js]])
        ax.scatter(P[:, 0], P[:, 1], s=22, c=col, marker=mk, edgecolors="white", linewidths=0.6,
                   label=c["name"] if c else "Unassigned", alpha=0.9, zorder=3)
        if c and two_d:
            _ellipse(ax, P, col)
    if ctx["selected"]:
        js = [id_pos[i] for i in ctx["selected"] if i in id_pos]
        if js:
            ax.scatter(S[js, 0], ycoord[js], s=70, facecolors="none", edgecolors=INK, linewidths=1.2, zorder=4,
                       label=f"Selected ({len(js)})")
    fx = f"{lab}1" + (f" ({100 * ev[0]:.1f} %)" if ev else "")
    fy = (f"{lab}2" + (f" ({100 * ev[1]:.1f} %)" if ev and len(ev) > 1 else "")) if two_d else "(jitter)"
    ax.set_xlabel(fx)
    ax.set_ylabel(fy)
    name = {"pca": "PCA", "plsda": "PLS-DA", "lda": "PCA-LDA", "tsne": "t-SNE"}.get(ex["method"], ex["method"])
    ax.set_title(f"{name} scores" + (" with 95 % confidence ellipses" if two_d else ""), loc="left")
    ax.legend(loc="best", markerscale=1.2)
    return _png(fig)


def fig_scree(ex):
    ev = np.asarray(ex["explained"]) * 100
    lab = ex.get("axis_label", "PC")
    fig, ax = plt.subplots(figsize=(5.2, 3.0))
    xs = np.arange(1, ev.size + 1)
    ax.bar(xs, ev, color=PALETTE[0], width=0.6, label="Per component")
    ax.plot(xs, np.cumsum(ev), color=PALETTE[1], marker="o", ms=4, lw=1.4, label="Cumulative")
    ax.set_xticks(xs)
    ax.set_xticklabels([f"{lab}{i}" for i in xs])
    ax.set_ylabel("Explained variance (%)")
    ax.set_ylim(0, 105)
    ax.set_title("Explained variance", loc="left")
    ax.legend(loc="center right")
    return _png(fig)


def fig_loadings(ex, axis):
    L = np.asarray(ex["loadings"], float)
    lab = ex.get("axis_label", "PC")
    fig, ax = plt.subplots(figsize=(7.2, 3.0))
    for k in range(min(3, L.shape[0])):
        ax.plot(axis, L[k], color=PALETTE[k], lw=1.2, label=f"{lab}{k + 1}")
    ax.axhline(0, color=AXIS, lw=0.8)
    ax.set_xlabel("Raman shift (cm⁻¹)")
    ax.set_ylabel("Loading")
    ax.set_title("Loadings", loc="left")
    ax.legend(loc="upper right", ncol=3)
    return _png(fig)


def fig_features(fs, ctx):
    axis = ctx["axis"]
    mean = ctx["Y"].mean(axis=0)
    sel = np.asarray(fs.get("selected") or [True] * axis.size, bool)
    fig, (a1, a2) = plt.subplots(2, 1, figsize=(7.2, 4.4), sharex=True, gridspec_kw={"height_ratios": [1, 1]})
    a1.plot(axis, mean, color=INK2, lw=1.1)
    if fs.get("kind") == "select":
        a1.scatter(axis[sel], mean[sel], s=6, color=PALETTE[0], zorder=3, label="Selected wavenumbers")
        a1.legend(loc="upper left")
    region = np.asarray(fs.get("region_mask") or [True] * axis.size, bool)
    if not region.all():
        step = abs(axis[1] - axis[0]) / 2 if axis.size > 1 else 0.5
        for ax_ in (a1, a2):
            start = None
            for i in range(axis.size + 1):
                out_ = i < axis.size and not region[i]
                if out_ and start is None:
                    start = i
                elif not out_ and start is not None:
                    ax_.axvspan(axis[start] - step, axis[i - 1] + step, color="#191919", alpha=0.06, lw=0)
                    start = None
    a1.set_ylabel("Mean spectrum")
    meth = FS_BY_KEY.get(fs["method"], {}).get("name", fs["method"])
    a1.set_title(f"Feature selection — {meth} ({fs.get('n_features')} features)", loc="left")
    if fs.get("kind") == "project" and fs.get("loadings"):
        L = np.array([[np.nan if v is None else v for v in row] for row in fs["loadings"]], float)
        for k in range(min(3, L.shape[0])):
            a2.plot(axis, L[k], color=PALETTE[k], lw=1.1, label=f"Component {k + 1}")
        a2.set_ylabel("Loading")
        a2.legend(loc="upper right", ncol=3)
    elif fs.get("scores") is not None:
        sc = np.array([np.nan if v is None else v for v in fs["scores"]], float)
        a2.plot(axis, sc, color=PALETTE[0], lw=1.1)
        if fs.get("threshold"):
            a2.axhline(fs["threshold"], color=PALETTE[7], lw=1, label="VIP = 1")
            a2.legend(loc="upper right")
        a2.set_ylabel("Feature score")
    a2.set_xlabel("Raman shift (cm⁻¹)")
    return _png(fig)


def fig_confusion(cm, names, title="Confusion matrix"):
    from matplotlib.colors import LinearSegmentedColormap

    cm = np.asarray(cm, float)
    row = cm.sum(axis=1, keepdims=True)
    row[row == 0] = 1
    frac = cm / row
    n = len(names)
    size = max(3.4, 0.7 * n + 1.8)
    fig, ax = plt.subplots(figsize=(size, size * 0.85))
    cmap = LinearSegmentedColormap.from_list("blue", BLUE_RAMP)
    ax.imshow(frac, cmap=cmap, vmin=0, vmax=1)
    ax.grid(False)
    for i in range(n):
        for j in range(n):
            ax.text(j, i, f"{int(cm[i, j])}\n{100 * frac[i, j]:.0f}%", ha="center", va="center", fontsize=8,
                    color="white" if frac[i, j] > 0.55 else INK)
    ax.set_xticks(range(n))
    ax.set_yticks(range(n))
    ax.set_xticklabels(names, rotation=30, ha="right")
    ax.set_yticklabels(names)
    ax.set_xlabel("Predicted class")
    ax.set_ylabel("True class")
    ax.set_title(title, loc="left")
    return _png(fig)


def fig_roc(run):
    fig, ax = plt.subplots(figsize=(4.4, 3.8))
    for r in run["roc"]:
        col = ccolor(run["class_colors"][r["class_index"]])
        ax.plot(r["fpr"], r["tpr"], color=col, lw=1.6, label=f"{r['class']} (AUC {r['auc']:.3f})")
    ax.plot([0, 1], [0, 1], color=AXIS, lw=0.8)
    ax.set_xlabel("False positive rate")
    ax.set_ylabel("True positive rate")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1.02)
    ax.set_title("ROC curves (one-vs-rest)", loc="left")
    ax.legend(loc="lower right")
    return _png(fig)


def fig_compare(runs):
    labels = [f"#{r['id']} {r['short']}" for r in runs]
    acc = [r["metrics"]["accuracy"] for r in runs]
    bal = [r["metrics"]["balanced_accuracy"] for r in runs]
    fig, ax = plt.subplots(figsize=(7.2, max(2.2, 0.42 * len(runs) + 1.0)))
    yy = np.arange(len(runs))
    ax.barh(yy - 0.18, acc, height=0.34, color=PALETTE[0], label="Accuracy")
    ax.barh(yy + 0.18, bal, height=0.34, color=PALETTE[1], label="Balanced accuracy")
    ax.set_yticks(yy)
    ax.set_yticklabels(labels)
    ax.invert_yaxis()
    ax.set_xlim(0, 1)
    ax.set_xlabel("Score")
    ax.set_title("Model comparison", loc="left")
    ax.legend(loc="lower right")
    return _png(fig)


def fig_tuning(grid):
    vals = grid["values"]
    mean = np.asarray(grid["mean"], float)
    fig, ax = plt.subplots(figsize=(5.2, 3.2))
    if len(vals) == 1:
        std = np.asarray(grid["std"], float)
        ax.plot(vals[0], mean, color=PALETTE[0], marker="o", ms=4)
        ax.fill_between(vals[0], mean - std, mean + std, color=PALETTE[0], alpha=0.15, lw=0)
        if min(vals[0]) > 0 and max(vals[0]) / max(min(vals[0]), 1e-12) > 50:
            ax.set_xscale("log")
        ax.set_xlabel(grid["params"][0])
        ax.set_ylabel(grid["metric"].replace("_", " "))
    else:
        from matplotlib.colors import LinearSegmentedColormap

        im = ax.imshow(mean, cmap=LinearSegmentedColormap.from_list("blue", BLUE_RAMP[1:]), aspect="auto", origin="lower")
        ax.grid(False)
        ax.set_yticks(range(len(vals[0])))
        ax.set_yticklabels([f"{v:.3g}" for v in vals[0]])
        ax.set_xticks(range(len(vals[1])))
        ax.set_xticklabels([f"{v:.3g}" for v in vals[1]], rotation=45)
        ax.set_ylabel(grid["params"][0])
        ax.set_xlabel(grid["params"][1])
        fig.colorbar(im, ax=ax, shrink=0.8)
    ax.set_title("Hyper-parameter tuning", loc="left")
    return _png(fig)


# =========================================================================== text helpers
def _fs_text(fs_cfg):
    m = fs_cfg.get("method", "none")
    name = FS_BY_KEY.get(m, {}).get("name", m)
    detail = ""
    if m in ("pca", "pls"):
        detail = f", {fs_cfg.get('n_components')} components"
    elif m != "none":
        detail = f", k = {fs_cfg.get('k')}"
    if fs_cfg.get("regions"):
        detail += "; regions " + ", ".join(f"{min(r):.0f}–{max(r):.0f}" for r in fs_cfg["regions"])
    return name + detail


def _val_text(v):
    k = v.get("kind", "kfold")
    s = VALIDATION_LABELS.get(k, k)
    if k in ("kfold", "group"):
        s += f" (k = {v.get('k', 5)})"
    if k == "holdout":
        s += f" ({int(100 * float(v.get('test_size', 0.25)))} % test)"
    return s + f", seed {v.get('seed', 0)}"


def _param_text(run):
    spec = {p["name"]: p for p in MODEL_BY_KEY[run["model"]]["params"]}
    out = []
    for k, v in run["params"].items():
        p = spec.get(k)
        if not p:
            continue
        vis = p.get("visible_if")
        if vis and not all(run["params"].get(a) in b for a, b in vis.items()):
            continue
        if isinstance(v, float):
            v = f"{v:.4g}"
        if v is None:
            v = p.get("null_label", "None")
        out.append(f"{p['label']}: {v}")
    return "; ".join(out)


def _best_run(runs):
    return max(runs, key=lambda r: (r["metrics"]["balanced_accuracy"], r["metrics"]["accuracy"])) if runs else None


# =========================================================================== DOCX
def build_docx(ws, body) -> bytes:
    from docx import Document
    from docx.enum.table import WD_TABLE_ALIGNMENT
    from docx.oxml import OxmlElement
    from docx.oxml.ns import qn
    from docx.shared import Cm, Pt, RGBColor

    ctx = _context(ws, body)
    S = ctx["sections"]
    doc = Document()
    st = doc.styles["Normal"]
    st.font.name = "Calibri"
    st.font.size = Pt(10.5)
    for sec in doc.sections:
        sec.left_margin = sec.right_margin = Cm(2.0)
        sec.top_margin = sec.bottom_margin = Cm(1.8)

    def shade(cell, hexcolor):
        tcPr = cell._tc.get_or_add_tcPr()
        shd = OxmlElement("w:shd")
        shd.set(qn("w:val"), "clear")
        shd.set(qn("w:color"), "auto")
        shd.set(qn("w:fill"), hexcolor)
        tcPr.append(shd)

    def table(headers, rows, widths=None):
        t = doc.add_table(rows=1, cols=len(headers))
        t.style = "Table Grid"
        t.alignment = WD_TABLE_ALIGNMENT.CENTER
        for i, h in enumerate(headers):
            c = t.rows[0].cells[i]
            c.text = ""
            r = c.paragraphs[0].add_run(str(h))
            r.bold = True
            r.font.size = Pt(9)
            r.font.color.rgb = RGBColor(0xFF, 0xFF, 0xFF)
            shade(c, "1F3A5F")
        for ri, row in enumerate(rows):
            cells = t.add_row().cells
            for i, v in enumerate(row):
                cells[i].text = ""
                run = cells[i].paragraphs[0].add_run("" if v is None else str(v))
                run.font.size = Pt(9)
                if ri % 2 == 1:
                    shade(cells[i], "F3F6FA")
        if widths:
            for row in t.rows:
                for i, w in enumerate(widths):
                    row.cells[i].width = Cm(w)
        doc.add_paragraph()
        return t

    def picture(png, width_cm=16, caption=None):
        doc.add_picture(io.BytesIO(png), width=Cm(width_cm))
        if caption:
            p = doc.add_paragraph(caption)
            p.runs[0].italic = True
            p.runs[0].font.size = Pt(8.5)
            p.runs[0].font.color.rgb = RGBColor(0x66, 0x66, 0x66)

    title = body.get("title") or "Spectral Classification Report"
    doc.add_heading(title, 0)
    meta = doc.add_paragraph()
    meta.add_run(f"Generated {time.strftime('%d %B %Y, %H:%M')} with Miyan's Lab Spectral Classifier Studio").italic = True
    if body.get("author"):
        doc.add_paragraph(f"Author: {body['author']}")
    if body.get("notes"):
        doc.add_paragraph(body["notes"])

    n_scope = int(ctx["in_scope"].sum())
    scope_txt = (f"Selected data points only ({n_scope} of {len(ctx['ids'])} spectra). Models were trained on the full "
                 "labelled dataset; tables and highlighted figure points refer to the selection."
                 if ctx["scope_selected"] else f"All {len(ctx['ids'])} spectra.")
    doc.add_heading("Summary", 1)
    best = _best_run(ctx["runs"])
    bl = [f"Scope: {scope_txt}",
          f"Dataset: {len(ctx['ids'])} spectra in {len(ctx['active'])} classes, "
          f"{ctx['axis'][0]:.0f}–{ctx['axis'][-1]:.0f} cm⁻¹ ({ctx['axis'].size} points after preprocessing)."]
    if best:
        bl.append(f"Best model: {best['model_name']} (run #{best['id']}) — accuracy {_pct(best['metrics']['accuracy'])}, "
                  f"balanced accuracy {_pct(best['metrics']['balanced_accuracy'])}, "
                  f"macro F1 {best['metrics']['f1_macro']:.3f}.")
    for b in bl:
        doc.add_paragraph(b, style="List Bullet")

    # ---------------------------------------------------------------- dataset
    if S["dataset"]:
        doc.add_heading("1. Dataset", 1)
        counts = ws.class_counts()
        rows = []
        for c in ws.classes:
            n_in = sum(1 for j, i in enumerate(ctx["ids"]) if ctx["in_scope"][j] and ws.spectra[i].class_id == c["id"])
            rows.append([c["name"], counts.get(c["id"], 0)] + ([n_in] if ctx["scope_selected"] else []))
        n_un = sum(1 for s in ws.spectra.values() if not s.class_id)
        if n_un:
            n_in = sum(1 for j, i in enumerate(ctx["ids"]) if ctx["in_scope"][j] and not ws.spectra[i].class_id)
            rows.append(["Unassigned", n_un] + ([n_in] if ctx["scope_selected"] else []))
        table(["Class", "Spectra"] + (["In selection"] if ctx["scope_selected"] else []), rows)
        n_files = len({s.source for s in ws.spectra.values()})
        doc.add_paragraph(f"{len(ws.spectra)} spectra from {n_files} source file(s).")

    # ---------------------------------------------------------------- preprocessing
    if S["preprocessing"]:
        doc.add_heading("2. Preprocessing", 1)
        if ctx["steps"]:
            for s in ctx["steps"]:
                doc.add_paragraph(s, style="List Number")
        else:
            doc.add_paragraph("No preprocessing applied (raw spectra on a common axis).")
        if ctx["active"]:
            picture(fig_class_means(ctx, ws), 16, "Figure: class mean spectra with ±1 standard deviation bands.")

    # ---------------------------------------------------------------- exploration
    ex = _exploration(ws, ctx) if S["exploration"] else None
    if S["exploration"] and ex:
        doc.add_heading("3. Exploratory analysis", 1)
        name = {"pca": "Principal component analysis (PCA)", "plsda": "PLS discriminant analysis (PLS-DA)",
                "lda": "PCA-LDA", "tsne": "t-SNE"}.get(ex["method"], ex["method"])
        txt = f"Method: {name}; scaling: {SCALING_LABELS.get(ex.get('scaling', 'mean'), ex.get('scaling'))}."
        if ex.get("explained"):
            ev = ex["explained"]
            txt += " Explained variance: " + ", ".join(f"{ex['axis_label']}{i + 1} {100 * v:.1f} %" for i, v in enumerate(ev[:5])) + "."
        doc.add_paragraph(txt)
        picture(fig_scores(ex, ctx, ws), 12.5, "Figure: score plot coloured by class"
                + ("; selected points are ringed." if ctx["selected"] else "."))
        if ex.get("explained") and len(ex["explained"]) > 1:
            picture(fig_scree(ex), 11)
        if ex.get("loadings"):
            picture(fig_loadings(ex, ctx["axis"]), 16, "Figure: loadings — which wavenumbers drive each component.")

    # ---------------------------------------------------------------- features
    fs = _features(ws, ctx) if S["features"] else None
    if S["features"] and fs:
        doc.add_heading("4. Feature selection", 1)
        meth = FS_BY_KEY.get(fs["method"], {})
        doc.add_paragraph(f"Method: {_fs_text(ws.fs_config)}. {meth.get('description', '')}")
        doc.add_paragraph(f"Features passed to the classifiers: {fs.get('n_features')} (of {fs.get('n_total')} wavenumbers). "
                          + ("Supervised selection is re-fitted inside every cross-validation fold to avoid information leakage."
                             if meth.get("supervised") else ""))
        picture(fig_features(fs, ctx), 16)

    # ---------------------------------------------------------------- classification
    if S["classification"]:
        doc.add_heading("5. Classification", 1)
        runs = ctx["runs"]
        if not runs:
            doc.add_paragraph("No classification models have been run yet.")
        else:
            rows = [[f"#{r['id']}", r["model_name"], _fs_text(r["feature_selection"]), _pct(r["metrics"]["accuracy"]),
                     _pct(r["metrics"]["balanced_accuracy"]), f"{r['metrics']['f1_macro']:.3f}",
                     f"{r['metrics'].get('auc_macro', float('nan')):.3f}" if r["metrics"].get("auc_macro") else "—"]
                    for r in runs]
            table(["Run", "Model", "Features", "Accuracy", "Bal. acc.", "F1 (macro)", "AUC"], rows)
            if len(runs) > 1:
                picture(fig_compare(runs), 15)
            for r in runs:
                doc.add_heading(f"Run #{r['id']} — {r['model_name']}", 2)
                doc.add_paragraph(f"Hyper-parameters: {_param_text(r) or 'defaults'}.")
                doc.add_paragraph(f"Scaling: {SCALING_LABELS.get(r['scaling'], r['scaling'])}. "
                                  f"Features: {_fs_text(r['feature_selection'])}. Validation: {_val_text(r['validation'])}.")
                m = r["metrics"]
                mrows = [["Accuracy", _pct(m["accuracy"])], ["Balanced accuracy", _pct(m["balanced_accuracy"])],
                         ["Macro F1", f"{m['f1_macro']:.3f}"], ["Cohen's κ", f"{m['kappa']:.3f}"],
                         ["Matthews corr. coef.", f"{m['mcc']:.3f}"], ["Training accuracy", _pct(m.get("train_accuracy"))]]
                if m.get("cv_std") is not None:
                    mrows.append(["Accuracy SD across folds", _pct(m["cv_std"])])
                if m.get("auc_macro") is not None:
                    mrows.append(["ROC AUC (macro)", f"{m['auc_macro']:.3f}"])
                table(["Metric", "Value"], mrows, [6, 4])
                sub = _subset_metrics(r, ctx)
                if sub:
                    doc.add_paragraph(f"On the {sub['n']} selected data points: accuracy {_pct(sub['metrics']['accuracy'])}, "
                                      f"balanced accuracy {_pct(sub['metrics']['balanced_accuracy'])}.")
                table(["Class", "Precision", "Recall (sensitivity)", "Specificity", "F1", "Support"],
                      [[p["class"], f"{p['precision']:.3f}", f"{p['recall']:.3f}", f"{p['specificity']:.3f}",
                        f"{p['f1']:.3f}", p["support"]] for p in r["per_class"]])
                picture(fig_confusion(r["confusion"], r["classes"]), min(14, 6 + 1.1 * len(r["classes"])))
                if r.get("roc"):
                    picture(fig_roc(r), 10)
                if r.get("tuning"):
                    g = r["tuning"]
                    doc.add_paragraph(f"Tuning: best {', '.join(f'{k} = {v:.4g}' if isinstance(v, float) else f'{k} = {v}' for k, v in g['best'].items())} "
                                      f"({g['metric'].replace('_', ' ')} {g['best_score']:.3f}). {g.get('note', '')}")
                    picture(fig_tuning(g), 11)
                for n in r.get("notes", []):
                    p = doc.add_paragraph(f"Note: {n}")
                    p.runs[0].italic = True

    # ---------------------------------------------------------------- data points
    if S["points"]:
        doc.add_heading("6. Data points" + (" (selection)" if ctx["scope_selected"] else ""), 1)
        best = _best_run(ctx["runs"])
        pred = {p["id"]: p for p in best["points"]} if best else {}
        unk = {p["id"]: p for p in best.get("unknown_predictions", [])} if best else {}
        ex_pos = {i: j for j, i in enumerate(ex["ids"])} if ex else {}
        S_ = np.asarray(ex["scores"]) if ex else None
        rows = []
        for j, i in enumerate(ctx["ids"]):
            if not ctx["in_scope"][j]:
                continue
            s = ws.spectra[i]
            pr = pred.get(i) or unk.get(i)
            pc = ""
            if pr is not None and best:
                pc = best["classes"][pr["pred"]]
            sc = ""
            if S_ is not None and i in ex_pos:
                k = ex_pos[i]
                sc = ", ".join(f"{v:.2f}" for v in S_[k, :2])
            rows.append([s.name, _class_name(ws, s.class_id), pc, sc])
        limit = 400
        if len(rows) > limit:
            doc.add_paragraph(f"Showing the first {limit} of {len(rows)} data points (all are in the Excel export).")
        lab = ex.get("axis_label", "PC") if ex else "PC"
        table(["Spectrum", "True class", f"Predicted (run #{best['id']})" if best else "Predicted",
               f"Scores ({lab}1, {lab}2)"], rows[:limit])

    doc.add_heading("Methods & software", 1)
    import sklearn
    doc.add_paragraph(f"Analysis performed with Python {platform.python_version()}, NumPy {np.__version__}, "
                      f"scikit-learn {sklearn.__version__}. Cross-validated predictions are out-of-fold: every "
                      "spectrum is predicted by a model that never saw it during training. Preprocessing is applied "
                      "per spectrum and therefore cannot leak information between folds; column scaling and feature "
                      "selection are fitted inside each training fold.")
    buf = io.BytesIO()
    doc.save(buf)
    return buf.getvalue()


# =========================================================================== XLSX
def build_xlsx(ws, body) -> bytes:
    from openpyxl import Workbook
    from openpyxl.drawing.image import Image as XLImage
    from openpyxl.styles import Alignment, Font, PatternFill
    from openpyxl.utils import get_column_letter

    ctx = _context(ws, body)
    S = ctx["sections"]
    wb = Workbook()
    head_fill = PatternFill("solid", fgColor="1F3A5F")
    head_font = Font(bold=True, color="FFFFFF")
    title_font = Font(bold=True, size=16, color="1F3A5F")
    h2 = Font(bold=True, size=12, color="1F3A5F")

    def header(sh, row, values, col=1):
        for k, v in enumerate(values):
            c = sh.cell(row=row, column=col + k, value=v)
            c.fill = head_fill
            c.font = head_font
            c.alignment = Alignment(horizontal="center", vertical="center", wrap_text=True)

    def rows_out(sh, row, rows, col=1):
        for r in rows:
            for k, v in enumerate(r):
                sh.cell(row=row, column=col + k, value=v)
            row += 1
        return row

    def widths(sh, w):
        for i, x in enumerate(w, start=1):
            sh.column_dimensions[get_column_letter(i)].width = x

    def img(sh, png, anchor, scale=0.5):
        im = XLImage(io.BytesIO(png))
        im.width, im.height = im.width * scale, im.height * scale
        sh.add_image(im, anchor)

    # ---------------------------------------------------------------- Summary
    sh = wb.active
    sh.title = "Summary"
    sh["A1"] = body.get("title") or "Spectral Classification Report"
    sh["A1"].font = title_font
    sh["A2"] = f"Generated {time.strftime('%Y-%m-%d %H:%M')} — Miyan's Lab Spectral Classifier Studio"
    sh["A2"].font = Font(italic=True, color="666666")
    r = 4
    info = [("Scope", f"Selected points ({int(ctx['in_scope'].sum())} of {len(ctx['ids'])})" if ctx["scope_selected"] else f"All {len(ctx['ids'])} spectra"),
            ("Spectra", len(ctx["ids"])), ("Classes", len(ctx["active"])),
            ("Spectral range (cm⁻¹)", f"{ctx['axis'][0]:.1f} – {ctx['axis'][-1]:.1f}"),
            ("Points per spectrum", int(ctx["axis"].size)),
            ("Preprocessing", " → ".join(ctx["steps"]) or "None"),
            ("Feature selection", _fs_text(ws.fs_config))]
    if body.get("author"):
        info.insert(0, ("Author", body["author"]))
    for k, v in info:
        sh.cell(row=r, column=1, value=k).font = Font(bold=True)
        sh.cell(row=r, column=2, value=v)
        r += 1
    r += 1
    sh.cell(row=r, column=1, value="Classes").font = h2
    r += 1
    header(sh, r, ["Class", "Spectra", "In scope"])
    r += 1
    counts = ws.class_counts()
    for c in ws.classes:
        n_in = sum(1 for j, i in enumerate(ctx["ids"]) if ctx["in_scope"][j] and ws.spectra[i].class_id == c["id"])
        r = rows_out(sh, r, [[c["name"], counts.get(c["id"], 0), n_in]])
    r += 1
    if ctx["runs"]:
        sh.cell(row=r, column=1, value="Model comparison").font = h2
        r += 1
        hdr = ["Run", "Model", "Features", "Scaling", "Validation", "Accuracy", "Balanced acc.", "F1 macro", "Kappa", "MCC",
               "AUC macro", "Train acc."] + (["Acc. on selection"] if ctx["scope_selected"] else [])
        header(sh, r, hdr)
        r += 1
        for run in ctx["runs"]:
            m = run["metrics"]
            sub = _subset_metrics(run, ctx)
            r = rows_out(sh, r, [[run["id"], run["model_name"], _fs_text(run["feature_selection"]),
                                  SCALING_LABELS.get(run["scaling"]), _val_text(run["validation"]),
                                  round(m["accuracy"], 4), round(m["balanced_accuracy"], 4), round(m["f1_macro"], 4),
                                  round(m["kappa"], 4), round(m["mcc"], 4),
                                  round(m["auc_macro"], 4) if m.get("auc_macro") is not None else None,
                                  round(m.get("train_accuracy", 0), 4)]
                                 + ([round(sub["metrics"]["accuracy"], 4) if sub else None] if ctx["scope_selected"] else [])])
    widths(sh, [26, 34, 30, 24, 40, 11, 13, 10, 9, 9, 10, 10, 14])
    best = _best_run(ctx["runs"])
    img_row = r + 2
    if best:
        img(sh, fig_confusion(best["confusion"], best["classes"], f"Confusion matrix — run #{best['id']} {best['short']}"),
            f"A{img_row}", 0.42)
    ex = _exploration(ws, ctx) if S["exploration"] else None
    if ex:
        img(sh, fig_scores(ex, ctx, ws), f"E{img_row}", 0.42)

    # ---------------------------------------------------------------- Data points
    if S["points"]:
        sp = wb.create_sheet("Data points")
        lab = ex.get("axis_label", "PC") if ex else "PC"
        n_sc = min(5, np.asarray(ex["scores"]).shape[1]) if ex else 0
        hdr = ["ID", "Spectrum", "Source file", "Group", "True class", "Selected"] + \
              [f"{lab}{k + 1}" for k in range(n_sc)]
        for run in ctx["runs"]:
            hdr += [f"Run #{run['id']} {run['short']} predicted", f"Run #{run['id']} correct", f"Run #{run['id']} confidence"]
        header(sp, 1, hdr)
        sp.freeze_panes = "C2"
        ex_pos = {i: j for j, i in enumerate(ex["ids"])} if ex else {}
        S_ = np.asarray(ex["scores"]) if ex else None
        run_maps = [({p["id"]: p for p in run["points"]}, {p["id"]: p for p in run.get("unknown_predictions", [])}, run)
                    for run in ctx["runs"]]
        row = 2
        for j, i in enumerate(ctx["ids"]):
            if not ctx["in_scope"][j]:
                continue
            s = ws.spectra[i]
            vals = [i, s.name, s.source, s.group, _class_name(ws, s.class_id), "yes" if i in ctx["selected"] else ""]
            vals += [round(float(S_[ex_pos[i], k]), 5) if S_ is not None and i in ex_pos else None for k in range(n_sc)]
            for pm, um, run in run_maps:
                p = pm.get(i)
                if p:
                    conf = max(p["proba"]) if p.get("proba") else None
                    vals += [run["classes"][p["pred"]], "yes" if p["pred"] == p["true"] else "NO",
                             round(conf, 4) if conf is not None else None]
                elif i in um:
                    u = um[i]
                    vals += [run["classes"][u["pred"]], "(unlabelled)",
                             round(u["confidence"], 4) if u.get("confidence") is not None else None]
                else:
                    vals += [None, None, None]
            for k, v in enumerate(vals):
                sp.cell(row=row, column=k + 1, value=v)
            row += 1
        widths(sp, [12, 30, 36, 24, 18, 9] + [10] * n_sc + [18, 10, 12] * len(ctx["runs"]))

    # ---------------------------------------------------------------- Processed spectra
    if S["spectra"]:
        ss = wb.create_sheet("Processed spectra")
        axis = ctx["axis"]
        header(ss, 1, ["Spectrum", "Class"] + [round(float(v), 3) for v in axis])
        ss.freeze_panes = "C2"
        row = 2
        for j, i in enumerate(ctx["ids"]):
            if not ctx["in_scope"][j]:
                continue
            s = ws.spectra[i]
            ss.cell(row=row, column=1, value=s.name)
            ss.cell(row=row, column=2, value=_class_name(ws, s.class_id))
            for k, v in enumerate(ctx["Y"][j]):
                ss.cell(row=row, column=k + 3, value=float(round(v, 6)))
            row += 1
        ss.column_dimensions["A"].width = 30
        ss.column_dimensions["B"].width = 16

        cm_ = wb.create_sheet("Class means")
        hdr = ["Raman shift (cm-1)"]
        cols = []
        for k, c in enumerate(ctx["active"]):
            m = (ctx["yidx"] == k) & ctx["in_scope"]
            if m.sum() == 0:
                continue
            hdr += [f"{c['name']} mean", f"{c['name']} SD"]
            cols += [ctx["Y"][m].mean(axis=0), ctx["Y"][m].std(axis=0)]
        header(cm_, 1, hdr)
        for k, x in enumerate(axis):
            cm_.cell(row=k + 2, column=1, value=round(float(x), 4))
            for c_i, col in enumerate(cols):
                cm_.cell(row=k + 2, column=c_i + 2, value=float(round(col[k], 6)))
        widths(cm_, [18] + [16] * len(cols))
        if ctx["active"]:
            img(cm_, fig_class_means(ctx, ws), f"{get_column_letter(len(cols) + 3)}2", 0.5)

    # ---------------------------------------------------------------- Exploration
    if ex:
        se = wb.create_sheet("Exploration")
        lab = ex.get("axis_label", "PC")
        se["A1"] = {"pca": "PCA", "plsda": "PLS-DA", "lda": "PCA-LDA", "tsne": "t-SNE"}.get(ex["method"], ex["method"])
        se["A1"].font = h2
        r = 3
        if ex.get("explained"):
            header(se, r, ["Component", "Explained variance", "Cumulative"])
            r += 1
            cum = 0
            for k, v in enumerate(ex["explained"]):
                cum += v
                r = rows_out(se, r, [[f"{lab}{k + 1}", round(v, 5), round(cum, 5)]])
            r += 1
        if ex.get("loadings"):
            L = np.asarray(ex["loadings"], float)
            header(se, r, ["Raman shift (cm-1)"] + [f"{lab}{k + 1} loading" for k in range(L.shape[0])])
            r += 1
            for k, x in enumerate(ctx["axis"]):
                se.cell(row=r, column=1, value=round(float(x), 4))
                for c in range(L.shape[0]):
                    se.cell(row=r, column=c + 2, value=float(round(L[c, k], 6)))
                r += 1
        widths(se, [20, 18, 14, 14, 14, 14, 14])
        img(se, fig_scores(ex, ctx, ws), "I3", 0.45)
        if ex.get("explained") and len(ex["explained"]) > 1:
            img(se, fig_scree(ex), "I30", 0.45)

    # ---------------------------------------------------------------- Feature selection
    fs = _features(ws, ctx) if S["features"] else None
    if fs:
        sf = wb.create_sheet("Feature selection")
        sf["A1"] = f"Feature selection — {_fs_text(ws.fs_config)}"
        sf["A1"].font = h2
        sf["A2"] = f"{fs.get('n_features')} features used of {fs.get('n_total')} wavenumbers"
        header(sf, 4, ["Raman shift (cm-1)", "Score", "Selected"])
        sc = fs.get("scores") or [None] * ctx["axis"].size
        sel = fs.get("selected") or [True] * ctx["axis"].size
        for k, x in enumerate(ctx["axis"]):
            sf.cell(row=k + 5, column=1, value=round(float(x), 4))
            sf.cell(row=k + 5, column=2, value=None if sc[k] is None else float(round(sc[k], 6)))
            sf.cell(row=k + 5, column=3, value="yes" if sel[k] else "")
        widths(sf, [20, 14, 10])
        img(sf, fig_features(fs, ctx), "E4", 0.45)

    # ---------------------------------------------------------------- Runs
    if S["classification"]:
        for run in ctx["runs"]:
            sr = wb.create_sheet(f"Run {run['id']} {run['short']}"[:31])
            sr["A1"] = f"Run #{run['id']} — {run['model_name']}"
            sr["A1"].font = h2
            r = 3
            for k, v in [("Hyper-parameters", _param_text(run)), ("Scaling", SCALING_LABELS.get(run["scaling"])),
                         ("Features", _fs_text(run["feature_selection"])), ("Validation", _val_text(run["validation"])),
                         ("Created", run.get("created")), ("Duration (s)", run.get("duration_s"))]:
                sr.cell(row=r, column=1, value=k).font = Font(bold=True)
                sr.cell(row=r, column=2, value=v)
                r += 1
            r += 1
            header(sr, r, ["Metric", "Value"])
            r += 1
            for k, v in run["metrics"].items():
                r = rows_out(sr, r, [[k.replace("_", " "), round(v, 5) if isinstance(v, float) else v]])
            r += 1
            header(sr, r, ["Class", "Precision", "Recall", "Specificity", "F1", "Support"])
            r += 1
            for p in run["per_class"]:
                r = rows_out(sr, r, [[p["class"], round(p["precision"], 4), round(p["recall"], 4),
                                      round(p["specificity"], 4), round(p["f1"], 4), p["support"]]])
            r += 1
            sr.cell(row=r, column=1, value="Confusion matrix (rows = true, columns = predicted)").font = Font(bold=True)
            r += 1
            header(sr, r, [""] + run["classes"])
            r += 1
            for k, rowv in enumerate(run["confusion"]):
                sr.cell(row=r, column=1, value=run["classes"][k]).font = Font(bold=True)
                for c, v in enumerate(rowv):
                    sr.cell(row=r, column=c + 2, value=v)
                r += 1
            if run.get("tuning"):
                g = run["tuning"]
                r += 1
                sr.cell(row=r, column=1, value="Tuning grid (mean CV score)").font = Font(bold=True)
                r += 1
                if len(g["values"]) == 1:
                    header(sr, r, [g["params"][0], "Mean", "SD"])
                    r += 1
                    for v, m, s in zip(g["values"][0], g["mean"], g["std"]):
                        r = rows_out(sr, r, [[v, round(m, 5), round(s, 5)]])
                else:
                    header(sr, r, [f"{g['params'][0]} \\ {g['params'][1]}"] + [f"{v:.4g}" for v in g["values"][1]])
                    r += 1
                    for v, rowm in zip(g["values"][0], g["mean"]):
                        r = rows_out(sr, r, [[v] + [round(x, 4) for x in rowm]])
            r += 1
            sr.cell(row=r, column=1, value="Out-of-fold predictions" + (" (selection)" if ctx["scope_selected"] else "")).font = Font(bold=True)
            r += 1
            header(sr, r, ["Spectrum", "True", "Predicted", "Correct"] + [f"P({c})" for c in run["classes"]])
            r += 1
            for p in _scope_points(run, ctx):
                r = rows_out(sr, r, [[p["name"], run["classes"][p["true"]], run["classes"][p["pred"]],
                                      "yes" if p["true"] == p["pred"] else "NO"] + (p["proba"] or [])])
            if run.get("unknown_predictions"):
                r += 1
                sr.cell(row=r, column=1, value="Predictions for unassigned spectra").font = Font(bold=True)
                r += 1
                header(sr, r, ["Spectrum", "Predicted", "Confidence"])
                r += 1
                for u in run["unknown_predictions"]:
                    if ctx["scope_selected"] and u["id"] not in ctx["selected"]:
                        continue
                    r = rows_out(sr, r, [[u["name"], run["classes"][u["pred"]], u.get("confidence")]])
            widths(sr, [30, 26, 16, 12, 12, 12, 12, 12])
            img(sr, fig_confusion(run["confusion"], run["classes"]), "J3", 0.42)
            if run.get("roc"):
                img(sr, fig_roc(run), "J28", 0.42)

    buf = io.BytesIO()
    wb.save(buf)
    return buf.getvalue()
