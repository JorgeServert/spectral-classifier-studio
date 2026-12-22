"""Robust parsing of spectral files into a list of spectra.

Supported layouts (text: .txt .csv .tsv .dat .asc .xy .prn, spreadsheets: .xlsx .xls):

* Two columns            -> one spectrum (x, y)
* Wide, spectra in columns -> first numeric column is the axis, every other column a spectrum
* Wide, spectra in rows    -> first row holds the axis; each further row is a spectrum.
                             Leading text columns become the spectrum name and/or class label.
* Long "map" export        -> X, Y, wavenumber, intensity (e.g. Renishaw/WiRE map export)
"""
from __future__ import annotations

import io
import os
import re
from dataclasses import dataclass, field

import numpy as np

TEXT_EXT = {".txt", ".csv", ".tsv", ".dat", ".asc", ".xy", ".prn", ".spe", ".text", ""}
SHEET_EXT = {".xlsx", ".xlsm", ".xls"}
SUPPORTED_EXT = TEXT_EXT | SHEET_EXT

LABEL_HEADER_RE = re.compile(r"^(class|label|labels|group|category|target|y|type|species|condition)$", re.I)
NAME_HEADER_RE = re.compile(r"^(name|id|sample|sample_id|spectrum|filename|file)$", re.I)
MIN_POINTS = 5


@dataclass
class ParsedSpectrum:
    name: str
    x: np.ndarray
    y: np.ndarray
    label: str | None = None
    group: str | None = None
    meta: dict = field(default_factory=dict)


class ParseError(ValueError):
    pass


# --------------------------------------------------------------------------- helpers
def _to_float(tok) -> float:
    if tok is None:
        return np.nan
    if isinstance(tok, (int, float, np.integer, np.floating)):
        return float(tok)
    s = str(tok).strip().strip('"').strip("'")
    if not s:
        return np.nan
    try:
        return float(s)
    except ValueError:
        # decimal comma ("1234,56") when the delimiter is not a comma
        if s.count(",") == 1 and "." not in s:
            try:
                return float(s.replace(",", "."))
            except ValueError:
                return np.nan
        return np.nan


def _is_monotonic(v: np.ndarray) -> bool:
    v = v[np.isfinite(v)]
    if v.size < MIN_POINTS:
        return False
    d = np.diff(v)
    return bool(np.all(d > 0) or np.all(d < 0))


def _detect_delimiter(lines: list[str]) -> str | None:
    """Return the delimiter that splits the sample lines most consistently."""
    sample = [ln for ln in lines[:400] if ln.strip()][-200:]
    best, best_score = None, 0.0
    for delim in [",", "\t", ";", "|"]:
        counts = [ln.count(delim) for ln in sample]
        if not counts or max(counts) == 0:
            continue
        mode = max(set(counts), key=counts.count)
        if mode == 0:
            continue
        consistency = counts.count(mode) / len(counts)
        score = consistency * (1 + np.log1p(mode))
        if score > best_score:
            best, best_score = delim, score
    return best  # None -> whitespace


def _text_to_grid(text: str) -> list[list[str]]:
    lines = text.replace("\r\n", "\n").replace("\r", "\n").split("\n")
    lines = [ln for ln in lines if ln.strip() and not ln.lstrip().startswith(("#", "%", "//"))]
    if not lines:
        raise ParseError("File is empty")
    delim = _detect_delimiter(lines)
    grid = []
    for ln in lines:
        if delim is None:
            toks = ln.split()
        else:
            toks = [t.strip() for t in ln.split(delim)]
            # trailing delimiter -> drop empty last token
            while toks and toks[-1] == "":
                toks.pop()
        grid.append(toks)
    # A comma delimiter with a decimal-comma file would be ambiguous; we rely on ';'/tab for those.
    return grid


def _sheet_to_grids(content: bytes, filename: str) -> list[tuple[str, list[list]]]:
    import pandas as pd

    engine = None if filename.lower().endswith(("xlsx", "xlsm")) else None
    xl = pd.read_excel(io.BytesIO(content), sheet_name=None, header=None, dtype=object, engine=engine)
    grids = []
    for sheet, df in xl.items():
        df = df.dropna(how="all").dropna(axis=1, how="all")
        if df.empty:
            continue
        grid = [["" if (v is None or (isinstance(v, float) and np.isnan(v))) else v for v in row]
                for row in df.itertuples(index=False, name=None)]
        grids.append((str(sheet), grid))
    if not grids:
        raise ParseError("Spreadsheet contains no data")
    return grids


# --------------------------------------------------------------------------- grid interpretation
def _interpret_grid(grid: list[list], base: str) -> list[ParsedSpectrum]:
    width = max(len(r) for r in grid)
    rows = [list(r) + [""] * (width - len(r)) for r in grid]
    num = np.array([[_to_float(c) for c in r] for r in rows], dtype=float)
    is_num = np.isfinite(num)

    # rows that are mostly numeric = data rows
    row_frac = is_num.sum(axis=1) / np.maximum(1, width)
    data_rows = np.where((is_num.sum(axis=1) >= 2) & (row_frac >= 0.5))[0]
    if data_rows.size == 0:
        raise ParseError("No numeric data found")
    first_data = int(data_rows[0])
    # keep the contiguous-ish block of data rows (drop footer junk)
    data_rows = data_rows[data_rows >= first_data]

    # leading text columns inside the data rows (names/labels)
    col_num_frac = is_num[data_rows].mean(axis=0)
    numeric_cols = np.where(col_num_frac >= 0.8)[0]
    text_cols = [c for c in range(width) if col_num_frac[c] < 0.2 and any(str(rows[r][c]).strip() for r in data_rows)]
    if numeric_cols.size == 0:
        raise ParseError("No numeric columns found")

    header = rows[first_data - 1] if first_data > 0 else None
    block = num[np.ix_(data_rows, numeric_cols)]
    n_r, n_c = block.shape

    # ---------- Case: long map format X, Y, wavenumber, intensity
    if n_c == 4 and not text_cols and n_r > 40:
        res = _try_long_map(block, base)
        if res:
            return res

    # ---------- Case: single spectrum
    if n_c == 1:
        y = block[:, 0]
        return [ParsedSpectrum(base, np.arange(y.size, dtype=float), y, group=base)]
    if n_c == 2 and not text_cols:
        x, y = block[:, 0], block[:, 1]
        ok = np.isfinite(x) & np.isfinite(y)
        return [ParsedSpectrum(base, x[ok], y[ok], group=base)]

    # ---------- Wide formats: decide orientation
    header_nums = None
    if header is not None:
        header_nums = np.array([_to_float(header[c]) for c in numeric_cols])
    row_axis_candidate = None
    if header_nums is not None and _is_monotonic(header_nums) and np.isfinite(header_nums).sum() >= n_c - 1:
        row_axis_candidate = ("header", header_nums)
    elif _is_monotonic(block[0, :]) and n_c >= MIN_POINTS:
        row_axis_candidate = ("firstrow", block[0, :])

    col_axis_ok = _is_monotonic(block[:, 0]) and n_r >= MIN_POINTS

    use_rows = False
    if row_axis_candidate is not None and not col_axis_ok:
        use_rows = True
    elif row_axis_candidate is not None and col_axis_ok:
        use_rows = n_c > n_r or bool(text_cols)
    elif row_axis_candidate is None and not col_axis_ok:
        # fallback: spectra in rows with index axis if rows are long, else columns
        use_rows = n_c > n_r

    if use_rows:
        return _rows_as_spectra(rows, data_rows, numeric_cols, text_cols, header, block, row_axis_candidate, base)
    return _cols_as_spectra(header, numeric_cols, block, base)


def _cols_as_spectra(header, numeric_cols, block, base) -> list[ParsedSpectrum]:
    x = block[:, 0]
    out = []
    for j in range(1, block.shape[1]):
        y = block[:, j]
        ok = np.isfinite(x) & np.isfinite(y)
        if ok.sum() < MIN_POINTS:
            continue
        name = None
        if header is not None:
            h = str(header[numeric_cols[j]]).strip()
            if h and not np.isfinite(_to_float(h)):
                name = h
        out.append(ParsedSpectrum(name or f"{base} [{j}]", x[ok], y[ok], group=base))
    if not out:
        raise ParseError("No spectra with enough points")
    return out


def _rows_as_spectra(rows, data_rows, numeric_cols, text_cols, header, block, axis_cand, base):
    kind, axis = axis_cand if axis_cand is not None else ("index", np.arange(block.shape[1], dtype=float))
    start = 1 if kind == "firstrow" else 0
    # identify which text column is a label vs a name
    label_col = name_col = None
    for c in text_cols:
        h = str(header[c]).strip() if header is not None else ""
        if LABEL_HEADER_RE.match(h) and label_col is None:
            label_col = c
        elif NAME_HEADER_RE.match(h) and name_col is None:
            name_col = c
    unassigned = [c for c in text_cols if c not in (label_col, name_col)]
    n_spec = len(data_rows) - start
    for c in unassigned:
        vals = [str(rows[r][c]).strip() for r in data_rows[start:]]
        n_unique = len(set(vals))
        if label_col is None and n_unique < max(2, 0.5 * n_spec) and n_unique <= 50:
            label_col = c
        elif name_col is None:
            name_col = c
    out = []
    for i, r in enumerate(data_rows[start:], start=start):
        y = block[i, :]
        ok = np.isfinite(axis) & np.isfinite(y)
        if ok.sum() < MIN_POINTS:
            continue
        name = str(rows[r][name_col]).strip() if name_col is not None else ""
        label = str(rows[r][label_col]).strip() if label_col is not None else None
        out.append(ParsedSpectrum(name or f"{base} [{i - start + 1}]", axis[ok], y[ok], label=label or None, group=base))
    if not out:
        raise ParseError("No spectra with enough points")
    return out


def _try_long_map(block, base):
    """X, Y, wave, intensity. Group by (X, Y)."""
    xs, ys, w, inten = block.T
    keys = np.round(xs, 6) * 1e7 + np.round(ys, 6)
    _, first_idx, inverse, counts = np.unique(keys, return_index=True, return_inverse=True, return_counts=True)
    if len(counts) < 2 or counts.min() < MIN_POINTS or counts.min() != counts.max():
        return None
    order = np.argsort(first_idx)
    out = []
    for k, g in enumerate(order):
        m = inverse == g
        wv, iv = w[m], inten[m]
        s = np.argsort(wv)
        out.append(ParsedSpectrum(f"{base} (x={xs[m][0]:g}, y={ys[m][0]:g})", wv[s], iv[s], group=base,
                                  meta={"map_x": float(xs[m][0]), "map_y": float(ys[m][0])}))
    return out


# --------------------------------------------------------------------------- public API
def parse_file(filename: str, content: bytes) -> list[ParsedSpectrum]:
    base, ext = os.path.splitext(os.path.basename(filename))
    ext = ext.lower()
    if ext not in SUPPORTED_EXT:
        raise ParseError(f"Unsupported file type '{ext}'")
    if ext in SHEET_EXT:
        out = []
        grids = _sheet_to_grids(content, filename)
        for sheet, grid in grids:
            label = base if len(grids) == 1 else f"{base}:{sheet}"
            out.extend(_interpret_grid(grid, label))
        return out
    try:
        text = content.decode("utf-8")
    except UnicodeDecodeError:
        text = content.decode("latin-1")
    text = text.lstrip("\ufeff")
    return _interpret_grid(_text_to_grid(text), base)


def folder_of(relpath: str) -> str | None:
    """Immediate parent folder of a relative path ('Bacteria/E.coli/s1.txt' -> 'E.coli')."""
    if not relpath:
        return None
    parts = [p for p in re.split(r"[\\/]", relpath) if p]
    return parts[-2] if len(parts) >= 2 else None
