import io
import zipfile

import numpy as np
import pytest
from fastapi.testclient import TestClient

from app.io_parsers import parse_file
from app.main import app

client = TestClient(app)
H = {"X-Session-Id": "pytest"}


# --------------------------------------------------------------------------- parsers
def _two_col(x, y, delim=","):
    return "\n".join(f"{a}{delim}{b}" for a, b in zip(x, y)).encode()


def test_parse_two_column_with_header_and_comments():
    x = np.linspace(400, 1800, 50)
    txt = b"# instrument: test\nWavenumber\tIntensity\n" + _two_col(x, np.sin(x), "\t")
    sp = parse_file("a.txt", txt)
    assert len(sp) == 1 and sp[0].x.size == 50


def test_parse_wide_columns():
    x = np.linspace(400, 1800, 30)
    lines = ["shift,s1,s2,s3"] + [f"{v},{v*2},{v*3},{v*4}" for v in x]
    sp = parse_file("w.csv", "\n".join(lines).encode())
    assert [s.name for s in sp] == ["s1", "s2", "s3"]


def test_parse_wide_rows_with_labels():
    x = np.linspace(400, 1800, 30)
    head = "name,class," + ",".join(f"{v:.2f}" for v in x)
    rows = [f"spec{i},{'A' if i % 2 else 'B'}," + ",".join(f"{v:.3f}" for v in np.random.rand(30)) for i in range(10)]
    sp = parse_file("r.csv", "\n".join([head] + rows).encode())
    assert len(sp) == 10
    assert {s.label for s in sp} == {"A", "B"}
    assert sp[0].name == "spec0"


def test_parse_semicolon_decimal_comma():
    x = np.linspace(400, 1800, 20)
    txt = "\n".join(f"{str(round(a, 2)).replace('.', ',')};{str(round(b, 3)).replace('.', ',')}" for a, b in zip(x, x * 2))
    sp = parse_file("d.txt", txt.encode())
    assert sp[0].x.size == 20 and abs(sp[0].x[-1] - 1800) < 1e-6


def test_parse_long_map():
    w = np.linspace(400, 1800, 20)
    lines = ["X\tY\tWave\tIntensity"]
    for px in range(3):
        for py in range(2):
            for v in w[::-1]:
                lines.append(f"{px}\t{py}\t{v}\t{v * 0.1}")
    sp = parse_file("map.txt", "\n".join(lines).encode())
    assert len(sp) == 6 and sp[0].x.size == 20


def test_parse_xlsx():
    import openpyxl

    wb = openpyxl.Workbook()
    sh = wb.active
    x = np.linspace(400, 1800, 25)
    sh.append(["wn", "a", "b"])
    for v in x:
        sh.append([float(v), float(v) * 2, float(v) * 3])
    buf = io.BytesIO()
    wb.save(buf)
    sp = parse_file("s.xlsx", buf.getvalue())
    assert len(sp) == 2


# --------------------------------------------------------------------------- API flow
@pytest.fixture(scope="module")
def demo():
    r = client.post("/api/demo", headers=H)
    assert r.status_code == 200
    return r.json()


def test_meta():
    r = client.get("/api/meta").json()
    assert {m["key"] for m in r["models"]} >= {"lda", "qda", "svm", "rf", "mlp"}


def test_upload_folder_and_auto_assign():
    h = {"X-Session-Id": "upload-test"}
    client.post("/api/reset", headers=h)
    x = np.linspace(500, 1500, 40)
    files, paths = [], []
    for cls in ("beta", "alpha"):  # uploaded out of order: classes must still come out sorted
        for i in range(3):
            files.append(("files", (f"s{i}.txt", _two_col(x, np.random.rand(40)), "text/plain")))
            paths.append(("paths", (None, f"root/{cls}/s{i}.txt")))
    r = client.post("/api/upload", headers=h, files=files + paths)
    assert r.status_code == 200, r.text
    d = r.json()
    assert d["added"] == 6 and d["suggest"]["folders"] == ["alpha", "beta"]
    r = client.post("/api/auto-assign", headers=h, json={"mode": "folder"}).json()
    names = {c["name"]: c["count"] for c in r["summary"]["classes"]}
    assert names["alpha"] == 3 and names["beta"] == 3
    assert [c["name"] for c in r["summary"]["classes"]] == ["alpha", "beta"]


def test_class_count_and_assign(demo):
    h = {"X-Session-Id": "cls-test"}
    client.post("/api/demo", headers=h)
    d = client.post("/api/classes/count", headers=h, json={"n": 5}).json()
    assert len(d["summary"]["classes"]) == 5
    d = client.post("/api/classes/count", headers=h, json={"n": 3}).json()
    assert len(d["summary"]["classes"]) == 3


@pytest.mark.parametrize("baseline", ["als", "modpoly", "rubberband"])
def test_preprocess(demo, baseline):
    cfg = {"despike": {"enabled": True}, "baseline": {"enabled": True, "method": baseline},
           "crop": {"enabled": True, "min": 700, "max": 1750}, "derivative": {"enabled": True, "order": 1},
           "binning": {"enabled": True, "factor": 2}}
    r = client.post("/api/preprocess", headers=H, json={"config": cfg})
    assert r.status_code == 200, r.text
    d = r.json()
    assert d["n_points"] > 100 and len(d["class_stats"]) == 3
    assert d["preview"]["baseline"] is not None


def test_preprocess_defaults(demo):
    r = client.post("/api/preprocess", headers=H, json={"config": {
        "crop": {"enabled": False}, "despike": {"enabled": True}, "derivative": {"enabled": False},
        "binning": {"enabled": False}, "baseline": {"enabled": True, "method": "als"}}})
    assert r.status_code == 200


@pytest.mark.parametrize("method", ["pca", "plsda", "lda", "tsne"])
def test_explore(demo, method):
    r = client.post("/api/explore", headers=H, json={"method": method, "n_components": 3, "scaling": "mean"})
    assert r.status_code == 200, r.text
    d = r.json()
    assert len(d["scores"]) == 120


@pytest.mark.parametrize("method", ["none", "pca", "pls", "anova", "mi", "vip", "rf", "rfe", "variance"])
def test_features(demo, method):
    r = client.post("/api/features", headers=H, json={"config": {"method": method, "k": 50, "n_components": 6,
                                                                   "regions": [[800, 1100], [1200, 1700]]}})
    assert r.status_code == 200, r.text
    assert r.json()["n_features"] > 0


@pytest.mark.parametrize("model", ["lda", "qda", "svm", "rf", "mlp", "knn", "logreg", "plsda"])
def test_classify_models(demo, model):
    fs = {"method": "pca", "n_components": 8} if model == "qda" else {"method": "none"}
    r = client.post("/api/classify", headers=H, json={"model": model, "params": {}, "feature_selection": fs,
                                                       "validation": {"kind": "kfold", "k": 5, "seed": 1}})
    assert r.status_code == 200, r.text
    d = r.json()
    assert d["metrics"]["accuracy"] > 0.5, (model, d["metrics"])
    assert len(d["points"]) == 120


@pytest.mark.parametrize("kind", ["holdout", "loo", "group"])
def test_validation_kinds(demo, kind):
    r = client.post("/api/classify", headers=H, json={"model": "lda", "feature_selection": {"method": "pca", "n_components": 10},
                                                       "validation": {"kind": kind, "k": 4, "test_size": 0.3}})
    assert r.status_code == 200, r.text


def test_tuning_2d(demo):
    r = client.post("/api/classify", headers=H, json={
        "model": "svm", "params": {"kernel": "rbf", "gamma_mode": "manual"}, "feature_selection": {"method": "none"},
        "validation": {"kind": "holdout", "test_size": 0.3},
        "tune": [{"name": "C", "min": 0.01, "max": 100, "steps": 4}, {"name": "gamma", "min": 1e-5, "max": 1e-1, "steps": 4}]})
    assert r.status_code == 200, r.text
    g = r.json()["tuning"]
    assert len(g["mean"]) == 4 and len(g["mean"][0]) == 4


def test_tuning_fs_param(demo):
    r = client.post("/api/classify", headers=H, json={
        "model": "lda", "feature_selection": {"method": "pca", "n_components": 5},
        "validation": {"kind": "kfold", "k": 3}, "tune": [{"name": "fs.n_components", "min": 2, "max": 20, "steps": 5}]})
    assert r.status_code == 200, r.text
    assert "fs.n_components" in r.json()["tuning"]["best"]


def test_decision_map_and_reports(demo):
    runs = client.get("/api/runs", headers=H).json()["runs"]
    rid = runs[0]["id"]
    r = client.post(f"/api/runs/{rid}/decision-map", headers=H)
    assert r.status_code == 200, r.text
    ds = client.get("/api/dataset", headers=H).json()
    sel = [s["id"] for s in ds["spectra"][:15]]
    for fmt in ("docx", "xlsx"):
        for scope in ("all", "selected"):
            r = client.post(f"/api/report/{fmt}", headers=H, json={
                "scope": scope, "selected_ids": sel, "run_ids": [x["id"] for x in runs[:4]], "title": "Test"})
            assert r.status_code == 200, r.text
            assert zipfile.ZipFile(io.BytesIO(r.content)).testzip() is None
    r = client.post("/api/export/csv", headers=H, json={"ids": sel})
    assert r.status_code == 200 and r.text.count("\n") == 15


def test_unknown_predictions():
    h = {"X-Session-Id": "unk"}
    ds = client.post("/api/demo", headers=h).json()
    ids = [s["id"] for s in ds["spectra"][::10]]
    client.post("/api/assign", headers=h, json={"ids": ids, "class_id": None})
    r = client.post("/api/classify", headers=h, json={"model": "lda", "feature_selection": {"method": "pca", "n_components": 10},
                                                     "validation": {"kind": "kfold", "k": 5}}).json()
    assert len(r["unknown_predictions"]) == len(ids)


def test_upload_into_class():
    h = {"X-Session-Id": "upload-class"}
    d = client.post("/api/reset", headers=h).json()
    cid = d["summary"]["classes"][1]["id"]
    x = np.linspace(500, 1500, 40)
    files = [("files", (f"s{i}.txt", _two_col(x, np.random.rand(40)), "text/plain")) for i in range(3)]
    r = client.post("/api/upload", headers=h, files=files, data={"class_id": cid}).json()
    assert r["added"] == 3
    assert all(s["class_id"] == cid for s in r["spectra"])
