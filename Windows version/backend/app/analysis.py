"""Scaling, feature selection transformers and exploratory projections (PCA, PLS-DA, LDA, t-SNE)."""
from __future__ import annotations

import numpy as np
from scipy import stats
from sklearn.base import BaseEstimator, TransformerMixin, clone
from sklearn.cross_decomposition import PLSRegression
from sklearn.decomposition import PCA
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_selection import RFE, SelectKBest, f_classif, mutual_info_classif
from sklearn.svm import LinearSVC

# =========================================================================== scaling
SCALING_LABELS = {
    "none": "No column scaling",
    "mean": "Mean-centring",
    "autoscale": "Autoscaling (unit variance)",
    "pareto": "Pareto scaling",
}


class Scaler(TransformerMixin, BaseEstimator):
    """Column-wise scaling: none, mean-centring, autoscaling or Pareto."""

    def __init__(self, method: str = "mean"):
        self.method = method

    def fit(self, X, y=None):
        X = np.asarray(X, float)
        self.mean_ = X.mean(axis=0) if self.method != "none" else np.zeros(X.shape[1])
        sd = X.std(axis=0)
        sd[sd == 0] = 1.0
        if self.method == "autoscale":
            self.scale_ = sd
        elif self.method == "pareto":
            self.scale_ = np.sqrt(sd)
        else:
            self.scale_ = np.ones(X.shape[1])
        return self

    def transform(self, X):
        return (np.asarray(X, float) - self.mean_) / self.scale_


# =========================================================================== feature selectors
class RegionMask(TransformerMixin, BaseEstimator):
    """Keep a fixed set of columns (user-chosen spectral regions)."""

    def __init__(self, mask=None):
        self.mask = mask

    def fit(self, X, y=None):
        self.mask_ = np.ones(X.shape[1], bool) if self.mask is None else np.asarray(self.mask, bool)
        return self

    def transform(self, X):
        return np.asarray(X)[:, self.mask_]


class _TopK(TransformerMixin, BaseEstimator):
    def _finish(self, scores):
        self.scores_ = np.nan_to_num(np.asarray(scores, float))
        k = int(min(max(1, self.k), self.scores_.size))
        idx = np.argsort(self.scores_)[::-1][:k]
        self.support_ = np.zeros(self.scores_.size, bool)
        self.support_[idx] = True
        return self

    def transform(self, X):
        return np.asarray(X)[:, self.support_]

    def get_support(self):
        return self.support_


class VarianceTopK(_TopK):
    def __init__(self, k=100):
        self.k = k

    def fit(self, X, y=None):
        return self._finish(np.asarray(X).var(axis=0))


def vip_scores(pls: PLSRegression) -> np.ndarray:
    t = pls.x_scores_
    w = pls.x_weights_
    q = pls.y_loadings_
    p = w.shape[0]
    ss = np.sum(t ** 2, axis=0) * np.sum(q ** 2, axis=0)
    wn = w / np.linalg.norm(w, axis=0, keepdims=True)
    return np.sqrt(p * (wn ** 2 @ ss) / ss.sum())


def _onehot(y):
    classes = np.unique(y)
    return (np.asarray(y)[:, None] == classes[None, :]).astype(float)


class VIPSelector(_TopK):
    def __init__(self, k=100, n_components=5):
        self.k = k
        self.n_components = n_components

    def fit(self, X, y):
        nc = int(max(1, min(self.n_components, X.shape[1], X.shape[0] - 1)))
        pls = PLSRegression(n_components=nc, scale=False).fit(X, _onehot(y))
        return self._finish(vip_scores(pls))


class RFImportanceSelector(_TopK):
    def __init__(self, k=100, n_estimators=200, random_state=0):
        self.k = k
        self.n_estimators = n_estimators
        self.random_state = random_state

    def fit(self, X, y):
        rf = RandomForestClassifier(n_estimators=int(self.n_estimators), random_state=self.random_state, n_jobs=-1)
        rf.fit(X, y)
        return self._finish(rf.feature_importances_)


class AnovaSelector(_TopK):
    def __init__(self, k=100):
        self.k = k

    def fit(self, X, y):
        with np.errstate(divide="ignore", invalid="ignore"):
            f, _ = f_classif(X, y)
        return self._finish(f)


class MutualInfoSelector(_TopK):
    def __init__(self, k=100, random_state=0):
        self.k = k
        self.random_state = random_state

    def fit(self, X, y):
        return self._finish(mutual_info_classif(X, y, random_state=self.random_state))


class RFESelector(_TopK):
    def __init__(self, k=100, step=0.1):
        self.k = k
        self.step = step

    def fit(self, X, y):
        k = int(min(max(1, self.k), X.shape[1]))
        rfe = RFE(LinearSVC(C=1.0, max_iter=5000), n_features_to_select=k, step=self.step).fit(X, y)
        ranking = rfe.ranking_.astype(float)
        self.ranking_ = ranking
        return self._finish(ranking.max() - ranking + 1)


class PLSScores(TransformerMixin, BaseEstimator):
    """Project onto PLS latent variables (supervised dimensionality reduction)."""

    def __init__(self, n_components=5):
        self.n_components = n_components

    def fit(self, X, y):
        nc = int(max(1, min(self.n_components, X.shape[1], X.shape[0] - 1)))
        self.pls_ = PLSRegression(n_components=nc, scale=False).fit(X, _onehot(y))
        return self

    def transform(self, X):
        return self.pls_.transform(X)


class PCAScores(TransformerMixin, BaseEstimator):
    def __init__(self, n_components=10):
        self.n_components = n_components

    def fit(self, X, y=None):
        nc = int(max(1, min(self.n_components, X.shape[1], X.shape[0])))
        self.pca_ = PCA(n_components=nc).fit(X)
        return self

    def transform(self, X):
        return self.pca_.transform(X)


FS_METHODS = [
    {"key": "none", "name": "Full spectrum", "kind": "none", "supervised": False,
     "description": "Use every wavenumber as a feature. A good baseline; works well with LDA (SVD), PLS-DA, SVM and RF."},
    {"key": "pca", "name": "PCA scores", "kind": "project", "supervised": False, "param": "n_components",
     "description": "Compress spectra into the first k principal components. Unsupervised, removes noise and collinearity. Essential before QDA."},
    {"key": "pls", "name": "PLS latent variables", "kind": "project", "supervised": True, "param": "n_components",
     "description": "Project onto k PLS components that maximise covariance with the class labels. Powerful but supervised: fitted inside each CV fold."},
    {"key": "anova", "name": "ANOVA F-test", "kind": "select", "supervised": True, "param": "k",
     "description": "Keep the k wavenumbers whose intensity differs most between classes (F-statistic)."},
    {"key": "mi", "name": "Mutual information", "kind": "select", "supervised": True, "param": "k",
     "description": "Keep the k wavenumbers sharing the most information with the class label; captures non-linear relations."},
    {"key": "vip", "name": "PLS-DA VIP scores", "kind": "select", "supervised": True, "param": "k",
     "description": "Variable Importance in Projection from a PLS-DA model; the chemometrics standard (VIP > 1 = important)."},
    {"key": "rf", "name": "Random-forest importance", "kind": "select", "supervised": True, "param": "k",
     "description": "Keep the k wavenumbers a random forest relies on most (impurity decrease)."},
    {"key": "rfe", "name": "Recursive elimination (RFE)", "kind": "select", "supervised": True, "param": "k",
     "description": "Repeatedly fit a linear SVM and drop the weakest 10 % of wavenumbers until k remain. Thorough but slower."},
    {"key": "variance", "name": "Highest variance", "kind": "select", "supervised": False, "param": "k",
     "description": "Keep the k most variable wavenumbers. Unsupervised and fast."},
]
FS_BY_KEY = {m["key"]: m for m in FS_METHODS}


def make_selector(cfg: dict, seed: int = 0):
    method = (cfg or {}).get("method", "none")
    k = int((cfg or {}).get("k", 100))
    nc = int((cfg or {}).get("n_components", 10))
    if method == "none":
        return None
    if method == "pca":
        return PCAScores(n_components=nc)
    if method == "pls":
        return PLSScores(n_components=nc)
    if method == "anova":
        return AnovaSelector(k=k)
    if method == "mi":
        return MutualInfoSelector(k=k, random_state=seed)
    if method == "vip":
        return VIPSelector(k=k, n_components=int((cfg or {}).get("vip_components", 5)))
    if method == "rf":
        return RFImportanceSelector(k=k, random_state=seed)
    if method == "rfe":
        return RFESelector(k=k)
    if method == "variance":
        return VarianceTopK(k=k)
    raise ValueError(f"Unknown feature-selection method '{method}'")


def region_mask(axis: np.ndarray, regions: list | None) -> np.ndarray | None:
    if not regions:
        return None
    m = np.zeros(axis.size, bool)
    for r in regions:
        lo, hi = sorted([float(r[0]), float(r[1])])
        m |= (axis >= lo) & (axis <= hi)
    if m.sum() < 2:
        raise ValueError("The selected spectral regions contain fewer than 2 points.")
    return m


def feature_preview(axis, X, y, cfg, scaling="mean", seed=0):
    """Fit the selector on all labelled data to visualise what it picks."""
    method = cfg.get("method", "none")
    mask = region_mask(axis, cfg.get("regions"))
    full_mask = mask if mask is not None else np.ones(axis.size, bool)
    Xs = Scaler(scaling).fit_transform(X)[:, full_mask]
    out = {"method": method, "n_total": int(axis.size), "n_region": int(full_mask.sum()),
           "region_mask": full_mask.tolist()}
    if method == "none":
        out.update(kind="none", n_features=int(full_mask.sum()), selected=full_mask.tolist())
        return out
    sel = make_selector(cfg, seed)
    if FS_BY_KEY[method]["supervised"] and len(np.unique(y)) < 2:
        raise ValueError("This method is supervised: assign spectra to at least two classes first.")
    sel.fit(Xs, y)
    if method in ("pca", "pls"):
        if method == "pca":
            comps = sel.pca_.components_
            evr = sel.pca_.explained_variance_ratio_
        else:
            comps = sel.pls_.x_loadings_.T
            t, p = sel.pls_.x_scores_, sel.pls_.x_loadings_
            tot = np.sum(Xs ** 2) or 1.0
            evr = np.array([np.sum(np.outer(t[:, a], p[:, a]) ** 2) / tot for a in range(t.shape[1])])
        load = np.full((comps.shape[0], axis.size), np.nan)
        load[:, full_mask] = comps
        contrib = np.full(axis.size, np.nan)
        contrib[full_mask] = (comps ** 2 * evr[:, None]).sum(axis=0)
        out.update(kind="project", n_features=int(comps.shape[0]), loadings=_nan_list(load),
                   explained=evr.tolist(), scores=_nan_list(contrib), selected=full_mask.tolist())
        return out
    scores = np.full(axis.size, np.nan)
    scores[full_mask] = sel.scores_
    selected = np.zeros(axis.size, bool)
    selected[np.where(full_mask)[0][sel.support_]] = True
    out.update(kind="select", n_features=int(selected.sum()), scores=_nan_list(scores), selected=selected.tolist())
    if method == "vip":
        out["threshold"] = 1.0
    return out


def _nan_list(a):
    a = np.asarray(a, float)
    return np.where(np.isfinite(a), a, None).tolist()


# =========================================================================== exploration
def explore(X, y, labelled, method="pca", n_components=5, scaling="mean", params=None, seed=0):
    """Return scores for every spectrum plus method-specific diagnostics.

    y: integer class index per spectrum (-1 = unassigned); labelled: bool mask.
    """
    params = params or {}
    n, p = X.shape
    scaler = Scaler(scaling).fit(X if method in ("pca", "tsne") else X[labelled])
    Xs = scaler.transform(X)
    out = {"method": method}

    if method == "pca":
        k = int(max(2, min(n_components, n, p))) if n >= 2 else 1
        k = min(k, n, p)
        pca = PCA(n_components=k).fit(Xs)
        T = pca.transform(Xs)
        # Hotelling T^2 and Q residuals for outlier screening
        ev = pca.explained_variance_
        ev[ev == 0] = 1e-12
        t2 = np.sum(T ** 2 / ev, axis=1)
        resid = Xs - T @ pca.components_
        q = np.sum(resid ** 2, axis=1)
        t2_lim = float(k * (n - 1) / max(1, n - k) * stats.f.ppf(0.95, k, max(1, n - k))) if n > k else None
        mq, vq = q.mean(), q.var()
        q_lim = float(vq / (2 * mq) * stats.chi2.ppf(0.95, 2 * mq ** 2 / vq)) if vq > 0 and mq > 0 else None
        out.update(scores=T.tolist(), explained=pca.explained_variance_ratio_.tolist(),
                   loadings=pca.components_.tolist(), t2=t2.tolist(), q=q.tolist(),
                   t2_limit=t2_lim, q_limit=q_lim, axis_label="PC")
        return out

    if labelled.sum() < 3 or len(np.unique(y[labelled])) < 2:
        raise ValueError("This method is supervised: assign spectra to at least two classes first.")
    Xl, yl = Xs[labelled], y[labelled]

    if method == "plsda":
        k = int(max(1, min(n_components, p, Xl.shape[0] - 1)))
        pls = PLSRegression(n_components=k, scale=False).fit(Xl, _onehot(yl))
        T = pls.transform(Xs)
        t, pl = pls.x_scores_, pls.x_loadings_
        tot = np.sum(Xl ** 2) or 1.0
        evr = [float(np.sum(np.outer(t[:, a], pl[:, a]) ** 2) / tot) for a in range(k)]
        out.update(scores=T.tolist(), explained=evr, loadings=pl.T.tolist(), vip=vip_scores(pls).tolist(), axis_label="LV")
        return out

    if method == "lda":
        n_cls = len(np.unique(yl))
        npc = int(params.get("pca_components", 20))
        npc = int(max(1, min(npc, Xl.shape[0] - n_cls, p)))
        pca = PCA(n_components=npc).fit(Xl)
        lda = LinearDiscriminantAnalysis(solver="svd").fit(pca.transform(Xl), yl)
        k = int(max(1, min(n_components, n_cls - 1)))
        T = lda.transform(pca.transform(Xs))[:, :k]
        load = (pca.components_.T @ lda.scalings_[:, :k]).T
        out.update(scores=T.tolist(), explained=lda.explained_variance_ratio_[:k].tolist(),
                   loadings=load.tolist(), axis_label="LD", pca_components=npc)
        return out

    raise ValueError(f"Unknown exploration method '{method}'")


def explore_tsne(X, n_components=2, scaling="mean", perplexity=30.0, seed=0):
    from sklearn.manifold import TSNE

    n, p = X.shape
    Xs = Scaler(scaling).fit_transform(X)
    npc = int(min(50, n, p))
    Z = PCA(n_components=npc, random_state=seed).fit_transform(Xs) if p > npc else Xs
    perp = float(min(perplexity, max(2.0, (n - 1) / 3)))
    k = 3 if int(n_components) >= 3 else 2
    T = TSNE(n_components=k, perplexity=perp, init="pca", random_state=seed).fit_transform(Z)
    return {"method": "tsne", "scores": T.tolist(), "explained": None, "loadings": None,
            "axis_label": "t-SNE ", "perplexity": perp}


__all__ = ["Scaler", "RegionMask", "make_selector", "region_mask", "feature_preview", "explore",
           "explore_tsne", "FS_METHODS", "FS_BY_KEY", "SCALING_LABELS", "vip_scores", "clone"]
