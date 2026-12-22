"""Classifier registry (with UI hyper-parameter schema), validation, tuning and metrics."""
from __future__ import annotations

import itertools
import time
import warnings

import numpy as np
from joblib import Parallel, delayed
from sklearn.base import BaseEstimator, ClassifierMixin, clone
from sklearn.cross_decomposition import PLSRegression
from sklearn.decomposition import PCA
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis, QuadraticDiscriminantAnalysis
from sklearn.ensemble import RandomForestClassifier
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, auc, balanced_accuracy_score, cohen_kappa_score, confusion_matrix,
                             f1_score, matthews_corrcoef, precision_recall_fscore_support, roc_curve)
from sklearn.model_selection import LeaveOneOut, StratifiedGroupKFold, StratifiedKFold, train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.svm import SVC

from .analysis import RegionMask, Scaler, make_selector, region_mask


# =========================================================================== custom estimators
class PLSDAClassifier(ClassifierMixin, BaseEstimator):
    """PLS-DA: PLS regression on one-hot class indicators, class = arg-max prediction."""

    def __init__(self, n_components=5):
        self.n_components = n_components

    def fit(self, X, y):
        self.classes_ = np.unique(y)
        Y = (np.asarray(y)[:, None] == self.classes_[None, :]).astype(float)
        nc = int(max(1, min(self.n_components, X.shape[1], X.shape[0] - 1)))
        self.pls_ = PLSRegression(n_components=nc, scale=False).fit(X, Y)
        return self

    def decision_function(self, X):
        return self.pls_.predict(X)

    def predict(self, X):
        return self.classes_[np.argmax(self.decision_function(X), axis=1)]

    def predict_proba(self, X):
        d = np.clip(self.decision_function(X), 1e-6, None)
        return d / d.sum(axis=1, keepdims=True)


class CalibratedSVC(ClassifierMixin, BaseEstimator):
    """SVC whose class predictions come from the SVM itself, with Platt-scaled probabilities.

    Replaces the deprecated ``SVC(probability=True)``: probabilities are calibrated on internal
    cross-validation of the training data only.
    """

    def __init__(self, kernel="rbf", C=1.0, gamma="scale", degree=3, class_weight=None, probability=True,
                 random_state=0):
        self.kernel = kernel
        self.C = C
        self.gamma = gamma
        self.degree = degree
        self.class_weight = class_weight
        self.probability = probability
        self.random_state = random_state

    def _svc(self):
        return SVC(kernel=self.kernel, C=self.C, gamma=self.gamma, degree=self.degree,
                   class_weight=self.class_weight, random_state=self.random_state)

    def fit(self, X, y):
        from sklearn.calibration import CalibratedClassifierCV

        self.svc_ = self._svc().fit(X, y)
        self.classes_ = self.svc_.classes_
        self.cal_ = None
        if self.probability:
            _, counts = np.unique(y, return_counts=True)
            cv = int(min(3, counts.min()))
            if cv >= 2:
                self.cal_ = CalibratedClassifierCV(self._svc(), method="sigmoid", cv=cv, ensemble=False).fit(X, y)
        return self

    def predict(self, X):
        return self.svc_.predict(X)

    def decision_function(self, X):
        return self.svc_.decision_function(X)

    def predict_proba(self, X):
        if self.cal_ is not None:
            return self.cal_.predict_proba(X)
        d = np.asarray(self.decision_function(X), float)
        if d.ndim == 1:
            d = np.column_stack([-d, d])
        e = np.exp(d - d.max(axis=1, keepdims=True))
        return e / e.sum(axis=1, keepdims=True)


def _logreg(C, max_iter, class_weight):
    """LogisticRegression across sklearn versions (``C`` is deprecated in favour of ``alpha`` from 1.10)."""
    if "alpha" in LogisticRegression().get_params():
        return LogisticRegression(alpha=1.0 / float(C), max_iter=max_iter, class_weight=class_weight)
    return LogisticRegression(C=float(C), max_iter=max_iter, class_weight=class_weight)


# =========================================================================== registry
def _choice(name, label, options, default, help_="", **kw):
    return {"name": name, "label": label, "type": "choice", "default": default, "help": help_,
            "options": [{"value": v, "label": l} for v, l in options], **kw}


CLASS_WEIGHT = _choice("class_weight", "Class weights", [("none", "Equal"), ("balanced", "Balanced")], "none",
                       "‘Balanced’ up-weights rare classes — useful when class sizes differ a lot.", advanced=True)
# "advanced": True marks rarely-changed parameters; the UI tucks them under "More settings".

MODEL_SPECS = [
    {
        "key": "lda", "short": "LDA", "name": "Linear Discriminant Analysis", "family": "Linear",
        "default_scaling": "mean",
        "description": "Projects data onto directions that best separate class means, assuming all classes share one covariance. Fast, robust, the classic spectroscopy baseline.",
        "params": [
            _choice("solver", "Solver", [("svd", "SVD"), ("lsqr", "Least squares"), ("eigen", "Eigen")], "svd",
                    "SVD copes with more wavenumbers than spectra. LSQR/Eigen allow shrinkage, which regularises the covariance."),
            _choice("shrinkage_mode", "Shrinkage", [("auto", "Auto (Ledoit–Wolf)"), ("manual", "Manual"), ("none", "Off")], "auto",
                    "Shrinkage pulls the covariance estimate toward a diagonal; vital when features ≫ spectra.",
                    visible_if={"solver": ["lsqr", "eigen"]}),
            {"name": "shrinkage", "label": "Shrinkage amount", "type": "float", "min": 0.0, "max": 1.0, "step": 0.01,
             "default": 0.1, "tunable": True, "visible_if": {"solver": ["lsqr", "eigen"], "shrinkage_mode": ["manual"]},
             "help": "0 = plain covariance, 1 = fully diagonal. Higher values = simpler, more regularised model."},
        ],
    },
    {
        "key": "qda", "short": "QDA", "name": "Quadratic Discriminant Analysis", "family": "Quadratic",
        "default_scaling": "mean", "needs_reduction": True,
        "description": "Like LDA, but every class gets its own covariance, giving curved boundaries. Needs fewer features than spectra per class — combine with PCA/PLS or k-best selection.",
        "params": [
            {"name": "reg_param", "label": "Regularisation", "type": "float", "min": 0.0, "max": 1.0, "step": 0.01,
             "default": 0.1, "tunable": True,
             "help": "Blends each class covariance with the identity. Raise it if QDA is unstable or over-fits."},
        ],
    },
    {
        "key": "svm", "short": "SVM", "name": "Support Vector Machine", "family": "Kernel",
        "default_scaling": "autoscale",
        "description": "Finds the boundary with the widest margin between classes; kernels allow non-linear boundaries. Excellent for high-dimensional spectra.",
        "params": [
            _choice("kernel", "Kernel", [("rbf", "RBF"), ("linear", "Linear"), ("poly", "Polynomial"), ("sigmoid", "Sigmoid")], "rbf",
                    "Linear is often enough for spectra; RBF captures non-linear class shapes."),
            {"name": "C", "label": "C (penalty)", "type": "logfloat", "min": 1e-3, "max": 1e3, "default": 1.0, "tunable": True,
             "help": "Low C = wide, tolerant margin (simpler). High C = fits training data tightly (risk of over-fitting)."},
            _choice("gamma_mode", "Gamma", [("scale", "Scale (auto)"), ("manual", "Manual")], "scale",
                    "‘Scale’ uses 1 / (n_features · variance), usually a good start.",
                    visible_if={"kernel": ["rbf", "poly", "sigmoid"]}),
            {"name": "gamma", "label": "Gamma value", "type": "logfloat", "min": 1e-6, "max": 10.0, "default": 1e-3,
             "tunable": True, "visible_if": {"kernel": ["rbf", "poly", "sigmoid"], "gamma_mode": ["manual"]},
             "help": "Reach of a single training spectrum. High gamma = very local, wiggly boundaries."},
            {"name": "degree", "label": "Polynomial degree", "type": "int", "min": 2, "max": 6, "step": 1, "default": 3,
             "tunable": True, "visible_if": {"kernel": ["poly"]}, "help": "Degree of the polynomial kernel."},
            CLASS_WEIGHT,
        ],
    },
    {
        "key": "rf", "short": "RF", "name": "Random Forest", "family": "Ensemble",
        "default_scaling": "none",
        "description": "An ensemble of decision trees trained on random subsets of spectra and wavenumbers; votes are averaged. Robust, little tuning, gives feature importances.",
        "params": [
            {"name": "n_estimators", "label": "Number of trees", "type": "int", "min": 10, "max": 1000, "step": 10, "default": 200,
             "tunable": True, "help": "More trees = more stable predictions (with diminishing returns) and slower training."},
            {"name": "max_depth", "label": "Max tree depth", "type": "int", "min": 1, "max": 50, "step": 1, "default": None,
             "nullable": True, "null_label": "Unlimited", "tunable": True,
             "help": "Limits how complex each tree can be. Shallower trees generalise better on small datasets."},
            {"name": "min_samples_split", "label": "Min samples to split", "type": "int", "min": 2, "max": 30, "step": 1,
             "default": 2, "tunable": True, "advanced": True, "help": "A node needs at least this many spectra to be split further."},
            {"name": "min_samples_leaf", "label": "Min samples per leaf", "type": "int", "min": 1, "max": 30, "step": 1,
             "default": 1, "tunable": True, "advanced": True, "help": "Larger leaves smooth the model and reduce over-fitting."},
            _choice("max_features", "Features per split", [("sqrt", "√n"), ("log2", "log₂ n"), ("all", "All")], "sqrt",
                    "How many wavenumbers each split may consider. Fewer = more diverse trees.", advanced=True),
            _choice("criterion", "Split criterion", [("gini", "Gini"), ("entropy", "Entropy")], "gini", "Impurity measure.",
                    advanced=True),
            CLASS_WEIGHT,
        ],
    },
    {
        "key": "mlp", "short": "NN", "name": "Neural Network (MLP)", "family": "Neural",
        "default_scaling": "autoscale",
        "description": "A feed-forward neural network (multi-layer perceptron). Learns non-linear combinations of wavenumbers; needs scaled inputs and enough spectra.",
        "params": [
            {"name": "hidden_layers", "label": "Hidden layers", "type": "layers", "default": [64], "min": 2, "max": 512,
             "max_layers": 4, "help": "Neurons per hidden layer. Start small (one layer of 32–128) for spectral data."},
            _choice("activation", "Activation", [("relu", "ReLU"), ("tanh", "tanh"), ("logistic", "Sigmoid")], "relu",
                    "Non-linearity applied by each neuron.", advanced=True),
            _choice("solver", "Optimiser", [("adam", "Adam"), ("lbfgs", "L-BFGS"), ("sgd", "SGD")], "adam",
                    "L-BFGS converges fast on small datasets; Adam is the robust default.", advanced=True),
            {"name": "alpha", "label": "L2 penalty (α)", "type": "logfloat", "min": 1e-6, "max": 1.0, "default": 1e-4,
             "tunable": True, "help": "Weight decay. Increase to fight over-fitting."},
            {"name": "learning_rate_init", "label": "Learning rate", "type": "logfloat", "min": 1e-4, "max": 1e-1,
             "default": 1e-3, "tunable": True, "advanced": True, "visible_if": {"solver": ["adam", "sgd"]},
             "help": "Step size of the optimiser. Too high = unstable, too low = slow."},
            {"name": "max_iter", "label": "Max epochs", "type": "int", "min": 50, "max": 3000, "step": 50, "default": 500,
             "advanced": True, "help": "Upper limit on training iterations."},
            {"name": "early_stopping", "label": "Early stopping", "type": "bool", "default": False, "advanced": True,
             "visible_if": {"solver": ["adam", "sgd"]},
             "help": "Hold out 10 % of the training spectra and stop when validation score stops improving."},
        ],
    },
    {
        "key": "knn", "short": "kNN", "name": "k-Nearest Neighbours", "family": "Instance",
        "default_scaling": "autoscale",
        "description": "Labels a spectrum by majority vote of its k most similar training spectra. Simple and intuitive; benefits from feature reduction.",
        "params": [
            {"name": "n_neighbors", "label": "Neighbours (k)", "type": "int", "min": 1, "max": 50, "step": 1, "default": 5,
             "tunable": True, "help": "Small k = flexible but noisy; large k = smoother boundaries."},
            _choice("weights", "Vote weighting", [("uniform", "Uniform"), ("distance", "By distance")], "uniform",
                    "‘By distance’ lets closer neighbours count more."),
            _choice("metric", "Distance", [("euclidean", "Euclidean"), ("manhattan", "Manhattan"), ("cosine", "Cosine")], "euclidean",
                    "Cosine compares spectral shape regardless of intensity.", advanced=True),
        ],
    },
    {
        "key": "logreg", "short": "LogReg", "name": "Logistic Regression", "family": "Linear",
        "default_scaling": "autoscale",
        "description": "Linear model giving calibrated class probabilities. L2-regularised; a strong, interpretable baseline.",
        "params": [
            {"name": "C", "label": "C (inverse regularisation)", "type": "logfloat", "min": 1e-4, "max": 1e3, "default": 1.0,
             "tunable": True, "help": "Lower C = stronger regularisation, simpler model."},
            {"name": "max_iter", "label": "Max iterations", "type": "int", "min": 100, "max": 5000, "step": 100, "default": 1000,
             "advanced": True, "help": "Increase if the solver does not converge."},
            CLASS_WEIGHT,
        ],
    },
    {
        "key": "plsda", "short": "PLS-DA", "name": "PLS Discriminant Analysis", "family": "Chemometric",
        "default_scaling": "mean",
        "description": "Partial least squares regression onto class indicators — the workhorse of chemometric classification. Handles thousands of collinear wavenumbers.",
        "params": [
            {"name": "n_components", "label": "Latent variables", "type": "int", "min": 1, "max": 30, "step": 1, "default": 5,
             "tunable": True, "help": "Too few under-fits; too many fits noise. Tune with cross-validation."},
        ],
    },
]
MODEL_BY_KEY = {m["key"]: m for m in MODEL_SPECS}


def default_params(model_key: str) -> dict:
    return {p["name"]: p["default"] for p in MODEL_BY_KEY[model_key]["params"]}


def resolve_params(model_key: str, params: dict | None) -> dict:
    out = default_params(model_key)
    for k, v in (params or {}).items():
        if k in out:
            out[k] = v
    return out


def build_classifier(model_key: str, params: dict | None, seed: int = 0, probability: bool = True):
    p = resolve_params(model_key, params)
    cw = None if p.get("class_weight", "none") == "none" else "balanced"
    if model_key == "lda":
        solver = p["solver"]
        shrink = None
        if solver != "svd":
            shrink = {"auto": "auto", "none": None}.get(p["shrinkage_mode"], float(p["shrinkage"]))
        return LinearDiscriminantAnalysis(solver=solver, shrinkage=shrink)
    if model_key == "qda":
        return QuadraticDiscriminantAnalysis(reg_param=float(p["reg_param"]))
    if model_key == "svm":
        gamma = "scale" if p["gamma_mode"] == "scale" else float(p["gamma"])
        return CalibratedSVC(kernel=p["kernel"], C=float(p["C"]), gamma=gamma, degree=int(p["degree"]),
                             class_weight=cw, probability=probability, random_state=seed)
    if model_key == "rf":
        mf = None if p["max_features"] == "all" else p["max_features"]
        md = None if p["max_depth"] in (None, "", 0) else int(p["max_depth"])
        return RandomForestClassifier(n_estimators=int(p["n_estimators"]), max_depth=md,
                                      min_samples_split=int(p["min_samples_split"]),
                                      min_samples_leaf=int(p["min_samples_leaf"]), max_features=mf,
                                      criterion=p["criterion"], class_weight=cw, random_state=seed, n_jobs=-1)
    if model_key == "mlp":
        layers = p["hidden_layers"]
        if isinstance(layers, (int, float)):
            layers = [int(layers)]
        layers = tuple(int(max(1, l)) for l in (layers or [64]))
        return MLPClassifier(hidden_layer_sizes=layers, activation=p["activation"], solver=p["solver"],
                             alpha=float(p["alpha"]), learning_rate_init=float(p["learning_rate_init"]),
                             max_iter=int(p["max_iter"]), early_stopping=bool(p["early_stopping"]), random_state=seed)
    if model_key == "knn":
        return KNeighborsClassifier(n_neighbors=int(p["n_neighbors"]), weights=p["weights"], metric=p["metric"])
    if model_key == "logreg":
        return _logreg(p["C"], int(p["max_iter"]), cw)
    if model_key == "plsda":
        return PLSDAClassifier(n_components=int(p["n_components"]))
    raise ValueError(f"Unknown model '{model_key}'")


def build_pipeline(model_key, params, scaling, fs_cfg, axis, seed=0, probability=True):
    steps = []
    mask = region_mask(axis, (fs_cfg or {}).get("regions"))
    if mask is not None:
        steps.append(("region", RegionMask(mask=mask)))
    steps.append(("scale", Scaler(method=scaling)))
    sel = make_selector(fs_cfg or {}, seed)
    if sel is not None:
        steps.append(("fs", sel))
    steps.append(("clf", build_classifier(model_key, params, seed, probability)))
    return Pipeline(steps)


# =========================================================================== validation
VALIDATION_LABELS = {
    "kfold": "Stratified k-fold cross-validation",
    "group": "Group k-fold (spectra from one source file stay together)",
    "loo": "Leave-one-out cross-validation",
    "holdout": "Hold-out test set",
}


def make_splits(y, groups, validation: dict, seed: int):
    kind = validation.get("kind", "kfold")
    notes = []
    n = len(y)
    counts = np.bincount(y)
    counts = counts[counts > 0]
    if kind == "holdout":
        ts = float(validation.get("test_size", 0.25))
        n_cls = len(counts)
        ts = max(ts, n_cls / n) if n * ts < n_cls else ts
        strat = y if counts.min() >= 2 else None
        tr, te = train_test_split(np.arange(n), test_size=ts, random_state=seed, stratify=strat)
        return [(np.sort(tr), np.sort(te))], notes
    if kind == "loo":
        return list(LeaveOneOut().split(np.zeros(n))), notes
    k = int(validation.get("k", 5))
    if kind == "group":
        n_groups = len(np.unique(groups))
        if n_groups < 2:
            raise ValueError("Group k-fold needs spectra from at least 2 different source files.")
        if k > n_groups:
            notes.append(f"Folds reduced from {k} to {n_groups} (number of source files).")
            k = n_groups
        sgk = StratifiedGroupKFold(n_splits=k, shuffle=True, random_state=seed)
        return list(sgk.split(np.zeros(n), y, groups)), notes
    if counts.min() < k:
        notes.append(f"Folds reduced from {k} to {max(2, counts.min())} (smallest class has {counts.min()} spectra).")
        k = max(2, int(counts.min()))
    skf = StratifiedKFold(n_splits=k, shuffle=True, random_state=seed)
    return list(skf.split(np.zeros(n), y)), notes


def _fit_fold(pipe, X, y, tr, te, n_classes, want_proba):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", category=ConvergenceWarning)
        warnings.simplefilter("ignore", category=UserWarning)
        warnings.simplefilter("ignore", category=RuntimeWarning)
        est = clone(pipe).fit(X[tr], y[tr])
        pred = est.predict(X[te])
        train_acc = accuracy_score(y[tr], est.predict(X[tr]))
        proba = None
        if want_proba and hasattr(est, "predict_proba"):
            try:
                pp = est.predict_proba(X[te])
                proba = np.zeros((len(te), n_classes))
                proba[:, est.classes_] = pp
            except Exception:
                proba = None
    return te, pred, proba, train_acc


def cross_predict(pipe, X, y, splits, n_classes, want_proba=True, n_jobs=-1):
    """Fit/predict every split; returns out-of-fold predictions, probabilities, per-fold scores."""
    n_jobs = 1 if len(splits) == 1 else n_jobs
    res = Parallel(n_jobs=n_jobs, prefer="threads" if len(y) < 200 else "processes")(
        delayed(_fit_fold)(pipe, X, y, tr, te, n_classes, want_proba) for tr, te in splits)
    pred = np.full(len(y), -1)
    proba = np.full((len(y), n_classes), np.nan) if want_proba else None
    fold_val, fold_train = [], []
    have_proba = want_proba
    for te, p, pp, tr_acc in res:
        pred[te] = p
        if pp is None:
            have_proba = False
        elif proba is not None:
            proba[te] = pp
        fold_val.append(float(accuracy_score(y[te], p)))
        fold_train.append(float(tr_acc))
    return pred, (proba if have_proba else None), fold_val, fold_train


# =========================================================================== metrics
def compute_metrics(y_true, y_pred, proba, class_names):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return _compute_metrics(y_true, y_pred, proba, class_names)


def _compute_metrics(y_true, y_pred, proba, class_names):
    k = len(class_names)
    labels = list(range(k))
    cm = confusion_matrix(y_true, y_pred, labels=labels)
    prec, rec, f1, sup = precision_recall_fscore_support(y_true, y_pred, labels=labels, zero_division=0)
    # specificity per class
    spec = []
    for i in labels:
        tn = cm.sum() - cm[i, :].sum() - cm[:, i].sum() + cm[i, i]
        fp = cm[:, i].sum() - cm[i, i]
        spec.append(float(tn / (tn + fp)) if (tn + fp) > 0 else 0.0)
    metrics = {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "balanced_accuracy": float(balanced_accuracy_score(y_true, y_pred)),
        "f1_macro": float(f1_score(y_true, y_pred, average="macro", labels=labels, zero_division=0)),
        "kappa": float(cohen_kappa_score(y_true, y_pred)) if len(np.unique(y_true)) > 1 else 0.0,
        "mcc": float(matthews_corrcoef(y_true, y_pred)) if len(np.unique(y_true)) > 1 else 0.0,
    }
    per_class = [{"class": class_names[i], "precision": float(prec[i]), "recall": float(rec[i]),
                  "specificity": spec[i], "f1": float(f1[i]), "support": int(sup[i])} for i in labels]
    roc = None
    if proba is not None and np.all(np.isfinite(proba)):
        roc = []
        aucs = []
        for i in labels:
            pos = (y_true == i).astype(int)
            if pos.sum() == 0 or pos.sum() == len(pos):
                continue
            fpr, tpr, _ = roc_curve(pos, proba[:, i])
            a = float(auc(fpr, tpr))
            aucs.append(a)
            if len(fpr) > 300:
                sel = np.unique(np.linspace(0, len(fpr) - 1, 300).astype(int))
                fpr, tpr = fpr[sel], tpr[sel]
            roc.append({"class": class_names[i], "class_index": i, "fpr": fpr.round(5).tolist(),
                        "tpr": tpr.round(5).tolist(), "auc": a})
            if k == 2:
                break  # binary: one curve tells the full story
        if aucs:
            metrics["auc_macro"] = float(np.mean(aucs))
    return metrics, cm.tolist(), per_class, roc


# =========================================================================== tuning
def _grid_values(spec: dict, lo, hi, steps):
    steps = int(max(2, min(15, steps)))
    t = spec["type"]
    if t == "logfloat":
        return np.logspace(np.log10(float(lo)), np.log10(float(hi)), steps).tolist()
    if t == "int":
        return sorted(set(np.linspace(int(lo), int(hi), steps).round().astype(int).tolist()))
    return np.linspace(float(lo), float(hi), steps).round(6).tolist()


def _apply_combo(params, fs_cfg, combo):
    params = dict(params)
    fs_cfg = dict(fs_cfg or {})
    for name, val in combo:
        if name.startswith("fs."):
            fs_cfg[name[3:]] = val
        else:
            params[name] = val
    return params, fs_cfg


def _tune_one(combo, model_key, params, scaling, fs_cfg, axis, X, y, splits, metric, seed):
    scorer = balanced_accuracy_score if metric == "balanced_accuracy" else accuracy_score
    p2, f2 = _apply_combo(params, fs_cfg, combo)
    pipe = build_pipeline(model_key, p2, scaling, f2, axis, seed, probability=False)
    scores = []
    for tr, te in splits:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            try:
                est = clone(pipe).fit(X[tr], y[tr])
                scores.append(scorer(y[te], est.predict(X[te])))
            except Exception:
                scores.append(np.nan)
    s = np.array(scores, float)
    if not np.isfinite(s).any():
        return 0.0, 0.0
    return float(np.nanmean(s)), float(np.nanstd(s))


def tune(model_key, params, scaling, fs_cfg, axis, X, y, splits, tune_cfg, metric, seed):
    """Grid search over 1–2 hyper-parameters. Returns grid scores and best combination."""
    specs = {p["name"]: p for p in MODEL_BY_KEY[model_key]["params"]}
    specs["fs.k"] = {"name": "fs.k", "type": "int"}
    specs["fs.n_components"] = {"name": "fs.n_components", "type": "int"}
    axes = []
    for t in tune_cfg[:2]:
        spec = specs[t["name"]]
        axes.append((t["name"], _grid_values(spec, t["min"], t["max"], t.get("steps", 7))))
    combos = list(itertools.product(*[[(n, v) for v in vals] for n, vals in axes]))
    if len(combos) > 225:
        raise ValueError("Tuning grid too large (max 225 combinations). Reduce the number of steps.")
    results = Parallel(n_jobs=-1, prefer="processes")(
        delayed(_tune_one)(c, model_key, params, scaling, fs_cfg, axis, X, y, splits, metric, seed) for c in combos)
    means = np.array([r[0] for r in results])
    best = int(np.nanargmax(means))
    grid = {"params": [a[0] for a in axes], "values": [a[1] for a in axes],
            "mean": means.reshape([len(a[1]) for a in axes]).tolist(),
            "std": np.array([r[1] for r in results]).reshape([len(a[1]) for a in axes]).tolist(),
            "best": {n: v for n, v in combos[best]}, "best_score": float(means[best]), "metric": metric}
    return grid


# =========================================================================== orchestration
def run_classification(X, y, groups, class_names, axis, cfg, names=None):
    """Full experiment: optional tuning, validation, metrics. Returns a JSON-able dict."""
    t0 = time.time()
    model_key = cfg["model"]
    params = resolve_params(model_key, cfg.get("params"))
    scaling = cfg.get("scaling", MODEL_BY_KEY[model_key]["default_scaling"])
    fs_cfg = cfg.get("feature_selection") or {"method": "none"}
    validation = cfg.get("validation") or {"kind": "kfold", "k": 5}
    seed = int(validation.get("seed", 0))
    metric = cfg.get("tune_metric", "balanced_accuracy")
    n_classes = len(class_names)
    notes = []

    splits, n2 = make_splits(y, groups, validation, seed)
    notes += n2
    if model_key == "qda":
        fs_m = fs_cfg.get("method", "none")
        n_feat = axis.size if fs_m == "none" else (fs_cfg.get("n_components") if fs_m in ("pca", "pls") else fs_cfg.get("k"))
        min_cls = int(np.bincount(y)[np.bincount(y) > 0].min())
        if n_feat and int(n_feat) >= min_cls:
            notes.append(f"QDA with {n_feat} features but only {min_cls} spectra in the smallest class: covariance is "
                         "singular. Use PCA/PLS or k-best feature selection with fewer features, or raise regularisation.")

    grid = None
    tuning = cfg.get("tune") or []
    if tuning:
        if validation.get("kind") == "holdout":
            tr = splits[0][0]
            inner, _ = make_splits(y[tr], groups[tr], {"kind": "kfold", "k": 5}, seed)
            grid = tune(model_key, params, scaling, fs_cfg, axis, X[tr], y[tr], inner, tuning, metric, seed)
            grid["note"] = "Tuned with 5-fold CV on the training set only; the test set stays untouched."
        else:
            tsplits = splits if validation.get("kind") != "loo" else make_splits(y, groups, {"kind": "kfold", "k": 5}, seed)[0]
            grid = tune(model_key, params, scaling, fs_cfg, axis, X, y, tsplits, tuning, metric, seed)
            grid["note"] = ("Tuned and evaluated on the same folds, so the score is slightly optimistic. "
                            "Use a hold-out test set for an unbiased estimate.")
        params, fs_cfg = _apply_combo(params, fs_cfg, list(grid["best"].items()))

    pipe = build_pipeline(model_key, params, scaling, fs_cfg, axis, seed, probability=True)
    pred, proba, fold_val, fold_train = cross_predict(pipe, X, y, splits, n_classes)
    evaluated = np.where(pred >= 0)[0]
    metrics, cm, per_class, roc = compute_metrics(y[evaluated], pred[evaluated],
                                                  None if proba is None else proba[evaluated], class_names)
    if validation.get("kind") == "holdout":
        metrics["train_accuracy"] = fold_train[0]
    else:
        metrics["train_accuracy"] = float(np.mean(fold_train))
        metrics["cv_std"] = float(np.std(fold_val))
    if metrics["train_accuracy"] - metrics["accuracy"] > 0.15:
        notes.append("Training accuracy is much higher than validation accuracy — the model is over-fitting. "
                     "Try stronger regularisation, fewer features or a simpler model.")

    return {
        "model": model_key, "model_name": MODEL_BY_KEY[model_key]["name"], "short": MODEL_BY_KEY[model_key]["short"],
        "params": params, "scaling": scaling, "feature_selection": fs_cfg, "validation": validation,
        "metrics": metrics, "confusion": cm, "per_class": per_class, "roc": roc,
        "fold_scores": fold_val if validation.get("kind") not in ("loo", "holdout") else None,
        "fold_train_scores": fold_train if validation.get("kind") not in ("loo", "holdout") else None,
        "evaluated_idx": evaluated.tolist(), "pred": pred[evaluated].tolist(),
        "proba": None if proba is None else np.round(proba[evaluated], 4).tolist(),
        "tuning": grid, "notes": notes, "classes": class_names, "n_train": int(len(y)),
        "duration_s": round(time.time() - t0, 2),
    }


def fit_final(X, y, axis, run):
    pipe = build_pipeline(run["model"], run["params"], run["scaling"], run["feature_selection"], axis,
                          int(run["validation"].get("seed", 0)), probability=True)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        pipe.fit(X, y)
    return pipe


def decision_map(X, y, run, resolution=120):
    """Refit the run's classifier on the first two PCs and predict a grid (illustrative).

    PCA uses mean-centring so the plane matches the Explore step. Hyper-parameters that depend on
    the input dimensionality are adapted: an explicit SVM gamma becomes 'scale', PLS-DA uses <= 2 LVs.
    """
    sc = Scaler("mean").fit(X)
    pca = PCA(n_components=2).fit(sc.transform(X))
    Z = pca.transform(sc.transform(X))
    params = dict(run["params"])
    note = None
    if run["model"] == "svm" and params.get("gamma_mode") == "manual":
        params["gamma_mode"] = "scale"
        note = "The SVM kernel width (gamma) was set to 'scale' for the 2-D refit."
    clf = build_classifier(run["model"], params, int(run["validation"].get("seed", 0)), probability=False)
    if run["model"] == "plsda":
        clf.set_params(n_components=min(2, int(params.get("n_components", 2))))
    pipe = Pipeline([("scale", Scaler("autoscale")), ("clf", clf)])
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        pipe.fit(Z, y)
    pad = 0.08
    x0, x1 = Z[:, 0].min(), Z[:, 0].max()
    y0, y1 = Z[:, 1].min(), Z[:, 1].max()
    dx, dy = (x1 - x0) * pad or 1, (y1 - y0) * pad or 1
    gx = np.linspace(x0 - dx, x1 + dx, resolution)
    gy = np.linspace(y0 - dy, y1 + dy, resolution)
    GX, GY = np.meshgrid(gx, gy)
    G = np.column_stack([GX.ravel(), GY.ravel()])
    pred = pipe.predict(G).reshape(GY.shape)
    acc2d = float(accuracy_score(y, pipe.predict(Z)))
    return {"x": gx.tolist(), "y": gy.tolist(), "z": pred.tolist(), "points": Z.tolist(),
            "explained": pca.explained_variance_ratio_.tolist(), "train_accuracy_2d": acc2d, "note": note}
