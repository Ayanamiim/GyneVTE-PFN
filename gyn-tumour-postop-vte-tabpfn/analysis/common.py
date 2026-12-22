"""Shared settings, data loading, predictor screening, bootstrap and output."""
import hashlib
import os
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
from scipy.stats import rankdata
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.model_selection import StratifiedKFold, train_test_split

ID, OUTCOME, NATURE, SET = "patient_id", "VTE", "_tumor_nature", "_set"
PROB = "Probability"
SEED, TEST_SIZE, N_FOLDS, N_BOOT = 20261016, 0.2, 5, 1000
MAX_MISSING, MAX_GAP, MAX_CORR = 0.25, 0.15, 0.90

# blood-count indices: numerators, denominator
INDICES = {
    "NLR": (["Neutrophil count"], "Lymphocyte count"),
    "PLR": (["Platelet count"], "Lymphocyte count"),
    "LMR": (["Lymphocyte count"], "Monocyte count"),
    "SII": (["Platelet count", "Neutrophil count"], "Lymphocyte count"),
    "SIRI": (["Neutrophil count", "Monocyte count"], "Lymphocyte count"),
    "AISI": (["Neutrophil count", "Monocyte count", "Platelet count"], "Lymphocyte count"),
}

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")


# ---------------------------------------------------------------- data
def add_indices(X):
    """Add the blood-count indices that the table does not hold yet."""
    for name, (numerators, denominator) in INDICES.items():
        cols, den = [f"lab:{c}" for c in numerators], f"lab:{denominator}"
        if f"derived:{name}" not in X.columns and set(cols + [den]) <= set(X.columns):
            ratio = X[cols].prod(axis=1, skipna=False) / X[den].where(X[den] > 0)
            X[f"derived:{name}"] = ratio.round(4)
    return X


def read_table(path):
    """Candidate predictors, outcome and tumor nature; columns with a leading underscore are not predictors."""
    T = pd.read_csv(path, dtype={ID: str}, encoding="utf-8-sig").set_index(ID)
    y, nature = T.pop(OUTCOME).to_numpy(int), T[NATURE].to_numpy(str)
    X = T[[c for c in T.columns if not c.startswith("_")]].apply(pd.to_numeric, errors="coerce")
    return add_indices(X), y, nature


def screen(X, y):
    """Drop predictors by missingness, availability gap, variation and collinearity."""
    keep = []
    for c in X.columns:
        values = X[c].dropna()
        missing = round(100 * X[c].isna().mean(), 1)
        have = [round(100 * X[c][y == g].notna().mean(), 1) for g in (1, 0)]
        gap = 0 if c.startswith("clinical:") else abs(round(have[0] - have[1], 1))
        if missing > 100 * MAX_MISSING or gap > 100 * MAX_GAP or values.nunique() < 2:
            continue
        if values.nunique() == 2 and values.value_counts().min() < 5:
            continue
        keep.append(c)
    # of two collinear predictors the better covered one stays; the blood-count indices always stay
    coverage = X[keep].notna().mean()
    kept = [c for c in keep if c.startswith("derived:")]
    rest = sorted((c for c in keep if c not in kept), key=lambda c: (-coverage[c], keep.index(c)))
    rho = X[kept + rest].rank().corr(min_periods=50).abs()
    for c in rest:
        if not any(rho.loc[c, k] > MAX_CORR for k in kept):
            kept.append(c)
    return [c for c in X.columns if c in kept]


def split(y):
    """Row numbers of the training and the internal test set."""
    return train_test_split(np.arange(len(y)), test_size=TEST_SIZE, stratify=y, random_state=SEED)


def patients(X, y, nature, feats, rows=slice(None)):
    """Predictor matrix (A), outcome, tumor nature and ids of the chosen rows."""
    return SimpleNamespace(A=X[feats].to_numpy(float)[rows], y=y[rows], nature=nature[rows], ids=X.index[rows].tolist())


def load_development(path):
    """Development table with its screened predictors (feats), training set and internal test set."""
    X, y, nature = read_table(path)
    feats, (tr, te) = screen(X, y), split(y)
    dev = patients(X, y, nature, feats)
    dev.feats, dev.train, dev.test = feats, patients(X, y, nature, feats, tr), patients(X, y, nature, feats, te)
    print(f"[data] {Path(path).name}: {len(y):,} women ({y.sum()} VTE); {len(feats)} of {X.shape[1]} candidates kept; "
          f"training {len(tr):,} ({y[tr].sum()} VTE), internal test {len(te):,} ({y[te].sum()} VTE)", flush=True)
    return dev


def load_validation(path, dev):
    """Validation table with the predictors of the development model (no screening of its own)."""
    X, y, nature = read_table(path)
    missing = [c for c in dev.feats if c not in X.columns]
    if missing:
        raise SystemExit(f"{path}: missing columns {missing[:5]}")
    if set(X.index) & set(dev.ids):
        raise SystemExit("some patients are in both tables")
    print(f"[data] {Path(path).name}: {len(y):,} women ({y.sum()} VTE)", flush=True)
    return patients(X, y, nature, dev.feats)


# ---------------------------------------------------------------- models
def cv_folds(y):
    """Stratified cross-validation folds."""
    return list(StratifiedKFold(N_FOLDS, shuffle=True, random_state=SEED).split(np.zeros(len(y)), y))


def oof_predictions(make, X, y, folds):
    """Out-of-fold predictions of make(seed) over the folds."""
    p = np.zeros(len(y))
    for f, (tr, va) in enumerate(folds):
        t0 = time.time()
        p[va] = make(SEED + 17 * f).fit(X[tr], y[tr]).predict_proba(X[va])
        auc, seconds = roc_auc_score(y[va], p[va]), time.time() - t0
        print(f"  [fold {f + 1}/{len(folds)}] AUC {auc:.3f} ({seconds:.0f}s)", flush=True)
    return p


def saved_run(path, dev):
    """Workbook of a finished model run on the same development table."""
    book = pd.read_excel(path, sheet_name=None, dtype={ID: str})
    if (book["Features"]["Column"].tolist() != dev.feats or book["Test_predictions"][ID].tolist() != dev.test.ids
            or book["Training_OOF"][ID].tolist() != dev.train.ids):
        raise SystemExit(f"{path}: this run used another development table")
    return book


def check_refit(name, p, saved, y):
    """The refitted model must reproduce the saved internal-test predictions."""
    p_saved = saved["Test_predictions"][PROB].to_numpy(float)
    gap, auc, auc_saved = np.abs(p - p_saved).max(), roc_auc_score(y, p), roc_auc_score(y, p_saved)
    print(f"[check] {name}: largest difference {gap:.1e}; AUC {auc:.4f}, saved {auc_saved:.4f}", flush=True)
    if gap > 0.05 or abs(auc - auc_saved) > 0.0015:
        raise SystemExit(f"{name}: the refitted model is not the saved one")


class Store(dict):
    """Predictions by model name, saved after every fit, so that a stopped run can go on with --resume."""

    def __init__(self, path, settings, resume):
        super().__init__()
        self.path, self.run = Path(path), hashlib.md5(repr(settings).encode("utf-8")).hexdigest()
        if resume and self.path.exists():
            with np.load(self.path) as z:
                if str(z["run"]) != self.run:
                    raise SystemExit(f"{self.path}: made with other data or settings")
                self.update({k: z[k] for k in z.files if k != "run"})
            print(f"[resume] {len(self)} saved predictions in {self.path.name}", flush=True)

    def keep(self, name, p):
        self[name] = p
        part = self.path.with_name(self.path.stem + ".tmp.npz")
        np.savez_compressed(part, run=self.run, **self)
        os.replace(part, self.path)


# ---------------------------------------------------------------- bootstrap
class Bootstrap:
    """AUC and PR-AUC on fixed bootstrap samples, with the paired difference from a reference model."""

    def __init__(self, y, p_ref, seed=SEED, pr_auc=True):
        rng = np.random.default_rng(seed)
        draws = (rng.integers(0, len(y), len(y)) for _ in range(N_BOOT))
        self.samples = np.array([b for b in draws if 0 < y[b].sum() < len(b)])
        self.y, self.pr_auc, self.Y = y, pr_auc, y[self.samples].astype(float)
        self.ref = self.scores(p_ref)

    def scores(self, p):
        """Estimate and bootstrap values of each metric (AUC by its rank formula)."""
        n1 = self.Y.sum(axis=1)
        n0 = self.Y.shape[1] - n1
        ranks = rankdata(p[self.samples], axis=1)
        out = {"AUC": (roc_auc_score(self.y, p), ((ranks * self.Y).sum(axis=1) - n1 * (n1 + 1) / 2) / (n1 * n0))}
        if self.pr_auc:
            out["PR-AUC"] = (average_precision_score(self.y, p),
                             np.array([average_precision_score(self.y[b], p[b]) for b in self.samples]))
        return out

    def __call__(self, p):
        """v, lo, hi: estimate and 95% CI; d, dlo, dhi, p: reference minus this model."""
        return {m: {"v": v, **interval(boot), **difference(self.ref[m][0] - v, self.ref[m][1] - boot)}
                for m, (v, boot) in self.scores(p).items()}


def interval(boot):
    lo, hi = np.percentile(boot, [2.5, 97.5])
    return {"lo": lo, "hi": hi}


def difference(d, boot):
    lo, hi = np.percentile(boot, [2.5, 97.5])
    return {"d": d, "dlo": lo, "dhi": hi, "p": min(1.0, 2 * min((boot <= 0).mean(), (boot >= 0).mean()))}


def ci(r):
    return f"{r['lo']:.3f}–{r['hi']:.3f}"


def diff_ci(r):
    return f"{r['dlo']:+.3f} to {r['dhi']:+.3f}"


# ---------------------------------------------------------------- output
def write_book(path, sheets):
    """Write (name, table) pairs; a workbook that is open in Excel is not overwritten."""
    path, n = Path(path), 2
    target = path
    while (target.parent / f"~${target.name}").exists():
        target, n = path.with_name(f"{path.stem}_v{n}{path.suffix}"), n + 1
    with pd.ExcelWriter(target, engine="xlsxwriter") as xw:
        for name, table in sheets:
            table.to_excel(xw, sheet_name=name, index=False)
            xw.sheets[name].set_column(0, max(table.shape[1] - 1, 0), 18)
            xw.sheets[name].freeze_panes(1, 0)
    print(f"[save] {target}", flush=True)
