"""Decision thresholds, performance metrics and calibration (used for HGB and TabPFN)."""
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss

from common import Bootstrap, ci


# ---------------------------------------------------------------- thresholds
def curve(y, p, t=None):
    """Confusion counts and metrics at each threshold (positive when p >= t)."""
    t = np.unique(p) if t is None else np.atleast_1d(np.asarray(t, dtype=float))
    pos, neg = np.sort(p[y == 1]), np.sort(p[y == 0])
    tp = (len(pos) - np.searchsorted(pos, t, "left")).astype(float)
    fp = (len(neg) - np.searchsorted(neg, t, "left")).astype(float)
    fn, tn = len(pos) - tp, len(neg) - fp
    prec = np.where(tp + fp > 0, tp / np.maximum(1, tp + fp), np.nan)
    npv = np.where(tn + fn > 0, tn / np.maximum(1, tn + fn), np.nan)
    f1 = np.where(tp > 0, 2 * tp / np.maximum(1, 2 * tp + fp + fn), 0.0)
    mcc = (tp * tn - fp * fn) / np.sqrt(np.maximum(1.0, (tp + fp) * (tp + fn) * (tn + fp) * (tn + fn)))
    return pd.DataFrame({"t": t, "tp": tp, "fp": fp, "fn": fn, "tn": tn, "se": tp / max(1, len(pos)),
                         "sp": tn / max(1, len(neg)), "prec": prec, "npv": npv, "f1": f1, "mcc": mcc})


def best(c, score):
    """Highest threshold among the maxima of a score."""
    s = np.asarray(score)
    return float(c["t"].to_numpy()[np.flatnonzero(s == np.nanmax(s))[-1]])


RULES = {
    "Youden J": lambda c: best(c, c.se + c.sp),
    "Sensitivity ≥ 90%": lambda c: float(c.loc[c.se >= 0.90 - 1e-12, "t"].max()),
    "Sensitivity ≥ 80%": lambda c: float(c.loc[c.se >= 0.80 - 1e-12, "t"].max()),
    "Specificity ≥ 90%": lambda c: float(c.loc[c.sp >= 0.90 - 1e-12, "t"].min()),
    "Specificity ≥ 95%": lambda c: float(c.loc[c.sp >= 0.95 - 1e-12, "t"].min()),
    "Max F1": lambda c: best(c, c.f1),
    "Max MCC": lambda c: best(c, c.mcc),
}


def thresholds(y_oof, p_oof):
    """Threshold of every rule, chosen on the out-of-fold predictions."""
    c = curve(y_oof, p_oof)
    return {rule: pick(c) for rule, pick in RULES.items()}


def at(y, p, t):
    """Operating characteristics at one threshold."""
    r = curve(y, p, t).iloc[0]
    return {"Threshold": float(f"{t:.4g}"), "TP": int(r.tp), "FP": int(r.fp), "FN": int(r.fn), "TN": int(r.tn),
            "Sensitivity": round(r.se, 3), "Specificity": round(r.sp, 3), "PPV": round(r.prec, 3),
            "NPV": round(r.npv, 3), "F1": round(r.f1, 3), "MCC": round(r.mcc, 3),
            "Accuracy": round((r.tp + r.tn) / len(y), 3), "Flagged %": round(100 * (r.tp + r.fp) / len(y), 1)}


def threshold_table(y_oof, p_oof, y, p):
    """The training thresholds applied to another set."""
    return pd.DataFrame([{"Rule (training out-of-fold)": rule, **at(y, p, t)}
                         for rule, t in thresholds(y_oof, p_oof).items()])


# ---------------------------------------------------------------- calibration and metrics
def logit(p):
    p = np.clip(p, 1e-6, 1 - 1e-6)
    return np.log(p / (1 - p))


def platt(y_oof, p_oof):
    """Logistic recalibration fitted on the out-of-fold predictions."""
    lr = LogisticRegression(C=1e6, max_iter=1000).fit(logit(p_oof)[:, None], y_oof)
    return lambda p: lr.predict_proba(logit(p)[:, None])[:, 1]


def calibration_slope(y, p):
    return float(LogisticRegression(C=1e6, max_iter=1000).fit(logit(p)[:, None], y).coef_[0, 0])


def calibration_in_the_large(y, p):
    """Intercept with the slope fixed at 1 (0 = right on average)."""
    z, a = logit(p), 0.0
    for _ in range(100):
        s = 1 / (1 + np.exp(-(a + z)))
        step = (y - s).sum() / max((s * (1 - s)).sum(), 1e-12)
        a += step
        if abs(step) < 1e-10:
            break
    return a


def risk_groups(p, n):
    """Number (0, 1, ...) of the equal-sized group of predicted risk of each patient."""
    edges = np.unique(np.quantile(p, np.linspace(0, 1, n + 1)))
    return np.clip(np.searchsorted(edges, p, "right") - 1, 0, len(edges) - 2)


def metrics(y, p):
    """Discrimination with bootstrap 95% CIs, and calibration."""
    r = Bootstrap(y, p)(p)
    return {"Women": len(y), "VTE": int(y.sum()), "AUC": round(r["AUC"]["v"], 3), "AUC 95% CI": ci(r["AUC"]),
            "PR-AUC": round(r["PR-AUC"]["v"], 3), "PR-AUC 95% CI": ci(r["PR-AUC"]),
            "Brier": round(brier_score_loss(y, p), 5), "Mean predicted risk %": round(100 * p.mean(), 2),
            "Observed VTE %": round(100 * y.mean(), 2), "Observed / expected": round(y.sum() / p.sum(), 2),
            "Calibration-in-the-large": round(calibration_in_the_large(y, p), 2),
            "Calibration slope": round(calibration_slope(y, p), 2)}
