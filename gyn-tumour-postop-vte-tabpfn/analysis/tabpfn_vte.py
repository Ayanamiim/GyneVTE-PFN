"""TabPFN v2 wrapper, SHAP values and the figures of the main model."""
import gc
import os
import sys
import time

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, brier_score_loss, precision_recall_curve, roc_auc_score, roc_curve

import tumor_english as EN
from threshold_hgb import curve, logit, risk_groups
from tumor_english import plt

os.environ.setdefault("TABPFN_DISABLE_TELEMETRY", "1")
COLOR = "#7A4FD5"
SHOWN_RULES = {"Youden J": "youden_j", "Max F1": "max_f1", "Max MCC": "max_mcc",
               "Specificity ≥ 90%": "specificity_90"}


# ---------------------------------------------------------------- model
def check_gpu(device, n_train):
    """TabPFN refuses the CPU for more than 1,000 training patients."""
    import torch
    cuda = torch.cuda.is_available()
    print(f"[device] requested {device}, CUDA available: {cuda}", flush=True)
    if (not cuda or device == "cpu") and n_train > 1000 and os.getenv("TABPFN_ALLOW_CPU_LARGE_DATASET") != "1":
        raise SystemExit("no GPU in use: run this script on a GPU (--device cuda)")


def classifier(**kw):
    """TabPFN classifier with the v2 weights, also in newer tabpfn versions."""
    from tabpfn import TabPFNClassifier
    try:
        from tabpfn.constants import ModelVersion
        make, v2 = TabPFNClassifier.create_default_for_version, ModelVersion.V2
    except (ImportError, AttributeError):
        return TabPFNClassifier(**kw)
    return make(v2, **kw)


class TabPFN:
    """One TabPFN; predict_proba returns the probability of VTE."""

    def __init__(self, device, seed, fingerprint=True):
        self.settings = {} if fingerprint else {"inference_config": {"FINGERPRINT_FEATURE": False}}
        self.device, self.seed = device, seed

    def fit(self, X, y):
        self.model = classifier(device=self.device, random_state=self.seed, **self.settings).fit(X, y)
        return self

    def predict_proba(self, X):
        return self.model.predict_proba(X)[:, list(self.model.classes_).index(1)]


def free_gpu():
    """Release the memory of a model that is no longer used."""
    gc.collect()
    torch = sys.modules.get("torch")
    if torch is not None and torch.cuda.is_available():
        torch.cuda.empty_cache()


def fold_table(y, p, folds):
    return pd.DataFrame([{"Fold": i + 1, "Women": len(va), "VTE": int(y[va].sum()), "AUC": roc_auc_score(y[va], p[va]),
                          "PR-AUC": average_precision_score(y[va], p[va])} for i, (_, va) in enumerate(folds)])


def shap_values(model, Xe, Xbg, pairs, rng):
    """Permutation-sampling Shapley values on the log-odds scale (each feature order with its reverse)."""
    n, d = Xe.shape
    phi, base, f_x = np.zeros((n, d)), np.zeros(n), None
    t0 = time.time()
    for p in range(pairs):
        order = rng.permutation(d)
        for o in (order, order[::-1]):
            # row j + 1 of a path: the first j + 1 features have the patient's own values
            Z = np.repeat(Xbg[rng.integers(0, len(Xbg), n)][:, None, :], d + 1, axis=1)
            for j in range(d):
                Z[:, j + 1:, o[j]] = Xe[:, o[j]][:, None]
            f = logit(model.predict_proba(Z.reshape(-1, d))).reshape(n, d + 1)
            phi[:, o] += np.diff(f, axis=1)
            base += f[:, 0]
            f_x = f[:, -1]
        print(f"  [shap] {2 * (p + 1)}/{2 * pairs} feature orders ({time.time() - t0:.0f}s)", flush=True)
    return phi / (2 * pairs), base / (2 * pairs), f_x


# ---------------------------------------------------------------- figures
def n_women(y):
    return f"{len(y):,} women, {int(np.sum(y))} VTE"


def roc_axes(ax):
    ax.plot([0, 1], [0, 1], ":", color="grey")
    ax.set(xlabel="1 − specificity", ylabel="Sensitivity", xlim=(0, 1), ylim=(0, 1.005))
    ax.set_aspect("equal")
    ax.legend(fontsize=8, loc="lower right")
    ax.grid(alpha=.25)


def fig_roc(y, p, ci, out):
    fig, ax = plt.subplots(figsize=(5.6, 5.4))
    f, t, _ = roc_curve(y, p)
    ax.plot(f, t, color=COLOR, lw=2.2, zorder=3, label=f"TabPFN\nAUC {roc_auc_score(y, p):.3f} (95% CI {ci})")
    roc_axes(ax)
    EN.title(fig, "ROC curve", f"Internal test set: {n_women(y)}")
    EN.save(fig, out / "c01_roc_test.png")


def fig_pr(y, p, ci, out):
    fig, ax = plt.subplots(figsize=(5.6, 5.4))
    prec, rec, _ = precision_recall_curve(y, p)
    ax.plot(rec, prec, color=COLOR, lw=2.2, zorder=3,
            label=f"TabPFN\nPR-AUC {average_precision_score(y, p):.3f} (95% CI {ci})")
    ax.axhline(y.mean(), ls=":", color="grey", label=f"VTE share {y.mean():.1%} (no model)")
    ax.set(xlabel="Recall (sensitivity)", ylabel="Precision (PPV)", xlim=(0, 1), ylim=(0, 1.005))
    ax.legend(fontsize=8, loc="upper right")
    ax.grid(alpha=.25)
    EN.title(fig, "Precision–recall curve", f"Internal test set: {n_women(y)}")
    EN.save(fig, out / "c02_pr_test.png")


def fig_calibration(y, p, p_cal, out):
    fig, ax = plt.subplots(figsize=(4.8, 4.5))
    top = 0
    for q, label, style in [(p, "TabPFN", "o-"), (p_cal, "Platt-recalibrated", "s--")]:
        g = risk_groups(q, 10)
        pred, obs = (np.array([v[g == i].mean() for i in np.unique(g)]) for v in (q, y))
        ax.plot(pred, obs, style, ms=4, label=f"{label} (Brier {brier_score_loss(y, q):.4f})")
        top = max(top, pred.max(), obs.max())
    top *= 1.15
    ax.plot([0, top], [0, top], ":", color="grey")
    ax.set(xlim=(0, top), ylim=(0, top), xlabel="Mean predicted probability", ylabel="Observed VTE share (10 groups)")
    ax.legend(fontsize=8, loc="upper left")
    ax.grid(alpha=.25)
    EN.title(fig, "Calibration plot", "Internal test set")
    EN.save(fig, out / "c03_calibration_test.png")


def fig_tradeoff(y, p, thr, out):
    fig, ax = plt.subplots(figsize=(7.5, 4.5))
    lo, hi = max(float(np.quantile(p, 0.001)), 1e-6), float(p.max())
    c = curve(y, p, np.geomspace(lo, hi, 400))
    for col, label, style in [("se", "Sensitivity", "-"), ("sp", "Specificity", "-"), ("prec", "Precision (PPV)", "--"),
                              ("f1", "F1", ":"), ("mcc", "MCC", "-.")]:
        ax.plot(c["t"], c[col], style, lw=1.8, label=label)
    lines = {}
    for rule, t in thr.items():
        if rule in SHOWN_RULES:
            lines.setdefault(float(f"{t:.3g}"), []).append(rule)
    for t, rules in lines.items():
        if lo <= t <= hi:
            ax.axvline(t, color="grey", lw=.8, ls="--")
            ax.text(t, 1.01, " = ".join(rules), rotation=90, fontsize=7, ha="right", va="bottom", color="grey")
    ax.set(xlabel="Threshold (predicted probability, log scale)", ylabel="Test-set value", ylim=(0, 1), xscale="log")
    ax.grid(alpha=.25)
    ax.legend(fontsize=8, loc="center right")
    EN.title(fig, "Threshold trade-off", "Internal test set; grey lines: the thresholds of the rules, chosen on the "
                                         "training out-of-fold predictions")
    EN.save(fig, out / "c04_threshold_tradeoff_test.png")


def fig_confusion(y, p, thr, out):
    for rule, slug in SHOWN_RULES.items():
        r = curve(y, p, thr[rule]).iloc[0]
        M = np.array([[r.tn, r.fp], [r.fn, r.tp]])
        fig, ax = plt.subplots(figsize=(4.4, 4.1))
        ax.imshow(M / M.sum(axis=1, keepdims=True), cmap="Blues", vmin=0, vmax=1)
        for (i, j), v in np.ndenumerate(M):
            share = v / M[i].sum()
            ax.text(j, i, f"{int(v)}\n({share:.0%})", ha="center", va="center", fontsize=11,
                    color="white" if share > .55 else "black")
        ax.set_xticks([0, 1])
        ax.set_xticklabels(["Predicted low risk", "Predicted high risk"], fontsize=9)
        ax.set_yticks([0, 1])
        ax.set_yticklabels(["non-VTE", "VTE"], fontsize=9)
        EN.title(fig, f"Confusion matrix: {rule}",
                 f"Internal test set, threshold {thr[rule]:.3g}\nsensitivity {r.se:.1%} · specificity {r.sp:.1%} · "
                 f"PPV {r.prec:.1%} · F1 {r.f1:.3f} · MCC {r.mcc:.3f}")
        EN.save(fig, out / f"c05_confusion_test_{slug}.png")


def fig_roc_folds(y, p, folds, FT, out):
    best = int(FT["AUC"].idxmax())
    spread = f"AUC {FT['AUC'].mean():.3f} ± {FT['AUC'].std():.3f}"
    fig, ax = plt.subplots(figsize=(5.6, 5.4))
    for i, (_, va) in enumerate(folds):
        f, t, _ = roc_curve(y[va], p[va])
        look = dict(color=COLOR, lw=2.2, zorder=3) if i == best else dict(color="#9AA3B1", lw=1.1, zorder=2)
        ax.plot(f, t, label=f"Fold {i + 1}: AUC {FT.loc[i, 'AUC']:.3f}" + (" (highest)" if i == best else ""), **look)
    f, t, _ = roc_curve(y, p)
    ax.plot(f, t, color="black", lw=1.5, ls="--", zorder=4, label=f"All folds pooled: AUC {roc_auc_score(y, p):.3f}")
    roc_axes(ax)
    EN.title(fig, "ROC curves of the cross-validation folds",
             f"Training set, {len(folds)}-fold cross-validation: {spread} (mean ± SD of the folds)")
    EN.save(fig, out / "c06_roc_training_folds.png")

    va = folds[best][1]
    f, t, _ = roc_curve(y[va], p[va])
    fig, ax = plt.subplots(figsize=(5.6, 5.4))
    ax.plot(f, t, color=COLOR, lw=2.2, label=f"TabPFN, fold {best + 1}\nAUC {FT.loc[best, 'AUC']:.3f} "
                                             f"({len(va)} women, {int(y[va].sum())} VTE)")
    roc_axes(ax)
    EN.title(fig, "ROC curve of the training fold with the highest AUC",
             f"Fold {best + 1} of {len(folds)}; all folds: {spread} (mean ± SD), range {FT['AUC'].min():.3f}–"
             f"{FT['AUC'].max():.3f}")
    EN.save(fig, out / "c07_roc_training_best_fold.png")


def fig_bars(T, value, error, xlabel, heading, path, top=20):
    """Horizontal bars of the leading predictors."""
    d = T.head(top).iloc[::-1]
    fig, ax = plt.subplots(figsize=(7, .34 * len(d) + 1.4))
    ax.barh(range(len(d)), d[value], xerr=d[error] if error else None, color=COLOR)
    ax.set_yticks(range(len(d)))
    ax.set_yticklabels([EN.english(c) for c in d["Column"]], fontsize=8.5)
    if error:
        ax.axvline(0, color="grey", lw=.8)
    ax.set(xlabel=xlabel)
    EN.title(fig, f"{heading} of the top {len(d)} features", "Internal test set")
    EN.save(fig, path)


def fig_shap_beeswarm(phi, A, S, out, top=15):
    """One dot per patient; colour = rank of the predictor value, grey = missing."""
    d = S.head(top).iloc[::-1]
    fig, ax = plt.subplots(figsize=(8, .42 * len(d) + 1.6))
    rng, cmap = np.random.default_rng(0), plt.get_cmap("coolwarm")
    for row, j in enumerate(d["_j"]):
        v, s = A[:, j], phi[:, j]
        ok, rank = np.isfinite(v), pd.Series(v).rank(pct=True).to_numpy()
        yy = row + rng.uniform(-0.28, 0.28, len(s))
        ax.scatter(s[~ok], yy[~ok], s=7, color="#B8BEC8", alpha=.6, lw=0)
        ax.scatter(s[ok], yy[ok], s=7, c=rank[ok], cmap=cmap, vmin=0, vmax=1, alpha=.8, lw=0)
    ax.axvline(0, color="grey", lw=.8)
    ax.set_yticks(range(len(d)))
    ax.set_yticklabels([EN.english(c) for c in d["Column"]], fontsize=8.5)
    ax.set(xlabel="SHAP value (change in log-odds of VTE)")
    cb = fig.colorbar(plt.cm.ScalarMappable(cmap=cmap, norm=plt.Normalize(0, 1)), ax=ax, pad=.01, fraction=.03)
    cb.set_ticks([0, 1])
    cb.set_ticklabels(["low", "high"])
    cb.set_label("Feature value (rank; grey = missing)", fontsize=8)
    EN.title(fig, f"SHAP summary plot of the top {len(d)} features", "Internal test set")
    EN.save(fig, out / "c10_shap_beeswarm.png")


def fig_shap_dependence(phi, A, S, y, out, top=6):
    """Predictor value against its SHAP value, one figure per leading predictor."""
    for rank, (j, col) in enumerate(zip(S["_j"].head(top), S["Column"].head(top)), start=1):
        v, s = A[:, j], phi[:, j]
        ok = np.isfinite(v)
        few = len(np.unique(v[ok])) <= 6
        x = v + (np.random.default_rng(0).uniform(-.08, .08, len(v)) if few else 0)
        fig, ax = plt.subplots(figsize=(5.8, 4.4))
        for g, label, color, size, alpha in [(0, "non-VTE", "#9AA3B1", 9, .55), (1, "VTE", "#C0392B", 15, .9)]:
            m = ok & (y == g)
            ax.scatter(x[m], s[m], s=size, color=color, alpha=alpha, lw=0, label=label)
        if not few and ok.sum() >= 50:
            d = pd.DataFrame({"v": v[ok], "s": s[ok]})
            med = d.groupby(pd.qcut(d["v"], 10, duplicates="drop"), observed=True).median()
            ax.plot(med["v"], med["s"], "-o", color="black", lw=1.3, ms=3, label="median (10 groups)")
            lo, hi = np.percentile(v[ok], [0.5, 99.5])
            ax.set_xlim(lo - .03 * (hi - lo), hi + .03 * (hi - lo))
        note = "" if ok.all() else (f"; {int((~ok).sum())} women without a value: mean SHAP {s[~ok].mean():+.2f}"
                                    .replace("-", "−"))
        ax.axhline(0, color="grey", lw=.8)
        ax.set(xlabel=EN.english_unit(col), ylabel="SHAP value (change in log-odds of VTE)")
        ax.legend(fontsize=8)
        ax.grid(alpha=.25)
        EN.title(fig, f"SHAP dependence plot of {EN.english(col)}", f"Rank {rank} by mean |SHAP|{note}")
        EN.save(fig, out / f"c11_shap_dependence_{rank:02d}.png")
