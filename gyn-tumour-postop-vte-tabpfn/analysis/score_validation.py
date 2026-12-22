"""Temporal validation: the final TabPFN and HGB models on the internal test and validation sets."""
import argparse
import math
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_curve

import hgb_vte
import tabpfn_large_vte
import tumor_english as EN
from common import (ID, NATURE, OUTCOME, PROB, Bootstrap, check_refit, ci, diff_ci, difference, load_development,
                    load_validation, saved_run, write_book)
from tabpfn_vte import check_gpu
from threshold_hgb import metrics, risk_groups, threshold_table
from tumor_english import plt

TEST, VALIDATION = "Internal test", "Validation"
COLOR, GREY, GRID, AXIS = "#f47230", "#666666", "#e6e6e6", "#bbbbbb"
STYLE = {TEST: ((0, (4, 2)), "s", "white"), VALIDATION: ("-", "o", COLOR)}       # line, marker, marker fill
NATURES = ("Malignant", "Benign", "Borderline", "In situ", "Not stated")
MIN_VTE = 5                                            # fewest VTE cases for the AUC of a tumor type


# ---------------------------------------------------------------- tables
def compare(sets, P):
    """TabPFN against HGB on the same women, and each model's validation against its internal test."""
    rows = []

    def add(comparison, metric, first, second, r):
        rows.append({"Comparison": comparison, "Metric": metric, "First": round(first, 3), "Second": round(second, 3),
                     "Difference": round(r["d"], 3), "95% CI": diff_ci(r), "p": round(r["p"], 3)})

    boots = {s: Bootstrap(d.y, P["TabPFN"][s]) for s, d in sets.items()}
    for s in sets:
        for m, r in boots[s](P["HGB"][s]).items():
            add(f"TabPFN − HGB, {s.lower()}", m, boots[s].ref[m][0], r["v"], r)
    for name in P:
        test, val = (boots[s].scores(P[name][s]) for s in (TEST, VALIDATION))
        for m in test:
            n = min(len(test[m][1]), len(val[m][1]))
            add(f"{name}: validation − internal test", m, val[m][0], test[m][0],
                difference(val[m][0] - test[m][0], val[m][1][:n] - test[m][1][:n]))
    return pd.DataFrame(rows)


def wilson(k, n, z=1.96):
    p, d = k / n, 1 + z * z / n
    c, h = (p + z * z / (2 * n)) / d, z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return max(0.0, c - h), min(1.0, c + h)


def calibration(y, p):
    """Predicted and observed risk in fifths of predicted risk."""
    g, rows = risk_groups(p, 5), []
    for i in np.unique(g):
        k, n = int(y[g == i].sum()), int((g == i).sum())
        lo, hi = wilson(k, n)
        rows.append({"Fifth": i + 1, "Women": n, "VTE": k, "Mean predicted %": round(100 * p[g == i].mean(), 3),
                     "Observed %": round(100 * k / n, 3), "Low %": round(100 * lo, 3), "High %": round(100 * hi, 3)})
    return rows


def by_nature(d, p):
    """AUC in all women and by tumor type."""
    rows = []
    for group in ("All women", *NATURES):
        m = np.ones(len(d.y), bool) if group == "All women" else d.nature == group
        if not m.any():
            continue
        y, q = d.y[m], p[m]
        r = {"Group": group, "Women": len(y), "VTE": int(y.sum()), "Observed / expected": round(y.sum() / q.sum(), 2)}
        if min(y.sum(), len(y) - y.sum()) >= MIN_VTE:
            b = Bootstrap(y, q, pr_auc=False)(q)["AUC"]
            r.update({"AUC": round(b["v"], 3), "AUC 95% CI": ci(b), "_v": b["v"], "_lo": b["lo"], "_hi": b["hi"]})
        rows.append(r)
    return rows


# ---------------------------------------------------------------- figures
def style(ax, xlabel, ylabel):
    ax.spines[["top", "right"]].set_visible(False)
    ax.spines[["left", "bottom"]].set_color(AXIS)
    ax.tick_params(colors=GREY, labelsize=8.5)
    ax.set_xlabel(xlabel, color=GREY, fontsize=9)
    ax.set_ylabel(ylabel, color=GREY, fontsize=9)
    ax.grid(color=GRID, lw=0.8)
    ax.set_axisbelow(True)


def fig_roc(sets, P, DISC, path):
    fig, ax = plt.subplots(figsize=(6.2, 5.6))
    for s, d in sets.items():
        f, t, _ = roc_curve(d.y, P[s])
        r = DISC[(DISC["Model"] == "TabPFN") & (DISC["Set"] == s)].iloc[0]
        ax.plot(f, t, color=COLOR, ls=STYLE[s][0], lw=2.2 if s == VALIDATION else 1.6,
                label=f"{s}: AUC {r['AUC']:.3f} ({r['AUC 95% CI']})")
    ax.plot([0, 1], [0, 1], ls=":", color=AXIS, lw=1)
    ax.set(xlim=(0, 1), ylim=(0, 1.01))
    style(ax, "1 − specificity", "Sensitivity")
    ax.legend(loc="lower right", fontsize=7.5, frameon=False, labelcolor=EN.INK)
    fig.tight_layout()
    EN.title(fig, "ROC curves", "Internal test set (dashed) and validation set (solid)")
    EN.save(fig, path)


def fig_calibration(CAL, path):
    C = CAL[CAL["Model"] == "TabPFN"]
    top = 1.08 * C[["Mean predicted %", "High %"]].to_numpy().max()
    fig, ax = plt.subplots(figsize=(4.8, 4.6))
    ax.plot([0, top], [0, top], ls=":", color=AXIS, lw=1)
    for s, (line, marker, fill) in STYLE.items():
        c = C[C["Set"] == s]
        ax.vlines(c["Mean predicted %"], c["Low %"], c["High %"], color=COLOR, lw=1, alpha=0.6)
        ax.plot(c["Mean predicted %"], c["Observed %"], ls=line, lw=1.6, marker=marker, ms=8, color=COLOR, mfc=fill,
                mew=1.6, label=s)
    # square-root axes spread the low-risk fifths
    for scale in (ax.set_xscale, ax.set_yscale):
        scale("function", functions=(lambda v: np.sqrt(np.clip(v, 0, None)), np.square))
    ticks = [t for t in (0, 0.5, 1, 2, 4, 8, 16, 32, 64) if t <= top]
    ax.set(xlim=(0, top), ylim=(0, top), xticks=ticks, yticks=ticks)
    ax.set_xticklabels([f"{t:g}" for t in ticks])
    ax.set_yticklabels([f"{t:g}" for t in ticks])
    style(ax, "Mean predicted risk, % (square-root scale)", "Observed VTE, % (95% CI; square-root scale)")
    ax.legend(loc="upper left", fontsize=8, frameon=False, labelcolor=EN.INK)
    fig.tight_layout()
    EN.title(fig, "Calibration plot", "Fifths of predicted risk, internal test and validation sets")
    EN.save(fig, path)


def fig_natures(GROUPS, path):
    shown = ("All women", "Malignant", "Benign")
    G = GROUPS[GROUPS["Model"] == "TabPFN"].set_index(["Group", "Set"])
    fig, ax = plt.subplots(figsize=(7.4, 4.1))
    for i, g in enumerate(shown):
        for dy, s in ((-0.15, TEST), (0.15, VALIDATION)):
            r = G.loc[(g, s)]
            if pd.notna(r["_v"]):
                ax.plot([r["_lo"], r["_hi"]], [i + dy] * 2, color=COLOR, lw=2, solid_capstyle="round")
                ax.plot(r["_v"], i + dy, marker=STYLE[s][1], ms=8, color=COLOR, mfc=STYLE[s][2], mew=1.6, zorder=3)
    ax.axvline(0.5, color="#cccccc", lw=1, zorder=0)
    ax.set(xlim=(0.45, 1.0), ylim=(len(shown) - 0.5, -0.5))
    style(ax, "AUC (95% CI)", "")
    ax.spines["left"].set_visible(False)
    ax.grid(visible=False, axis="y")
    ax.tick_params(length=0)
    ax.set_yticks(range(len(shown)), [f"{g}\ninternal test {G.loc[(g, TEST), 'VTE']} VTE, validation "
                                      f"{G.loc[(g, VALIDATION), 'VTE']} VTE" for g in shown], color=EN.INK)
    handles = [plt.Line2D([], [], color=GREY, marker=STYLE[s][1], mfc=STYLE[s][2] if s == TEST else GREY, ms=8, lw=2,
                          label=s) for s in STYLE]
    fig.legend(handles=handles, loc="upper center", ncol=2, frameon=False, fontsize=9, bbox_to_anchor=(0.5, 1.03))
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    EN.title(fig, "AUC by tumor type", "Internal test and validation sets")
    EN.save(fig, path)


# ---------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--dev", required=True, help="development table")
    ap.add_argument("--val", required=True, help="validation table")
    ap.add_argument("--hgb", required=True, help="output folder of hgb_vte.py")
    ap.add_argument("--tabpfn", required=True, help="output folder of tabpfn_large_vte.py")
    ap.add_argument("--out", required=True, help="output folder")
    ap.add_argument("--device", default="auto", help="cuda, cpu or auto")
    ap.add_argument("--batch", type=int, default=20000, help="rows per prediction call")
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    dev = load_development(a.dev)
    val = load_validation(a.val, dev)
    sets = {TEST: dev.test, VALIDATION: val}
    check_gpu(a.device, len(dev.train.y))

    # refit both models on the training set and score both sets
    models = {"TabPFN": (tabpfn_large_vte.ChunkedTabPFN(a.device, batch=a.batch),
                         saved_run(Path(a.tabpfn) / tabpfn_large_vte.BOOK, dev)),
              "HGB": (hgb_vte.HGB(), saved_run(Path(a.hgb) / hgb_vte.BOOK, dev))}
    P = {}
    for name, (model, saved) in models.items():
        model.fit(dev.train.A, dev.train.y)
        P[name] = {s: model.predict_proba(d.A) for s, d in sets.items()}
        check_refit(name, P[name][TEST], saved, dev.test.y)

    disc, thr, cal, groups = [], [], [], []
    for name in P:
        p_oof = models[name][1]["Training_OOF"][PROB].to_numpy(float)
        for s, d in sets.items():
            key, p = {"Model": name, "Set": s}, P[name][s]
            disc.append({**key, **metrics(d.y, p)})
            thr.append(threshold_table(dev.train.y, p_oof, d.y, p).assign(**key))
            cal += [{**key, **r} for r in calibration(d.y, p)]
            groups += [{**key, **r} for r in by_nature(d, p)]
    DISC, CAL, GROUPS, COMP = pd.DataFrame(disc), pd.DataFrame(cal), pd.DataFrame(groups), compare(sets, P)
    THR = pd.concat(thr).set_index(["Model", "Set"]).reset_index()
    print(DISC.to_string(index=False), COMP.to_string(index=False), sep="\n", flush=True)

    write_book(out / "temporal_validation.xlsx", [
        ("Discrimination", DISC), ("Comparison", COMP), ("Thresholds", THR), ("Calibration", CAL),
        ("Tumor_types", GROUPS[[c for c in GROUPS if not c.startswith("_")]]),
        ("Validation_predictions", pd.DataFrame({ID: val.ids, OUTCOME: val.y, NATURE.strip("_"): val.nature,
                                                 **{f"{n} probability": P[n][VALIDATION].round(6) for n in P}}))])
    fig_roc(sets, P["TabPFN"], DISC, out / "v1_roc_internal_vs_validation.png")
    fig_calibration(CAL, out / "v2_calibration.png")
    fig_natures(GROUPS, out / "v3_auc_by_tumor_type.png")


if __name__ == "__main__":
    main()
