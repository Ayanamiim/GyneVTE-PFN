"""Backward elimination: the least important predictor is removed and TabPFN refitted, down to one predictor."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from matplotlib.legend_handler import HandlerTuple
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from sklearn.metrics import roc_auc_score

import tumor_english as EN
from common import (Bootstrap, Store, check_refit, ci, diff_ci, load_development, load_validation, saved_run,
                    write_book)
from tabpfn_large_vte import BOOK, ChunkedTabPFN
from tabpfn_vte import check_gpu, free_gpu
from tumor_english import plt

LAST = 20                                              # final steps shown one by one
STYLE = {"Internal test": ("#0072B2", "o"), "Validation": ("#D55E00", "s")}
GREY, GRID, SPAN, DASH, DOT = "#666666", "#E6E6E6", "#F2F2F2", (0, (4, 3)), (0, (1, 1.6))
RC = {"font.size": 8, "axes.titlesize": 9, "axes.labelsize": 8, "xtick.labelsize": 7.5, "ytick.labelsize": 7.5,
      "legend.fontsize": 7.5, "legend.frameon": False, "axes.spines.top": False, "axes.edgecolor": GREY,
      "axes.linewidth": .8, "xtick.color": GREY, "ytick.color": GREY, "xtick.labelcolor": EN.INK,
      "ytick.labelcolor": EN.INK, "axes.labelcolor": EN.INK, "text.color": EN.INK}


def ranking(saved, feats):
    """Predictors by weighted mean |SHAP|, the most important first (ties: permutation importance)."""
    V, drop = saved["SHAP_values"], saved["Importance"].set_index("Column")["Mean drop in PR-AUC"]
    shap = {c: np.average(V[c].abs(), weights=V["Weight"]) for c in feats}
    return sorted(feats, key=lambda c: (-shap[c], -drop[c], feats.index(c))), shap


def figure(R, sets, sizes, labels, fewest, last, path):
    """Left: AUC of every model. Right: the final steps with the predictor removed at each of them."""
    K, tail = sizes[0], [k for k in sizes[1:] if k <= LAST]
    full = {s: R[s][K]["v"] for s in sets}
    y = np.arange(len(tail))[::-1].astype(float)
    with plt.rc_context(RC):
        fig = plt.figure(figsize=(7.2, 4.9), layout="constrained")
        grid = fig.add_gridspec(1, 2, width_ratios=[1.12, 1])
        ax, bx = fig.add_subplot(grid[0]), fig.add_subplot(grid[1])
        ax.axvspan(max(tail) + .5, .5, color=SPAN, lw=0, zorder=0)
        limits, tail_limits = list(full.values()), list(full.values())
        for s, shift in zip(sets, (.18, -.18)):
            color, marker = STYLE[s]
            v, lo, hi = (np.array([R[s][k][q] for k in sizes]) for q in ("v", "lo", "hi"))
            ax.fill_between(sizes, lo, hi, color=color, alpha=.15, lw=0, zorder=1)
            ax.axhline(full[s], color=color, lw=.9, ls=DASH, zorder=2)
            ax.plot(sizes, v, color=color, lw=1.3, marker=None if len(sizes) > 30 else marker, ms=3.5, zorder=3)
            limits += [lo.min(), hi.max()]
            v, lo, hi = v[-len(tail):], lo[-len(tail):], hi[-len(tail):]
            bx.axvline(full[s], color=color, lw=.9, ls=DASH, zorder=1)
            bx.errorbar(v, y + shift, xerr=[v - lo, hi - v], fmt=marker, color=color, ms=3.2, lw=.9, capsize=1.6,
                        zorder=3)
            tail_limits += [lo.min(), hi.max()]
        if fewest < K:
            ax.axvline(fewest, color=EN.INK, lw=.9, ls=DOT, zorder=4)
        pad = max(1.0, K * .02)
        ax.set(xlim=(K + pad, 1 - pad), ylim=(max(0, min(limits) - .015), min(1, max(limits) + .015)),
               xticks=sorted({1, K} | set(range(10, K - 4, 10))), xlabel="Number of features retained",
               ylabel="AUC (95% CI)", title="All steps")
        ax.spines["right"].set_visible(False)
        ax.grid(color=GRID, lw=.6)
        bx.set(ylim=(-.6, len(tail) - .4), xlim=(max(0, min(tail_limits) - .015), min(1, max(tail_limits) + .015)),
               xlabel="AUC (95% CI)", ylabel="Feature removed at this step", title=f"Last {len(tail)} steps")
        bx.set_yticks(y, [labels[k] for k in tail], fontsize=7)
        bx.grid(axis="x", color=GRID, lw=.6)
        right = bx.twinx()
        right.set(ylim=bx.get_ylim(), ylabel="Features retained")
        right.set_yticks(y, [str(k) for k in tail], fontsize=7)
        for axis in (ax, bx):
            axis.set_axisbelow(True)

        handles, texts = [], []
        for s, d in sets.items():
            color, marker = STYLE[s]
            band, line = Patch(color=color, alpha=.15, lw=0), Line2D([], [], color=color, lw=1.3, marker=marker, ms=3.5)
            handles += [(band, line), Line2D([], [], color=color, lw=.9, ls=DASH)]
            texts += [f"{s} set ({len(d.y):,} women, {d.y.sum()} VTE): AUC (95% CI)",
                      f"{s} set, all {K} features: AUC {full[s]:.3f}"]
        if fewest < K:
            handles.append(Line2D([], [], color=EN.INK, lw=.9, ls=DOT))
            texts.append(f"Fewest features with no significant AUC loss (internal test): {fewest}")
        handles.append(Patch(color=SPAN, lw=0))
        texts.append("Steps shown on the right")
        by_row = [*range(0, len(handles), 2), *range(1, len(handles), 2)]
        fig.legend([handles[i] for i in by_row], [texts[i] for i in by_row], loc="outside lower center", ncol=2,
                   handler_map={tuple: HandlerTuple(ndivide=1)}, handlelength=2.4, columnspacing=1.8)
        EN.title(fig, "AUC as the least important features are removed",
                 "TabPFN: features ranked by mean |SHAP| on the internal test set and removed one at a time, the model "
                 "refitted at every step\nand scored on the internal test and validation sets; the last feature left "
                 f"is {last}", size=10, sub_size=8)
        EN.save(fig, path)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--dev", required=True, help="development table")
    ap.add_argument("--val", required=True, help="validation table")
    ap.add_argument("--tabpfn", required=True, help="output folder of tabpfn_large_vte.py")
    ap.add_argument("--out", required=True, help="output folder")
    ap.add_argument("--sizes", default=None, help="numbers of predictors to fit, e.g. 50,20,10,5 (default: all)")
    ap.add_argument("--resume", action="store_true", help="continue a stopped run")
    ap.add_argument("--device", default="auto", help="cuda, cpu or auto")
    ap.add_argument("--batch", type=int, default=20000, help="rows per prediction call")
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    dev = load_development(a.dev)
    val = load_validation(a.val, dev)
    sets, n_test = {"Internal test": dev.test, "Validation": val}, len(dev.test.y)
    saved = saved_run(Path(a.tabpfn) / BOOK, dev)
    order, shap = ranking(saved, dev.feats)
    K = len(order)
    sizes = range(1, K + 1) if a.sizes is None else [int(k) for k in a.sizes.split(",")]
    sizes = sorted({K, 1, *(k for k in sizes if 1 <= k <= K)}, reverse=True)

    # one refit per number of predictors
    store = Store(out / "feature_reduction_predictions.npz", [order, dev.test.ids, val.ids], a.resume)
    todo = [k for k in sizes if str(k) not in store]
    if todo:
        check_gpu(a.device, len(dev.train.y))
    for n, k in enumerate(todo, start=1):
        cols = sorted(dev.feats.index(c) for c in order[:k])
        free_gpu()
        model = ChunkedTabPFN(a.device, batch=a.batch).fit(dev.train.A[:, cols], dev.train.y)
        p = [model.predict_proba(d.A[:, cols]) for d in sets.values()]
        store.keep(str(k), np.concatenate(p))
        if k == K:
            check_refit("TabPFN", p[0], saved, dev.test.y)
        print(f"  [{n}/{len(todo)}] {k} predictors: AUC internal test {roc_auc_score(dev.test.y, p[0]):.3f}, "
              f"validation {roc_auc_score(val.y, p[1]):.3f}", flush=True)

    # AUC of every model and its drop from the full model
    P = {k: dict(zip(sets, np.split(store[str(k)], [n_test]))) for k in sizes}
    boots = {s: Bootstrap(d.y, P[K][s]) for s, d in sets.items()}
    R, labels, rows = {s: {} for s in sets}, {}, []
    for previous, k in zip([K] + sizes, sizes):
        removed = order[k:previous][::-1]
        labels[k] = f"− {EN.english(removed[0], short=True)}" if len(removed) == 1 else f"− {len(removed)} features"
        row = {"Features retained": k, "Removed at this step": " + ".join(EN.english(c) for c in removed)}
        for s in sets:
            result = boots[s](P[k][s])
            R[s][k] = result["AUC"]
            for m, r in result.items():
                row.update({f"{s} {m}": round(r["v"], 3), f"{s} {m} 95% CI": ci(r)})
                if k < K:
                    row.update({f"{s} {m} drop": round(r["d"], 3), f"{s} {m} drop 95% CI": diff_ci(r),
                                f"{s} p ({m} drop)": round(r["p"], 3)})
        rows.append(row)
    STEPS = pd.DataFrame(rows)
    fewest = K
    for k in sizes:
        if R["Internal test"][k]["dlo"] > 0:
            break
        fewest = k
    shown = ["Features retained", "Internal test AUC", "Validation AUC", "Validation AUC 95% CI"]
    print(STEPS[shown].to_string(index=False))
    print(f"fewest predictors with no significant AUC loss on the internal test set: {fewest}")

    j = [dev.feats.index(c) for c in order]
    write_book(out / "feature_reduction_results.xlsx", [("Steps", STEPS), ("Ranking", pd.DataFrame({
        "Rank": range(1, K + 1), "Feature": [EN.english(c) for c in order], "Column": order,
        "mean |SHAP|": [round(shap[c], 6) for c in order],
        "Missing %, development": (100 * np.isnan(dev.A[:, j]).mean(axis=0)).round(1),
        "Missing %, validation": (100 * np.isnan(val.A[:, j]).mean(axis=0)).round(1)}))])
    figure(R, sets, sizes, labels, fewest, EN.english(order[0]), out / "fr1_auc_by_feature_count.png")


if __name__ == "__main__":
    main()
