"""Masking of the five leading predictors: set to missing at prediction, or removed and the model refitted."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from matplotlib.lines import Line2D
from matplotlib.ticker import FormatStrFormatter, FuncFormatter, MaxNLocator

import tumor_english as EN
from common import (Bootstrap, Store, check_refit, ci, diff_ci, load_development, load_validation, saved_run,
                    write_book)
from tabpfn_large_vte import BOOK, ChunkedTabPFN
from tabpfn_vte import check_gpu, free_gpu
from tumor_english import plt

TOP = 5
MIN_VTE = 10                                           # fewest VTE cases for the AUC of a tumor type
TOGETHER = [tuple(range(1, k + 1)) for k in range(1, TOP + 1)]                 # ranks 1, 1-2, ..., 1-5
ALONE = [(r,) for r in range(1, TOP + 1)]
MASKED, REFIT = "Masked at prediction", "Removed and retrained"
STYLE = {MASKED: ("#D55E00", "o"), REFIT: ("#0072B2", "s")}
GREY, GRID, DASH = "#A3A3A3", "#E6E6E6", (0, (4, 3))
RC = {"font.size": 8, "axes.titlesize": 8, "axes.labelsize": 8, "xtick.labelsize": 7, "ytick.labelsize": 7,
      "legend.fontsize": 7.5, "legend.frameon": False}


def key(strategy, ranks):
    return f"{'masked' if strategy == MASKED else 'removed'}_{'-'.join(map(str, ranks))}"


def tumor_groups(d, p_full):
    """Rows and bootstrap of all women and of each tumor nature (no bootstrap with too few VTE cases)."""
    groups = {"All women": (np.arange(len(d.y)), Bootstrap(d.y, p_full))}
    names, sizes = np.unique(d.nature, return_counts=True)
    for name in names[np.argsort(-sizes, kind="stable")]:
        rows = np.flatnonzero(d.nature == name)
        enough = MIN_VTE <= d.y[rows].sum() < len(rows)
        label = f"{name} tumors" if name in ("Malignant", "Benign", "Borderline") else name
        groups[label] = (rows, Bootstrap(d.y[rows], p_full[rows], pr_auc=False) if enough else None)
    return groups


# ---------------------------------------------------------------- figures
def panels(sets, groups, height, draw, legend, heading, sub, path):
    """One row of panels per set and one column per group with enough VTE cases."""
    cols = list(dict.fromkeys(g for s in groups for g, (_, b) in groups[s].items() if b))
    found = {s: {g: groups[s].get(g, ([], None)) for g in cols} for s in sets}
    cols = [g for g in cols if any(found[s][g][1] for s in sets)]
    with plt.rc_context(RC):
        fig, axes = plt.subplots(len(sets), len(cols), figsize=(7.2, height * len(sets) + 1.0), squeeze=False,
                                 layout="constrained")
        for i, s in enumerate(sets):
            for j, g in enumerate(cols):
                ax, (rows, boot) = axes[i, j], found[s][g]
                n = f"{len(rows):,} women, {int(sets[s].y[rows].sum())} VTE"
                if boot is None:
                    ax.axis("off")
                    ax.text(.5, .5, f"{g}\n{n}:\ntoo few VTE for an AUC\n(at least {MIN_VTE} needed)", ha="center",
                            va="center", fontsize=7.5, color="#666666", transform=ax.transAxes)
                    continue
                lowest = not any(found[t][g][1] for t in list(sets)[i + 1:])
                draw(ax, s, g, first=j == 0, lowest=lowest)
                ax.set_title(f"{g}\n{n}")
                ax.set_axisbelow(True)
                ax.spines[["top", "right"]].set_visible(False)
        handles = [Line2D([], [], color=c, marker=m, ms=3.4, lw=1.1) for c, m in STYLE.values()]
        fig.legend(handles + [Line2D([], [], color=GREY, lw=.8, ls=DASH)], [*STYLE, legend], loc="outside lower center",
                   ncol=3, handlelength=2.4, columnspacing=2.0)
        if len(sets) == 1:
            s = next(iter(sets))
            hidden = [f"{g}: {len(r):,} women, {int(sets[s].y[r].sum())} VTE" for g, (r, b) in groups[s].items()
                      if b is None and sets[s].y[r].sum()]
            sub += f"\nNot shown (fewer than {MIN_VTE} VTE): " + "; ".join(hidden) if hidden else ""
        EN.title(fig, heading, sub, size=10, sub_size=8)
        EN.save(fig, path)


def fig_together(R, sets, groups, names, path):
    """AUC after masking the leading predictors one after another."""
    x = np.arange(TOP + 1)

    def draw(ax, s, g, first, lowest):
        for i, (strategy, (color, marker)) in enumerate(STYLE.items()):
            r = [R[s]["full"][g]] + [R[s][key(strategy, ranks)][g] for ranks in TOGETHER]
            v, lo, hi = (np.array([q[k] for q in r]) for k in ("v", "lo", "hi"))
            xs = x + (i - .5) * .2
            ax.errorbar(xs, (lo + hi) / 2, yerr=(hi - lo) / 2, fmt="none", ecolor=color, elinewidth=.8, capsize=1.8,
                        zorder=3)
            ax.plot(xs, v, color=color, marker=marker, ms=3.4, lw=1.1, zorder=4)
        ax.axhline(R[s]["full"][g]["v"], color=GREY, lw=.8, ls=DASH, zorder=1)
        ax.set_xlim(-.5, TOP + .5)
        ax.set_xticks(x, ["None (full model)"] + [f"+ {n}" for n in names], rotation=40, ha="right",
                      rotation_mode="anchor")
        ax.yaxis.set_major_locator(MaxNLocator(nbins=6, steps=[1, 2, 5, 10]))
        ax.yaxis.set_major_formatter(FormatStrFormatter("%.2f"))
        ax.grid(axis="y", color=GRID, lw=.6)
        ax.set(xlabel="Features masked (cumulative)" if lowest else "", ylabel=f"{s} AUC (95% CI)" if first else "")

    on = f", scored on the {next(iter(sets)).lower()} set" if len(sets) == 1 else ""
    panels(sets, groups, 2.6, draw, "Full model (all features)", f"Cumulative masking of the top {TOP} features",
           f"TabPFN: the top {TOP} features by mean |SHAP| on the internal test set, masked one after another{on}.\n"
           "Masked at prediction: the fitted model kept, the features set to missing; removed and retrained: the model "
           "fitted again without them", path)


def fig_alone(R, sets, groups, names, path):
    """AUC drop when one predictor is masked on its own."""
    y = np.arange(TOP)[::-1].astype(float)

    def draw(ax, s, g, first, lowest):
        for i, (strategy, (color, marker)) in enumerate(STYLE.items()):
            r = [R[s][key(strategy, ranks)][g] for ranks in ALONE]
            d, lo, hi = (np.array([q[k] for q in r]) for k in ("d", "dlo", "dhi"))
            ys = y + (.5 - i) * .32
            ax.errorbar((lo + hi) / 2, ys, xerr=(hi - lo) / 2, fmt="none", ecolor=color, elinewidth=1.0, capsize=1.8,
                        zorder=3)
            ax.plot(d, ys, ls="none", color=color, marker=marker, ms=3.4, zorder=4)
        ax.axvline(0, color=GREY, lw=.8, ls=DASH, zorder=1)
        ax.set_yticks(y, names if first else [])
        ax.set_ylim(-.6, TOP - .4)
        ax.xaxis.set_major_locator(MaxNLocator(nbins=4, steps=[1, 2, 5, 10]))
        ax.xaxis.set_major_formatter(FuncFormatter(
            lambda v, _: "0" if abs(v) < 1e-9 else f"{v:+.2f}".replace("-", "−")))
        ax.grid(axis="x", color=GRID, lw=.6)
        ax.set(xlabel="AUC drop (95% CI)" if lowest else "", ylabel=f"{s} set" if first else "")

    on = f", scored on the {next(iter(sets)).lower()} set" if len(sets) == 1 else ""
    panels(sets, groups, 2.0, draw, "No change from the full model", f"Masking each of the top {TOP} features alone",
           f"TabPFN: each of the top {TOP} features by mean |SHAP| on the internal test set masked on its own{on}\n"
           "AUC drop = AUC of the full model minus AUC without the feature; above 0 = lower AUC without it", path)


# ---------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--dev", required=True, help="development table")
    ap.add_argument("--val", required=True, help="validation table")
    ap.add_argument("--tabpfn", required=True, help="output folder of tabpfn_large_vte.py")
    ap.add_argument("--out", required=True, help="output folder")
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
    leading = saved["SHAP"]["Column"].head(TOP).tolist()
    column = {r: dev.feats.index(c) for r, c in enumerate(leading, start=1)}
    print("[mask]", "; ".join(f"{r}. {EN.english(c)}" for r, c in enumerate(leading, start=1)))

    # predictions of the full model, the masked inputs and the refitted models
    store = Store(out / "mask_validation_predictions.npz", [dev.feats, leading, dev.test.ids, val.ids], a.resume)
    scenarios = list(dict.fromkeys(TOGETHER + ALONE))
    everything = list(range(len(dev.feats)))
    wanted = ["full"] + [key(strategy, ranks) for strategy in STYLE for ranks in scenarios]
    if any(name not in store for name in wanted):
        check_gpu(a.device, len(dev.train.y))

    def fit(cols):
        return ChunkedTabPFN(a.device, batch=a.batch).fit(dev.train.A[:, cols], dev.train.y)

    def score(name, model, change):
        store.keep(name, np.concatenate([model.predict_proba(change(d.A)) for d in sets.values()]))
        print(f"  [{len(store)}/{len(wanted)}] {name}", flush=True)

    def set_missing(cols):
        return lambda A: np.where(np.isin(np.arange(A.shape[1]), cols), np.nan, A)

    if any(name not in store for name in wanted[:len(scenarios) + 1]):
        full = fit(everything)
        score("full", full, lambda A: A)
        check_refit("TabPFN", store["full"][:n_test], saved, dev.test.y)
        for ranks in scenarios:
            score(key(MASKED, ranks), full, set_missing([column[r] for r in ranks]))
        del full
    for ranks in scenarios:
        if key(REFIT, ranks) not in store:
            free_gpu()
            cols = [j for j in everything if j not in [column[r] for r in ranks]]
            score(key(REFIT, ranks), fit(cols), lambda A: A[:, cols])

    # AUC and its drop from the full model, on each set and in each tumor type
    P = {name: dict(zip(sets, np.split(p, [n_test]))) for name, p in store.items()}
    groups = {s: tumor_groups(d, P["full"][s]) for s, d in sets.items()}
    R, rows = {}, []
    for s in sets:
        R[s] = {name: {g: boot(p[s][i]) for g, (i, boot) in groups[s].items() if boot} for name, p in P.items()}
        for strategy, ranks in [("Full model", ())] + [(m, r) for m in STYLE for r in scenarios]:
            result = R[s][key(strategy, ranks) if ranks else "full"]
            row = {"Set": s, "Strategy": strategy, "Ranks masked": ", ".join(map(str, ranks)),
                   "Features masked": " + ".join(EN.english(leading[r - 1]) for r in ranks)}
            for g, r in result.items():
                for m, q in r.items():
                    row[f"{m}, {g}"], row[f"{m} 95% CI, {g}"] = round(q["v"], 3), ci(q)
                    if ranks:
                        row[f"{m} drop, {g}"], row[f"{m} drop 95% CI, {g}"] = round(q["d"], 3), diff_ci(q)
                        row[f"p, {m} drop, {g}"] = round(q["p"], 3)
            rows.append(row)
        R[s] = {name: {g: r["AUC"] for g, r in result.items()} for name, result in R[s].items()}
    M = pd.DataFrame(rows)
    print(M[["Set", "Strategy", "Ranks masked", "AUC, All women", "AUC 95% CI, All women"]].to_string(index=False))
    write_book(out / "mask_validation_results.xlsx", [
        ("Masking", M), ("Masked_features", pd.DataFrame({
            "Rank": list(column), "Feature": [EN.english(c) for c in leading], "Column": leading,
            "Missing %, development": [round(100 * np.isnan(dev.A[:, j]).mean(), 1) for j in column.values()],
            "Missing %, validation": [round(100 * np.isnan(val.A[:, j]).mean(), 1) for j in column.values()]}))])

    names = [EN.english(c, short=True) for c in leading]
    for n, (tag, shown) in enumerate((("both_sets", list(sets)), ("internal_test", ["Internal test"]),
                                      ("validation", ["Validation"])), start=1):
        shown = {s: sets[s] for s in shown}
        fig_together(R, shown, groups, names, out / f"mk{n}_mask_top_auc_{tag}.png")
        fig_alone(R, shown, groups, names, out / f"mk{n + 3}_mask_single_auc_drop_{tag}.png")


if __name__ == "__main__":
    main()
