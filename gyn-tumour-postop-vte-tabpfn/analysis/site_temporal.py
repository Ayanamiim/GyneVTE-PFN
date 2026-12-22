"""Exploratory temporal validation by tumor site: the main model against site-only models."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

import tumor_english as EN
from common import ID, SEED, Bootstrap, ci, diff_ci, load_development, load_validation, write_book
from tabpfn_large_vte import ChunkedTabPFN
from tabpfn_vte import check_gpu, free_gpu
from tumor_english import plt

MAIN, SITE, GREY, GRID, AXIS = "#f47230", "#257de0", "#666666", "#e6e6e6", "#bbbbbb"


def auc(y, p, seed, p_ref=None):
    """AUC with its 95% CI; with p_ref also the paired difference p_ref minus p."""
    return Bootstrap(y, p if p_ref is None else p_ref, seed, pr_auc=False)(p)["AUC"]


def status(y_train, y_val):
    """'estimated', or the reason why there is no AUC."""
    if len(y_val) == 0:
        return "no validation women"
    if y_val.min() == y_val.max():
        return "no VTE among the validation women" if y_val[0] == 0 else "no validation women without VTE"
    return "estimated" if 0 < y_train.sum() < len(y_train) else "no VTE among the training women"


def figure(R, path):
    """AUC of the main model and of the site-only models in the validation set."""
    R = R[R["Validation women"] > 0].reset_index(drop=True)
    low = np.nanmin([.5, R["_main_lo"].min(), R["_site_lo"].min()])
    left = max(0.0, np.floor((low - 0.03) * 20) / 20)
    fig, ax = plt.subplots(figsize=(9.2, 0.6 * len(R) + 2.0), layout="constrained")
    note = dict(va="center", ha="left", fontsize=8.5, color=GREY)
    box = dict(facecolor="white", edgecolor="none", pad=1.5)
    for i, r in R.iterrows():
        by_site = r["Group"] == "Site"
        if pd.isna(r["_main"]):
            ax.text(left + 0.01, i, r["Status"], bbox=box, **note)
            continue
        for model, color, marker, dy in (("main", MAIN, "s", -0.15), ("site", SITE, "o", 0.15)):
            if pd.notna(r[f"_{model}"]):
                y, limits = i + dy * by_site, [r[f"_{model}_lo"], r[f"_{model}_hi"]]
                ax.plot(limits, [y, y], color=color, lw=2, solid_capstyle="round", clip_on=False)
                ax.plot(r[f"_{model}"], y, marker=marker, ms=8, color=color, mec="white", mew=1.5, zorder=3,
                        clip_on=False)
        if by_site and pd.isna(r["_site"]):
            ax.text(left + 0.01, i + 0.15, f"site-only: {r['Status']}", bbox=box, **note)
        elif by_site:
            ax.text(1.02, i, f"{r['_d']:+.3f}".replace("-", "−"), transform=ax.get_yaxis_transform(), **note)
    ax.text(1.02, -0.62, "Site − main", transform=ax.get_yaxis_transform(), **{**note, "va": "bottom"})
    ax.axhline((R["Group"] != "Site").sum() - 0.5, color=AXIS, lw=0.8)
    ax.axvline(0.5, color="#cccccc", lw=1, zorder=0)
    ax.grid(axis="x", color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    ax.spines[["top", "right", "left"]].set_visible(False)
    ax.spines["bottom"].set_color(AXIS)
    ax.tick_params(colors=GREY, labelsize=9, length=0)
    ax.set(xlim=(left, 1.0), ylim=(len(R) - 0.5, -0.5))
    labels = [f"{label}\n{n:,} {'woman' if n == 1 else 'women'}, {vte} VTE"
              for label, n, vte in zip(R["Label"], R["Validation women"], R["Validation VTE"])]
    ax.set_yticks(range(len(R)), labels, fontsize=9, color=EN.INK)
    ax.set_xlabel("AUC (95% CI), validation set", color=GREY, fontsize=10)
    handles = [plt.Line2D([], [], color=c, marker=m, ms=8, lw=2, mec="white", label=label) for c, m, label in
               ((MAIN, "s", "Main model (all tumors)"), (SITE, "o", "Site-only model (this site's women only)"))]
    fig.legend(handles=handles, loc="outside lower center", ncol=2, frameon=False, fontsize=9.5)
    EN.title(fig, "AUC by tumor site in the validation set", "TabPFN main model and site-only models", size=12)
    EN.save(fig, path)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--dev", required=True, help="development table")
    ap.add_argument("--val", required=True, help="validation table")
    ap.add_argument("--sites", required=True, help="site_membership.csv of split_tumor_subsets.py")
    ap.add_argument("--out", required=True, help="output folder")
    ap.add_argument("--device", default="auto", help="cuda, cpu or auto")
    ap.add_argument("--batch", type=int, default=20000, help="rows per prediction call")
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    dev = load_development(a.dev)
    val = load_validation(a.val, dev)
    tr, te = dev.train, dev.test
    M = pd.read_csv(a.sites, dtype={ID: str}, encoding="utf-8-sig").set_index(ID)
    check_gpu(a.device, len(tr.y))

    model = ChunkedTabPFN(a.device, batch=a.batch).fit(tr.A, tr.y)
    p_val, r_te = model.predict_proba(val.A), auc(te.y, model.predict_proba(te.A), SEED + 1)
    del model

    def row(group, label, in_train, in_val, seed, site_model=False):
        """Both models on the validation women of one group."""
        y, p = val.y[in_val], p_val[in_val]
        r = {"Group": group, "Label": label, "Training women": in_train.sum(), "Training VTE": tr.y[in_train].sum(),
             "Validation women": len(y), "Validation VTE": y.sum(), "Status": status(tr.y[in_train], y)}
        if "validation" not in r["Status"]:
            main_auc = auc(y, p, seed)
            if site_model and r["Status"] == "estimated":
                free_gpu()
                fitted = ChunkedTabPFN(a.device, batch=a.batch).fit(tr.A[in_train], tr.y[in_train])
                p_site = fitted.predict_proba(val.A[in_val])
                site_auc, main_auc = auc(y, p_site, seed), auc(y, p, seed, p_ref=p_site)
                r.update({"AUC site-only model": round(site_auc["v"], 3), "95% CI site-only": ci(site_auc),
                          "Difference (site-only − main)": round(main_auc["d"], 3),
                          "Difference 95% CI": diff_ci(main_auc), "p": round(main_auc["p"], 3), "_d": main_auc["d"],
                          **{f"_site{k}": site_auc[v] for k, v in (("", "v"), ("_lo", "lo"), ("_hi", "hi"))}})
            r.update({"AUC main model": round(main_auc["v"], 3), "95% CI main": ci(main_auc),
                      **{f"_main{k}": main_auc[v] for k, v in (("", "v"), ("_lo", "lo"), ("_hi", "hi"))}})
        print(f"  {label}: {len(y)} women, {y.sum()} VTE; main {r.get('AUC main model', '-')}, "
              f"site-only {r.get('AUC site-only model', '-')} ({r['Status']})", flush=True)
        return r

    rows = [row("Overall", "All women", np.ones(len(tr.y), bool), np.ones(len(val.y), bool), SEED + 21)]
    for k, nature in enumerate(("Malignant", "Benign"), start=22):
        rows.append(row("Overall", nature, tr.nature == nature, val.nature == nature, SEED + k))
    for k, site in enumerate(M.columns, start=51):
        in_train, in_val = (M[site].reindex(d.ids).eq(1).to_numpy() for d in (tr, val))
        rows.append(row("Site", site, in_train, in_val, SEED + k, site_model=True))
    columns = ["Group", "Label", "Training women", "Training VTE", "Validation women", "Validation VTE", "Status",
               "AUC main model", "95% CI main", "AUC site-only model", "95% CI site-only",
               "Difference (site-only − main)", "Difference 95% CI", "p"]
    plotted = ["_main", "_main_lo", "_main_hi", "_site", "_site_lo", "_site_hi", "_d"]
    R = pd.DataFrame(rows).reindex(columns=columns + plotted)
    main_model = pd.DataFrame([
        {"Set": "Training", "Women": len(tr.y), "VTE": tr.y.sum(), "Predictors": len(dev.feats)},
        {"Set": "Internal test", "Women": len(te.y), "VTE": te.y.sum(), "AUC": round(r_te["v"], 3),
         "95% CI": ci(r_te)}])
    write_book(out / "site_temporal.xlsx", [("By_site", R[columns]), ("Main_model", main_model)])
    figure(R, out / "st1_site_temporal.png")


if __name__ == "__main__":
    main()
