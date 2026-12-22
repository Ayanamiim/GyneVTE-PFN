"""Main model: chunked TabPFN v2 with internal test, decision thresholds and SHAP values."""
import argparse
import math
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score

import tabpfn_vte as T
from common import ID, OUTCOME, PROB, SEED, cv_folds, load_development, oof_predictions, write_book
from threshold_hgb import logit, metrics, platt, threshold_table, thresholds
from tumor_english import english

BOOK = "tabpfn_chunked_results.xlsx"
MAX_CONTEXT = 10000                                    # training patients one TabPFN v2 takes
PERM_CONTROLS, PERM_REPEATS = 1000, 3
SHAP_CONTROLS, SHAP_PAIRS, SHAP_BACKGROUND = 250, 10, 50


class ChunkedTabPFN:
    """One TabPFN per disjoint chunk of controls, each with every VTE case, averaged on the log-odds scale."""

    def __init__(self, device="auto", seed=SEED, batch=20000):
        self.device, self.seed, self.batch = device, seed, batch

    def fit(self, X, y):
        rng = np.random.default_rng(self.seed)
        cases, controls = np.flatnonzero(y == 1), rng.permutation(np.flatnonzero(y == 0))
        chunks = np.array_split(controls, max(1, math.ceil(len(controls) / (MAX_CONTEXT - len(cases)))))
        # TabPFN's row fingerprint never ends when several rows are missing in every feature
        fingerprint = np.isnan(X).all(axis=1).sum() < 2
        self.members, self.offsets, self.sizes = [], [], []
        for i, c in enumerate(chunks):
            rows = np.sort(np.r_[cases, c])
            self.members.append(T.TabPFN(self.device, self.seed + i, fingerprint).fit(X[rows], y[rows]))
            self.offsets.append(math.log(len(c) / len(controls)))      # corrects for the controls left out
            self.sizes.append((len(cases), len(c)))
        return self

    def predict_proba(self, X):
        z = np.zeros(len(X))
        for member, offset in zip(self.members, self.offsets):
            p = np.concatenate([member.predict_proba(X[i:i + self.batch]) for i in range(0, len(X), self.batch)])
            z += logit(p) + offset
        return 1 / (1 + np.exp(-z / len(self.members)))


def permutation_importance(model, A, y, weights, p, feats):
    """Drop in PR-AUC and AUC when one predictor is shuffled."""
    rng, n, rows, t0 = np.random.default_rng(SEED), len(y), [], time.time()
    base = [f(y, p, sample_weight=weights) for f in (average_precision_score, roc_auc_score)]
    for j, col in enumerate(feats):
        Z = np.tile(A, (PERM_REPEATS, 1))
        for r in range(PERM_REPEATS):
            Z[r * n:(r + 1) * n, j] = A[rng.permutation(n), j]
        pz = model.predict_proba(Z).reshape(PERM_REPEATS, n)
        ap = [base[0] - average_precision_score(y, q, sample_weight=weights) for q in pz]
        auc = [base[1] - roc_auc_score(y, q, sample_weight=weights) for q in pz]
        rows.append({"Feature": english(col), "Column": col, "Mean drop in PR-AUC": np.mean(ap), "SD": np.std(ap),
                     "Mean drop in AUC": np.mean(auc)})
        if (j + 1) % 10 == 0:
            print(f"  [importance] {j + 1}/{len(feats)} predictors ({time.time() - t0:.0f}s)", flush=True)
    return pd.DataFrame(rows).round(4).sort_values("Mean drop in PR-AUC", ascending=False)


def shap_table(phi, A, weights, feats):
    rho = [pd.Series(phi[:, j]).corr(pd.Series(A[:, j]), method="spearman") for j in range(len(feats))]
    S = pd.DataFrame({"_j": range(len(feats)), "Feature": [english(c) for c in feats], "Column": feats,
                      "mean |SHAP|": np.average(np.abs(phi), axis=0, weights=weights).round(4),
                      "mean SHAP": np.average(phi, axis=0, weights=weights).round(4),
                      "Spearman(SHAP, value)": np.round(rho, 3)})
    return S.sort_values("mean |SHAP|", ascending=False).reset_index(drop=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--dev", required=True, help="development table")
    ap.add_argument("--out", required=True, help="output folder")
    ap.add_argument("--device", default="auto", help="cuda, cpu or auto")
    ap.add_argument("--batch", type=int, default=20000, help="rows per prediction call (lower it for a small GPU)")
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    dev = load_development(a.dev)
    tr, te, feats = dev.train, dev.test, dev.feats
    T.check_gpu(a.device, len(tr.y))

    # out-of-fold predictions and the final model
    folds = cv_folds(tr.y)
    p_oof = oof_predictions(lambda seed: ChunkedTabPFN(a.device, seed, a.batch), tr.A, tr.y, folds)
    FT = T.fold_table(tr.y, p_oof, folds)
    model = ChunkedTabPFN(a.device, SEED, a.batch).fit(tr.A, tr.y)
    p_te = model.predict_proba(te.A)
    DISC = pd.DataFrame([{"Set": "Training (out-of-fold)", **metrics(tr.y, p_oof)},
                         {"Set": "Internal test", **metrics(te.y, p_te)}])
    TH = threshold_table(tr.y, p_oof, te.y, p_te)
    print(DISC.to_string(index=False), TH.to_string(index=False), sep="\n", flush=True)

    # explanation: every VTE case and a random sample of controls, weighted back to the whole test set
    rng = np.random.default_rng(SEED + 2)
    cases, controls = np.flatnonzero(te.y == 1), np.flatnonzero(te.y == 0)

    def sample(n):
        c = np.sort(rng.choice(controls, min(n, len(controls)), replace=False))
        return np.r_[cases, c], np.r_[np.ones(len(cases)), np.full(len(c), len(controls) / len(c))]

    i, w = sample(PERM_CONTROLS)
    IMP = permutation_importance(model, te.A[i], te.y[i], w, p_te[i], feats)
    i, w = sample(SHAP_CONTROLS)
    background = tr.A[np.random.default_rng(SEED).choice(len(tr.y), SHAP_BACKGROUND, replace=False)]
    phi, base, log_odds = T.shap_values(model, te.A[i], background, SHAP_PAIRS, np.random.default_rng(SEED + 1))
    S = shap_table(phi, te.A[i], w, feats)
    SV = pd.concat([pd.DataFrame({ID: np.array(te.ids)[i], OUTCOME: te.y[i], "Weight": w.round(2),
                                  "log-odds": log_odds.round(4), "background log-odds": base.round(4)}),
                    pd.DataFrame(phi.round(4), columns=feats)], axis=1)

    members = pd.DataFrame(model.sizes, columns=["VTE cases", "Controls"])
    members["Added to the log-odds"] = np.round(model.offsets, 3)
    members.insert(0, "Member", range(1, len(members) + 1))
    write_book(out / BOOK, [
        ("Discrimination", DISC), ("Thresholds_test", TH), ("Training_folds", FT.round(4)), ("Members", members),
        ("Importance", IMP), ("SHAP", S.drop(columns="_j")), ("SHAP_values", SV),
        ("Test_predictions", pd.DataFrame({ID: te.ids, OUTCOME: te.y, PROB: p_te.round(6)})),
        ("Training_OOF", pd.DataFrame({ID: tr.ids, OUTCOME: tr.y, PROB: p_oof.round(6)})),
        ("Features", pd.DataFrame({"Feature": [english(c) for c in feats], "Column": feats}))])

    test, thr = DISC.iloc[1], thresholds(tr.y, p_oof)
    T.fig_roc(te.y, p_te, test["AUC 95% CI"], out)
    T.fig_pr(te.y, p_te, test["PR-AUC 95% CI"], out)
    T.fig_calibration(te.y, p_te, platt(tr.y, p_oof)(p_te), out)
    T.fig_tradeoff(te.y, p_te, thr, out)
    T.fig_confusion(te.y, p_te, thr, out)
    T.fig_roc_folds(tr.y, p_oof, folds, FT, out)
    T.fig_bars(IMP, "Mean drop in PR-AUC", "SD", f"Drop in test-set PR-AUC when the feature is shuffled "
               f"({PERM_REPEATS} repeats)", "Permutation importance", out / "c08_importance_permutation.png")
    T.fig_bars(S, "mean |SHAP|", None, "Mean |SHAP value| (log-odds of VTE)", "SHAP importance",
               out / "c09_shap_importance.png")
    T.fig_shap_beeswarm(phi, te.A[i], S, out)
    T.fig_shap_dependence(phi, te.A[i], S, te.y[i], out)


if __name__ == "__main__":
    main()
