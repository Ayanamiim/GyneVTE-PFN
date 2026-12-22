"""Comparator: histogram-based gradient boosting (HGB)."""
import argparse
from pathlib import Path

import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier

from common import ID, OUTCOME, PROB, SEED, cv_folds, load_development, oof_predictions, write_book
from threshold_hgb import metrics, threshold_table

BOOK = "hgb_results.xlsx"
PARAMS = dict(learning_rate=0.03, max_iter=600, max_leaf_nodes=8, min_samples_leaf=30, l2_regularization=1.0,
              early_stopping=True, validation_fraction=0.15, n_iter_no_change=30)


class HGB:
    """Gradient boosting; predict_proba returns the probability of VTE."""

    def __init__(self, seed=SEED):
        self.model = HistGradientBoostingClassifier(random_state=seed, **PARAMS)

    def fit(self, X, y):
        self.model.fit(X, y)
        return self

    def predict_proba(self, X):
        return self.model.predict_proba(X)[:, 1]


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--dev", required=True, help="development table")
    ap.add_argument("--out", required=True, help="output folder")
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)

    dev = load_development(a.dev)
    tr, te = dev.train, dev.test
    p_oof = oof_predictions(HGB, tr.A, tr.y, cv_folds(tr.y))
    p_te = HGB().fit(tr.A, tr.y).predict_proba(te.A)

    DISC = pd.DataFrame([{"Set": "Training (out-of-fold)", **metrics(tr.y, p_oof)},
                         {"Set": "Internal test", **metrics(te.y, p_te)}])
    print(DISC.to_string(index=False))
    write_book(out / BOOK, [
        ("Discrimination", DISC), ("Thresholds_test", threshold_table(tr.y, p_oof, te.y, p_te)),
        ("Test_predictions", pd.DataFrame({ID: te.ids, OUTCOME: te.y, PROB: p_te.round(6)})),
        ("Training_OOF", pd.DataFrame({ID: tr.ids, OUTCOME: tr.y, PROB: p_oof.round(6)})),
        ("Features", pd.DataFrame({"Column": dev.feats}))])


if __name__ == "__main__":
    main()
