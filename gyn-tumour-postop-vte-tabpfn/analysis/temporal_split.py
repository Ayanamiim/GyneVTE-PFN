"""Chronological split of the analysis table into a development and a validation table."""
import argparse
from pathlib import Path

import pandas as pd

from common import ID, NATURE, OUTCOME, SET, split


def count(T, label, start="", end=""):
    n, vte, malignant = len(T), T[OUTCOME].astype(int).sum(), (T[NATURE] == "Malignant").sum()
    return {"Period": label, "From": start, "To": end, "Women": n, "VTE": vte, "VTE %": round(100 * vte / max(n, 1), 2),
            "Malignant": malignant, "Malignant %": round(100 * malignant / max(n, 1), 1)}


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--table", required=True, help="analysis table")
    ap.add_argument("--dates", required=True, help="CSV with patient_id and operation_date")
    ap.add_argument("--out", required=True, help="output folder")
    ap.add_argument("--dev-end", default="2025-12-31", help="last operation date of the development set")
    ap.add_argument("--val-start", default="2026-01-01", help="first operation date of the validation set")
    ap.add_argument("--val-end", default=None, help="last operation date (default: 30 days before the last operation)")
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)

    # read as text, so that every value is copied unchanged
    T = pd.read_csv(a.table, dtype=str, keep_default_na=False, encoding="utf-8-sig")
    dates = pd.read_csv(a.dates, dtype=str, encoding="utf-8-sig").set_index(ID)["operation_date"]
    day = pd.to_datetime(T[ID].map(dates)).dt.normalize()
    if day.isna().any():
        raise SystemExit(f"{a.dates}: no operation date for {day.isna().sum()} patients")
    dev_end, val_start = pd.Timestamp(a.dev_end), pd.Timestamp(a.val_start)
    val_end = pd.Timestamp(a.val_end) if a.val_end else day.max() - pd.Timedelta(days=30)
    if not dev_end < val_start <= val_end:
        raise SystemExit("the periods must follow each other: --dev-end < --val-start <= --val-end")

    dev, val = T[day <= dev_end].copy(), T[day.between(val_start, val_end)].copy()
    dev[SET], val[SET] = "training", "validation"
    dev.iloc[split(dev[OUTCOME].astype(int).to_numpy())[1], dev.columns.get_loc(SET)] = "test"
    S = pd.DataFrame([
        count(dev, "Development", end=f"{dev_end:%Y-%m-%d}"), count(dev[dev[SET] == "training"], "Training"),
        count(dev[dev[SET] == "test"], "Internal test"),
        count(val, "Validation", f"{val_start:%Y-%m-%d}", f"{val_end:%Y-%m-%d}"),
        count(T[(day > val_end) | ((day > dev_end) & (day < val_start))], "Left out")])
    print(S.to_string(index=False))
    for table, name in ((dev, "development.csv"), (val, "validation.csv"), (S, "temporal_summary.csv")):
        table.to_csv(out / name, index=False, encoding="utf-8-sig")


if __name__ == "__main__":
    main()
