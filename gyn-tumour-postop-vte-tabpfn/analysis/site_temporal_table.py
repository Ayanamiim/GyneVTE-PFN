"""Formatted Excel table of the temporal validation by tumor site."""
import argparse
from pathlib import Path

import pandas as pd

NAMES = {"Malignant": "Malignant tumors (all sites)", "Benign": "Benign tumors",
         "Uterine fibroid": "Uterine fibroid (no other site)"}
COLUMNS = ["Group / tumor site", "Women", "VTE", "Women", "VTE, n (%)", "Main model", "Site-only model",
           "Difference (site-only − main)"]
WIDTHS = [30, 9, 7, 9, 11, 20, 20, 24]


def cells(r):
    """Texts of one row; None = not estimable."""
    n, vte = int(r["Validation women"]), int(r["Validation VTE"])
    text = [NAMES.get(r["Label"], r["Label"]), int(r["Training women"]), int(r["Training VTE"]), n,
            f"{vte} ({100 * vte / n:.1f})" if n else "0"]
    text.append(f"{r['AUC main model']:.3f} ({r['95% CI main']})" if pd.notna(r["AUC main model"]) else None)
    if r["Group"] == "Overall":
        return text + ["—", "—"]
    if pd.isna(r["AUC site-only model"]):
        return text + [None, None]
    return text + [f"{r['AUC site-only model']:.3f} ({r['95% CI site-only']})",
                   f"{r['Difference (site-only − main)']:+.3f} ({r['Difference 95% CI']})".replace("-", "−")]


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--results", required=True, help="output folder of site_temporal.py")
    ap.add_argument("--dev-label", default="2022–2024", help="development period shown in the table")
    ap.add_argument("--val-label", default="2025–2026", help="validation period shown in the table")
    a = ap.parse_args()
    book = pd.read_excel(Path(a.results) / "site_temporal.xlsx", sheet_name=None)
    B, (training, test) = book["By_site"], [r for _, r in book["Main_model"].iterrows()]
    notes = [f"Main model: fitted on the training women of all tumor types ({training['Women']:,} women, "
             f"{training['VTE']} VTE; {training['Predictors']:.0f} predictors); internal test AUC {test['AUC']:.3f} "
             f"({test['95% CI']}).",
             "Site-only model: the same predictors, fitted on the training women of that site only.",
             "A woman with two sites is counted in both rows.",
             "95% CI: 1,000 bootstrap samples; differences are paired."]

    path = Path(a.results) / f"Table_site_temporal_{a.val_label.replace('–', '_')}.xlsx"
    last = len(COLUMNS) - 1
    with pd.ExcelWriter(path, engine="xlsxwriter") as xw:
        base = {"font_name": "Arial", "font_size": 9, "valign": "vcenter", "border": 1, "align": "center"}
        head = xw.book.add_format({**base, "bold": True, "text_wrap": True, "bg_color": "#F2F2F2"})
        cell = xw.book.add_format({**base, "num_format": "#,##0"})
        left = xw.book.add_format({**base, "align": "left"})
        section = xw.book.add_format({**base, "align": "left", "bold": True, "bg_color": "#FAFAFA"})
        gap = xw.book.add_format({**base, "italic": True, "font_color": "#666666"})
        plain = xw.book.add_format({"font_name": "Arial", "font_size": 8.5})
        ws = xw.book.add_worksheet("Table")
        ws.write(0, 0, "Table. Temporal validation by malignant tumor site", xw.book.add_format(
            {"font_name": "Arial", "font_size": 11, "bold": True}))
        ws.merge_range(1, 0, 2, 0, COLUMNS[0], head)
        for first, end, text in ((1, 2, f"Development set, {a.dev_label} (training part)"),
                                 (3, 4, f"Validation set, {a.val_label}"),
                                 (5, 7, "AUC (95% CI) in the validation women")):
            ws.merge_range(1, first, 1, end, text, head)
        for j, width in enumerate(WIDTHS):
            ws.set_column(j, j, width)
            if j:
                ws.write(2, j, COLUMNS[j], head)
        row = 3
        for i, r in B.iterrows():
            if i and r["Group"] == "Site" and B["Group"][i - 1] != "Site":
                ws.merge_range(row, 0, row, last, "Malignant tumors by site", section)
                row += 1
            text = cells(r)
            for j, v in enumerate(text):
                ws.write(row, j, v, left if j == 0 else cell)
            if None in text:
                reason = r["Status"].replace("the training women", "the site's training women")
                ws.merge_range(row, text.index(None), row, last, f"Not estimable ({reason})", gap)
            print(" | ".join("n.e." if v is None else str(v) for v in text))
            row += 1
        for i, text in enumerate(notes, start=1):
            ws.write(row + i, 0, text, plain)
        ws.set_row(1, 30)
        ws.set_row(2, 28)
        ws.freeze_panes(3, 1)
        ws.set_landscape()
        ws.fit_to_pages(1, 0)
    print(f"[save] {path}")


if __name__ == "__main__":
    main()
