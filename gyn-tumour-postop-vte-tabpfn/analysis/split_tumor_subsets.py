"""Malignant tumor sites: site membership of every patient and case counts."""
import argparse
from pathlib import Path

import pandas as pd

from common import ID, NATURE, OUTCOME

SITES = ["Endometrium", "Cervix", "Ovary", "Fallopian tube", "Site not stated", "Uterine sarcoma",
         "Peritoneum / pelvis", "Vagina", "Vulva", "Uterine fibroid", "Uterus, part not stated", "Trophoblastic"]
VAGUE = {"Site not stated", "Uterus, part not stated", "Uterine fibroid"}      # count only without another site


def site_list(recorded):
    """Sites of one patient; several recorded sites are separated by semicolons."""
    sites = [s.strip() for s in recorded.split(";") if s.strip()]
    return [s for s in sites if s not in VAGUE] or sites or ["Site not stated"]


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--table", required=True, help="analysis table")
    ap.add_argument("--sites", required=True, help="CSV with patient_id and tumor_site")
    ap.add_argument("--out", required=True, help="output folder")
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)

    T = pd.read_csv(a.table, dtype={ID: str}, encoding="utf-8-sig", usecols=[ID, OUTCOME, NATURE])
    recorded = pd.read_csv(a.sites, dtype=str, encoding="utf-8-sig").set_index(ID)["tumor_site"].fillna("")
    if not T[ID].isin(recorded.index).all():
        raise SystemExit(f"{a.sites}: some patients of the table are missing")
    T = T[T[NATURE] == "Malignant"]
    sites = T[ID].map(recorded).map(site_list)
    unknown = set(sites.explode()) - set(SITES)
    if unknown:
        raise SystemExit(f"{a.sites}: unknown sites {sorted(unknown)}")

    M = pd.DataFrame({site: sites.map(lambda v: int(site in v)) for site in SITES})
    S = pd.DataFrame([{"Site": s, "Women": M[s].sum(), "VTE": T.loc[M[s] == 1, OUTCOME].sum()} for s in SITES])
    print(S.to_string(index=False))
    S.to_csv(out / "subsets_summary.csv", index=False, encoding="utf-8-sig")
    M.insert(0, ID, T[ID])
    M.to_csv(out / "site_membership.csv", index=False, encoding="utf-8-sig")


if __name__ == "__main__":
    main()
