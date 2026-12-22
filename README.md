# Predicting postoperative venous thromboembolism in gynecological tumour surgery with TabPFN

Code of the final models, their validation and the figures of the paper. The outcome is venous thromboembolism (VTE)
within 30 days after surgery. The model is [TabPFN v2](https://github.com/PriorLabs/TabPFN); histogram-based gradient
boosting (HGB) is the comparator. This repository contains code only, no data.

## Setup

Python 3.10 and an NVIDIA GPU are needed.

```bash
pip install -r requirements-model.txt
```

TabPFN downloads its pretrained weights the first time it runs.

## Input files

Three CSV files (UTF-8) with one row per patient. The commands below expect them in a folder named `data`.

| File | Columns |
|---|---|
| `analysis_table.csv` | `patient_id`, `VTE` (1 or 0), `_tumor_nature` (`Malignant`, `Benign`, `Borderline`, `In situ` or `Not stated`), and one numeric column per candidate predictor |
| `operation_dates.csv` | `patient_id`, `operation_date` (YYYY-MM-DD) |
| `tumor_sites.csv` | `patient_id`, `tumor_site` (names as in `split_tumor_subsets.py`; several sites separated by `;`) |

Predictor columns start with `clinical:` or `lab:`, for example `clinical:Age` or `lab:D-dimer`. Missing values stay
empty. The blood-count indices (NLR, PLR, LMR, SII, SIRI, AISI) are calculated from `lab:Neutrophil count`,
`lab:Lymphocyte count`, `lab:Monocyte count` and `lab:Platelet count`.

## Usage

Run the commands from the repository folder, in this order.

**1. Split by operation date** into a development set (training and internal test) and a validation set.

```bash
python analysis/temporal_split.py --table data/analysis_table.csv --dates data/operation_dates.csv --out tables/main --dev-end 2025-12-31 --val-start 2026-01-01
```

**2. Train and test the comparator (HGB).**

```bash
python analysis/hgb_vte.py --dev tables/main/development.csv --out results/hgb
```

**3. Train, test and explain the main model (TabPFN).**

```bash
python analysis/tabpfn_large_vte.py --dev tables/main/development.csv --out results/tabpfn --device cuda
```

**4. Score both models on the validation set.**

```bash
python analysis/score_validation.py --dev tables/main/development.csv --val tables/main/validation.csv --hgb results/hgb --tabpfn results/tabpfn --out results/validation --device cuda
```

**5. Mask or remove the five leading predictors.**

```bash
python analysis/mask_validation_tabpfn.py --dev tables/main/development.csv --val tables/main/validation.csv --tabpfn results/tabpfn --out results/masking --device cuda --resume
```

**6. Remove the least important predictors one by one.**

```bash
python analysis/feature_reduction_tabpfn.py --dev tables/main/development.csv --val tables/main/validation.csv --tabpfn results/tabpfn --out results/elimination --device cuda --resume
```

**7. Validate by tumour site.** This analysis uses its own, earlier split dates.

```bash
python analysis/split_tumor_subsets.py --table data/analysis_table.csv --sites data/tumor_sites.csv --out tables/sites
python analysis/temporal_split.py --table data/analysis_table.csv --dates data/operation_dates.csv --out tables/site_split --dev-end 2024-12-31 --val-start 2025-01-01
python analysis/site_temporal.py --dev tables/site_split/development.csv --val tables/site_split/validation.csv --sites tables/sites/site_membership.csv --out results/site --device cuda
python analysis/site_temporal_table.py --results results/site
```

Useful options:

* `--batch 5000`: fewer rows per prediction call, if the GPU runs out of memory.
* `--resume` (steps 5 and 6): a stopped run continues where it ended.
* `--sizes 50,20,10,5` (step 6): fit only these numbers of predictors.
* `--help`: all options of a script.

## Figures and tables of the paper

| Paper | File | Script |
|---|---|---|
| Figure 2 | `results/validation/v1_roc_internal_vs_validation.png` | `score_validation.py` |
| Figure 3A | `results/tabpfn/c09_shap_importance.png` | `tabpfn_large_vte.py` |
| Figure 3B | `results/tabpfn/c10_shap_beeswarm.png` | `tabpfn_large_vte.py` |
| Figure 4 | `results/masking/mk3_mask_top_auc_validation.png` | `mask_validation_tabpfn.py` |
| Figure 5 | `results/elimination/fr1_auc_by_feature_count.png` | `feature_reduction_tabpfn.py` |
| Table 3 | `results/tabpfn/tabpfn_chunked_results.xlsx`, sheet `Thresholds_test` | `tabpfn_large_vte.py` |
| Table 4 | `results/site/Table_site_temporal_2025_2026.xlsx` | `site_temporal_table.py` |
| TabPFN against HGB | `results/validation/temporal_validation.xlsx`, sheet `Comparison` | `score_validation.py` |

## Scripts

| Script in `analysis/` | Purpose |
|---|---|
| `temporal_split.py` | development and validation tables by operation date |
| `hgb_vte.py` | HGB comparator |
| `tabpfn_large_vte.py` | main model: TabPFN members on chunks of controls, internal test, thresholds, SHAP values |
| `score_validation.py` | both models on the internal test and validation sets |
| `mask_validation_tabpfn.py` | masking or removal of the five leading predictors |
| `feature_reduction_tabpfn.py` | backward elimination of the predictors |
| `split_tumor_subsets.py` | tumour sites of the malignant cases |
| `site_temporal.py` | main model and site-only models by tumour site |
| `site_temporal_table.py` | Excel table of the results by tumour site |
| `common.py` | shared: settings, data loading, predictor screening, bootstrap |
| `threshold_hgb.py` | shared: decision thresholds, metrics, calibration |
| `tabpfn_vte.py` | shared: TabPFN wrapper, SHAP values, figures |
| `tumor_english.py` | shared: figure names, titles and fonts |

The random seed, the split and the screening limits are set at the top of `common.py`.

## Data

The patient data cannot be shared. `.gitignore` lets only code and documentation into the repository.
