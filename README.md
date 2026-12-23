# Explainable Machine Learning for Three-Hour-Ahead Fog Prediction: A Case Study of Ivato Airport

Code for the paper *Explainable Machine Learning for Three-Hour-Ahead Fog Prediction: A Case Study of
Ivato Airport*. Preprint: https://doi.org/10.5281/zenodo.24362148

The code predicts fog (visibility below 1 km with FG reported) three hours ahead from routine hourly METAR
reports at Ivato (FMMI, Madagascar), and tests the same method at Dhaka (VGHS) and Bogota (SKBO).
It compares persistence, climatology, a simple rule, logistic regression, Random Forest and XGBoost,
explains XGBoost with SHAP, and checks whether ERA5 reanalysis variables reduce false alarms.

## Data

No data is stored in this repository. Put the six CSV files below in the `data/` folder (see `data/README.md`).

| File | Content | Source |
|---|---|---|
| `FMMI_2005_2025.csv`, `VGHS_2005_2025.csv`, `SKBO_2005_2025.csv` | Hourly METAR reports, 2005-2025 | Iowa Environmental Mesonet (IEM) ASOS/METAR archive |
| `open-meteo-18.75S47.50E1265m.csv` (Ivato), `open-meteo-23.75N90.50E8m.csv` (Dhaka), `open-meteo-4.75N74.25W2547m.csv` (Bogota) | Hourly ERA5 reanalysis | Open-Meteo Historical Weather API |

## Installation

    pip install -r requirements.txt

## Reproducing the results

    python multi_airport.py             # main results, per-airport periods
    python multi_airport.py --common    # sensitivity check, 2016-2025 for all airports
    python multi_airport.py --lags      # optional: 1-h and 3-h trend features
    python make_figures.py              # pod_far_tradeoff.png, shap_comparison.png
    python shap_examples_ieee.py        # shap_examples_FMMI_ieee.png (hit, false alarm, miss)
    python era5_test.py                 # era5_test_results.xlsx (METAR vs METAR + ERA5)
    python era5_roll_boot.py            # era5_rolling_bootstrap.csv (pooled gain with confidence interval)

All outputs are written to `results/`. The results from the paper's run are included there.
The main analysis takes a few minutes on a laptop CPU.

**Settings (same at all airports).** Target: fog 3 h after the report. Training up to 2021, threshold chosen on
2022 (maximum CSI), test 2023-2025. XGBoost: 300 trees, depth 3, learning rate 0.05, chosen by multi-year
cross-validation on PR-AUC. Bootstrap: 2,000 resamples of whole days. Random seed 42.

**Note on reproducibility.** Persistence, climatology, the rule, logistic regression and Random Forest reproduce
exactly. XGBoost can give slightly different numbers on another operating system or CPU, even with the same
library versions (`subsample` and `colsample_bytree` are used). The paper's results were produced on Windows
with the versions in `requirements.txt`.

## Outputs (per airport: files end in `_FMMI`, `_VGHS`, `_SKBO`)

| File | Content |
|---|---|
| `row_counts.csv` | Rows kept at each preprocessing stage |
| `results_*.csv` | Test 2023-2025: all forecasts (POD, FAR, CSI, PR-AUC, confidence intervals) |
| `paired_*.csv` | Paired bootstrap differences in CSI (XGBoost minus each other forecast) |
| `onset_*.csv` | Same scores on fog onsets only (no fog at forecast time) |
| `rolling_*.csv` | Rolling check by year (persistence vs XGBoost) |
| `operating_points_*.csv` | XGBoost at stricter thresholds chosen on 2022 (false-alarm targets) |
| `podfar_curve_*.csv` | POD and FAR for every threshold |
| `shap_share_*.csv` | Share of total mean absolute SHAP value per feature |

## Citation

    Andriafalimanana, V. (2026). Explainable Machine Learning for Three-Hour-Ahead Fog Prediction:
    A Case Study of Ivato Airport. Preprint. Zenodo. https://doi.org/10.5281/zenodo.24362148

## Licence

Code: MIT (see `LICENSE`). METAR data: Iowa Environmental Mesonet. ERA5 data via Open-Meteo (CC BY 4.0).
