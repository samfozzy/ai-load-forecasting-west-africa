# Explainable net-load forecasting for the Pwalugu PV–BESS case study

Code and data for the revised manuscript ECMX-D-26-01932, *Explainable net-load forecasting for
high-penetration solar-PV-plus-storage grids: a West African case study*.

The dataset is **synthetic**. Plant parameters and the Year-1 energy target come from the project's
engineering tender documents (which are confidential and not included); every parameter used is listed in
`data_gen.py` and in Section 3 / Table 1 of the paper.

## Reproduce everything (two-core CPU, about 45 min)

```bash
pip install numpy pandas scipy matplotlib torch xgboost statsmodels shap
mkdir -p out
python data_gen.py out             # generate + calibrate the dataset, writes dataset_summary.json
python baselines.py                # persistence, seasonal naive, Holt-Winters, XGBoost (+quantile, +NWP), SHAP
./run_all_nn.sh                    # TFT-lite, ablations, LSTM, TFT-lite+NWP for 5 seeds
python perm_hourly.py              # horizon-resolved permutation importance (needs saved models)
python analyze.py                  # all tables and statistics -> out/results.json
python figures.py                  # all figures -> out/figs
```

## Files

| File | Purpose |
|---|---|
| `data_gen.py` | Irradiance, PV, demand and BESS generator; calibration to 2,030.3 kWh/m² and 83,335 MWh |
| `common.py` | Windowing, chronological split, engineered features, metrics, Diebold–Mariano (HLN) test |
| `models.py` | TFT-lite, its ablations and the LSTM ablation (PyTorch) |
| `train_nn.py` | Trains one neural model for one seed; saves predictions, weights and interpretability outputs |
| `baselines.py` | Statistical and tree baselines, SHAP |
| `perm_hourly.py` | Single and grouped permutation importance by target hour |
| `analyze.py`, `figures.py` | Tables, tests and figures |
| `out/pwalugu_synthetic_dataset.csv` | The generated hourly dataset (26,280 rows) |
| `out/preds/` | Test-set predictions for every model and seed |
| `out/results.json` | Every number reported in the paper |

## Licence

Code: MIT (see `LICENSE` in the repository root). Data: CC BY 4.0.
