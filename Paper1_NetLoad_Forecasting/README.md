# Explainable probabilistic net-load forecasting for the Pwalugu PV–BESS case study

Code and data for the revised manuscript ECMX-D-26-01932, *Explainable probabilistic net-load forecasting
for a solar-PV-plus-storage plant in West Africa: a calibrated synthetic case study*.

The dataset is **synthetic**. Plant parameters and the Year-1 energy target come from the project's
engineering tender documents (which are confidential and not included); every parameter used is listed in
`data_gen.py` and in Section 3 / Table 1 of the paper. The agreement with the documented annual energy is
imposed by calibration and is not evidence that the data are realistic.

## Reproduce everything

Runs on a two-core CPU; the full set of experiments takes several hours, most of it in the
cross-validation, scenario and neuralforecast runs.

```bash
pip install numpy pandas scipy matplotlib torch xgboost statsmodels shap neuralforecast
mkdir -p out out/exp2
python data_gen.py out             # generate + calibrate the dataset, writes dataset_summary.json
python baselines.py                # persistence, seasonal naive, Holt-Winters, XGBoost (+quantile, +NWP), SHAP
./run_all_nn.sh                    # TFT-lite, ablations, LSTM, TFT-lite+NWP for 10 seeds
python perm_hourly.py              # horizon-resolved permutation importance (needs saved models)
# second-round experiments (see the scripts' docstrings for the job names)
python xgb_level.py main; python xgb_level.py cv; python xgb_level.py scen shift   # level-adjusted XGBoost
python exp2.py lvl SEED main       # level-adjusted TFT-lite (also: lvl SEED shift, lvl SEED cv FOLD)
python exp2.py scen NAME SEED      # NAME in hist90 hist180 hist365 noise shift highpv south
python exp2.py cv FOLD SEED        # rolling-origin cross-validation, FOLD 0-3
python exp2.py nr SEED             # TFT-lite on non-redundant inputs + permutation importance
python exp2.py tune D LR SEED; python exp2.py xgbtune               # tuning on the validation period
python nf_baselines.py MODEL SEED  # MODEL in nhits patchtst tft_ref (neuralforecast)
python analyze.py                  # main tables and statistics -> out/results.json
python summarise_exp2.py           # scenarios, cross-validation, tuning -> out/*_summary.json
python calib.py; python dispatch.py  # calibration diagnostics and BESS scheduling experiment
python figures.py; python figures2.py  # all figures -> out/figs
```

## Files

| File | Purpose |
|---|---|
| `data_gen.py` | Irradiance, PV, demand and BESS generator; calibration to 2,030.3 kWh/m² and 83,335 MWh |
| `common.py` | Windowing, chronological split, engineered features, metrics, Diebold–Mariano (HLN) test |
| `models.py` | TFT-lite, its ablations and the LSTM ablation (PyTorch) |
| `train_nn.py` | Trains one neural model for one seed; saves predictions, weights and interpretability outputs |
| `baselines.py` | Statistical and tree baselines, SHAP |
| `xgb_level.py` | Level-adjusted XGBoost (main split, cross-validation, scenarios) |
| `exp2.py` | Robustness scenarios, rolling-origin cross-validation, non-redundant inputs, tuning, level-adjusted TFT-lite |
| `nf_baselines.py` | N-HiTS, PatchTST and the reference TFT via neuralforecast |
| `perm_hourly.py` | Single and grouped permutation importance by target hour |
| `calib.py`, `dispatch.py` | Calibration diagnostics; day-ahead BESS scheduling and reserve experiment |
| `analyze.py`, `summarise_exp2.py`, `figures.py`, `figures2.py` | Tables, tests and figures |
| `out/pwalugu_synthetic_dataset.csv` | The generated hourly dataset (26,280 rows) |
| `out/exp2/data_highpv.csv`, `out/exp2/data_south.csv` | Scenario datasets (100 MWp plant; southern Ghana site) |
| `out/preds/`, `out/exp2/` | Test-set predictions and per-run results |
| `out/results.json`, `out/*_summary.json`, `out/calib.json`, `out/dispatch.json` | Every number reported in the paper |

## Licence

Code: MIT (see `LICENSE` in the repository root). Data: CC BY 4.0.
