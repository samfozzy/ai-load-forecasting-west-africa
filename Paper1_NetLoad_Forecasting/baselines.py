"""Persistence, weekly seasonal naive, Holt-Winters (daily refit) and XGBoost
(point and quantile, with and without the synthetic NWP input), plus SHAP."""
import os, json, time, warnings
import numpy as np
import xgboost as xgb
from statsmodels.tsa.holtwinters import ExponentialSmoothing
from common import load, windows, split, tabular, SEEDS, HORIZON

warnings.filterwarnings("ignore")
OUT = os.environ.get("OUT", "out")
os.makedirs(f"{OUT}/preds", exist_ok=True)
df = load(f"{OUT}/pwalugu_synthetic_dataset.csv")
Xh, Xf, Y, start = windows(df)
tr, va, te = split(len(Y))
yte = Y[te]
nl = df.net_load_mw.values

# ---- naive baselines ----
pers = np.stack([nl[s - 24:s] for s in start[te]])
snaive = np.stack([nl[s - 168:s - 144] for s in start[te]])
np.savez_compressed(f"{OUT}/preds/persistence.npz", p=pers, y=yte)
np.savez_compressed(f"{OUT}/preds/snaive_weekly.npz", p=snaive, y=yte)

# ---- Holt-Winters: refit at every forecast origin on the trailing 8 weeks ----
if not os.path.exists(f"{OUT}/preds/holtwinters.npz"):
    t0 = time.time()
    hw = np.zeros_like(yte)
    for i, s in enumerate(start[te]):
        series = nl[s - 24 * 56:s]
        try:
            fit = ExponentialSmoothing(series, trend="add", damped_trend=True, seasonal="add",
                                       seasonal_periods=24,
                                       initialization_method="estimated").fit(optimized=True)
            hw[i] = fit.forecast(24)
        except Exception:
            hw[i] = pers[i]
    np.savez_compressed(f"{OUT}/preds/holtwinters.npz", p=hw, y=yte)
    print(f"Holt-Winters done in {time.time()-t0:.0f}s", flush=True)

# ---- XGBoost ----
PARAMS = dict(n_estimators=200, max_depth=4, learning_rate=0.05, subsample=0.8,
              colsample_bytree=0.8, n_jobs=1)


def run_xgb(nwp, seed, quantile=False, keep_models=False):
    X, Yt = tabular(df, nwp=nwp)
    a, b, c = split(len(Yt))
    assert len(Yt) == len(Y)
    preds = np.zeros((len(c), HORIZON, 3 if quantile else 1))
    models = []
    t0 = time.time()
    for h in range(HORIZON):
        if quantile:
            m = xgb.XGBRegressor(objective="reg:quantileerror",
                                 quantile_alpha=np.array([0.1, 0.5, 0.9]),
                                 random_state=seed, **PARAMS)
        else:
            m = xgb.XGBRegressor(random_state=seed, **PARAMS)
        m.fit(X.iloc[a], Yt[a, h])
        p = m.predict(X.iloc[c])
        preds[:, h, :] = p.reshape(len(c), -1)
        if keep_models:
            models.append(m)
    dt = time.time() - t0
    if quantile:
        cross = float(np.mean((preds[..., 0] > preds[..., 1]) | (preds[..., 1] > preds[..., 2])))
        preds = np.sort(preds, -1)
    else:
        cross = None
    return preds, dt, models, X, c, cross


meta = {}
for nwp in (False, True):
    for seed in SEEDS:
        tag = f"xgb{'_nwp' if nwp else ''}_s{seed}"
        if not os.path.exists(f"{OUT}/preds/{tag}.npz"):
            p, dt, models, X, c, _ = run_xgb(nwp, seed, keep_models=(seed == 42))
            np.savez_compressed(f"{OUT}/preds/{tag}.npz", p=p[..., 0], y=yte)
            meta[tag] = dict(train_s=dt)
            print(tag, f"{dt:.0f}s RMSE={np.sqrt(np.mean((p[...,0]-yte)**2)):.3f}", flush=True)
            if seed == 42:
                import shap
                shap_out = {}
                for h in range(HORIZON):
                    ex = shap.TreeExplainer(models[h])
                    sv = ex.shap_values(X.iloc[c])
                    shap_out[f"h{h:02d}"] = np.abs(sv).mean(0)
                np.savez_compressed(f"{OUT}/preds/shap{'_nwp' if nwp else ''}.npz",
                                    features=np.array(X.columns), **shap_out)
        tagq = f"xgbq{'_nwp' if nwp else ''}_s{seed}"
        if not os.path.exists(f"{OUT}/preds/{tagq}.npz"):
            p, dt, _, _, _, cross = run_xgb(nwp, seed, quantile=True)
            np.savez_compressed(f"{OUT}/preds/{tagq}.npz", q=p, y=yte)
            meta[tagq] = dict(train_s=dt, crossing_frac=cross)
            print(tagq, f"{dt:.0f}s RMSE(med)={np.sqrt(np.mean((p[...,1]-yte)**2)):.3f}", flush=True)
json.dump(meta, open(f"{OUT}/preds/xgb_meta.json", "w"), indent=1)
print("BASELINES_DONE")
