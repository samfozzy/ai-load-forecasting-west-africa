"""Level-adjusted XGBoost: a fairer tree baseline for a growing, shifting series.
Regression trees cannot predict outside the range of their training targets, so with 7%/yr demand
growth (and in the demand-shift scenario) a plain XGBoost under-forecasts. Here every net-load feature
and the target are expressed as deviations from the last-168 h mean net load L; the forecast is L plus
the predicted deviation. Same features, hyperparameters and seeds as the plain XGBoost.
python xgb_level.py main | cv | scen NAME"""
import sys, os, json
import numpy as np
from common import load, split, tabular, point_metrics, prob_metrics, SEEDS
import exp2 as E

OUT = "out"; P2 = f"{OUT}/exp2"


def level_frame(X):
    X = X.copy()
    L = X["netload_168h_mean"].values
    for c in X.columns:
        if c.startswith("netload_lag") or c in ("netload_24h_mean", "netload_24h_min", "netload_24h_max"):
            X[c] = X[c].values - L
    return X, L


def fit(X, Y, tr, te, seed):
    Xl, L = level_frame(X)
    D = Y - L[:, None]
    p = E.run_xgb(Xl, D, tr, te, seed) + L[te][:, None]
    q = E.run_xgb(Xl, D, tr, te, seed, quantile=True) + L[te][:, None, None]
    return p, q


def metrics(p, q, y):
    r = {"point": point_metrics(p, y), "q": point_metrics(q[..., 1], y)}
    r["q"].update(prob_metrics(q, y))
    return r


job = sys.argv[1] if __name__ == "__main__" and len(sys.argv) > 1 else None
if job == "main":
    df = load(f"{OUT}/pwalugu_synthetic_dataset.csv")
    X, Y = tabular(df)
    tr, va, te = split(len(Y))
    for s in SEEDS:
        tag = f"xgblvl_s{s}"
        if os.path.exists(f"{P2}/{tag}.json"):
            continue
        p, q = fit(X, Y, tr, te, s)
        np.savez_compressed(f"{P2}/{tag}.npz", p=p, q=q, y=Y[te])
        r = metrics(p, q, Y[te]); json.dump(r, open(f"{P2}/{tag}.json", "w"), indent=1)
        print(tag, round(r["point"]["RMSE"], 3), round(r["q"]["PICP"], 1), flush=True)
elif job == "cv":
    df = E.add_cal(load(f"{OUT}/pwalugu_synthetic_dataset.csv"))
    X, Y = tabular(df)
    for f in range(4):
        tr, va, te = E.cv_split(len(Y), f)
        for s in [42, 7, 123]:
            tag = f"cvlvl_f{f}_s{s}"
            if os.path.exists(f"{P2}/{tag}.json"):
                continue
            p, q = fit(X, Y, tr, te, s)
            r = metrics(p, q, Y[te]); json.dump(r, open(f"{P2}/{tag}.json", "w"), indent=1)
            print(tag, round(r["point"]["RMSE"], 3), flush=True)
elif job == "scen":
    name = sys.argv[2]
    df_in, df_true = E.scenario_df(name)
    df_in, df_true = E.add_cal(df_in), E.add_cal(df_true)
    Xh, Xf, Ym, Yt, st = E.windows(df_in, df_true, E.HIST_FEATURES)
    tr, va, te = split(len(Ym))
    if name.startswith("hist"):
        tr = tr[-int(name[4:]):]
    X, _ = tabular(df_in)
    for s in [42, 7, 123]:
        tag = f"scenlvl_{name}_s{s}"
        if os.path.exists(f"{P2}/{tag}.json"):
            continue
        Xl, L = level_frame(X)
        D = Ym - L[:, None]
        p = E.run_xgb(Xl, D, tr, te, s) + L[te][:, None]
        q = E.run_xgb(Xl, D, tr, te, s, quantile=True) + L[te][:, None, None]
        r = metrics(p, q, Yt[te]); json.dump(r, open(f"{P2}/{tag}.json", "w"), indent=1)
        print(tag, round(r["point"]["RMSE"], 3), flush=True)
