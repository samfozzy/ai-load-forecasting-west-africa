"""Downstream BESS scheduling experiment: does forecast quality change operational outcomes?
Day-ahead, at midnight, the operator (i) schedules evening BESS discharge for peak shaving and
(ii) books dispatchable reserve for every hour from the forecast. Outcomes are evaluated on the
realised net load. Runs over all available seeds of each model."""
import json, os
import numpy as np
from common import SEEDS

P = "out/preds"; P2 = "out/exp2"
y = np.load(f"{P}/persistence.npz")["y"]
W = np.arange(17, 22)                     # discharge window 17:00-22:00 (O&M method statement)
ETA_D, ETA_C = 0.9901, 0.9882
C_RES = 20.0                              # illustrative USD/MWh of dispatchable reserve booked
C_SHORTS = (200.0, 400.0, 1000.0)         # shortfall (emergency supply) prices; 200 makes q=0.9 cost-optimal
C_SHORT = 200.0


def schedule(f, P_max, E):
    """Water-filling peak shaving over window W with power P_max and deliverable energy E*eta."""
    fw = f[W]
    lo, hi = fw.min() - P_max, fw.max()
    budget = E * ETA_D
    for _ in range(60):
        T = 0.5 * (lo + hi)
        used = np.minimum(P_max, np.maximum(fw - T, 0)).sum()
        lo, hi = (T, hi) if used > budget else (lo, T)
    d = np.zeros(24); d[W] = np.minimum(P_max, np.maximum(fw - hi, 0))
    s = d[W].sum()
    if s > budget:
        d *= budget / s
    return d


def evaluate(point, upper, P_max, E):
    out = dict(peak=[], peak_oracle=[], short_mwh=[], short_hours=[], reserve_mwh=[], cost=[], throughput=[],
               **{f"cost_{int(c)}": [] for c in C_SHORTS})
    for i in range(len(y)):
        d = schedule(point[i], P_max, E)
        do = schedule(y[i], P_max, E)
        resid = y[i] - d
        out["peak"].append(resid[W].max()); out["peak_oracle"].append((y[i] - do)[W].max())
        reserve = np.maximum(upper[i] - d, 0)            # dispatchable capacity booked per hour
        short = np.maximum(resid - reserve, 0)
        out["short_mwh"].append(short.sum()); out["short_hours"].append((short > 1e-9).mean())
        out["reserve_mwh"].append(reserve.sum())
        out["cost"].append(C_RES * reserve.sum() + C_SHORT * short.sum())
        for c in C_SHORTS:
            out[f"cost_{int(c)}"].append(C_RES * reserve.sum() + c * short.sum())
        out["throughput"].append(d.sum() / E)
    return {k: float(np.mean(v)) for k, v in out.items()}


def models():
    m = {}
    for name, tag in [("TFT-lite", "tft"), ("XGBoost-Q", "xgbq"), ("LSTM ablation", "lstm")]:
        m[name] = [(np.load(f"{P}/{tag}_s{s}.npz")["q"][..., 1], np.load(f"{P}/{tag}_s{s}.npz")["q"][..., 2])
                   for s in SEEDS if os.path.exists(f"{P}/{tag}_s{s}.npz")]
    for name, tag in [("N-HiTS", "nf_nhits"), ("Reference TFT", "nf_tft_ref"), ("XGBoost-Q (level-adjusted)", "xgblvl"),
                      ("TFT-lite (level-adjusted)", "tftlvl")]:
        m[name] = [(np.load(f"{P2}/{tag}_s{s}.npz")["q"][..., 1], np.load(f"{P2}/{tag}_s{s}.npz")["q"][..., 2])
                   for s in SEEDS if os.path.exists(f"{P2}/{tag}_s{s}.npz")]
    # point forecasts with an empirical 90% margin learned on the validation-period errors of persistence
    pers = np.load(f"{P}/persistence.npz")["p"]
    snv = np.load(f"{P}/snaive_weekly.npz")["p"]
    xg = [np.load(f"{P}/xgb_s{s}.npz")["p"] for s in SEEDS if os.path.exists(f"{P}/xgb_s{s}.npz")]
    margin = val_margins()
    m["XGBoost + margin"] = [(p, p + margin["xgb"]) for p in xg]
    xl = [np.load(f"{P2}/xgblvl_s{s}.npz")["p"] for s in SEEDS if os.path.exists(f"{P2}/xgblvl_s{s}.npz")]
    if xl:
        m["XGBoost (level-adjusted) + margin"] = [(p, p + margin["xgblvl"]) for p in xl]
    m["Seasonal naive + margin"] = [(snv, snv + margin["snaive"])]
    m["Persistence + margin"] = [(pers, pers + margin["pers"])]
    m["Perfect forecast"] = [(y, y)]
    return {k: v for k, v in m.items() if v}


def val_margins():
    """Hour-specific 90th percentile of validation-period errors (no test information)."""
    import pandas as pd
    from common import load, windows, split, tabular
    import xgboost as xgb
    df = load("out/pwalugu_synthetic_dataset.csv")
    Xh, Xf, Y, st = windows(df)
    tr, va, te = split(len(Y))
    nl = df.net_load_mw.values
    pers_v = np.stack([nl[s - 24:s] for s in st[va]]); sn_v = np.stack([nl[s - 168:s - 144] for s in st[va]])
    X, Yt = tabular(df)
    xv = np.zeros((len(va), 24))
    for h in range(24):
        mm = xgb.XGBRegressor(n_estimators=200, max_depth=4, learning_rate=0.05, subsample=0.8,
                              colsample_bytree=0.8, n_jobs=1, random_state=42)
        mm.fit(X.iloc[tr], Yt[tr, h]); xv[:, h] = mm.predict(X.iloc[va])
    from xgb_level import level_frame
    Xl, L = level_frame(X)
    xl = np.zeros((len(va), 24))
    for h in range(24):
        mm = xgb.XGBRegressor(n_estimators=200, max_depth=4, learning_rate=0.05, subsample=0.8,
                              colsample_bytree=0.8, n_jobs=1, random_state=42)
        mm.fit(Xl.iloc[tr], Yt[tr, h] - L[tr]); xl[:, h] = mm.predict(Xl.iloc[va]) + L[va]
    q = lambda e: np.percentile(e, 90, axis=0)
    return dict(pers=q(Y[va] - pers_v), snaive=q(Y[va] - sn_v), xgb=q(Y[va] - xv), xgblvl=q(Y[va] - xl))


if __name__ == "__main__":
    res = {}
    M = models()
    for cfg, (Pm, E) in {"15 MW / 25 MWh (design)": (15.0, 25.0), "30 MW / 60 MWh": (30.0, 60.0)}.items():
        res[cfg] = {}
        for name, runs in M.items():
            ev = [evaluate(p, u, Pm, E) for p, u in runs]
            res[cfg][name] = {k: [float(np.mean([e[k] for e in ev])), float(np.std([e[k] for e in ev], ddof=1))
                                  if len(ev) > 1 else 0.0] for k in ev[0]}
            res[cfg][name]["n_runs"] = len(ev)
            print(cfg, name, {k: round(v[0], 3) for k, v in res[cfg][name].items() if k != "n_runs"})
    res["assumptions"] = dict(window="17:00-22:00", soc_start="full (observed in all days of the dataset)",
                              eta_dis=ETA_D, eta_ch=ETA_C, reserve_cost=C_RES, shortfall_cost=C_SHORT,
                              shortfall_costs=list(C_SHORTS))
    json.dump(res, open("out/dispatch.json", "w"), indent=1)
