"""Second-round experiments requested by reviewers.
python exp2.py JOB [args]
Jobs:
  scen NAME SEED      scenario run (TFT-lite, XGBoost, XGBoost-Q, naive baselines)
  cv FOLD SEED        rolling-origin cross-validation fold (0-3)
  nr SEED             TFT-lite with non-redundant inputs (no net load, no SoC) + permutation
  tune D LR SEED      TFT-lite tuning grid point on the main split (validation score only)
  xgbtune             XGBoost grid on validation, then 10 seeds on test with the chosen setting
"""
import sys, os, json, time
import numpy as np
import pandas as pd
import torch
from torch.utils.data import TensorDataset, DataLoader
import xgboost as xgb
import data_gen as G
from common import (load, split, tabular, point_metrics, prob_metrics, HIST_FEATURES, CAL_FEATURES,
                    NWP_FEATURE, LOOKBACK, HORIZON, SEEDS)
from models import TFTLite, qloss, n_params

OUT = "out"
P2 = f"{OUT}/exp2"
os.makedirs(P2, exist_ok=True)
torch.set_num_threads(int(os.environ.get("THREADS", "1")))
XGB = dict(n_estimators=200, max_depth=4, learning_rate=0.05, subsample=0.8, colsample_bytree=0.8, n_jobs=1)


def add_cal(df):
    df = df.copy()
    df["hour_sin"] = np.sin(2 * np.pi * df.hour / 24); df["hour_cos"] = np.cos(2 * np.pi * df.hour / 24)
    df["dow_sin"] = np.sin(2 * np.pi * df.dow / 7); df["dow_cos"] = np.cos(2 * np.pi * df.dow / 7)
    df["month_sin"] = np.sin(2 * np.pi * df.month / 12); df["month_cos"] = np.cos(2 * np.pi * df.month / 12)
    return df


def windows(df_in, df_true, hist, nwp=False):
    fut = CAL_FEATURES + ([NWP_FEATURE] if nwp else [])
    H = df_in[hist].values.astype(np.float32); F = df_in[fut].values.astype(np.float32)
    ym = df_in.net_load_mw.values.astype(np.float32); yt = df_true.net_load_mw.values.astype(np.float32)
    n_days = len(df_in) // 24
    Xh, Xf, Ym, Yt, st = [], [], [], [], []
    for d in range(7, n_days - 1):
        e = (d + 1) * 24
        Xh.append(H[e - LOOKBACK:e]); Xf.append(F[e:e + HORIZON]); Ym.append(ym[e:e + HORIZON])
        Yt.append(yt[e:e + HORIZON]); st.append(e)
    return np.stack(Xh), np.stack(Xf), np.stack(Ym), np.stack(Yt), np.array(st)


def train_tft(Xh, Xf, Ym, tr, va, te, seed, d=48, lr=1e-3, epochs=40, patience=6, bs=32, nwp=False,
              return_model=False):
    torch.manual_seed(seed); np.random.seed(seed)
    nh = Xh.shape[-1]
    hm = Xh[tr].reshape(-1, nh).mean(0); hs = Xh[tr].reshape(-1, nh).std(0) + 1e-6
    ym, ys = Ym[tr].mean(), Ym[tr].std()
    Xhn = ((Xh - hm) / hs).astype(np.float32); Xfn = Xf.copy()
    if nwp:
        fm, fs = Xf[tr][..., -1].mean(), Xf[tr][..., -1].std() + 1e-6
        Xfn[..., -1] = (Xf[..., -1] - fm) / fs
    Yn = ((Ym - ym) / ys).astype(np.float32)
    T = torch.tensor
    g = torch.Generator().manual_seed(seed)
    dl = DataLoader(TensorDataset(T(Xhn[tr]), T(Xfn[tr]), T(Yn[tr])), batch_size=bs, shuffle=True, generator=g)
    dv = DataLoader(TensorDataset(T(Xhn[va]), T(Xfn[va]), T(Yn[va])), batch_size=128)
    m = TFTLite(nh, Xf.shape[-1], d=d)
    opt = torch.optim.Adam(m.parameters(), lr=lr)
    best, state, bad = np.inf, None, 0
    t0 = time.time()
    for ep in range(epochs):
        m.train()
        for a, b, y in dl:
            opt.zero_grad(); l = qloss(m(a, b), y); l.backward()
            torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0); opt.step()
        m.eval()
        with torch.no_grad():
            vl = np.mean([qloss(m(a, b), y).item() for a, b, y in dv])
        if vl < best - 1e-4:
            best, bad = vl, 0; state = {k: v.clone() for k, v in m.state_dict().items()}
        else:
            bad += 1
            if bad >= patience:
                break
    m.load_state_dict(state); m.eval()
    with torch.no_grad():
        out, wh, wf, aw = m(T(Xhn[te]), T(Xfn[te]), interp=True)
    q = np.sort(out.numpy() * ys + ym, -1)
    res = dict(q=q, val=float(best) * ys, train_s=time.time() - t0, epochs=ep + 1, w_hist=wh.numpy().mean((0, 1)))
    if return_model:
        res["model"] = m; res["norm"] = (hm, hs, ym, ys); res["Xhn"] = Xhn; res["Xfn"] = Xfn
    return res


def run_xgb(X, Ym, tr, te, seed, quantile=False, params=None):
    params = params or XGB
    out = np.zeros((len(te), HORIZON, 3 if quantile else 1))
    for h in range(HORIZON):
        if quantile:
            m = xgb.XGBRegressor(objective="reg:quantileerror", quantile_alpha=np.array([0.1, 0.5, 0.9]),
                                 random_state=seed, **params)
        else:
            m = xgb.XGBRegressor(random_state=seed, **params)
        m.fit(X.iloc[tr], Ym[tr, h])
        out[:, h, :] = m.predict(X.iloc[te]).reshape(len(te), -1)
    return np.sort(out, -1) if quantile else out[..., 0]


def summarise(tag, preds, yt):
    res = {}
    for k, v in preds.items():
        if v.ndim == 3:
            r = point_metrics(v[..., 1], yt); r.update(prob_metrics(v, yt))
        else:
            r = point_metrics(v, yt)
        r["R2"] = float(1 - ((v[..., 1] if v.ndim == 3 else v) - yt).var() / yt.var()) if False else \
            float(1 - np.sum(((v[..., 1] if v.ndim == 3 else v) - yt) ** 2) / np.sum((yt - yt.mean()) ** 2))
        res[k] = r
    json.dump(res, open(f"{P2}/{tag}.json", "w"), indent=1)
    np.savez_compressed(f"{P2}/{tag}.npz", y=yt, **{k.replace(" ", "_"): v for k, v in preds.items()})
    print(tag, {k: round(v["RMSE"], 3) for k, v in res.items()}, flush=True)


# ---------------- scenario datasets ----------------
def scenario_df(name):
    base = load(f"{OUT}/pwalugu_synthetic_dataset.csv")
    if name.startswith("hist") or name == "base":
        return base, base
    if name == "noise":
        rng = np.random.default_rng(2026)
        noisy = base.copy()
        for c, rel, absn in [("pv_mw", 0.02, 0.0), ("demand_mw", 0.02, 0.0), ("ghi_wm2", 0.05, 0.0),
                             ("t_amb_c", 0.0, 0.5), ("clearness_index", 0.05, 0.0), ("bess_soc_mwh", 0.01, 0.0)]:
            v = noisy[c].values
            noisy[c] = v * (1 + rng.normal(0, rel, len(v))) + rng.normal(0, absn, len(v))
        noisy["net_load_mw"] = noisy.demand_mw - noisy.pv_mw
        # 5% random missing hours plus one 3-day outage per month, forward-filled
        miss = rng.random(len(noisy)) < 0.05
        for start in range(0, len(noisy), 24 * 30):
            s0 = start + int(rng.integers(0, 24 * 27))
            miss[s0:s0 + 72] = True
        meas = ["pv_mw", "demand_mw", "ghi_wm2", "t_amb_c", "clearness_index", "bess_soc_mwh", "net_load_mw"]
        noisy.loc[miss, meas] = np.nan
        noisy[meas] = noisy[meas].ffill().bfill()
        return noisy, base
    if name == "shift":
        df = base.copy()
        n_days = len(df) // 24
        test_start_day = 7 + int(0.70 * (n_days - 8)) + int(0.15 * (n_days - 8))
        idx = np.arange(len(df)) >= test_start_day * 24
        df.loc[idx, "demand_mw"] *= 1.10
        df["net_load_mw"] = df.demand_mw - df.pv_mw
        return df, df
    if name in ("highpv", "south"):
        path = f"{P2}/data_{name}.csv"
        if not os.path.exists(path):
            make_scenario_data(name, path)
        d = load(path)
        return d, d
    raise ValueError(name)


def make_scenario_data(name, path):
    import importlib
    g = importlib.reload(G)
    if name == "highpv":
        level, K, amp = g.calibrate()
        g.C_DC, g.C_AC, g.BESS_P, g.BESS_E = 100.0, 88.0, 30.0, 50.0
        df = g.build(level=level, K=K, peak_amp=amp)
    elif name == "south":
        g.LAT, g.LON_W = 5.60, 0.19
        g.GHI_TARGET = 1800.0

        def kt_south(doy, level):
            r1 = np.exp(-0.5 * ((doy - 150) / 30.0) ** 2)   # major rains, May-June
            r2 = np.exp(-0.5 * ((doy - 280) / 20.0) ** 2)   # minor rains, Sep-Oct
            aug = np.exp(-0.5 * ((doy - 220) / 18.0) ** 2)  # cloudy 'little dry' season
            harm = ((doy >= 335) | (doy <= 45)).astype(float)
            return level - 0.18 * r1 - 0.12 * r2 - 0.10 * aug - 0.05 * harm
        g.seasonal_kt = kt_south
        level, K, amp = g.calibrate()
        # keep the plant's documented K (transposition) rather than re-targeting energy
        K = 1.019
        df = g.build(level=level, K=K, peak_amp=amp)
    df.to_csv(path, index=False)
    y1 = df.iloc[:8760]
    meta = dict(ghi=y1.ghi_wm2.sum() / 1000, pv=y1.pv_mw.sum(), neg_hours=int((df.net_load_mw < 0).sum()),
                clip_hours=int((df.pv_mw >= g.C_AC - 1e-6).sum()), nl_min=float(df.net_load_mw.min()),
                pv_share=float(df.pv_mw.sum() / df.demand_mw.sum()),
                max_share=float((df.pv_mw / df.demand_mw).max()))
    json.dump(meta, open(path.replace(".csv", "_meta.json"), "w"), indent=1)
    print(name, meta, flush=True)


def job_scen(name, seed):
    tag = f"scen_{name}_s{seed}"
    if os.path.exists(f"{P2}/{tag}.json"):
        return
    df_in, df_true = scenario_df(name)
    df_in, df_true = add_cal(df_in), add_cal(df_true)
    Xh, Xf, Ym, Yt, st = windows(df_in, df_true, HIST_FEATURES)
    tr, va, te = split(len(Ym))
    if name.startswith("hist"):
        n = int(name[4:]); tr = tr[-n:]
    preds = {}
    preds["TFT-lite"] = train_tft(Xh, Xf, Ym, tr, va, te, seed)["q"]
    X, _ = tabular(df_in)
    preds["XGBoost"] = run_xgb(X, Ym, tr, te, seed)
    preds["XGBoost-Q"] = run_xgb(X, Ym, tr, te, seed, quantile=True)
    nl = df_in.net_load_mw.values
    preds["Persistence"] = np.stack([nl[s - 24:s] for s in st[te]])
    preds["Seasonal naive"] = np.stack([nl[s - 168:s - 144] for s in st[te]])
    summarise(tag, preds, Yt[te])


def cv_split(n, fold, block=91, n_folds=4):
    start = n - block * n_folds + block * fold
    te = np.arange(start, start + block)
    pre = np.arange(0, start)
    nv = int(0.15 * len(pre))
    return pre[:-nv], pre[-nv:], te


def job_cv(fold, seed):
    tag = f"cv_f{fold}_s{seed}"
    if os.path.exists(f"{P2}/{tag}.json"):
        return
    df = add_cal(load(f"{OUT}/pwalugu_synthetic_dataset.csv"))
    Xh, Xf, Ym, Yt, st = windows(df, df, HIST_FEATURES)
    tr, va, te = cv_split(len(Ym), fold)
    preds = {"TFT-lite": train_tft(Xh, Xf, Ym, tr, va, te, seed)["q"]}
    X, _ = tabular(df)
    preds["XGBoost"] = run_xgb(X, Ym, tr, te, seed)
    preds["XGBoost-Q"] = run_xgb(X, Ym, tr, te, seed, quantile=True)
    nl = df.net_load_mw.values
    preds["Persistence"] = np.stack([nl[s - 24:s] for s in st[te]])
    preds["Seasonal naive"] = np.stack([nl[s - 168:s - 144] for s in st[te]])
    summarise(tag, preds, Yt[te])
    json.dump(dict(test_first=str(df.timestamp.iloc[st[te][0]]), test_last=str(df.timestamp.iloc[st[te][-1]]),
                   n_train=len(tr), n_val=len(va), n_test=len(te)), open(f"{P2}/{tag}_meta.json", "w"))


def job_nr(seed):
    tag = f"nr_s{seed}"
    if os.path.exists(f"{P2}/{tag}.json"):
        return
    hist = ["pv_mw", "demand_mw", "ghi_wm2", "t_amb_c", "clearness_index"]
    df = add_cal(load(f"{OUT}/pwalugu_synthetic_dataset.csv"))
    Xh, Xf, Ym, Yt, st = windows(df, df, hist)
    tr, va, te = split(len(Ym))
    r = train_tft(Xh, Xf, Ym, tr, va, te, seed, return_model=True)
    m, (hm, hs, ym, ys) = r["model"], r["norm"]
    xh, xf = r["Xhn"][te], r["Xfn"][te]
    f = lambda a: np.sort(m(torch.tensor(a), torch.tensor(xf)).detach().numpy() * ys + ym, -1)[..., 1]
    rng = np.random.default_rng(0)
    with torch.no_grad():
        base = np.sqrt(np.mean((f(xh) - Yt[te]) ** 2))
        perm = []
        for j in range(len(hist)):
            inc = []
            for rep in range(5):
                a = xh.copy(); a[:, :, j] = a[rng.permutation(len(te)), :, j]
                inc.append(np.sqrt(np.mean((f(a) - Yt[te]) ** 2)) - base)
            perm.append(float(np.mean(inc)))
    summarise(tag, {"TFT-lite (non-redundant inputs)": r["q"]}, Yt[te])
    json.dump(dict(features=hist, vsn=r["w_hist"].tolist(), perm=perm), open(f"{P2}/{tag}_interp.json", "w"))


def job_tune(d, lr, seed):
    tag = f"tune_d{d}_lr{lr}_s{seed}"
    if os.path.exists(f"{P2}/{tag}.json"):
        return
    df = add_cal(load(f"{OUT}/pwalugu_synthetic_dataset.csv"))
    Xh, Xf, Ym, Yt, st = windows(df, df, HIST_FEATURES)
    tr, va, te = split(len(Ym))
    r = train_tft(Xh, Xf, Ym, tr, va, te, seed, d=int(d), lr=float(lr))
    json.dump(dict(d=int(d), lr=float(lr), seed=seed, val_pinball=float(r["val"]),
                   test_rmse=float(np.sqrt(np.mean((r["q"][..., 1] - Yt[te]) ** 2)))),
              open(f"{P2}/{tag}.json", "w"))
    print(tag, r["val"], flush=True)


def job_xgbtune():
    df = add_cal(load(f"{OUT}/pwalugu_synthetic_dataset.csv"))
    X, Ym = tabular(df)
    tr, va, te = split(len(Ym))
    grid = []
    for depth in (3, 4, 6):
        for lr_ in (0.03, 0.05, 0.1):
            for n in (200, 500):
                p = dict(XGB, max_depth=depth, learning_rate=lr_, n_estimators=n)
                pv = run_xgb(X, Ym, tr, va, 42, params=p)
                grid.append((float(np.sqrt(np.mean((pv - Ym[va]) ** 2))), depth, lr_, n))
    grid.sort()
    _, depth, lr_, n = grid[0]
    best = dict(XGB, max_depth=depth, learning_rate=lr_, n_estimators=n)
    res = {"grid": grid, "best": dict(max_depth=depth, learning_rate=lr_, n_estimators=n)}
    for s in SEEDS:
        p = run_xgb(X, Ym, tr, te, s, params=best)
        q = run_xgb(X, Ym, tr, te, s, quantile=True, params=best)
        res[f"s{s}"] = dict(point=point_metrics(p, Ym[te]), prob=prob_metrics(q, Ym[te]))
        np.savez_compressed(f"{P2}/xgbtuned_s{s}.npz", p=p, q=q)
    json.dump(res, open(f"{P2}/xgbtune.json", "w"), indent=1)
    print("xgbtune best", res["best"], flush=True)



def job_lvl(seed, context="main", fold=None):
    """TFT-lite with the same level adjustment as the level-adjusted XGBoost: net-load input and target
    are expressed as deviations from the last-168 h mean net load, which is added back to the forecast."""
    tag = f"tftlvl_s{seed}" if context == "main" else (f"cvtftlvl_f{fold}_s{seed}" if context == "cv" else f"scentftlvl_{context}_s{seed}")
    if os.path.exists(f"{P2}/{tag}.json"):
        return
    if context in ("main", "cv"):
        df_in = df_true = add_cal(load(f"{OUT}/pwalugu_synthetic_dataset.csv"))
    else:
        df_in, df_true = scenario_df(context)
        df_in, df_true = add_cal(df_in), add_cal(df_true)
    Xh, Xf, Ym, Yt, st = windows(df_in, df_true, HIST_FEATURES)
    if context == "cv":
        tr, va, te = cv_split(len(Ym), fold)
    else:
        tr, va, te = split(len(Ym))
        if context.startswith("hist"):
            tr = tr[-int(context[4:]):]
    L = Xh[:, :, 0].mean(1)
    Xh = Xh.copy(); Xh[:, :, 0] = Xh[:, :, 0] - L[:, None]
    r = train_tft(Xh, Xf, (Ym - L[:, None]).astype(np.float32), tr, va, te, seed)
    q = np.sort(r["q"] + L[te][:, None, None], -1)
    res = point_metrics(q[..., 1], Yt[te]); res.update(prob_metrics(q, Yt[te]))
    res["train_s"] = r["train_s"]; res["epochs"] = r["epochs"]
    json.dump(res, open(f"{P2}/{tag}.json", "w"), indent=1)
    np.savez_compressed(f"{P2}/{tag}.npz", q=q, y=Yt[te], w_hist=r["w_hist"])
    print(tag, round(res["RMSE"], 3), round(res["PICP"], 1), flush=True)

if __name__ == "__main__":
    job = sys.argv[1]
    if job == "scen":
        job_scen(sys.argv[2], int(sys.argv[3]))
    elif job == "cv":
        job_cv(int(sys.argv[2]), int(sys.argv[3]))
    elif job == "nr":
        job_nr(int(sys.argv[2]))
    elif job == "tune":
        job_tune(sys.argv[2], sys.argv[3], int(sys.argv[4]))
    elif job == "xgbtune":
        job_xgbtune()
    elif job == "lvl":
        ctx = sys.argv[3] if len(sys.argv) > 3 else "main"
        job_lvl(int(sys.argv[2]), ctx, int(sys.argv[4]) if len(sys.argv) > 4 else None)
