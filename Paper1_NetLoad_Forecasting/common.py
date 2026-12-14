"""Shared windowing, splitting and metric utilities."""
import numpy as np
import pandas as pd

LOOKBACK, HORIZON = 168, 24
HIST_FEATURES = ["net_load_mw", "pv_mw", "demand_mw", "ghi_wm2", "t_amb_c",
                 "clearness_index", "bess_soc_mwh"]
HIST_LABELS = ["Net load", "PV output", "Demand", "GHI", "Ambient temp.",
               "Clearness index", "BESS SoC"]
CAL_FEATURES = ["hour_sin", "hour_cos", "dow_sin", "dow_cos", "month_sin", "month_cos",
                "is_weekend"]
CAL_LABELS = ["Hour (sin)", "Hour (cos)", "Weekday (sin)", "Weekday (cos)",
              "Month (sin)", "Month (cos)", "Weekend flag"]
NWP_FEATURE = "ghi_fc_wm2"
SEEDS = [7, 42, 123, 2024, 31415, 1, 99, 777, 1234, 8888]
QUANTILES = (0.1, 0.5, 0.9)


def load(path):
    df = pd.read_csv(path, parse_dates=["timestamp"])
    df["hour_sin"] = np.sin(2 * np.pi * df.hour / 24)
    df["hour_cos"] = np.cos(2 * np.pi * df.hour / 24)
    df["dow_sin"] = np.sin(2 * np.pi * df.dow / 7)
    df["dow_cos"] = np.cos(2 * np.pi * df.dow / 7)
    df["month_sin"] = np.sin(2 * np.pi * df.month / 12)
    df["month_cos"] = np.cos(2 * np.pi * df.month / 12)
    return df


def windows(df, nwp=False):
    """One sample per day: history = 168 h ending at 24:00 of day D,
    target = 24 hourly net-load values of day D+1."""
    fut_cols = CAL_FEATURES + ([NWP_FEATURE] if nwp else [])
    H = df[HIST_FEATURES].values.astype(np.float32)
    F = df[fut_cols].values.astype(np.float32)
    y = df["net_load_mw"].values.astype(np.float32)
    n_days = len(df) // 24
    Xh, Xf, Y, start = [], [], [], []
    for d in range(7, n_days - 1):
        e = (d + 1) * 24
        Xh.append(H[e - LOOKBACK:e]); Xf.append(F[e:e + HORIZON])
        Y.append(y[e:e + HORIZON]); start.append(e)
    return np.stack(Xh), np.stack(Xf), np.stack(Y), np.array(start)


def split(n, tr=0.70, va=0.15):
    a, b = int(n * tr), int(n * tr) + int(n * va)
    return np.arange(0, a), np.arange(a, b), np.arange(b, n)


def tabular(df, nwp=False):
    """Engineered features for XGBoost, one row per forecast day."""
    nl, pv, dm = df.net_load_mw.values, df.pv_mw.values, df.demand_mw.values
    soc, kt, ta = df.bess_soc_mwh.values, df.clearness_index.values, df.t_amb_c.values
    n_days = len(df) // 24
    rows, Y = [], []
    for d in range(7, n_days - 1):
        e = (d + 1) * 24
        f = {
            "netload_24h_mean": nl[e - 24:e].mean(), "netload_24h_std": nl[e - 24:e].std(),
            "netload_24h_min": nl[e - 24:e].min(), "netload_24h_max": nl[e - 24:e].max(),
            "netload_168h_mean": nl[e - 168:e].mean(), "netload_168h_std": nl[e - 168:e].std(),
            "pv_24h_mean": pv[e - 24:e].mean(), "demand_24h_mean": dm[e - 24:e].mean(),
            "soc_last": soc[e - 1], "kt_24h_mean": kt[e - 24:e].mean(),
            "tamb_24h_mean": ta[e - 24:e].mean(),
            "month": df.month.values[e], "dow_next": df.dow.values[e],
            "weekend_next": df.is_weekend.values[e],
        }
        for h in range(24):
            f[f"netload_lag24_h{h:02d}"] = nl[e - 24 + h]
            f[f"netload_lag168_h{h:02d}"] = nl[e - 168 + h]
        if nwp:
            g = df[NWP_FEATURE].values[e:e + 24]
            f["ghi_fc_daysum"] = g.sum()
            for h in range(24):
                f[f"ghi_fc_h{h:02d}"] = g[h]
        rows.append(f); Y.append(nl[e:e + 24])
    return pd.DataFrame(rows), np.stack(Y)


# ---------------- metrics ----------------
def point_metrics(p, y):
    e = p - y
    return dict(RMSE=float(np.sqrt(np.mean(e ** 2))), MAE=float(np.mean(np.abs(e))),
                MAPE=float(100 * np.mean(np.abs(e) / np.maximum(np.abs(y), 1e-3))),
                nRMSE=float(100 * np.sqrt(np.mean(e ** 2)) / np.mean(np.abs(y))),
                R2=float(1 - np.sum(e ** 2) / np.sum((y - y.mean()) ** 2)))


def pinball(q_pred, y, qs=QUANTILES):
    out = []
    for i, q in enumerate(qs):
        u = y - q_pred[..., i]
        out.append(np.mean(np.maximum(q * u, (q - 1) * u)))
    return float(np.mean(out))


def prob_metrics(q_pred, y, alpha=0.2):
    lo, md, hi = q_pred[..., 0], q_pred[..., 1], q_pred[..., 2]
    inside = (y >= lo) & (y <= hi)
    width = hi - lo
    wink = width + (2 / alpha) * (lo - y) * (y < lo) + (2 / alpha) * (y - hi) * (y > hi)
    return dict(PICP=float(100 * inside.mean()), MPIW=float(width.mean()),
                Pinball=pinball(q_pred, y), Winkler=float(wink.mean()),
                Cover_lo=float(100 * (y < lo).mean()), Cover_hi=float(100 * (y > hi).mean()))


def dm_test(e1, e2):
    """Diebold-Mariano test with the Harvey-Leybourne-Newbold small-sample
    correction. Loss differential = squared error, aggregated to one value per
    forecast day (non-overlapping daily issues), so h = 1 and no HAC lags are
    needed. Positive statistic -> model 1 has larger loss. Returns (stat, p)."""
    from scipy import stats
    d = (e1 ** 2 - e2 ** 2).mean(axis=1)
    n = len(d)
    dbar = d.mean()
    var = d.var(ddof=0) / n
    dm = dbar / np.sqrt(var)
    hln = dm * np.sqrt((n + 1 - 2 + 0) / n)   # h = 1: sqrt((n+1-2h+h(h-1)/n)/n)
    p = 2 * stats.t.sf(abs(hln), df=n - 1)
    return float(hln), float(p)
