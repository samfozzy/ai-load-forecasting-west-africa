"""Calibration diagnostics: quantile reliability, conditional coverage, extreme-error behaviour."""
import json, os
import numpy as np
from common import load, windows, split, SEEDS

P = "out/preds"; P2 = "out/exp2"
df = load("out/pwalugu_synthetic_dataset.csv")
Xh, Xf, Y, st = windows(df)
tr, va, te = split(len(Y))
y = np.load(f"{P}/persistence.npz")["y"]
kt_day = np.array([df.clearness_index.values[s:s + 24][7:17].mean() for s in st[te]])
cl_t = np.quantile(kt_day, [1 / 3, 2 / 3])
day_cls = np.digitize(kt_day, cl_t)                       # 0 cloudy, 1 medium, 2 clear
lvl_t = np.quantile(y, [1 / 3, 2 / 3])
lvl = np.digitize(y, lvl_t)                                # hourly net-load tercile
hours = np.tile(np.arange(24), (len(y), 1))


def runs(tag, base=P):
    return [np.load(f"{base}/{tag}_s{s}.npz")["q"] for s in SEEDS if os.path.exists(f"{base}/{tag}_s{s}.npz")]


M = {"TFT-lite": runs("tft"), "XGBoost-Q": runs("xgbq"), "LSTM ablation": runs("lstm"),
     "N-HiTS": runs("nf_nhits", P2), "Reference TFT": runs("nf_tft_ref", P2), "PatchTST": runs("nf_patchtst", P2),
     "XGBoost-Q (level-adjusted)": runs("xgblvl", P2), "TFT-lite (level-adjusted)": runs("tftlvl", P2)}
M = {k: v for k, v in M.items() if v}
R = {}
for name, qs in M.items():
    rel = np.mean([[np.mean(y <= q[..., j]) for j in range(3)] for q in qs], 0)
    cov = lambda mask: float(np.mean([100 * np.mean(((y >= q[..., 0]) & (y <= q[..., 2]))[mask]) for q in qs]))
    above = lambda mask: float(np.mean([100 * np.mean((y > q[..., 2])[mask]) for q in qs]))
    err = np.mean([np.abs(q[..., 1] - y) for q in qs], 0)
    worst_days = np.argsort(err.mean(1))[::-1][:max(1, int(0.05 * len(y)))]
    top_err = err >= np.quantile(err, 0.95)
    peak_hours = y >= np.quantile(y, 0.9)
    exceed_mag = float(np.mean([np.mean((y - q[..., 2])[y > q[..., 2]]) if (y > q[..., 2]).any() else 0 for q in qs]))
    R[name] = dict(
        reliability=rel.tolist(),
        cov_cloudy=cov(day_cls[:, None].repeat(24, 1) == 0), cov_medium=cov(day_cls[:, None].repeat(24, 1) == 1),
        cov_clear=cov(day_cls[:, None].repeat(24, 1) == 2),
        cov_low=cov(lvl == 0), cov_mid=cov(lvl == 1), cov_high=cov(lvl == 2),
        cov_peak10=cov(peak_hours), above_peak10=above(peak_hours),
        cov_worst_days=cov(np.isin(np.arange(len(y)), worst_days)[:, None].repeat(24, 1)),
        cov_top5_err_hours=cov(top_err), exceed_mag_mw=exceed_mag, n_runs=len(qs))
    print(name, {k: (np.round(v, 3).tolist() if isinstance(v, list) else round(v, 2)) for k, v in R[name].items()})
json.dump(R, open("out/calib.json", "w"), indent=1)
