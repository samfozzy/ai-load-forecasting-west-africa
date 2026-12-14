"""Summaries of the second-round experiments: scenarios, rolling-origin CV, tuning, non-redundant inputs."""
import json, glob, os
import numpy as np
from common import point_metrics, prob_metrics

P, P2 = "out/preds", "out/exp2"
y = np.load(f"{P}/persistence.npz")["y"]
sn = np.load(f"{P}/snaive_weekly.npz")["p"]
MODELS = ["TFT-lite", "XGBoost", "XGBoost-Q", "Persistence", "Seasonal naive"]
S = {}


def ms(v):
    v = np.asarray(v, float)
    return [float(v.mean()), float(v.std(ddof=1)) if len(v) > 1 else 0.0, int(len(v))]


# main split, same three seeds as the scenarios
base = {"TFT-lite": [], "XGBoost": [], "XGBoost-Q": []}
rmse_sn = point_metrics(sn, y)["RMSE"]
for s in [42, 7, 123]:
    base["TFT-lite"].append(point_metrics(np.load(f"{P}/tft_s{s}.npz")["q"][..., 1], y))
    base["XGBoost"].append(point_metrics(np.load(f"{P}/xgb_s{s}.npz")["p"], y))
    base["XGBoost-Q"].append(point_metrics(np.load(f"{P}/xgbq_s{s}.npz")["q"][..., 1], y))
S["base"] = {n: {"RMSE": ms([r["RMSE"] for r in v]), "MAE": ms([r["MAE"] for r in v]),
                 "skill": ms([100 * (1 - r["RMSE"] / rmse_sn) for r in v])} for n, v in base.items()}
S["base"]["Seasonal naive"] = {"RMSE": [rmse_sn, 0, 1]}
lv = [point_metrics(np.load(f"{P2}/xgblvl_s{x}.npz")["p"], y) for x in [42, 7, 123] if os.path.exists(f"{P2}/xgblvl_s{x}.npz")]
if lv:
    S["base"]["XGBoost (level-adjusted)"] = {"RMSE": ms([r["RMSE"] for r in lv]), "skill": ms([100 * (1 - r["RMSE"] / rmse_sn) for r in lv])}
tl = [point_metrics(np.load(f"{P2}/tftlvl_s{x}.npz")["q"][..., 1], y) for x in [42, 7, 123] if os.path.exists(f"{P2}/tftlvl_s{x}.npz")]
if tl:
    S["base"]["TFT-lite (level-adjusted)"] = {"RMSE": ms([r["RMSE"] for r in tl]), "skill": ms([100 * (1 - r["RMSE"] / rmse_sn) for r in tl])}
S["base"]["Persistence"] = {"RMSE": [point_metrics(np.load(f"{P}/persistence.npz")["p"], y)["RMSE"], 0, 1]}
for sc in ["hist365", "hist180", "hist90", "noise", "shift", "highpv", "south"]:
    runs = [json.load(open(f)) for f in sorted(glob.glob(f"{P2}/scen_{sc}_s*.json"))]
    if not runs:
        continue
    S[sc] = {}
    for n in MODELS:
        d = {m: ms([r[n][m] for r in runs]) for m in ["RMSE", "MAE", "R2"]}
        d["skill"] = ms([100 * (1 - r[n]["RMSE"] / r["Seasonal naive"]["RMSE"]) for r in runs])
        if "PICP" in runs[0][n]:
            for m in ["PICP", "Pinball", "Winkler", "Cover_hi"]:
                d[m] = ms([r[n][m] for r in runs])
        S[sc][n] = d
    lv = [json.load(open(f)) for f in sorted(glob.glob(f"{P2}/scenlvl_{sc}_s*.json"))]
    if lv:
        S[sc]["XGBoost (level-adjusted)"] = {"RMSE": ms([r["point"]["RMSE"] for r in lv]),
                                             "skill": ms([100 * (1 - r["point"]["RMSE"] / rr["Seasonal naive"]["RMSE"]) for r, rr in zip(lv, runs)]),
                                             "PICP": ms([r["q"]["PICP"] for r in lv])}
    tl = [json.load(open(f)) for f in sorted(glob.glob(f"{P2}/scentftlvl_{sc}_s*.json"))]
    if tl:
        S[sc]["TFT-lite (level-adjusted)"] = {"RMSE": ms([r["RMSE"] for r in tl]), "PICP": ms([r["PICP"] for r in tl]),
                                              "skill": ms([100 * (1 - r["RMSE"] / runs[0]["Seasonal naive"]["RMSE"]) for r in tl])}
json.dump(S, open("out/scenario_summary.json", "w"), indent=1)

CV = {}
for f in range(4):
    runs = [json.load(open(x)) for x in sorted(glob.glob(f"{P2}/cv_f{f}_s*.json")) if not x.endswith("_meta.json")]
    if not runs:
        continue
    meta = json.load(open(sorted(glob.glob(f"{P2}/cv_f{f}_s*_meta.json"))[0]))
    CV[f] = {"meta": meta}
    for n in MODELS:
        d = {m: ms([r[n][m] for r in runs]) for m in ["RMSE", "MAE", "R2"]}
        if "PICP" in runs[0][n]:
            for m in ["PICP", "Pinball", "Cover_hi"]:
                d[m] = ms([r[n][m] for r in runs])
        CV[f][n] = d
    lv = [json.load(open(x)) for x in sorted(glob.glob(f"{P2}/cvlvl_f{f}_s*.json"))]
    if lv:
        CV[f]["XGBoost (level-adjusted)"] = {"RMSE": ms([r["point"]["RMSE"] for r in lv]), "PICP": ms([r["q"]["PICP"] for r in lv])}
        CV[f]["XGBoost-Q (level-adjusted)"] = {"RMSE": ms([r["q"]["RMSE"] for r in lv]), "PICP": ms([r["q"]["PICP"] for r in lv]),
                                               "Pinball": ms([r["q"]["Pinball"] for r in lv])}
    tl = [json.load(open(x)) for x in sorted(glob.glob(f"{P2}/cvtftlvl_f{f}_s*.json"))]
    if tl:
        CV[f]["TFT-lite (level-adjusted)"] = {"RMSE": ms([r["RMSE"] for r in tl]), "PICP": ms([r["PICP"] for r in tl]),
                                              "Pinball": ms([r["Pinball"] for r in tl])}
# pooled over folds: mean of per-seed means and paired difference TFT-lite - XGBoost per fold and seed
pooled = {}
diffs = []
for n in MODELS:
    vals = [json.load(open(x))[n]["RMSE"] for x in sorted(glob.glob(f"{P2}/cv_f*_s*.json")) if not x.endswith("_meta.json")]
    pooled[n] = ms(vals)
for x in sorted(glob.glob(f"{P2}/cv_f*_s*.json")):
    if x.endswith("_meta.json"):
        continue
    r = json.load(open(x)); diffs.append(r["TFT-lite"]["RMSE"] - r["XGBoost"]["RMSE"])
for n in ["XGBoost (level-adjusted)", "XGBoost-Q (level-adjusted)", "TFT-lite (level-adjusted)"]:
    v = [CV[f][n]["RMSE"][0] for f in CV if isinstance(f, int) and n in CV[f]]
    if len(v) == 4:
        pooled[n] = [float(np.mean(v)), 0.0, 4]
CV["pooled"] = pooled
CV["tft_minus_xgb"] = dict(mean=float(np.mean(diffs)) if diffs else None, n=len(diffs),
                           wins_tft=int(np.sum(np.array(diffs) < 0)))
if len(diffs) > 2:
    from scipy import stats
    CV["tft_minus_xgb"]["p_t"] = float(stats.ttest_1samp(diffs, 0).pvalue)
json.dump(CV, open("out/cv_summary.json", "w"), indent=1)

T = {}
for x in sorted(glob.glob(f"{P2}/tune_*.json")):
    T[os.path.basename(x)[:-5]] = json.load(open(x))
if os.path.exists(f"{P2}/xgbtune.json"):
    T["xgbtune"] = json.load(open(f"{P2}/xgbtune.json"))
json.dump(T, open("out/tune_summary.json", "w"), indent=1)

NR = [json.load(open(x)) for x in sorted(glob.glob(f"{P2}/nr_s*.json")) if "interp" not in x]
json.dump(NR, open("out/nr_summary.json", "w"), indent=1)
print("scenarios:", {k: {n: round(v[n]["RMSE"][0], 3) for n in v if "RMSE" in v[n]} for k, v in S.items()})
print("cv:", {k: {n: round(v[n]["RMSE"][0], 3) for n in MODELS if n in v} for k, v in CV.items() if isinstance(k, int)})
print("cv diff:", CV["tft_minus_xgb"])
