"""Aggregate all predictions into tables and statistics (results.json)."""
import json, os, glob
import numpy as np
from scipy import stats
from common import point_metrics, prob_metrics, dm_test, SEEDS, HIST_FEATURES, CAL_FEATURES

OUT = os.environ.get("OUT", "out")
P = f"{OUT}/preds"
R = {}


P2 = f"{OUT}/exp2"


def ld(tag):
    if os.path.exists(f"{P}/{tag}.npz"):
        return np.load(f"{P}/{tag}.npz", allow_pickle=True)
    return np.load(f"{P2}/{tag}.npz", allow_pickle=True)


def has(tag):
    return os.path.exists(f"{P}/{tag}.npz") or os.path.exists(f"{P2}/{tag}.npz")


y = ld("persistence")["y"]
# ---------- deterministic baselines ----------
det = {"Persistence": ld("persistence")["p"], "Seasonal naive (weekly)": ld("snaive_weekly")["p"],
       "Holt-Winters": ld("holtwinters")["p"]}
R["det"] = {k: point_metrics(v, y) for k, v in det.items()}

# ---------- stochastic models over seeds ----------
point_models = {"XGBoost": "xgb", "XGBoost-Q (median)": "xgbq", "LSTM ablation": "lstm",
                "TFT-lite w/o VSN": "tft_novsn", "TFT-lite w/o attention": "tft_noattn",
                "TFT-lite": "tft", "XGBoost + NWP": "xgb_nwp", "XGBoost-Q + NWP": "xgbq_nwp",
                "TFT-lite + NWP": "tft_nwp", "N-HiTS": "nf_nhits", "PatchTST": "nf_patchtst",
                "Reference TFT": "nf_tft_ref", "XGBoost (tuned)": "xgbtuned",
                "XGBoost (level-adjusted)": "xgblvl", "TFT-lite (level-adjusted)": "tftlvl"}


def get_point(tag, s):
    d = ld(f"{tag}_s{s}")
    return d["p"] if "p" in d else d["q"][..., 1]


def get_q(tag, s):
    return ld(f"{tag}_s{s}")["q"]


R["seeds"] = {}
R["mean"] = {}
avail = {}
for name, tag in point_models.items():
    ss = [s for s in SEEDS if has(f"{tag}_s{s}")]
    avail[name] = ss
    if not ss:
        continue
    per = {s: point_metrics(get_point(tag, s), y) for s in ss}
    R["seeds"][name] = per
    R["mean"][name] = {m: [float(np.mean([per[s][m] for s in ss])),
                           float(np.std([per[s][m] for s in ss], ddof=1)) if len(ss) > 1 else 0.0]
                       for m in ["RMSE", "MAE", "MAPE", "nRMSE", "R2"]}
    R["mean"][name]["n_seeds"] = len(ss)

# ---------- probabilistic ----------
prob_models = {"XGBoost-Q": "xgbq", "LSTM ablation": "lstm", "TFT-lite w/o VSN": "tft_novsn",
               "TFT-lite w/o attention": "tft_noattn", "TFT-lite": "tft",
               "XGBoost-Q + NWP": "xgbq_nwp", "TFT-lite + NWP": "tft_nwp", "N-HiTS": "nf_nhits",
               "PatchTST": "nf_patchtst", "Reference TFT": "nf_tft_ref", "XGBoost-Q (tuned)": "xgbtuned",
               "XGBoost-Q (level-adjusted)": "xgblvl", "TFT-lite (level-adjusted)": "tftlvl"}
R["prob"] = {}
for name, tag in prob_models.items():
    ss = [s for s in SEEDS if has(f"{tag}_s{s}")]
    if not ss:
        continue
    per = {s: prob_metrics(get_q(tag, s), y) for s in ss}
    R["prob"][name] = {m: [float(np.mean([per[s][m] for s in ss])),
                           float(np.std([per[s][m] for s in ss], ddof=1)) if len(ss) > 1 else 0.0]
                       for m in per[ss[0]]}
    R["prob"][name]["per_seed"] = per

# ---------- DM tests per seed ----------
pairs = [("TFT-lite", "XGBoost"), ("TFT-lite", "LSTM ablation"), ("TFT-lite", "Persistence"),
         ("TFT-lite", "Holt-Winters"), ("TFT-lite", "Seasonal naive (weekly)"), ("TFT-lite", "TFT-lite w/o VSN"),
         ("TFT-lite", "TFT-lite w/o attention"), ("XGBoost", "Persistence"),
         ("TFT-lite + NWP", "TFT-lite"), ("XGBoost + NWP", "XGBoost"),
         ("TFT-lite + NWP", "XGBoost + NWP"), ("TFT-lite", "N-HiTS"), ("TFT-lite", "PatchTST"),
         ("TFT-lite", "Reference TFT"), ("TFT-lite", "XGBoost (tuned)"),
         ("TFT-lite", "XGBoost (level-adjusted)"), ("TFT-lite (level-adjusted)", "XGBoost (level-adjusted)"),
         ("TFT-lite (level-adjusted)", "TFT-lite")]
R["dm"] = {}
for a, b in pairs:
    res = []
    for s in SEEDS:
        def pred(name):
            if name in det:
                return det[name]
            tag = point_models[name]
            if not has(f"{tag}_s{s}"):
                return None
            return get_point(tag, s)
        pa, pb = pred(a), pred(b)
        if pa is None or pb is None:
            continue
        st, p = dm_test(pa - y, pb - y)
        res.append(dict(seed=s, stat=st, p=p))
    if res:
        R["dm"][f"{a} vs {b}"] = dict(per_seed=res,
                                       n_sig=int(sum(r["p"] < 0.05 for r in res)),
                                       n=len(res),
                                       p_median=float(np.median([r["p"] for r in res])),
                                       p_max=float(np.max([r["p"] for r in res])),
                                       stat_median=float(np.median([r["stat"] for r in res])))

# paired comparison across seeds (RMSE)
R["paired"] = {}
for a, b in [("TFT-lite", "XGBoost"), ("TFT-lite", "LSTM ablation"),
             ("TFT-lite", "TFT-lite w/o VSN"), ("TFT-lite", "TFT-lite w/o attention"),
             ("TFT-lite + NWP", "TFT-lite"), ("TFT-lite", "XGBoost (tuned)"),
             ("TFT-lite", "XGBoost (level-adjusted)"), ("TFT-lite (level-adjusted)", "XGBoost (level-adjusted)"),
             ("TFT-lite (level-adjusted)", "TFT-lite")]:
    if a in R["seeds"] and b in R["seeds"]:
        ss = sorted(set(R["seeds"][a]) & set(R["seeds"][b]))
        if len(ss) >= 2:
            ra = np.array([R["seeds"][a][s]["RMSE"] for s in ss])
            rb = np.array([R["seeds"][b][s]["RMSE"] for s in ss])
            t, p = stats.ttest_rel(ra, rb)
            R["paired"][f"{a} vs {b}"] = dict(t=float(t), p=float(p), n=len(ss),
                                              wins_a=int((ra < rb).sum()),
                                              mean_diff=float((ra - rb).mean()))

# ---------- moving-block bootstrap CI of the RMSE difference (seed-averaged) ----------
R["bootstrap"] = {}
rng_b = np.random.default_rng(1)
for a_, b_ in [("TFT-lite", "XGBoost"), ("TFT-lite", "XGBoost (tuned)"), ("TFT-lite", "LSTM ablation"),
               ("TFT-lite", "TFT-lite w/o VSN"), ("TFT-lite", "TFT-lite w/o attention"),
               ("TFT-lite", "N-HiTS"), ("TFT-lite", "PatchTST"), ("TFT-lite", "Reference TFT"),
               ("TFT-lite + NWP", "TFT-lite"), ("TFT-lite + NWP", "XGBoost + NWP"),
               ("TFT-lite", "XGBoost (level-adjusted)"), ("TFT-lite (level-adjusted)", "XGBoost (level-adjusted)"),
               ("TFT-lite (level-adjusted)", "TFT-lite")]:
    ss = sorted(set(avail.get(a_, [])) & set(avail.get(b_, [])))
    if not ss:
        continue
    ea = np.stack([(get_point(point_models[a_], s) - y) ** 2 for s in ss])   # seeds x days x 24
    eb = np.stack([(get_point(point_models[b_], s) - y) ** 2 for s in ss])
    n, blk = ea.shape[1], 7
    diffs = []
    for _ in range(2000):
        starts = rng_b.integers(0, n - blk + 1, size=int(np.ceil(n / blk)))
        idx = np.concatenate([np.arange(s0, s0 + blk) for s0 in starts])[:n]
        ra = np.sqrt(ea[:, idx].mean((1, 2))); rb = np.sqrt(eb[:, idx].mean((1, 2)))
        diffs.append((ra - rb).mean())
    obs = float((np.sqrt(ea.mean((1, 2))) - np.sqrt(eb.mean((1, 2)))).mean())
    R["bootstrap"][f"{a_} vs {b_}"] = dict(diff=obs, lo=float(np.percentile(diffs, 2.5)),
                                           hi=float(np.percentile(diffs, 97.5)), n_seeds=len(ss))

# ---------- per-horizon RMSE ----------
R["per_hour"] = {}
for name in ["Persistence", "Holt-Winters"]:
    R["per_hour"][name] = np.sqrt(((det[name] - y) ** 2).mean(0)).tolist()
for name in ["XGBoost", "LSTM ablation", "TFT-lite", "TFT-lite + NWP", "XGBoost + NWP", "N-HiTS",
             "Reference TFT", "PatchTST"]:
    tag = point_models[name]
    ss = avail.get(name, [])
    if ss:
        R["per_hour"][name] = np.mean([np.sqrt(((get_point(tag, s) - y) ** 2).mean(0)) for s in ss],
                                      0).tolist()

# ---------- interpretability (TFT-lite) ----------
R["interp"] = {}
for tag, label in [("tft", "TFT-lite"), ("tft_nwp", "TFT-lite + NWP")]:
    ws, wf = [], []
    for s in SEEDS:
        if os.path.exists(f"{P}/{tag}_s{s}.npz"):
            d = ld(f"{tag}_s{s}")
            ws.append(d["w_hist"].mean((0, 1))); wf.append(d["w_fut"].mean((0, 1)))
    if not ws:
        continue
    ws, wf = np.array(ws), np.array(wf)
    rho = [stats.spearmanr(ws[i], ws[j])[0] for i in range(len(ws)) for j in range(i + 1, len(ws))]
    R["interp"][label] = dict(hist_mean=ws.mean(0).tolist(), hist_sd=ws.std(0, ddof=1).tolist()
                              if len(ws) > 1 else None,
                              fut_mean=wf.mean(0).tolist(),
                              hist_seed42=ws[SEEDS.index(42) if len(ws) == len(SEEDS) else 0].tolist(),
                              spearman_mean=float(np.mean(rho)) if rho else None,
                              spearman_min=float(np.min(rho)) if rho else None)
    if os.path.exists(f"{P}/{tag}_s42.npz"):
        d = ld(f"{tag}_s42")
        a = d["attn"]  # (24, 192)
        Tn = a.shape[1]
        ent = []
        for t in range(a.shape[0]):
            valid = 168 + t + 1
            p = a[t, :valid] / a[t, :valid].sum()
            ent.append(float(-(p * np.log(p + 1e-12)).sum() / np.log(valid)))
        hist_mass = float(a[:, :168].sum(1).mean())
        uniform_hist = float(np.mean([168 / (168 + t + 1) for t in range(24)]))
        # attention on same-hour lags: for forecast step t, history index of lag 24 h and 168 h
        lag24 = float(np.mean([a[t, 168 + t - 24] for t in range(24)]))
        lag168 = float(np.mean([a[t, t] for t in range(24)]))
        unif = float(np.mean([1 / (168 + t + 1) for t in range(24)]))
        R["interp"][label].update(attn_entropy_ratio_mean=float(np.mean(ent)),
                                  attn_hist_mass=hist_mass, attn_hist_mass_uniform=uniform_hist,
                                  attn_lag24=lag24, attn_lag168=lag168, attn_uniform=unif,
                                  attn_top_lags=[int(168 - i) for i in np.argsort(a[:, :168].mean(0))[::-1][:6]])
    j = f"{P}/{tag}_s42.json"
    if os.path.exists(j):
        R["interp"][label]["perm"] = json.load(open(j)).get("perm")

# ---------- cost ----------
R["cost"] = {}
for tag in ["tft", "tft_novsn", "tft_noattn", "lstm", "tft_nwp"]:
    js = [json.load(open(f)) for f in glob.glob(f"{P}/{tag}_s*.json")
          if not f.endswith("_nwp_s42.json") or tag == "tft_nwp"]
    js = [x for x in js if (x["nwp"] == (tag == "tft_nwp"))]
    if js:
        R["cost"][tag] = dict(params=js[0]["params"],
                              train_s=float(np.mean([x["train_s"] for x in js])),
                              epochs=float(np.mean([x["epochs"] for x in js])),
                              infer_ms_per_day=float(np.mean([1000 * x["infer_s"] / len(y) for x in js])),
                              crossing=float(np.mean([x["crossing_frac"] for x in js])))
if os.path.exists(f"{P}/xgb_meta.json"):
    R["cost"]["xgb_meta"] = json.load(open(f"{P}/xgb_meta.json"))

# ---------- SHAP ----------
for nm in ["shap", "shap_nwp"]:
    if os.path.exists(f"{P}/{nm}.npz"):
        d = ld(nm)
        feats = list(d["features"])
        R[nm] = {}
        for h in [3, 7, 12, 15, 19, 21]:
            v = d[f"h{h:02d}"]
            o = np.argsort(v)[::-1][:8]
            R[nm][f"h{h:02d}"] = [(feats[i], float(v[i])) for i in o]

R["test_mean_abs_netload"] = float(np.mean(np.abs(y)))
R["test_days"] = int(len(y))
json.dump(R, open(f"{OUT}/results.json", "w"), indent=1)
print(json.dumps({k: R[k] for k in ["det", "mean"]}, indent=1))
print(json.dumps(R["dm"], indent=0)[:3000])
