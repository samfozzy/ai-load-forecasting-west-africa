"""Second-round figures: calibration (Fig 8), robustness (Fig 9), BESS scheduling (Fig 10)."""
import json, os, glob
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

OUT = "out"; FIG = f"{OUT}/figs"; P2 = f"{OUT}/exp2"
C = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"
plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 8.5, "axes.titlesize": 9, "axes.labelsize": 8.5,
    "xtick.labelsize": 8, "ytick.labelsize": 8, "legend.fontsize": 7.8,
    "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2, "ytick.color": INK2,
    "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True,
    "grid.color": GRID, "grid.linewidth": 0.6, "axes.axisbelow": True,
    "lines.linewidth": 1.6, "legend.frameon": False, "savefig.dpi": 600,
})
# fixed colour per model across all figures (colour follows the entity)
MC = {"TFT-lite": C[0], "XGBoost": C[1], "XGBoost-Q": C[3], "N-HiTS": C[2], "Reference TFT": C[6],
      "XGBoost (level-adjusted)": C[7], "XGBoost-Q (level-adjusted)": C[7], "TFT-lite (level-adjusted)": C[5],
      "PatchTST": C[4], "Seasonal naive": INK2, "LSTM ablation": C[7], "Persistence": "#999999"}
MK = {"TFT-lite": "o", "XGBoost": "s", "XGBoost-Q": "D", "XGBoost (level-adjusted)": "s", "XGBoost-Q (level-adjusted)": "D",
      "TFT-lite (level-adjusted)": "o", "N-HiTS": "^", "Reference TFT": "v",
      "PatchTST": "P", "Seasonal naive": "x", "LSTM ablation": "*"}


def save(fig, name):
    fig.savefig(f"{FIG}/{name}.png", bbox_inches="tight", dpi=600)
    fig.savefig(f"{FIG}/{name}.pdf", bbox_inches="tight")
    plt.close(fig)


def panel(ax, s):
    ax.text(-0.13, 1.04, s, transform=ax.transAxes, fontsize=10, fontweight="bold", color=INK)


# ---------------- Fig 8: calibration ----------------
cal = json.load(open(f"{OUT}/calib.json"))
fig, axs = plt.subplots(1, 2, figsize=(7.1, 2.9), gridspec_kw=dict(width_ratios=[1, 1.6]))
ax = axs[0]
ax.plot([0, 1], [0, 1], color=INK2, lw=0.9, ls=":", label="Ideal")
for name in ["TFT-lite", "XGBoost-Q", "XGBoost-Q (level-adjusted)", "N-HiTS", "Reference TFT", "PatchTST"]:
    if name in cal:
        r = cal[name]["reliability"]
        ax.plot([0.1, 0.5, 0.9], r, marker=MK[name], color=MC[name], ms=5, lw=1.3, label=name)
ax.set_xlabel("Nominal quantile level"); ax.set_ylabel("Observed frequency $y \\leq \\hat{y}^{(q)}$")
ax.set_xticks([0.1, 0.5, 0.9]); ax.set_xlim(0, 1); ax.set_ylim(0, 1)
ax.legend(loc="upper left", fontsize=6.8)
panel(ax, "(a)")
ax = axs[1]
conds = [("cov_cloudy", "Cloudy\ndays"), ("cov_medium", "Medium\ndays"), ("cov_clear", "Clear\ndays"),
         ("cov_low", "Low\nnet load"), ("cov_mid", "Mid\nnet load"), ("cov_high", "High\nnet load"),
         ("cov_peak10", "Top 10%\nhours")]
names = [n for n in ["TFT-lite", "XGBoost-Q", "XGBoost-Q (level-adjusted)", "N-HiTS", "Reference TFT"] if n in cal]
w = 0.8 / len(names)
x = np.arange(len(conds))
for i, n in enumerate(names):
    v = [cal[n][k] for k, _ in conds]
    ax.bar(x + (i - (len(names) - 1) / 2) * w, v, width=w * 0.9, color=MC[n], label=n,
           edgecolor="white", linewidth=0.6)
ax.axhline(80, color=INK, lw=0.9, ls="--")
ax.text(len(conds) - 0.5, 81.5, "Nominal 80%", ha="right", fontsize=7, color=INK)
ax.set_xticks(x); ax.set_xticklabels([l for _, l in conds], fontsize=7)
ax.set_ylabel("Coverage of 80% interval (%)"); ax.set_ylim(0, 100)
ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.2), ncol=3, fontsize=6.8)
panel(ax, "(b)")
fig.tight_layout()
save(fig, "Fig8_calibration")

# ---------------- Fig 9: robustness ----------------
def load_runs(pattern):
    return [json.load(open(f)) for f in sorted(glob.glob(f"{P2}/{pattern}")) if not f.endswith("_meta.json")]


fig, axs = plt.subplots(1, 2, figsize=(7.1, 3.4), gridspec_kw=dict(width_ratios=[1, 1.35]))
ax = axs[0]
folds = ["Jan–Mar", "Apr–Jun", "Jul–Sep", "Oct–Dec"]
cvm = ["TFT-lite", "TFT-lite (level-adjusted)", "XGBoost", "XGBoost (level-adjusted)", "Seasonal naive"]
CVS = json.load(open(f"{OUT}/cv_summary.json"))
for j, n in enumerate(cvm):
    if any(n not in CVS[str(f)] for f in range(4)):
        continue
    mu = [CVS[str(f)][n]["RMSE"][0] for f in range(4)]; sd = [CVS[str(f)][n]["RMSE"][1] for f in range(4)]
    off = (j - 2) * 0.07
    ax.errorbar(np.arange(4) + off, mu, yerr=sd, marker=MK[n], color=MC[n], ms=5, lw=1.3, capsize=2,
                ls="--" if "level" in n else "-", mfc="white" if "level" in n else MC[n],
                label=n.replace(" (median)", ""))
folds = ["Jan–Mar", "Apr–Jun", "Jul–Sep", "Oct–Dec"]
ax.set_xticks(range(4)); ax.set_xticklabels(folds, fontsize=6.8)
ax.set_ylabel("RMSE (MW)"); ax.set_xlabel("Test fold (91 days each, final simulated year)")
ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.24), ncol=2, fontsize=6.4)
panel(ax, "(a)")
ax = axs[1]
scen = [("base", "Main split"), ("hist365", "365 d history"), ("hist180", "180 d history"),
        ("hist90", "90 d history"), ("noise", "Noise + gaps"), ("shift", "+10% demand shift"),
        ("highpv", "100 MWp PV"), ("south", "Southern site")]
sm = ["TFT-lite", "TFT-lite (level-adjusted)", "XGBoost", "XGBoost (level-adjusted)"]
S = json.load(open(f"{OUT}/scenario_summary.json"))
yy = np.arange(len(scen))[::-1]
h = 0.2
for j, n in enumerate(sm):
    v = [S[k][n]["skill"][0] if n in S[k] else np.nan for k, _ in scen]
    e = [S[k][n]["skill"][1] if n in S[k] else 0 for k, _ in scen]
    ax.barh(yy + (1.5 - j) * h, v, height=h * 0.92, xerr=e, color=MC[n], label=n, edgecolor="white",
            linewidth=0.5, error_kw=dict(lw=0.8, capsize=1.5, ecolor=INK2))
ax.axvline(0, color=INK, lw=0.9)
ax.set_yticks(yy); ax.set_yticklabels([l for _, l in scen], fontsize=7.4)
ax.set_xlabel("RMSE skill vs seasonal naive (%)")
ax.legend(loc="upper left", fontsize=6.6)
panel(ax, "(b)")
fig.tight_layout()
save(fig, "Fig9_robustness")

# ---------------- Fig 10: BESS scheduling ----------------
D = json.load(open(f"{OUT}/dispatch.json"))
cfg = "15 MW / 25 MWh (design)"
order = ["Perfect forecast", "TFT-lite", "TFT-lite (level-adjusted)", "Reference TFT", "N-HiTS", "XGBoost-Q",
         "XGBoost-Q (level-adjusted)", "XGBoost + margin", "XGBoost (level-adjusted) + margin",
         "Seasonal naive + margin", "Persistence + margin"]
order = [o for o in order if o in D[cfg]]
fig, axs = plt.subplots(1, 2, figsize=(7.1, 3.0), sharey=True)
yy = np.arange(len(order))[::-1]
col = lambda o: MC.get(o.replace(" + margin", ""), INK2) if o != "Perfect forecast" else "#bbbbbb"
ax = axs[0]
cr, cs = D["assumptions"]["reserve_cost"], D["assumptions"]["shortfall_cost"]
r0 = D[cfg]["Perfect forecast"]["reserve_mwh"][0]
res = [cr * (D[cfg][o]["reserve_mwh"][0] - r0) for o in order]
sh = [cs * D[cfg][o]["short_mwh"][0] for o in order]
ax.barh(yy, res, color=[col(o) for o in order], height=0.62, edgecolor="white", linewidth=0.6,
        label="Extra reserve booked")
ax.barh(yy, sh, left=res, color="white", height=0.62, edgecolor=[col(o) for o in order], linewidth=1.0,
        hatch="////", label="Shortfall")
for i, o in enumerate(order):
    ax.text(res[i] + sh[i] + 40, yy[i], f"{res[i] + sh[i]:,.0f}", va="center", fontsize=7, color=INK)
ax.set_yticks(yy); ax.set_yticklabels(order, fontsize=7.4)
ax.set_xlabel("Cost above perfect forecast (USD/day)")
ax.set_xlim(0, max(r + q for r, q in zip(res, sh)) * 1.5)
ax.legend(loc="center right", fontsize=6.8)
panel(ax, "(a)")
ax = axs[1]
exc = [D[cfg][o]["peak"][0] - D[cfg][o]["peak_oracle"][0] for o in order]
ax.barh(yy, exc, color=[col(o) for o in order], height=0.62, edgecolor="white", linewidth=0.6)
for i, o in enumerate(order):
    ax.text(exc[i] + 0.03, yy[i], f"{exc[i]:.2f}", va="center", fontsize=7, color=INK)
ax.set_xlabel("Evening peak above perfect forecast (MW)")
panel(ax, "(b)")
fig.tight_layout()
save(fig, "Fig10_dispatch")
print("figures done")
