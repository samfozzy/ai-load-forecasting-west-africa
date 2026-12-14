"""Publication figures (PNG 600 dpi + PDF)."""
import json, os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
from common import load, SEEDS, HIST_LABELS, CAL_LABELS, HIST_FEATURES

OUT = os.environ.get("OUT", "out")
FIG = f"{OUT}/figs"
os.makedirs(FIG, exist_ok=True)
P = f"{OUT}/preds"
R = json.load(open(f"{OUT}/results.json"))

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


def save(fig, name):
    fig.savefig(f"{FIG}/{name}.png", bbox_inches="tight", dpi=600)
    fig.savefig(f"{FIG}/{name}.pdf", bbox_inches="tight")
    plt.close(fig)


def panel(ax, s):
    ax.text(-0.11, 1.04, s, transform=ax.transAxes, fontsize=10, fontweight="bold", color=INK)


df = load(f"{OUT}/pwalugu_synthetic_dataset.csv")
ld = lambda t: np.load(f"{P}/{t}.npz", allow_pickle=True)
y = ld("persistence")["y"]
start = ld("tft_s42")["start"]

# ---------------- Fig 1: case-study data ----------------
fig, axs = plt.subplots(1, 2, figsize=(7.1, 2.7), gridspec_kw=dict(width_ratios=[1, 1.25]))
ax = axs[0]
y1 = df.iloc[:8760]
for col, lab, c, ls in [("demand_mw", "Demand", C[0], "-"), ("pv_mw", "PV output", C[1], "--"),
                        ("net_load_mw", "Net load", C[6], "-")]:
    g = y1.groupby("hour")[col]
    m, lo, hi = g.mean(), g.quantile(0.1), g.quantile(0.9)
    ax.fill_between(m.index, lo, hi, color=c, alpha=0.13, lw=0)
    ax.plot(m.index, m, color=c, ls=ls, label=lab)
ax.set_xlabel("Hour of day"); ax.set_ylabel("Power (MW)")
ax.set_xticks([0, 6, 12, 18, 23]); ax.set_xlim(0, 23)
ax.legend(loc="upper left", ncol=1)
panel(ax, "(a)")
ax = axs[1]
daily = df.groupby(df.index // 24).agg(pv=("pv_mw", "sum"), d=("demand_mw", "sum"))
dd = np.arange(len(daily))
ax.plot(dd, daily.pv, color=C[1], lw=0.7, alpha=0.55, label="Daily PV energy")
ax.plot(dd, daily.pv.rolling(15, center=True).mean(), color=C[1], lw=1.8,
        label="15-day rolling mean")
ax.set_xlabel("Day of simulated period"); ax.set_ylabel("Daily PV energy (MWh)")
n = len(daily); a, b = int(0.70 * (n - 8)) + 7, int(0.85 * (n - 8)) + 7
for x0, x1, lab in [(7, a, "Train"), (a, b, "Val."), (b, n, "Test")]:
    ax.axvspan(x0, x1, color=["#f5f5f5", "#ebebeb", "#dcdcdc"][["Train", "Val.", "Test"].index(lab)],
               lw=0, zorder=0)
    ax.text((x0 + x1) / 2, 0.02, lab, transform=ax.get_xaxis_transform(), ha="center",
            va="bottom", color=INK2, fontsize=7.5)
ax.set_xlim(0, n); ax.set_ylim(0, 380)
ax.legend(loc="upper left", ncol=2)
panel(ax, "(b)")
fig.tight_layout()
save(fig, "fig1_case_study_data")

# ---------------- Fig 2: architecture schematic ----------------
fig, ax = plt.subplots(figsize=(7.1, 3.4))
ax.set_xlim(0, 104); ax.set_ylim(0, 50); ax.axis("off")


def box(x, y, w, h, txt, fc="#eef4fc", ec=C[0], fs=6.5):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.35,rounding_size=1.2",
                                fc=fc, ec=ec, lw=1.0))
    ax.text(x + w / 2, y + h / 2, txt, ha="center", va="center", fontsize=fs, color=INK,
            linespacing=1.3)


def arr(x0, y0, x1, y1, c=INK2):
    ax.add_patch(FancyArrowPatch((x0, y0), (x1, y1), arrowstyle="-|>", mutation_scale=8,
                                 lw=0.9, color=c, shrinkA=1, shrinkB=1))


box(0.5, 30, 19, 14, "Observed history\n(168 h × 7)\nnet load, PV,\ndemand, GHI, temp.,\nclearness, SoC",
    fc="#f5f5f5", ec=INK2)
box(0.5, 4, 19, 14, "Known future\n(24 h × 7)\ncalendar inputs\n(+ NWP GHI in the\nsensitivity run)",
    fc="#f5f5f5", ec=INK2)
box(24, 32, 14, 10, "Encoder VSN\nweights $w_{t,i}$", fc="#fdf0e8", ec=C[1])
box(24, 6, 14, 10, "Decoder VSN\nweights $v_{\\tau,j}$", fc="#fdf0e8", ec=C[1])
box(42.5, 32, 12, 10, "LSTM\nencoder")
box(42.5, 6, 12, 10, "LSTM\ndecoder")
box(61, 17, 13, 14, "Gated skip\n(GRN) and\npositional\nembedding")
box(77.5, 17, 11.5, 14, "Masked\nmulti-head\nattention\n$A_{\\tau,s}$", fc="#fdf0e8", ec=C[1])
box(92, 17, 11.5, 14, "GRN and\nquantile\noutputs\n(0.1, 0.5,\n0.9)")
arr(20, 37, 23.6, 37); arr(20, 11, 23.6, 11)
arr(38.4, 37, 42.1, 37); arr(38.4, 11, 42.1, 11)
arr(48.5, 31.6, 48.5, 16.4)
ax.text(47.6, 24, "final state\n$(h, c)$", fontsize=6.6, color=INK2, va="center", ha="right")
arr(54.9, 37, 63, 31.4); arr(54.9, 11, 63, 16.6)
arr(74.4, 24, 77.1, 24); arr(89.4, 24, 91.6, 24)
ax.text(52, 48, "Orange blocks: interpretability outputs (variable-selection weights, attention)",
        fontsize=7.2, color=C[1], ha="center")
save(fig, "fig2_architecture")

# ---------------- Fig 3: example test days ----------------
tq = ld("tft_s42")["q"]; xg = ld("xgb_s42")["p"]; pe = ld("persistence")["p"]
kt_day = np.array([df.clearness_index.values[s:s + 24][6:18].mean() for s in start])
i_clear = int(np.argmax(kt_day)); i_cloud = int(np.argmin(kt_day))
fig, axs = plt.subplots(1, 2, figsize=(7.1, 2.6), sharey=True)
for ax, i, ttl, lab in [(axs[0], i_clear, "Clear-sky test day", "(a)"),
                        (axs[1], i_cloud, "Overcast test day", "(b)")]:
    h = np.arange(24)
    ax.fill_between(h, tq[i, :, 0], tq[i, :, 2], color=C[0], alpha=0.18, lw=0,
                    label="TFT-lite 10–90% interval")
    ax.plot(h, y[i], color=INK, lw=1.8, label="Actual")
    ax.plot(h, tq[i, :, 1], color=C[0], label="TFT-lite median")
    ax.plot(h, xg[i], color=C[1], ls="--", label="XGBoost")
    ax.plot(h, pe[i], color=C[2], ls=":", lw=1.8, label="Persistence")
    date = pd.Timestamp(df.timestamp.values[start[i]]).strftime("%d %b, year %Y").replace("year 2024", "year 1").replace("year 2025", "year 2").replace("year 2026", "year 3")
    ax.set_title(f"{ttl} ({date})", color=INK)
    ax.set_xlabel("Hour of forecast day"); ax.set_xticks([0, 6, 12, 18, 23]); ax.set_xlim(0, 23)
    panel(ax, lab)
axs[0].set_ylabel("Net load (MW)")
axs[1].legend(loc="upper left", fontsize=7.2)
fig.tight_layout()
save(fig, "fig3_example_days")

# ---------------- Fig 4: per-hour RMSE and coverage ----------------
fig, axs = plt.subplots(1, 2, figsize=(7.1, 2.7))
ax = axs[0]
ph = R["per_hour"]
for name, c, ls in [("Persistence", C[2], ":"), ("LSTM ablation", C[3], "-."),
                    ("XGBoost", C[1], "--"), ("TFT-lite", C[0], "-"), ("TFT-lite + NWP", C[6], "-")]:
    if name in ph:
        ax.plot(range(24), ph[name], color=c, ls=ls, label=name, lw=1.9 if name == "TFT-lite" else 1.4)
ax.set_xlabel("Forecast hour"); ax.set_ylabel("RMSE (MW)"); ax.set_xticks([0, 6, 12, 18, 23])
ax.set_xlim(0, 23); ax.set_ylim(0, 6.2); ax.legend(loc="upper left", ncol=2, fontsize=7.0)
panel(ax, "(a)")
ax = axs[1]
for name, tag, c, ls in [("TFT-lite", "tft", C[0], "-"), ("XGBoost-Q", "xgbq", C[1], "--"),
                         ("LSTM ablation", "lstm", C[3], "-.")]:
    cov = np.mean([100 * ((y >= ld(f"{tag}_s{s}")["q"][..., 0]) & (y <= ld(f"{tag}_s{s}")["q"][..., 2])).mean(0)
                   for s in SEEDS if os.path.exists(f"{P}/{tag}_s{s}.npz")], 0)
    ax.plot(range(24), cov, color=c, ls=ls, label=name)
ax.axhline(80, color=INK2, lw=0.9, ls=(0, (4, 3)), label="Nominal 80%")
ax.set_xlabel("Forecast hour"); ax.set_ylabel("Interval coverage (%)")
ax.set_xticks([0, 6, 12, 18, 23]); ax.set_xlim(0, 23); ax.set_ylim(30, 105)
ax.legend(loc="lower left", ncol=2, fontsize=7.0)
panel(ax, "(b)")
fig.tight_layout()
save(fig, "fig4_hourly_error_coverage")

# ---------------- Fig 5: VSN weights vs permutation importance ----------------
it = R["interp"]["TFT-lite"]
PH = json.load(open(f"{OUT}/perm_hourly.json"))["base"]
blue_cmap = matplotlib.colors.LinearSegmentedColormap.from_list(
    "b", ["#ffffff", "#cce3fd", "#84b9f3", "#338ced", "#1b64be", "#0e3d7e"])
fig = plt.figure(figsize=(7.1, 2.9))
gs = fig.add_gridspec(1, 3, width_ratios=[1, 0.82, 1.55], wspace=0.08)
ax0 = fig.add_subplot(gs[0]); ax1 = fig.add_subplot(gs[1], sharey=ax0); ax2 = fig.add_subplot(gs[2])
w = np.array(it["hist_mean"]); sd = np.array(it["hist_sd"])
pm = np.array(PH["single_global"]); psd = np.array(PH["single_global_sd"])
o = np.argsort(w); yy = np.arange(len(w))
ax0.barh(yy, w[o], height=0.6, color=C[0], xerr=sd[o], error_kw=dict(lw=0.8, ecolor=INK2))
ax0.set_yticks(yy); ax0.set_yticklabels([HIST_LABELS[i] for i in o])
ax0.set_xlabel("Mean VSN weight"); ax0.set_xlim(0, 0.34)
ax0.set_title("(a) VSN weight", loc="left", fontsize=8.6)
ax1.barh(yy, pm[o], height=0.6, color=C[1], xerr=psd[o], error_kw=dict(lw=0.8, ecolor=INK2))
ax1.axvline(0, color=INK2, lw=0.6)
plt.setp(ax1.get_yticklabels(), visible=False); ax1.tick_params(axis="y", length=0)
ax1.set_xlabel("ΔRMSE (MW)"); ax1.set_xlim(-0.02, 0.30)
ax1.set_title("(b) Permutation", loc="left", fontsize=8.6)
G = np.array(PH["group_mean"])
im = ax2.imshow(G, aspect="auto", cmap=blue_cmap, origin="upper", vmin=0)
ax2.set_yticks(range(len(PH["groups"])))
ax2.set_yticklabels(["Solar group", "Load group", "Temperature", "BESS SoC"], fontsize=7.6)
ax2.yaxis.tick_right()
ax2.set_xticks([0, 6, 12, 18, 23]); ax2.set_xlabel("Forecast hour"); ax2.grid(False)
cb = fig.colorbar(im, ax=ax2, orientation="horizontal", fraction=0.07, pad=0.28)
cb.set_label("Grouped permutation ΔRMSE (MW)"); cb.outline.set_visible(False)
ax2.set_title("(c) Grouped permutation by hour", loc="left", fontsize=8.6)
save(fig, "fig5_variable_importance")

# ---------------- Fig S1: time-resolved VSN weights (supplementary) ----------------
wh = ld("tft_s42")["w_hist"]
hours_of_step = np.arange(168) % 24
M = np.stack([wh[:, hours_of_step == h, :].mean((0, 1)) for h in range(24)], 1)
fig, axs = plt.subplots(1, 2, figsize=(7.1, 2.8), gridspec_kw=dict(width_ratios=[1.3, 1]))
ax = axs[0]
im = ax.imshow(M, aspect="auto", cmap=blue_cmap, origin="upper", vmin=0)
ax.set_yticks(range(7)); ax.set_yticklabels(HIST_LABELS); ax.grid(False)
ax.set_xticks([0, 6, 12, 18, 23]); ax.set_xlabel("Hour of day of the input time step")
cb = fig.colorbar(im, ax=ax, fraction=0.045, pad=0.02); cb.set_label("Mean encoder VSN weight")
cb.outline.set_visible(False)
ax.set_title("(a) Encoder VSN weights by input hour (seed 42)", loc="left", fontsize=8.6)
ax = axs[1]
fw = np.array(it["fut_mean"]); o = np.argsort(fw)
ax.barh(range(len(fw)), fw[o], color=C[0], height=0.6)
ax.set_yticks(range(len(fw))); ax.set_yticklabels([CAL_LABELS[i] for i in o])
ax.set_xlabel("Mean decoder VSN weight (10 seeds)")
ax.set_title("(b) Decoder VSN weights", loc="left", fontsize=8.6)
fig.tight_layout()
save(fig, "figS1_vsn_time_resolved")

# ---------------- Fig 6: SHAP midday vs evening ----------------
sh = np.load(f"{P}/shap.npz", allow_pickle=True)
feats = list(sh["features"])


def nice(f):
    rep = {"netload_24h_mean": "Net load, last-24 h mean", "netload_24h_std": "Net load, last-24 h SD",
           "netload_24h_min": "Net load, last-24 h min", "netload_24h_max": "Net load, last-24 h max",
           "netload_168h_mean": "Net load, last-168 h mean", "netload_168h_std": "Net load, last-168 h SD",
           "pv_24h_mean": "PV, last-24 h mean", "demand_24h_mean": "Demand, last-24 h mean",
           "soc_last": "BESS SoC at origin", "kt_24h_mean": "Clearness, last-24 h mean",
           "tamb_24h_mean": "Temperature, last-24 h mean", "month": "Month", "dow_next": "Weekday (target)",
           "weekend_next": "Weekend flag (target)"}
    if f in rep:
        return rep[f]
    if f.startswith("netload_lag24_h"):
        return f"Net load, same day−1, {int(f[-2:]):02d}:00"
    if f.startswith("netload_lag168_h"):
        return f"Net load, same day−7, {int(f[-2:]):02d}:00"
    return f


solar = {"pv_24h_mean", "kt_24h_mean"}
fig, axs = plt.subplots(1, 2, figsize=(7.1, 2.8))
for ax, h, ttl, lab in [(axs[0], 12, "(a) Midday target hour (12:00–13:00)", None),
                        (axs[1], 19, "(b) Evening-peak target hour (19:00–20:00)", None)]:
    v = sh[f"h{h:02d}"]; o = np.argsort(v)[::-1][:8][::-1]
    cols = [C[1] if feats[i] in solar else C[0] for i in o]
    ax.barh(range(8), v[o], color=cols, height=0.62)
    ax.set_yticks(range(8)); ax.set_yticklabels([nice(feats[i]) for i in o], fontsize=7.2)
    ax.set_xlabel("Mean |SHAP| (MW)"); ax.set_title(ttl, color=INK, loc="left", x=-0.9, fontsize=8.8)
from matplotlib.patches import Patch
axs[1].legend(handles=[Patch(color=C[1], label="Solar-related"), Patch(color=C[0], label="Other")],
              loc="lower right", fontsize=7.2)
fig.tight_layout()
save(fig, "fig6_shap_xgboost")

# ---------------- Fig 7: attention ----------------
A = ld("tft_s42")["attn"]  # (24,192)
fig, axs = plt.subplots(1, 2, figsize=(7.1, 2.7), gridspec_kw=dict(width_ratios=[1.35, 1]))
ax = axs[0]
An = A * (168 + np.arange(24)[:, None] + 1)
Am = np.ma.masked_where(A <= 0, An)
im = ax.imshow(Am, aspect="auto", cmap=matplotlib.colors.LinearSegmentedColormap.from_list(
    "b", ["#ffffff", "#cce3fd", "#84b9f3", "#338ced", "#1b64be", "#0e3d7e"]), origin="upper",
    extent=[-168, 24, 23.5, -0.5])
ax.axvline(0, color=C[1], lw=1.0, ls="--")
ax.set_xlabel("Key position relative to forecast origin (h)"); ax.set_ylabel("Forecast hour (query)")
ax.set_xticks([-168, -144, -120, -96, -72, -48, -24, 0, 24]); ax.grid(False)
cb = fig.colorbar(im, ax=ax, fraction=0.045, pad=0.02); cb.set_label("Relative weight (1 = uniform)")
cb.outline.set_visible(False)
panel(ax, "(a)")
ax = axs[1]
lag = np.zeros(193); cnt = np.zeros(193)
for t in range(24):
    for s_ in range(168 + t + 1):
        L = 168 + t - s_
        lag[L] += A[t, s_] * (168 + t + 1); cnt[L] += 1
prof = lag / np.maximum(cnt, 1)
ax.plot(np.arange(1, 169), prof[1:169], color=C[0], lw=1.2)
ax.axhline(1, color=INK2, lw=0.9, ls=(0, (4, 3)))
for L in [24, 48, 168]:
    ax.annotate(f"{L} h", (L, prof[L]), textcoords="offset points", xytext=(0, 6), ha="center",
                fontsize=7, color=INK2)
ax.set_xlabel("Lag from target hour (h)"); ax.set_ylabel("Relative attention (1 = uniform)")
ax.set_xticks([1, 24, 48, 72, 96, 120, 144, 168]); ax.set_xlim(1, 168)
panel(ax, "(b)")
fig.tight_layout()
save(fig, "fig7_attention")
print("figures written to", FIG)
