"""Modern deep-learning baselines via neuralforecast: N-HiTS, PatchTST, reference TFT.
python nf_baselines.py MODEL SEED   (MODEL in nhits, patchtst, tft_ref)
Same chronological split, daily forecast origins at midnight, 168 h input, 24 h horizon,
80% interval + median (MQLoss), early stopping on the same validation period."""
import sys, os, json, time, logging, warnings
import numpy as np, pandas as pd
warnings.filterwarnings("ignore")
logging.getLogger("pytorch_lightning").setLevel(logging.ERROR)
logging.getLogger("lightning.pytorch").setLevel(logging.ERROR)
os.environ["PL_DISABLE_FORK"] = "1"
import torch
torch.set_num_threads(int(os.environ.get("THREADS", "1")))
from neuralforecast import NeuralForecast
from neuralforecast.models import NHITS, PatchTST, TFT
from neuralforecast.losses.pytorch import MQLoss
from common import load, point_metrics, prob_metrics

name, seed = sys.argv[1], int(sys.argv[2])
OUT = "out/exp2"
tag = f"nf_{name}_s{seed}"
df = load("out/pwalugu_synthetic_dataset.csv")
hist = ["pv_mw", "demand_mw", "ghi_wm2", "t_amb_c", "clearness_index", "bess_soc_mwh"]
futr = ["hour_sin", "hour_cos", "dow_sin", "dow_cos", "month_sin", "month_cos", "is_weekend"]
n_days = len(df) // 24
test_days, val_days = 164, 163
# Global standardisation with training-period statistics (no test leakage). A per-window
# scaler is not used: discrete calendar features (month) are constant inside a 7-day window,
# so window-level scaling divides by ~0 on the first day of each month.
n_train = (n_days - test_days - val_days) * 24
def zs(v):
    m, s = v[:n_train].mean(), v[:n_train].std()
    return (v - m) / (s if s > 0 else 1.0), m, s
yv, y_mu, y_sd = zs(df.net_load_mw.values.astype(float))
long = pd.DataFrame({"unique_id": "pwalugu", "ds": df.timestamp, "y": yv})
for c in hist + futr:
    long[c] = zs(df[c].values.astype(float))[0]
common = dict(h=24, input_size=168, loss=MQLoss(level=[80]), max_steps=1000, val_check_steps=50,
              early_stop_patience_steps=5, batch_size=32, windows_batch_size=256, inference_windows_batch_size=256, learning_rate=1e-3,
              scaler_type="identity",
              random_seed=seed, accelerator="cpu", enable_progress_bar=False,
              enable_model_summary=False, logger=False)
if name == "nhits":
    model = NHITS(hist_exog_list=hist, futr_exog_list=futr, **common)
elif name == "patchtst":
    model = PatchTST(**common)  # univariate in neuralforecast
elif name == "tft_ref":
    model = TFT(hist_exog_list=hist, futr_exog_list=futr, hidden_size=64, **common)
nf = NeuralForecast(models=[model], freq="h")
t0 = time.time()
cv = nf.cross_validation(long, n_windows=test_days, step_size=24, val_size=val_days * 24,
                         test_size=None, refit=False)
dt = time.time() - t0
col = [c for c in cv.columns if c.endswith("-median")][0]
base = col.replace("-median", "")
inv = lambda a: a * y_sd + y_mu
med = inv(cv[col].values.reshape(test_days, 24))
lo = inv(cv[f"{base}-lo-80"].values.reshape(test_days, 24))
hi = inv(cv[f"{base}-hi-80"].values.reshape(test_days, 24))
y = inv(cv["y"].values.reshape(test_days, 24))
ref = np.load("out/preds/persistence.npz")["y"]
assert np.allclose(y, ref, atol=1e-3), "test targets misaligned"
q = np.sort(np.stack([lo, med, hi], -1), -1)
r = point_metrics(q[..., 1], y); r.update(prob_metrics(q, y))
r["R2"] = float(1 - np.sum((q[..., 1] - y) ** 2) / np.sum((y - y.mean()) ** 2))
r["train_s"] = dt
r["params"] = int(sum(p.numel() for p in model.parameters() if p.requires_grad))
np.savez_compressed(f"{OUT}/{tag}.npz", q=q, y=y)
json.dump(r, open(f"{OUT}/{tag}.json", "w"), indent=1)
print(tag, {k: round(v, 3) for k, v in r.items()}, flush=True)
