"""Horizon-resolved permutation importance for TFT-lite (single and grouped inputs)."""
import os, json, sys
import numpy as np, torch
from common import load, windows, split, HIST_FEATURES, SEEDS
from models import TFTLite
OUT = "out"; torch.set_num_threads(2)
GROUPS = {"Solar (PV, GHI, clearness)": [1, 3, 5], "Load (net load, demand)": [0, 2],
          "Temperature": [4], "BESS SoC": [6]}
df = load(f"{OUT}/pwalugu_synthetic_dataset.csv")
res = {}
for nwp in [False, True]:
    Xh, Xf, Y, start = windows(df, nwp=nwp)
    tr, va, te = split(len(Y))
    hm = Xh[tr].reshape(-1, 7).mean(0); hs = Xh[tr].reshape(-1, 7).std(0) + 1e-6
    ym, ys = Y[tr].mean(), Y[tr].std()
    Xhn = ((Xh - hm) / hs).astype(np.float32); Xfn = Xf.copy()
    if nwp:
        fm, fs = Xf[tr][..., -1].mean(), Xf[tr][..., -1].std() + 1e-6
        Xfn[..., -1] = (Xf[..., -1] - fm) / fs
    xh, xf, yte = Xhn[te], Xfn[te], Y[te]
    single, group, base_all = [], [], []
    for s in SEEDS:
        tag = f"tft{'_nwp' if nwp else ''}_s{s}"
        m = TFTLite(7, Xf.shape[-1]); m.load_state_dict(torch.load(f"{OUT}/models/{tag}.pt")); m.eval()
        f = lambda a: np.sort(m(torch.tensor(a), torch.tensor(xf)).detach().numpy() * ys + ym, -1)[..., 1]
        with torch.no_grad():
            p0 = f(xh)
            saved = np.load(f"{OUT}/preds/{tag}.npz")["q"][..., 1]
            assert np.allclose(p0, saved, atol=1e-3), "non-deterministic reload"
            base = np.sqrt(((p0 - yte) ** 2).mean(0)); base_all.append(base)
            rng = np.random.default_rng(0)
            sg = np.zeros((7, 24)); gg = np.zeros((len(GROUPS), 24))
            for rep in range(5):
                perm = rng.permutation(len(te))
                for j in range(7):
                    a = xh.copy(); a[:, :, j] = a[perm, :, j]
                    sg[j] += (np.sqrt(((f(a) - yte) ** 2).mean(0)) - base) / 5
                for gi, idx in enumerate(GROUPS.values()):
                    a = xh.copy(); a[:, :, idx] = a[perm][:, :, idx]
                    gg[gi] += (np.sqrt(((f(a) - yte) ** 2).mean(0)) - base) / 5
            single.append(sg); group.append(gg)
        print(tag, "done", flush=True)
    single, group = np.array(single), np.array(group)
    key = "nwp" if nwp else "base"
    res[key] = dict(single_mean=single.mean(0).tolist(), single_sd=single.std(0, ddof=1).tolist(),
                    group_mean=group.mean(0).tolist(), group_sd=group.std(0, ddof=1).tolist(),
                    single_global=single.mean((0, 2)).tolist(), single_global_sd=single.mean(2).std(0, ddof=1).tolist(),
                    group_global=group.mean((0, 2)).tolist(), group_global_sd=group.mean(2).std(0, ddof=1).tolist(),
                    groups=list(GROUPS), features=HIST_FEATURES)
json.dump(res, open(f"{OUT}/perm_hourly.json", "w"), indent=1)
print("PERM_DONE")
