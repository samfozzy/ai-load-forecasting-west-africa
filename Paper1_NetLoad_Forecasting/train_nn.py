"""Train one neural model for one seed and save test predictions.
python train_nn.py MODEL SEED [nwp]
MODEL in {tft, tft_novsn, tft_noattn, lstm}"""
import sys, time, json, os
import numpy as np
import torch
from torch.utils.data import TensorDataset, DataLoader
from common import load, windows, split, HIST_FEATURES, QUANTILES, LOOKBACK, HORIZON
from models import TFTLite, LSTMAblation, qloss, n_params

OUT = os.environ.get("OUT", "out")
torch.set_num_threads(int(os.environ.get("THREADS", "2")))


def run(model_name, seed, nwp=False, epochs=40, patience=6, lr=1e-3, bs=32):
    torch.manual_seed(seed); np.random.seed(seed)
    df = load(f"{OUT}/pwalugu_synthetic_dataset.csv")
    Xh, Xf, Y, start = windows(df, nwp=nwp)
    tr, va, te = split(len(Y))
    hm = Xh[tr].reshape(-1, Xh.shape[-1]).mean(0); hs = Xh[tr].reshape(-1, Xh.shape[-1]).std(0) + 1e-6
    ym, ys = Y[tr].mean(), Y[tr].std()
    Xhn = ((Xh - hm) / hs).astype(np.float32)
    Xfn = Xf.copy()
    if nwp:  # standardise the NWP column with train statistics
        fm, fs = Xf[tr][..., -1].mean(), Xf[tr][..., -1].std() + 1e-6
        Xfn[..., -1] = (Xf[..., -1] - fm) / fs
    Yn = ((Y - ym) / ys).astype(np.float32)
    T = lambda a: torch.tensor(a)
    g = torch.Generator().manual_seed(seed)
    dl_tr = DataLoader(TensorDataset(T(Xhn[tr]), T(Xfn[tr]), T(Yn[tr])), batch_size=bs,
                       shuffle=True, generator=g)
    dl_va = DataLoader(TensorDataset(T(Xhn[va]), T(Xfn[va]), T(Yn[va])), batch_size=128)

    nh, nf = Xh.shape[-1], Xf.shape[-1]
    if model_name == "tft":
        m = TFTLite(nh, nf)
    elif model_name == "tft_novsn":
        m = TFTLite(nh, nf, use_vsn=False)
    elif model_name == "tft_noattn":
        m = TFTLite(nh, nf, use_attn=False)
    elif model_name == "lstm":
        m = LSTMAblation(nh, nf)
    else:
        raise ValueError(model_name)
    opt = torch.optim.Adam(m.parameters(), lr=lr)
    best, best_state, bad, ep_run = np.inf, None, 0, 0
    t0 = time.time()
    for ep in range(epochs):
        m.train()
        for xh, xf, y in dl_tr:
            opt.zero_grad()
            loss = qloss(m(xh, xf), y)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0)
            opt.step()
        m.eval()
        with torch.no_grad():
            vl = np.mean([qloss(m(xh, xf), y).item() for xh, xf, y in dl_va])
        ep_run = ep + 1
        if vl < best - 1e-4:
            best, bad = vl, 0
            best_state = {k: v.clone() for k, v in m.state_dict().items()}
        else:
            bad += 1
            if bad >= patience:
                break
    train_s = time.time() - t0
    m.load_state_dict(best_state)
    m.eval()
    with torch.no_grad():
        t1 = time.time()
        out, wh, wf, aw = m(T(Xhn[te]), T(Xfn[te]), interp=True)
        infer_s = time.time() - t1
    q = out.numpy() * ys + ym
    crossing = float(np.mean((q[..., 0] > q[..., 1]) | (q[..., 1] > q[..., 2])))
    q = np.sort(q, axis=-1)  # monotone rearrangement
    res = dict(q=q, y=Y[te], start=start[te])
    if wh is not None:
        res["w_hist"] = wh.numpy(); res["w_fut"] = wf.numpy()
    if aw is not None:
        res["attn"] = aw.numpy().mean(0)
        res["attn_all"] = aw.numpy().astype(np.float16)
    # permutation importance on historical inputs (test set), for VSN models
    perm = None
    if model_name in ("tft", "tft_noattn") and seed == 42:
        rng = np.random.default_rng(0)
        base_rmse = np.sqrt(np.mean((q[..., 1] - Y[te]) ** 2))
        perm = {}
        with torch.no_grad():
            for j, name in enumerate(HIST_FEATURES):
                inc = []
                for rep in range(5):
                    xp = Xhn[te].copy()
                    xp[:, :, j] = xp[rng.permutation(len(te)), :, j]
                    p = np.sort(m(T(xp), T(Xfn[te])).numpy() * ys + ym, -1)[..., 1]
                    inc.append(np.sqrt(np.mean((p - Y[te]) ** 2)) - base_rmse)
                perm[name] = float(np.mean(inc))
    tag = f"{model_name}{'_nwp' if nwp else ''}_s{seed}"
    os.makedirs(f"{OUT}/models", exist_ok=True)
    torch.save(m.state_dict(), f"{OUT}/models/{tag}.pt")
    np.savez_compressed(f"{OUT}/preds/{tag}.npz", **res)
    meta = dict(model=model_name, nwp=nwp, seed=seed, params=n_params(m), epochs=ep_run,
                best_val=float(best), train_s=train_s, infer_s=infer_s,
                crossing_frac=crossing, perm=perm)
    json.dump(meta, open(f"{OUT}/preds/{tag}.json", "w"), indent=1)
    print(tag, f"params={meta['params']} ep={ep_run} train={train_s:.0f}s "
          f"RMSE={np.sqrt(np.mean((q[...,1]-Y[te])**2)):.3f}", flush=True)


if __name__ == "__main__":
    os.makedirs(f"{OUT}/preds", exist_ok=True)
    run(sys.argv[1], int(sys.argv[2]), nwp=(len(sys.argv) > 3 and sys.argv[3] == "nwp"))
