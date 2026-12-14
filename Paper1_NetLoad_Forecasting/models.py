"""TFT-lite and ablations (PyTorch)."""
import math
import numpy as np
import torch
import torch.nn as nn


class GRN(nn.Module):
    """Gated residual network: LayerNorm(skip(x) + sigmoid(Wg x) * W2 ELU(W1 x))."""
    def __init__(self, d_in, d_out, d_hidden=None, dropout=0.1):
        super().__init__()
        d_hidden = d_hidden or d_out
        self.fc1, self.fc2 = nn.Linear(d_in, d_hidden), nn.Linear(d_hidden, d_out)
        self.gate = nn.Linear(d_in, d_out)
        self.skip = nn.Linear(d_in, d_out) if d_in != d_out else nn.Identity()
        self.drop, self.norm = nn.Dropout(dropout), nn.LayerNorm(d_out)

    def forward(self, x):
        h = self.fc2(self.drop(nn.functional.elu(self.fc1(x))))
        return self.norm(self.skip(x) + torch.sigmoid(self.gate(x)) * h)


class VSN(nn.Module):
    """Variable selection network: per-variable GRN embeddings, softmax weights."""
    def __init__(self, n_var, d, dropout=0.1):
        super().__init__()
        self.emb = nn.ModuleList([GRN(1, d, dropout=dropout) for _ in range(n_var)])
        self.wgrn = GRN(n_var, n_var, d_hidden=d, dropout=dropout)

    def forward(self, x):
        z = torch.stack([g(x[..., i:i + 1]) for i, g in enumerate(self.emb)], dim=2)
        w = torch.softmax(self.wgrn(x), dim=-1)
        return (z * w.unsqueeze(-1)).sum(2), w


class LinearEmbed(nn.Module):
    """Replacement for a VSN in the no-VSN ablation (no selection weights)."""
    def __init__(self, n_var, d):
        super().__init__()
        self.lin = nn.Linear(n_var, d)

    def forward(self, x):
        return self.lin(x), None


class TFTLite(nn.Module):
    def __init__(self, n_hist, n_fut, d=48, heads=4, dropout=0.1, T_hist=168, T_fut=24,
                 use_vsn=True, use_attn=True, n_q=3):
        super().__init__()
        self.use_attn, self.T_hist, self.T_fut = use_attn, T_hist, T_fut
        self.hist_sel = VSN(n_hist, d, dropout) if use_vsn else LinearEmbed(n_hist, d)
        self.fut_sel = VSN(n_fut, d, dropout) if use_vsn else LinearEmbed(n_fut, d)
        self.enc = nn.LSTM(d, d, batch_first=True)
        self.dec = nn.LSTM(d, d, batch_first=True)
        self.lstm_gate = GRN(d, d, dropout=dropout)   # post-LSTM gated skip
        if use_attn:
            self.attn = nn.MultiheadAttention(d, heads, dropout=dropout, batch_first=True)
            self.pos = nn.Parameter(torch.zeros(1, T_hist + T_fut, d))
            nn.init.normal_(self.pos, std=0.02)
            # causal mask: forecast step t sees all history and decoder steps <= t
            m = torch.zeros(T_fut, T_hist + T_fut, dtype=torch.bool)
            for t in range(T_fut):
                m[t, T_hist + t + 1:] = True
            self.register_buffer("mask", m)
        self.post = GRN(d, d, dropout=dropout)
        self.head = nn.Linear(d, n_q)

    def forward(self, xh, xf, interp=False):
        sh, wh = self.hist_sel(xh)
        sf, wf = self.fut_sel(xf)
        eo, (h, c) = self.enc(sh)
        do, _ = self.dec(sf, (h, c))
        seq = self.lstm_gate(torch.cat([eo, do], 1) + torch.cat([sh, sf], 1))
        dq = seq[:, self.T_hist:]
        aw = None
        if self.use_attn:
            k = seq + self.pos
            a, aw = self.attn(dq + self.pos[:, self.T_hist:], k, seq, attn_mask=self.mask,
                              need_weights=True, average_attn_weights=True)
            z = self.post(a + dq)
        else:
            z = self.post(dq)
        out = self.head(z)
        if interp:
            return out, wh, wf, aw
        return out


class LSTMAblation(nn.Module):
    """Same encoder-decoder LSTM backbone, no VSN, no gating, no attention."""
    def __init__(self, n_hist, n_fut, d=48, n_q=3):
        super().__init__()
        self.enc = nn.LSTM(n_hist, d, batch_first=True)
        self.fut = nn.Linear(n_fut, d)
        self.dec = nn.LSTM(d, d, batch_first=True)
        self.head = nn.Linear(d, n_q)

    def forward(self, xh, xf, interp=False):
        _, (h, c) = self.enc(xh)
        do, _ = self.dec(torch.relu(self.fut(xf)), (h, c))
        out = self.head(do)
        return (out, None, None, None) if interp else out


def qloss(pred, y, qs=(0.1, 0.5, 0.9)):
    tot = 0.0
    for i, q in enumerate(qs):
        u = y - pred[..., i]
        tot = tot + torch.max(q * u, (q - 1) * u).mean()
    return tot / len(qs)


def n_params(m):
    return sum(p.numel() for p in m.parameters() if p.requires_grad)
