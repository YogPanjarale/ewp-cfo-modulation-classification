"""KEF-Transformer (Shin and Kam, IEEE ICC, 2026), built on FEA-T."""
import torch
import torch.nn as nn
import torch.nn.functional as F

from .common import NUM_CLASSES, N
from .feat import frames, TalkingHeadAttention, FEATLayer


def alibi_slopes(h):
    return torch.tensor([2 ** (-8 * (i + 1) / h) for i in range(h)])


class KEFAttention(nn.Module):
    """KA-WMHSA: a main talking-head path plus a high-frequency path on Q, K, V minus their causal EMA (eqs. 11-13),
    fused as Y = Xout + diag(lambda) Xout_diff (eq. 15).
    ASSUMPTION: EMA window Lk = 4 tokens and gain alpha = 0.5."""
    def __init__(self, d, h, Lk=4, alpha=0.5):
        super().__init__()
        self.main, self.hf = TalkingHeadAttention(d, h), TalkingHeadAttention(d, h)
        self.hf.q, self.hf.k, self.hf.v = self.main.q, self.main.k, self.main.v   # same projections, filtered
        w = torch.tensor([alpha * (1 - alpha) ** l for l in range(Lk)])
        self.register_buffer('w', w / w.sum())
        self.lam = nn.Parameter(torch.ones(d))

    def ema(self, z):                     # z: [B, h, n, dp]; causal depthwise filter along tokens
        b, h, n, dp = z.shape
        zz = F.pad(z.permute(0, 1, 3, 2).reshape(-1, 1, n), (len(self.w) - 1, 0))
        f = F.conv1d(zz, self.w.flip(0).view(1, 1, -1))
        return f.view(b, h, dp, n).permute(0, 1, 3, 2)

    def forward(self, x, bias=None):
        m = self.main
        q, k, v = m.split(m.q(x)), m.split(m.k(x)), m.split(m.v(x))
        o_main = torch.softmax(m.scores(q, k, bias), -1) @ v
        qd, kd, vd = q - self.ema(q), k - self.ema(k), v - self.ema(v)
        o_hf = torch.softmax(self.hf.scores(qd, kd, bias), -1) @ vd
        o_main, o_hf = (o.transpose(1, 2).reshape(x.shape) for o in (o_main, o_hf))
        return o_main + self.lam * o_hf


class KEFLayer(FEATLayer):
    def __init__(self, d, h, df, dropout):
        super().__init__(d, h, df, dropout)
        self.att = KEFAttention(d, h)


class KEF(nn.Module):
    """FEA-T with KA-WMHSA layers, and ALiBi instead of the position embedding."""
    def __init__(self, n_classes=NUM_CLASSES, L=16, R=8, layers=4, heads=4, dropout=0.1):
        super().__init__()
        self.L, self.R, self.h = L, R, heads
        d, nf = 2 * L, (N - L) // R + 1
        self.embed = nn.Linear(d, d)
        self.cls = nn.Parameter(torch.zeros(1, 1, d)); nn.init.trunc_normal_(self.cls, std=.02)
        self.layers = nn.ModuleList(KEFLayer(d, heads, 4 * L, dropout) for _ in range(layers))
        self.norm, self.head = nn.LayerNorm(d), nn.Linear(d, n_classes)
        pos = torch.arange(nf + 1)
        dist = (pos[None, :] - pos[:, None]).abs().float()
        self.register_buffer('alibi', -alibi_slopes(heads)[:, None, None] * dist[None])

    def forward(self, x):
        t = self.embed(frames(x, self.L, self.R))
        t = torch.cat((self.cls.expand(len(t), -1, -1), t), 1)
        for layer in self.layers: t = layer(t, self.alibi[None])
        return self.head(self.norm(t[:, 0]))
