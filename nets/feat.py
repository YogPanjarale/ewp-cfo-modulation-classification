"""FEA-T (Chen et al., IEEE Commun. Lett., 2023)."""
import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from .common import NUM_CLASSES, N


def frames(x, L, R):
    """[B, 2, N] -> [B, F, 2L] with interleaved I/Q per frame, as in FEA-T eq. (3)."""
    z = x.unfold(-1, L, R)                       # [B, 2, F, L]
    return z.permute(0, 2, 3, 1).reshape(x.shape[0], z.shape[2], 2 * L)


class TalkingHeadAttention(nn.Module):
    """Multi-head attention with a learned head-mixing matrix applied to the pre-softmax scores."""
    def __init__(self, d, h):
        super().__init__()
        self.h, self.dp = h, d // h
        self.q, self.k, self.v = nn.Linear(d, d), nn.Linear(d, d), nn.Linear(d, d)
        self.mix = nn.Parameter(torch.eye(h))

    def split(self, t):
        b, n, _ = t.shape
        return t.view(b, n, self.h, self.dp).transpose(1, 2)      # [B, h, n, dp]

    def scores(self, q, k, bias=None):
        s = q @ k.transpose(-1, -2) / math.sqrt(self.dp)          # [B, h, n, n]
        s = torch.einsum('bhij,hg->bgij', s, self.mix)
        return s if bias is None else s + bias

    def forward(self, x, bias=None):
        q, k, v = self.split(self.q(x)), self.split(self.k(x)), self.split(self.v(x))
        o = torch.softmax(self.scores(q, k, bias), -1) @ v
        return o.transpose(1, 2).reshape(x.shape)


class DBGLU(nn.Module):
    """FEA-T eq. (6): W3(W1x * g(W2x) + W2x * g(W1x)), GELU gate, df = 4L = 2d."""
    def __init__(self, d, df):
        super().__init__()
        self.w1, self.w2, self.w3 = nn.Linear(d, df), nn.Linear(d, df), nn.Linear(df, d)

    def forward(self, x):
        a, b = self.w1(x), self.w2(x)
        return self.w3(a * F.gelu(b) + b * F.gelu(a))


class FEATLayer(nn.Module):
    def __init__(self, d, h, df, dropout):
        super().__init__()
        self.n1, self.n2 = nn.LayerNorm(d), nn.LayerNorm(d)   # ASSUMPTION: pre-norm placement.
        self.att, self.out = TalkingHeadAttention(d, h), nn.Linear(d, d)
        self.ffn, self.drop = DBGLU(d, df), nn.Dropout(dropout)

    def forward(self, x, bias=None):
        x = x + self.drop(self.out(self.att(self.n1(x), bias)))
        return x + self.drop(self.ffn(self.n2(x)))


class FEAT(nn.Module):
    """FEA-T. For N = 1024 the paper derives L = 32 (L ~ sqrt(N)) with R = L/2 and M = 4 layers.
    ASSUMPTION: for N = 128 we use L = 16, R = 8 (15 tokens, d = 32) and 4 heads."""
    def __init__(self, n_classes=NUM_CLASSES, L=16, R=8, layers=4, heads=4, dropout=0.1):
        super().__init__()
        self.L, self.R = L, R
        d, nf = 2 * L, (N - L) // R + 1
        self.embed = nn.Linear(d, d)
        self.cls = nn.Parameter(torch.zeros(1, 1, d))
        self.pos = nn.Parameter(torch.zeros(1, nf + 1, d))
        self.layers = nn.ModuleList(FEATLayer(d, heads, 4 * L, dropout) for _ in range(layers))
        self.norm, self.head = nn.LayerNorm(d), nn.Linear(d, n_classes)
        nn.init.trunc_normal_(self.pos, std=.02); nn.init.trunc_normal_(self.cls, std=.02)

    def forward(self, x):
        t = self.embed(frames(x, self.L, self.R))
        t = torch.cat((self.cls.expand(len(t), -1, -1), t), 1) + self.pos
        for layer in self.layers: t = layer(t)
        return self.head(self.norm(t[:, 0]))
