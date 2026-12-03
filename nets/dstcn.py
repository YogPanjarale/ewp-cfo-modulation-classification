"""Domain Aware DSTCN-MHA, Light variant at K = 1 (Zahid et al., IEEE ICC, 2026)."""
import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from .common import NUM_CLASSES


def _lag(z, k):
    """z[t] conj(z[t-k]), zero for t < k (eqs. 7 and 11)."""
    r = z[:, k:] * z[:, :-k].conj()
    return F.pad(r, (k, 0))


class UNet1D(nn.Module):
    """Compact 1-D U-Net denoiser, two levels with skips, residual output.
    ASSUMPTION: widths 16/32, kernel 5; trained by the CE loss only."""
    def __init__(self, w=(16, 32)):
        super().__init__()
        blk = lambda i, o: nn.Sequential(nn.Conv1d(i, o, 5, padding=2), nn.BatchNorm1d(o), nn.GELU())
        self.e1, self.e2, self.mid = blk(2, w[0]), blk(w[0], w[1]), blk(w[1], w[1])
        self.d2, self.d1 = blk(2 * w[1], w[0]), blk(2 * w[0], w[0])
        self.out = nn.Conv1d(w[0], 2, 1)

    def forward(self, x):
        s1 = self.e1(x); s2 = self.e2(F.max_pool1d(s1, 2))
        z = self.mid(F.max_pool1d(s2, 2))
        z = self.d2(torch.cat((F.interpolate(z, scale_factor=2), s2), 1))
        z = self.d1(torch.cat((F.interpolate(z, scale_factor=2), s1), 1))
        return x + self.out(z)


def domain_features(x, eps=1e-6):
    """Eqs. 1-17: median normalisation, mean removal, whitening rotation, then the six streams and five statistics."""
    i, q = x[:, 0], x[:, 1]
    s = torch.sqrt(i * i + q * q + eps).median(-1, keepdim=True).values
    i, q = i / s, q / s
    i, q = i - i.mean(-1, keepdim=True), q - q.mean(-1, keepdim=True)
    c11, c22, c12 = (i * i).mean(-1, keepdim=True), (q * q).mean(-1, keepdim=True), (i * q).mean(-1, keepdim=True)
    th = .5 * torch.atan2(2 * c12, c11 - c22 + eps)
    sig = torch.sqrt(c11 + c22 + eps)
    ih, qh = (torch.cos(th) * i + torch.sin(th) * q) / sig, (-torch.sin(th) * i + torch.cos(th) * q) / sig
    z = torch.complex(ih, qh)
    a = z.abs()
    r1, r2 = _lag(z, 1), _lag(z, 2)
    dphi = torch.atan2(r1.imag, r1.real + eps) / math.pi           # ASSUMPTION: increment normalised by pi
    t = torch.arange(x.shape[-1], device=x.device, dtype=x.dtype)
    tc = t - t.mean()
    slope = (dphi * tc).sum(-1, keepdim=True) / (tc * tc).sum()
    res = dphi - dphi.mean(-1, keepdim=True) - slope * tc          # least-squares line removed (eqs. 9-10)
    streams = torch.stack((ih, qh, a, res, r2.real, r2.imag), 1)
    p = (a * a).mean(-1) + eps
    xn = z / p.sqrt()[:, None]
    m2, m4 = (xn * xn).mean(-1), (xn ** 4).mean(-1)
    e2, e4 = (xn.abs() ** 2).mean(-1), (xn.abs() ** 4).mean(-1)
    cva = a.std(-1) / (a.mean(-1) + eps)
    c40 = (m4 - 3 * m2 * m2).real / (e2 * e2 + eps)
    c42 = (e4 - m2.abs() ** 2 - 2 * e2 * e2) / (e2 * e2 + eps)
    varf = res.var(-1)
    u = r1 / (r1.abs() + eps)
    rcon = u.mean(-1).abs()                                         # ASSUMPTION: |E[exp(j angle r1)]|
    stats = torch.stack((cva, c40, c42, varf, rcon), 1)
    return streams, stats


class SE(nn.Module):
    def __init__(self, c, r=4):
        super().__init__()
        self.f = nn.Sequential(nn.Linear(c, c // r), nn.GELU(), nn.Linear(c // r, c), nn.Sigmoid())

    def forward(self, x):
        return x * self.f(x.mean(-1))[..., None]


class DSRes(nn.Module):
    """Dilated depthwise-separable residual block: depthwise conv, BN, GELU, pointwise, BN, skip.
    ASSUMPTION: depthwise kernel 5, dilations 1, 2, 4, 8, 16, 32 for the paper's six blocks."""
    def __init__(self, w, dil):
        super().__init__()
        self.f = nn.Sequential(nn.Conv1d(w, w, 5, padding=2 * dil, dilation=dil, groups=w), nn.BatchNorm1d(w), nn.GELU(),
                               nn.Conv1d(w, w, 1), nn.BatchNorm1d(w))

    def forward(self, x):
        return F.gelu(x + self.f(x))


class DSTCN(nn.Module):
    """Light variant (W = 60, H = 96, D = 96, Ds = 24, SE after the stem) at K = 1. At K = 1 the inter-frame
    attention sees a single token, so it is left out.
    ASSUMPTION: stem kernel 7 with 6 groups; projection W -> H -> D (about 68k parameters with the denoiser, against
    the paper's 59.1k); stats MLP 5 -> 24 -> 24; classifier 120 -> 64 -> 11, dropout 0.2."""
    def __init__(self, n_classes=NUM_CLASSES, W=60, H=96, D=96, Ds=24):
        super().__init__()
        self.den = UNet1D()
        self.stem = nn.Sequential(nn.Conv1d(6, W, 7, padding=3, groups=6), nn.BatchNorm1d(W), nn.GELU(), SE(W))
        self.blocks = nn.Sequential(*(DSRes(W, 2 ** k) for k in range(6)))
        self.proj = nn.Sequential(nn.Linear(W, H), nn.GELU(), nn.Linear(H, D))
        self.stat_norm = nn.BatchNorm1d(5)
        self.mlp = nn.Sequential(nn.Linear(5, Ds), nn.GELU(), nn.Linear(Ds, Ds))
        self.head = nn.Sequential(nn.Linear(D + Ds, 64), nn.GELU(), nn.Dropout(.2), nn.Linear(64, n_classes))

    def forward(self, x):
        streams, stats = domain_features(self.den(x))
        h = self.proj(self.blocks(self.stem(streams)).mean(-1))
        return self.head(torch.cat((h, self.mlp(self.stat_norm(stats))), 1))
