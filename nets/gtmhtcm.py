"""GTM-HTCM (Zeng et al., IEEE Commun. Lett., 2026)."""
import torch
import torch.nn as nn

from .common import NUM_CLASSES


class _DWPW(nn.Module):
    """Depthwise conv (kernel k, dilation d, 'same' padding) -> pointwise conv -> BN -> GELU."""
    def __init__(self, c, k, d=1):
        super().__init__()
        self.dw = nn.Conv1d(c, c, k, padding=d * (k - 1) // 2, dilation=d, groups=c)
        self.pw = nn.Conv1d(c, c, 1); self.bn = nn.BatchNorm1d(c); self.act = nn.GELU()

    def forward(self, x):
        return self.act(self.bn(self.pw(self.dw(x))))


class HTCM(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.ms = nn.ModuleList(_DWPW(c, k) for k in (3, 5, 7))
        self.tcn = nn.ModuleList(_DWPW(c, 3, d) for d in (1, 2, 4))

    def forward(self, f):
        f = f + sum(b(f) for b in self.ms) / len(self.ms)          # eq. (1)
        for b in self.tcn: f = f + b(f)                              # eq. (2)
        return f


class GTM(nn.Module):
    def __init__(self, c, r=4, k=7, e=2):
        super().__init__()
        self.dw = nn.Conv1d(c, c, k, padding=k // 2, groups=c)
        self.tg = nn.Sequential(nn.Conv1d(c, c // r, 1), nn.GELU(), nn.Conv1d(c // r, c, 1), nn.Sigmoid())
        self.cg = nn.Sequential(nn.Linear(2 * c, c // r), nn.GELU(), nn.Linear(c // r, c), nn.Sigmoid())
        self.gamma = nn.Parameter(torch.ones(1))
        self.ffn = nn.Sequential(nn.Conv1d(c, e * c, 1), nn.GELU(), nn.Conv1d(e * c, c, 1))

    def forward(self, z):                                             # z: [B, C, T]
        z = z + self.dw(z) * self.tg(z.mean(2, keepdim=True))         # eq. (3)
        u = torch.cat((z.mean(2), z.std(2)), 1)
        z = z * (1 + self.gamma * self.cg(u)[:, :, None])             # eq. (4)
        return z + self.ffn(z)                                        # eq. (5)


class GTMHTCM(nn.Module):
    """Depthwise k5 -> BN -> pointwise stem, two HTCM + GTM units, global average pooling, classifier.
    ASSUMPTION (chosen to land near the paper's 0.16M parameters): width 80; TCN depthwise kernel 3; TokenMix kernel 7;
    gate hidden size C/4; FFN expansion 2; BN + GELU after each pointwise conv in HTCM; gamma initialised to 1;
    dropout 0.1 before the classifier."""
    def __init__(self, n_classes=NUM_CLASSES, c=80, units=2, dropout=0.1):
        super().__init__()
        self.lfe = nn.Sequential(nn.Conv1d(2, 2, 5, padding=2, groups=2), nn.BatchNorm1d(2), nn.Conv1d(2, c, 1))
        self.body = nn.Sequential(*[nn.Sequential(HTCM(c), GTM(c)) for _ in range(units)])
        self.head = nn.Sequential(nn.Dropout(dropout), nn.Linear(c, n_classes))

    def forward(self, x):
        return self.head(self.body(self.lfe(x)).mean(2))
