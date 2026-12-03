"""AD-AMR Net (Zhu et al., IEEE ICC, 2024)."""
import torch
import torch.nn as nn
import torch.nn.functional as F

from .common import NUM_CLASSES, N


class ECA(nn.Module):
    """Efficient channel attention: GAP, 1-D conv across channels (k = 3), sigmoid."""
    def __init__(self, k=3):
        super().__init__()
        self.conv = nn.Conv1d(1, 1, k, padding=k // 2, bias=False)

    def forward(self, x):
        w = torch.sigmoid(self.conv(x.mean(-1, keepdim=True).transpose(1, 2))).transpose(1, 2)
        return x * w


class ERSB(nn.Module):
    """Efficient residual shrinkage block: two conv-BN-ReLU, soft threshold from |.|-GAP and ECA, shortcut."""
    def __init__(self, cin, cout, stride):
        super().__init__()
        self.body = nn.Sequential(nn.Conv1d(cin, cout, 3, stride, 1), nn.BatchNorm1d(cout), nn.ReLU(),
                                  nn.Conv1d(cout, cout, 3, 1, 1), nn.BatchNorm1d(cout))
        self.eca = ECA()
        self.short = nn.Identity() if cin == cout and stride == 1 else nn.Sequential(nn.Conv1d(cin, cout, 1, stride), nn.BatchNorm1d(cout))

    def forward(self, x):
        z = self.body(x)
        a = z.abs()
        tau = a.mean(-1, keepdim=True) * self.eca(a).mean(-1, keepdim=True).sigmoid()
        z = torch.sign(z) * F.relu(a - tau)
        return F.relu(z + self.short(x))


class ADM(nn.Module):
    """Adaptive denoising module, Wave-U-Net style. Down: conv k15 -> decimate 2 -> ECA; up: upsample -> concat skip
    -> conv k5 -> ECA. ASSUMPTION: depth 3 with 16/24/32 channels."""
    def __init__(self, widths=(16, 24, 32)):
        super().__init__()
        self.down, cin = nn.ModuleList(), 2
        for w in widths:
            self.down.append(nn.Sequential(nn.Conv1d(cin, w, 15, padding=7), nn.LeakyReLU(.1))); cin = w
        self.decas = nn.ModuleList(ECA() for _ in widths)
        self.mid = nn.Sequential(nn.Conv1d(cin, cin, 15, padding=7), nn.LeakyReLU(.1))
        self.up, self.ueca = nn.ModuleList(), nn.ModuleList()
        for w in reversed(widths):
            self.up.append(nn.Sequential(nn.Conv1d(cin + w, w, 5, padding=2), nn.LeakyReLU(.1))); self.ueca.append(ECA()); cin = w
        self.final = nn.Conv1d(cin + 2, 2, 1)

    def forward(self, x):
        skips, z = [], x
        for blk, eca in zip(self.down, self.decas):
            z = blk(z); skips.append(z); z = eca(z[..., ::2])
        z = self.mid(z)
        for blk, eca, s in zip(self.up, self.ueca, reversed(skips)):
            z = F.interpolate(z, size=s.shape[-1], mode='linear', align_corners=False)
            z = eca(blk(torch.cat((z, s), 1)))
        return self.final(torch.cat((z, x), 1))


class ADAMR(nn.Module):
    """ADM, then the feature extractor of the paper's Table I (conv k3 s1 16; ERSB s2 16, 32, 32, 64), FC.
    Train with CE + 0.1 x `aux_loss` (MSE between the denoised frame and the input)."""
    aux_weight = 0.1

    def __init__(self, n_classes=NUM_CLASSES):
        super().__init__()
        self.adm = ADM()
        self.fem = nn.Sequential(nn.Conv1d(2, 16, 3, 1, 1), nn.BatchNorm1d(16), nn.ReLU(),
                                 ERSB(16, 16, 2), ERSB(16, 32, 2), ERSB(32, 32, 2), ERSB(32, 64, 2))
        self.fc = nn.Linear(64 * (N // 16), n_classes)
        self.last_denoised = None

    def forward(self, x):
        d = self.adm(x)
        self.last_denoised = d
        return self.fc(self.fem(d).flatten(1))

    def aux_loss(self, x):
        return F.mse_loss(self.last_denoised, x)
