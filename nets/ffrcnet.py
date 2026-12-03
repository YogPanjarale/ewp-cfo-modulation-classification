"""FFRCNet (Ma et al., IEEE Commun. Lett., 2026)."""
import copy

import torch
import torch.nn as nn
import torch.nn.functional as F

from .common import NUM_CLASSES


class MRPC(nn.Module):
    """Multi-branch re-parameterisable convolution: Conv+BN branches with kernels 3, 5, 7, summed, then ReLU.
    `fuse()` merges them into one equivalent 7-tap convolution for deployment (eval mode only).
    ASSUMPTION: no conv bias (BN follows)."""
    def __init__(self, channels=32):
        super().__init__()
        self.branches = nn.ModuleList([
            nn.Sequential(nn.Conv1d(channels, channels, k, padding=k // 2, bias=False), nn.BatchNorm1d(channels))
            for k in (3, 5, 7)])
        self.relu = nn.ReLU()

    def forward(self, x):
        if hasattr(self, 'fused'):
            return self.relu(self.fused(x))
        return self.relu(sum(branch(x) for branch in self.branches))

    @torch.no_grad()
    def fuse(self):
        if hasattr(self, 'fused'):
            return
        if self.training:
            raise RuntimeError('Call model.eval() before fusing: BatchNorm must use its running statistics.')
        first = self.branches[0][0]
        fused = nn.Conv1d(first.out_channels, first.out_channels, 7, padding=3, bias=True).to(first.weight)
        weight, bias = torch.zeros_like(fused.weight), torch.zeros_like(fused.bias)
        for conv, bn in self.branches:
            scale = bn.weight / torch.sqrt(bn.running_var + bn.eps)
            pad = (7 - conv.kernel_size[0]) // 2
            weight += F.pad(conv.weight * scale[:, None, None], (pad, pad))
            bias += bn.bias - bn.running_mean * scale
        fused.weight.copy_(weight); fused.bias.copy_(bias)
        self.fused = fused
        del self.branches


class RFF(nn.Module):
    """Real-valued frequency filter: 2-D real FFT over (channel, time), learned real mask, inverse FFT.
    ASSUMPTION: mask initialised to ones (identity filter)."""
    def __init__(self, channels=32, length=64):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(channels, length // 2 + 1))
        self.length = length

    def forward(self, x):
        spectrum = torch.fft.rfft2(x, dim=(-2, -1), norm='ortho')
        return torch.fft.irfft2(spectrum * self.weight, s=(x.shape[-2], self.length), dim=(-2, -1), norm='ortho')


class SpatialAttention(nn.Module):
    """Gate each time step by sigmoid(conv7([channel mean; channel max])). ASSUMPTION: kernel 7 with bias."""
    def __init__(self):
        super().__init__()
        self.conv = nn.Conv1d(2, 1, 7, padding=3, bias=True)

    def forward(self, x):
        descriptors = torch.cat([x.mean(dim=1, keepdim=True), x.amax(dim=1, keepdim=True)], dim=1)
        return x * torch.sigmoid(self.conv(descriptors))


class FFRCNet(nn.Module):
    """Stem conv 2 -> 32 (k7, stride 2), three groups of 3 x [MRPC -> RFF] + spatial attention, average over time,
    linear 32 -> 11. ASSUMPTION: no BN/ReLU in the stem; global average pooling before the classifier; logits
    returned instead of the figure's final sigmoid."""
    def __init__(self, n_classes=NUM_CLASSES, channels=32, groups=3, pairs_per_group=3):
        super().__init__()
        self.stem = nn.Conv1d(2, channels, 7, stride=2, padding=3, bias=False)
        self.groups = nn.ModuleList([
            nn.Sequential(*[nn.Sequential(MRPC(channels), RFF(channels)) for _ in range(pairs_per_group)],
                          SpatialAttention())
            for _ in range(groups)])
        self.pool = nn.AdaptiveAvgPool1d(1)
        self.classifier = nn.Linear(channels, n_classes)

    def forward(self, x):
        x = self.stem(x)
        for group in self.groups:
            x = group(x)
        return self.classifier(self.pool(x).flatten(1))

    def deploy(self):
        """Copy with the MRPC branches fused, for inference."""
        model = copy.deepcopy(self).eval()
        for module in model.modules():
            if isinstance(module, MRPC):
                module.fuse()
        return model
