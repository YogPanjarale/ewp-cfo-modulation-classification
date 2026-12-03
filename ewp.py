"""Evidence-weighted frequency-offset pooling (EWP) for modulation classification.

A frozen classifier trained over a narrow offset range (+-w) is run on a bank of frequency-corrected copies of
each frame. Every copy i gets the classical 4th/8th-power offset score E_i, and the decision is

    c_hat = argmax_c  log sum_i exp( z_ci / T + kappa * N * E_i )

with z_ci the classifier logit of class c on copy i. kappa = 0 gives plain logit pooling; kappa -> inf gives
estimate-then-classify on the copy with the largest score. Only (T, kappa) are tuned; the network is not retrained.

Frames are complex baseband tensors x of shape [B, N]. Offsets are given in Hz together with the sample rate.
"""
import math
import torch

__all__ = ['offset_grid', 'derotate', 'power_score', 'ewp_decision']


def offset_grid(w_max_hz, step_hz=1000.0, device=None):
    """Bank offsets -w_max ... +w_max in steps of step_hz (J = 2 w_max / step + 1 copies), in Hz."""
    j = int(round(w_max_hz / step_hz))
    return torch.arange(-j, j + 1, device=device, dtype=torch.float32) * step_hz


def derotate(x, f_hz, fs_hz):
    """Copies x_n exp(-j 2 pi phi n), phi = f / fs in cycles per sample. x: [B, N] complex; f_hz: [J]. -> [B, J, N]."""
    n = torch.arange(x.shape[-1], device=x.device, dtype=torch.float32)
    phi = (f_hz.to(x.device) / fs_hz)[:, None]
    return x[:, None, :] * torch.exp(-2j * math.pi * phi * n[None, :])


def power_score(x, f_hz, fs_hz, orders=(4, 8)):
    """Offset score E_i = max_M |sum_n x~_n^(M) exp(-j 2 pi M phi_i n)|^2 in [0, N], where x~^(M) is x^M scaled to
    unit energy (x first scaled to unit average power). x: [B, N] complex; f_hz: [J]. Returns float [B, J]."""
    n = torch.arange(x.shape[-1], device=x.device, dtype=torch.float32)
    phi = (f_hz.to(x.device) / fs_hz)
    xn = x / x.abs().pow(2).mean(1, keepdim=True).sqrt()
    E = []
    for M in orders:
        z = xn ** M
        z = z / z.abs().pow(2).sum(1, keepdim=True).sqrt()
        A = torch.exp(-2j * math.pi * M * phi[:, None] * n[None, :])        # [J, N]
        E.append((z @ A.T).abs().pow(2))
    return torch.stack(E, 2).max(2).values.float()


def _ewp(z, E, T, kappa, N):
    return torch.logsumexp(z / T + kappa * N * E[:, :, None], 1).argmax(1)


def ewp_decision(z, E, T, kappa, N=128):
    """EWP class decision. z: logits [B, J, C]; E: power scores [B, J] in [0, N]; N: samples per frame.
    Returns class indices [B]."""
    return _ewp(z, E, T, kappa, N)
