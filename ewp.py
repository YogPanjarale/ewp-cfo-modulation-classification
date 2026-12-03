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

__all__ = ['offset_grid', 'derotate', 'power_normalize', 'bank_logits', 'power_score', 'ewp_decision',
           'pool_decision', 'power_decision', 'calibrate']


def offset_grid(w_max_hz, step_hz=1000.0, device=None):
    """Bank offsets -w_max ... +w_max in steps of step_hz (J = 2 w_max / step + 1 copies), in Hz."""
    j = int(round(w_max_hz / step_hz))
    return torch.arange(-j, j + 1, device=device, dtype=torch.float32) * step_hz


def derotate(x, f_hz, fs_hz):
    """Copies x_n exp(-j 2 pi phi n), phi = f / fs in cycles per sample. x: [B, N] complex; f_hz: [J]. -> [B, J, N]."""
    n = torch.arange(x.shape[-1], device=x.device, dtype=torch.float32)
    phi = (f_hz.to(x.device) / fs_hz)[:, None]
    return x[:, None, :] * torch.exp(-2j * math.pi * phi * n[None, :])


def power_normalize(iq):
    """Scale a real I/Q batch [B, 2, N] to unit average power per frame (the input normalisation used in the letter)."""
    rms = (iq.square().sum(1).mean(-1) + 1e-12).sqrt()
    return iq / rms[:, None, None]


@torch.inference_mode()
def bank_logits(model, x, f_hz, fs_hz, batch=1024, classes=None):
    """Logits of a frozen classifier on every derotated copy. model maps [B, 2, N] real I/Q to [B, C] logits.
    classes: optional index tensor to keep a subset of the model's outputs. Returns float [B, J, C]."""
    out = []
    for f in f_hz:
        xr = derotate(x, f.reshape(1), fs_hz)[:, 0]
        lg = torch.cat([model(power_normalize(torch.stack((xr[i:i + batch].real, xr[i:i + batch].imag), 1)))
                        for i in range(0, len(xr), batch)]).float()
        out.append(lg if classes is None else lg[:, classes])
    return torch.stack(out, 1)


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


def pool_decision(z, T):
    """Logit pooling over copies (EWP with kappa = 0)."""
    return torch.logsumexp(z / T, 1).argmax(1)


def power_decision(z, E):
    """Estimate-then-classify: classify the single copy with the largest power score."""
    return z[torch.arange(len(z)), E.argmax(1)].argmax(1)


def calibrate(cells, Ts=(0.1, 0.2, 0.3, 0.5, 1.0, 2.0, 3.0, 5.0, 10.0),
              kappas=(0, 0.0003, 0.001, 0.003, 0.01, 0.03, 0.1, 0.3, 1), N=128):
    """Choose (T, kappa) by mean accuracy over calibration cells, each a tuple (z [B,J,C], E [B,J], y [B]).
    Use labelled calibration frames that are disjoint from the test frames. Returns (T, kappa, score).
    For the pooling baseline's T (pool_T), pass kappas=(0,)."""
    best = None
    for T in Ts:
        for k in kappas:
            s = sum(float((_ewp(z, E, T, k, N) == y).float().mean()) for z, E, y in cells) / len(cells)
            if best is None or s > best[2]:
                best = (T, k, s)
    return best
