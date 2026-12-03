"""Frames used in the letter: the simulator and RadioML2016.10a with injected offsets.

Simulator: BPSK, QPSK, 8PSK and QAM16, 8 samples per symbol, root-raised-cosine roll-off 0.35, random timing,
128-sample frames at unit average power. Offsets are in Hz at fs = 1 MHz; E_s/N0 is per symbol.
RadioML2016.10a: the 220,000 frames of RML2016.10a_dict.pkl, split 600/200/200 per (class, SNR) with seed 20260920.
"""
import pickle

import numpy as np
import torch

CLASSES = ['8PSK', 'AM-DSB', 'AM-SSB', 'BPSK', 'CPFSK', 'GFSK', 'PAM4', 'QAM16', 'QAM64', 'QPSK', 'WBFM']   # RadioML order
MODS = ['BPSK', 'QPSK', '8PSK', 'QAM16']                 # the four classes of the decision
IDX = [CLASSES.index(m) for m in MODS]                    # their network outputs
N, SPS, BETA, FS = 128, 8, 0.35, 1e6
SNRS, WS = [30, 15, 12, 9, 6], [5000, 25000]              # test and calibration cells
SEED = {'test': 23, 'cal': 29}                            # generator seeds of the test and calibration frames
SPLIT_SEED = 20260920


# ---------------------------------------------------------------- simulator

def _rrc(beta=BETA, sps=SPS, span=10):
    t = np.arange(-span * sps // 2, span * sps // 2 + 1) / sps
    h = np.empty_like(t)
    for i, v in enumerate(t):
        if abs(v) < 1e-10:
            h[i] = 1 + beta * (4 / np.pi - 1)
        elif abs(abs(v) - 1 / (4 * beta)) < 1e-10:
            h[i] = beta / np.sqrt(2) * ((1 + 2 / np.pi) * np.sin(np.pi / (4 * beta)) + (1 - 2 / np.pi) * np.cos(np.pi / (4 * beta)))
        else:
            h[i] = (np.sin(np.pi * v * (1 - beta)) + 4 * beta * v * np.cos(np.pi * v * (1 + beta))) / (np.pi * v * (1 - (4 * beta * v) ** 2))
    return h / np.sqrt(np.sum(h * h))


PULSE = _rrc()
DELAY = (len(PULSE) - 1) // 2


def _symbols(mod, rng, n):
    if mod == 'BPSK': return 1 - 2. * rng.integers(2, size=n)
    if mod == 'QPSK': return np.exp(1j * (np.pi / 2 * rng.integers(4, size=n) + np.pi / 4))
    if mod == '8PSK': return np.exp(2j * np.pi * rng.integers(8, size=n) / 8)
    if mod == 'QAM16': return ((2 * rng.integers(4, size=n) - 3) + 1j * (2 * rng.integers(4, size=n) - 3)) / np.sqrt(10)
    raise ValueError(mod)


def _clean(rng, per_class):
    """Noise-free unit-power frames, per_class of each class in MODS order; 25 frames are cut from each 600-symbol burst."""
    out = []
    for m in MODS:
        fr = []
        for _ in range(per_class // 25):
            up = np.zeros(600 * SPS, complex); up[::SPS] = _symbols(m, rng, 600)
            w = np.convolve(up, PULSE); w = w / np.sqrt(np.mean(np.abs(w[2 * DELAY:-2 * DELAY]) ** 2))
            t = int(rng.integers(SPS)); fr.append(w[2 * DELAY + t:2 * DELAY + t + 25 * N].reshape(25, N))
        out.append(np.concatenate(fr))
    return out


def clean_frames(per_class, seed):
    """Training frames for the simulator: x complex64 [4 per_class, N], y RadioML class indices."""
    fr = _clean(np.random.default_rng(seed), per_class)
    return np.concatenate(fr).astype(np.complex64), np.repeat(IDX, [len(f) for f in fr])


def sim_frames(which, per_class=1500):
    """Test ('test') or calibration ('cal') frames. Returns ({(snr_db, W_hz): complex64 [B, N]}, {W_hz: offsets Hz [B]},
    labels 0..3 in MODS order). Offset uniform in +-W and phase uniform, both shared across SNRs; fresh noise per SNR."""
    rng = np.random.default_rng(SEED[which])
    fr = _clean(rng, per_class); x0 = np.concatenate(fr); y = np.repeat(np.arange(4), [len(f) for f in fr])
    n = np.arange(N); frames, offsets = {}, {}
    for W in [0] + WS:                                    # the W = 0 draw only keeps the random sequence of the letter
        f = rng.uniform(-W, W, len(x0)); th = rng.uniform(0, 2 * np.pi, len(x0))
        rot = x0 * np.exp(1j * (2 * np.pi * (f * 1e-6)[:, None] * n[None] + th[:, None]))
        for s in SNRS:
            noise = (rng.standard_normal(rot.shape) + 1j * rng.standard_normal(rot.shape)) * np.sqrt(10 ** (-s / 10) * SPS / 2)
            if W:
                frames[(s, W)] = (rot + noise).astype(np.complex64)
        if W:
            offsets[W] = f.astype(np.float32)
    return frames, offsets, y


def impair(x, W, g, snr_lo=0.0, snr_hi=30.0):
    """Training impairment: x complex [B, N] -> real I/Q [B, 2, N] with offset uniform in +-W Hz, uniform phase and
    E_s/N0 uniform in [snr_lo, snr_hi] dB, drawn fresh for every call from the torch.Generator g."""
    B, n = x.shape[0], torch.arange(x.shape[1], device=x.device, dtype=torch.float32)
    f = (torch.rand(B, device=x.device, generator=g) * 2 - 1) * W * 1e-6
    th = torch.rand(B, device=x.device, generator=g) * 2 * np.pi
    s = snr_lo + (snr_hi - snr_lo) * torch.rand(B, device=x.device, generator=g)
    r = x * torch.exp(1j * (2 * np.pi * f[:, None] * n[None] + th[:, None]))
    r = r + (torch.randn(r.shape, device=x.device, generator=g) + 1j * torch.randn(r.shape, device=x.device, generator=g)) \
        * torch.sqrt(10 ** (-s / 10) * SPS / 2)[:, None]
    return torch.stack((r.real, r.imag), 1)


# ---------------------------------------------------------------- RadioML2016.10a

class _NumpyOnly(pickle.Unpickler):
    OK = {('numpy.core.multiarray', '_reconstruct'), ('numpy._core.multiarray', '_reconstruct'),
          ('numpy', 'ndarray'), ('numpy', 'dtype'), ('_codecs', 'encode')}

    def find_class(self, module, name):
        if (module, name) not in self.OK:
            raise pickle.UnpicklingError(f'refusing {module}.{name}')
        return super().find_class(module, name)


def load_radioml(path):
    """RML2016.10a_dict.pkl -> x float32 [220000, 2, 128], y class index (CLASSES), snr dB, and the train/val/test
    split used in the letter (600/200/200 frames of every (class, SNR) pair). Also reads the .npz cache of train.py."""
    if str(path).endswith('.npz'):
        with np.load(path) as z:
            return z['x'], z['y'], z['snr'], {k: z[k] for k in ('train', 'val', 'test')}
    with open(path, 'rb') as fh:
        d = _NumpyOnly(fh, encoding='latin1').load()
    keys = sorted(d)
    rng = np.random.default_rng(SPLIT_SEED)
    x, y, snr, split = [], [], [], {'train': [], 'val': [], 'test': []}
    i = 0
    for k in keys:
        a = np.asarray(d[k], dtype=np.float32); ids = np.arange(i, i + len(a)); i += len(a)
        x.append(a); y.append(np.full(len(a), CLASSES.index(k[0]))); snr.append(np.full(len(a), int(k[1])))
        p = rng.permutation(ids)
        split['train'] += p[:600].tolist(); split['val'] += p[600:800].tolist(); split['test'] += p[800:].tolist()
    return (np.concatenate(x), np.concatenate(y).astype(np.int64), np.concatenate(snr).astype(np.int16),
            {k: np.array(v, dtype=np.int64) for k, v in split.items()})


def radioml_test_frames(x, y, snr, test_ids, W=25000, labels=(18, 10, 4, 0), seed=41):
    """Four-class RadioML test frames with an injected offset uniform in +-W Hz (fs taken as 1 MHz).
    Returns {snr_label: (complex64 [B, N], labels 0..3 in MODS order)}; 800 frames per label."""
    rng = np.random.default_rng(seed); four = np.isin(y, IDX); out = {}
    for s in labels:
        ids = test_ids[(snr[test_ids] == s) & four[test_ids]]
        xc = x[ids, 0] + 1j * x[ids, 1]
        f = rng.uniform(-W, W, len(ids)) * 1e-6
        out[s] = ((xc * np.exp(2j * np.pi * f[:, None] * np.arange(N)[None])).astype(np.complex64),
                  np.array([IDX.index(c) for c in y[ids]]))
    return out


def radioml11_test_frames(x, y, snr, test_ids, W=25000, labels=(18, 10, 4, 0), seed=43):
    """All eleven classes of the RadioML test split with an injected offset uniform in +-W Hz.
    Returns {snr_label: (complex64 [B, N], labels as CLASSES indices)}; 2,200 frames per label."""
    rng = np.random.default_rng(seed); out = {}
    for s in labels:
        ids = np.sort(test_ids[snr[test_ids] == s])
        xc = x[ids, 0] + 1j * x[ids, 1]
        f = rng.uniform(-W, W, len(ids)) * 1e-6
        out[s] = ((xc * np.exp(2j * np.pi * f[:, None] * np.arange(N)[None])).astype(np.complex64), y[ids].astype(np.int64))
    return out
