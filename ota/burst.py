"""Burst format of the over-the-air tests and the sync detector.

Burst: guard, 63-symbol BPSK sync, 32-bit header (class, burst id, plan tag, CRC-8), 64-symbol QPSK pilot, 512 payload
symbols of one class, a second pilot, guard. Pulse shaping as in data.py.
"""
import numpy as np

from data import DELAY, PULSE, SPS

MODS = ['BPSK', 'QPSK', '8PSK', 'QAM16', 'GFSK']       # transmitted classes; the letter scores the first four
FRAME = 128
GUARD_SYMBOLS, SYNC_SYMBOLS, HEADER_BITS, PILOT_SYMBOLS, PAYLOAD_SYMBOLS = 32, 63, 32, 64, 512
FRAME_MARGIN = 64                                       # samples skipped at each payload edge: 31 frames per burst
GFSK_BT, GFSK_SENSITIVITY = 0.35, 0.1


def _mseq63():
    """Maximal-length sequence from x^6 + x + 1, as +-1."""
    state, out = [1] * 6, []
    for _ in range(63):
        out.append(state[-1]); fb = state[-1] ^ state[0]
        state = [fb] + state[:-1]
    return 1 - 2 * np.array(out, float)


SYNC = _mseq63()
PILOT = np.exp(1j * (np.pi / 2 * np.random.default_rng(6400).integers(4, size=PILOT_SYMBOLS) + np.pi / 4))


def crc8(bits):
    reg = 0
    for b in bits:
        reg ^= int(b) << 7
        reg = ((reg << 1) ^ 0x07) & 0xFF if reg & 0x80 else (reg << 1) & 0xFF
    return reg


def _bits(value, n):
    return [(value >> (n - 1 - i)) & 1 for i in range(n)]


def header_bits(mod_code, burst_id, plan_tag):
    body = _bits(mod_code, 4) + _bits(burst_id, 12) + _bits(plan_tag, 8)
    return np.array(body + _bits(crc8(body), 8))


def parse_header(bits):
    bits = [int(b) for b in bits]
    body, crc = bits[:24], bits[24:]
    value = lambda b: int(''.join(map(str, b)), 2)
    return {'mod_code': value(body[:4]), 'burst_id': value(body[4:16]), 'plan_tag': value(body[16:24]),
            'crc_ok': value(crc) == crc8(body)}


def shape(symbols):
    up = np.zeros(len(symbols) * SPS, complex); up[::SPS] = symbols
    return np.convolve(up, PULSE)                       # length len * SPS + 2 * DELAY


def _unit(w):
    return w / np.sqrt(np.mean(np.abs(w[2 * DELAY:-2 * DELAY]) ** 2))


def preamble_symbols(bits):
    return np.concatenate((SYNC, 1 - 2. * bits, PILOT))


def payload_symbols(mod, rng, n=PAYLOAD_SYMBOLS):
    if mod in ('BPSK', 'GFSK'): return 1 - 2. * rng.integers(2, size=n)
    if mod == 'QPSK': return np.exp(1j * (np.pi / 2 * rng.integers(4, size=n) + np.pi / 4))
    if mod == '8PSK': return np.exp(2j * np.pi * rng.integers(8, size=n) / 8)
    if mod == 'QAM16': return ((2 * rng.integers(4, size=n) - 3) + 1j * (2 * rng.integers(4, size=n) - 3)) / np.sqrt(10)
    raise ValueError(mod)


def _gfsk(bits_pm):
    t = np.arange(-4 * SPS // 2, 4 * SPS // 2 + 1) / SPS
    g = np.exp(-2 * (np.pi * GFSK_BT * t) ** 2 / np.log(2)); g = g / g.sum()
    return np.exp(1j * np.cumsum(GFSK_SENSITIVITY * np.convolve(np.repeat(bits_pm, SPS), g, 'same')))


def build_burst(mod, burst_id, plan_tag, seed):
    """Waveform of one burst and the sample offsets of its parts, relative to the burst start."""
    pre = _unit(shape(preamble_symbols(header_bits(MODS.index(mod), burst_id, plan_tag))))
    sym = payload_symbols(mod, np.random.default_rng([seed, burst_id]))
    payload = _gfsk(sym) if mod == 'GFSK' else _unit(shape(sym))
    tail = _unit(shape(PILOT)); guard = np.zeros(GUARD_SYMBOLS * SPS, complex)
    parts = [guard, pre, payload, tail, guard]
    starts = np.cumsum([0] + [len(p) for p in parts])
    layout = {'preamble': int(starts[1]), 'payload': int(starts[2]), 'payload_len': len(payload),
              'tail': int(starts[3]), 'length': int(starts[-1])}
    return np.concatenate(parts), layout


def burst_train(seed, bursts_per_mod=4, plan_tag=None):
    """Cyclic transmit waveform: bursts_per_mod bursts of every class in a seeded random order, unit peak.
    Returns (waveform, table of bursts with class, id and position)."""
    plan_tag = seed % 256 if plan_tag is None else plan_tag
    order = [m for m in MODS for _ in range(bursts_per_mod)]
    np.random.default_rng(seed).shuffle(order)
    waves, table, pos = [], [], 0
    for burst_id, mod in enumerate(order):
        w, layout = build_burst(mod, burst_id, plan_tag, seed)
        table.append({'burst_id': burst_id, 'modulation': mod, 'train_offset': pos, **layout})
        waves.append(w); pos += len(w)
    wave = np.concatenate(waves)
    return wave / np.max(np.abs(wave)), table


def preamble_reference(bits):
    """Known preamble waveform for a decoded header, normalised as transmitted."""
    return _unit(shape(preamble_symbols(np.asarray(bits))))


SYNC_TEMPLATE = shape(SYNC)[:len(SYNC) * SPS + DELAY]   # sync without the header-dependent tail


def detect(rx, max_nu=0.03, threshold=0.5, min_gap=None):
    """Sync occurrences by normalised correlation over an offset grid (step 0.5 / template length, coherent loss under
    1 dB). Returns sorted (start of sync template, coarse offset in cycles per sample, normalised peak)."""
    from scipy.signal import fftconvolve
    tpl = SYNC_TEMPLATE; L = len(tpl); n = np.arange(L)
    step = 0.5 / L; k = int(np.ceil(max_nu / step)); grid = step * np.arange(-k, k + 1)
    energy = np.sqrt(np.maximum(fftconvolve(np.abs(rx) ** 2, np.ones(L), 'valid'), 1e-20))
    best = np.zeros(len(rx) - L + 1); best_nu = np.zeros_like(best)
    for nu in grid:
        t = tpl * np.exp(2j * np.pi * nu * n)
        c = np.abs(fftconvolve(rx, t[::-1].conj(), 'valid')) / (energy * np.linalg.norm(t))
        better = c > best; best[better] = c[better]; best_nu[better] = nu
    min_gap = min_gap or L
    hits, taken = [], np.zeros(len(best), bool)
    for i in np.argsort(best)[::-1]:
        if best[i] < threshold: break
        if taken[i]: continue
        hits.append((int(i), float(best_nu[i]), float(best[i])))
        taken[max(0, i - min_gap):i + min_gap] = True
    return sorted(hits)
