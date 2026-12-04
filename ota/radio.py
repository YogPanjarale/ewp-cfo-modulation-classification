"""Two AD936x boards through pyadi-iio (TX on one, RX on the other), and a simulated link with the same interface.
Commanded offset = tx_hz - rx_hz + rx_trim_hz.
"""
import numpy as np

FULL_SCALE = 2048.0                                     # 12-bit samples as returned by pyadi-iio


class BoardPair:
    """TX on `uri`, RX on `rx_uri` (independent oscillators); one board in loopback if rx_uri is None."""
    kind = 'board'

    def __init__(self, uri, sample_rate_hz, tx_hz, tx_gain_db, rx_gain_db, rf_bandwidth_hz, buffer_size, rx_uri=None):
        import adi
        self.sdr = adi.Pluto(uri)
        self.rx_sdr = adi.Pluto(rx_uri) if rx_uri and rx_uri != uri else self.sdr
        for d in {id(self.sdr): self.sdr, id(self.rx_sdr): self.rx_sdr}.values():
            d.sample_rate = int(sample_rate_hz)
            d.rx_rf_bandwidth = d.tx_rf_bandwidth = int(rf_bandwidth_hz)
            d.tx_lo = d.rx_lo = int(tx_hz)
        t, r = self.sdr, self.rx_sdr
        r.gain_control_mode_chan0 = 'manual'
        r.rx_hardwaregain_chan0 = float(rx_gain_db)
        t.tx_hardwaregain_chan0 = float(tx_gain_db)
        r.rx_buffer_size = int(buffer_size)
        t.tx_cyclic_buffer = True
        if r is not t:                                  # silence the receiver board's own transmitter
            self.kind = 'board_pair'
            r.tx_hardwaregain_chan0 = -89.
            r._ctrl.find_channel('altvoltage1', True).attrs['powerdown'].value = '1'

    def info(self):
        t, r = self.sdr, self.rx_sdr
        fw = lambda d: dict(getattr(d.ctx, 'attrs', {})).get('fw_version')
        return {'kind': self.kind, 'sample_rate_hz': int(r.sample_rate), 'tx_hz': int(t.tx_lo), 'rx_hz': int(r.rx_lo),
                'rx_rf_bandwidth_hz': int(r.rx_rf_bandwidth), 'tx_gain_db': float(t.tx_hardwaregain_chan0),
                'rx_gain_db': float(r.rx_hardwaregain_chan0), 'firmware': [fw(t), fw(r)]}

    def transmit(self, wave):
        """Start cyclic transmission of a unit-peak complex waveform."""
        self.sdr.tx_destroy_buffer()
        self.sdr.tx(np.asarray(wave * 2 ** 14 * 0.5, np.complex64))

    def set_rx_hz(self, hz): self.rx_sdr.rx_lo = int(round(hz))
    def get_rx_hz(self): return int(self.rx_sdr.rx_lo)
    def receive(self): return np.asarray(self.rx_sdr.rx(), np.complex64)

    def close(self):
        try:
            self.sdr.tx_destroy_buffer()
        except Exception:
            pass


class SimLink:
    """No hardware: random delay and phase, commanded plus natural offset, white noise, 12-bit clipping."""
    kind = 'simulated'

    def __init__(self, sample_rate_hz, tx_hz, buffer_size, snr_db=25., natural_hz=0., level=0.25, seed=0, **_):
        self.fs, self.tx_hz, self.rx_hz, self.n = float(sample_rate_hz), float(tx_hz), float(tx_hz), int(buffer_size)
        self.snr_db, self.extra_nu, self.level = snr_db, natural_hz / sample_rate_hz, level
        self.rng = np.random.default_rng(seed); self.wave = None; self.clock = 0

    def info(self):
        return {'kind': self.kind, 'sample_rate_hz': self.fs, 'tx_hz': self.tx_hz, 'rx_hz': self.rx_hz, 'snr_db': self.snr_db,
                'natural_hz': self.extra_nu * self.fs}

    def transmit(self, wave): self.wave = np.asarray(wave, complex) / np.max(np.abs(wave))
    def set_rx_hz(self, hz): self.rx_hz = float(round(hz))
    def get_rx_hz(self): return int(self.rx_hz)
    def close(self): pass

    def receive(self):
        sigma = self.level * FULL_SCALE * np.sqrt(0.25 / 2 / 10 ** (self.snr_db / 10))   # idle TX gives the noise floor
        z = np.zeros(self.n, complex)
        if self.wave is not None:
            start = self.rng.integers(len(self.wave))
            z = self.wave[(start + np.arange(self.n)) % len(self.wave)] * self.level * FULL_SCALE
            nu = (self.tx_hz - self.rx_hz) / self.fs + self.extra_nu
            z = z * np.exp(1j * (2 * np.pi * nu * (self.clock + np.arange(self.n)) + self.rng.uniform(0, 2 * np.pi)))
        self.clock += self.n
        z = z + (self.rng.standard_normal(self.n) + 1j * self.rng.standard_normal(self.n)) * sigma
        clip = lambda v: np.clip(np.round(v), -FULL_SCALE, FULL_SCALE - 1)
        return (clip(z.real) + 1j * clip(z.imag)).astype(np.complex64)
