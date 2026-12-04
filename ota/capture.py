"""Transmit the burst train on one board and record raw buffers on the other (commands in ota/README.md).

natural: no retuning, one buffer every 5 s for 5 min. sweep: receiver retuned to 0, +-4, ..., +-24 kHz in shuffled
order, 8 buffers per step. Defaults are the letter's settings. Writes captures/<run-id>/: plan.json, tx_wave.npy,
captures.jsonl, raw/.
"""
import argparse
import datetime as dt
import hashlib
import json
import time
from pathlib import Path

import numpy as np

from ota.burst import burst_train, detect
from ota.radio import FULL_SCALE, BoardPair, SimLink

SWEEP_HZ = list(range(-24000, 0, 4000)) + list(range(4000, 24001, 4000))      # order fixes the shuffle


def sha256(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for chunk in iter(lambda: f.read(1 << 20), b''):
            h.update(chunk)
    return h.hexdigest()


def save_json(path, value):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(json.dumps(value, indent=2, allow_nan=False), encoding='utf-8')


def clipping_fraction(z):
    return float(np.mean((np.abs(z.real) >= FULL_SCALE - 1) | (np.abs(z.imag) >= FULL_SCALE - 1)))


def schedule(offsets, seed, reference_every, captures_per_step):
    """Shuffled offsets with a zero-offset reference step before every reference_every-th offset and at the end."""
    order = list(offsets); np.random.default_rng(seed + 1).shuffle(order)
    steps = []
    for i, f in enumerate(order):
        if i % reference_every == 0:
            steps.append({'commanded_offset_hz': 0, 'reference': True})
        steps.append({'commanded_offset_hz': int(f), 'reference': False})
    steps.append({'commanded_offset_hz': 0, 'reference': True})
    return [dict(s, step=i, captures=captures_per_step) for i, s in enumerate(steps)]


def make_radio(a):
    common = dict(sample_rate_hz=a.sample_rate, tx_hz=a.tx_hz, buffer_size=a.buffer)
    if a.sim:
        return SimLink(**common, snr_db=a.sim_snr, natural_hz=a.sim_natural_hz, seed=a.seed)
    return BoardPair(a.uri, tx_gain_db=a.tx_gain, rx_gain_db=a.rx_gain, rf_bandwidth_hz=a.rf_bandwidth, rx_uri=a.rx_uri, **common)


def run(a):
    out = Path(a.out) / a.run_id
    if (out / 'plan.json').exists():
        raise FileExistsError(f'{out} exists; choose a new --run-id')
    (out / 'raw').mkdir(parents=True)
    natural = a.cmd == 'natural'
    wave, table = burst_train(a.seed, a.bursts_per_mod)
    np.save(out / 'tx_wave.npy', wave.astype(np.complex64))
    steps = ([{'commanded_offset_hz': 0, 'reference': True, 'step': 0, 'captures': None}] if natural else
             schedule(a.offsets, a.seed, a.reference_every, a.captures_per_step))
    radio = make_radio(a)
    plan = {'run_id': a.run_id, 'seed': a.seed, 'plan_tag': a.seed % 256, 'created_utc': dt.datetime.now(dt.timezone.utc).isoformat(),
            'args': vars(a), 'sample_rate_hz': a.sample_rate, 'symbol_rate_hz': a.sample_rate / 8, 'tx_hz': a.tx_hz,
            'tx_wave_sha256': sha256(out / 'tx_wave.npy'), 'train_length': len(wave), 'bursts': table, 'steps': steps,
            'device': radio.info(), 'sign_convention': 'commanded_offset_hz = tx_hz - rx_hz + rx_trim_hz',
            'rx_trim_hz': a.rx_trim_hz, 'natural_mode': natural, 'notes': a.notes}
    save_json(out / 'plan.json', plan)
    log = (out / 'captures.jsonl').open('a', encoding='utf-8')

    def take(cid, s):
        z = radio.receive(); path = out / 'raw' / f'{cid}.npy'; np.save(path, z)
        row = {'capture_id': cid, 'step': s['step'], 'reference': s['reference'], 'commanded_offset_hz': s['commanded_offset_hz'],
               'tx_hz': a.tx_hz, 'rx_hz': radio.get_rx_hz(), 'rx_trim_hz': a.rx_trim_hz,
               'time_utc': dt.datetime.now(dt.timezone.utc).isoformat(), 'samples': len(z),
               'rms': float(np.sqrt(np.mean(np.abs(z) ** 2))), 'peak': float(np.max(np.abs(z))),
               'clipping_fraction': clipping_fraction(z), 'raw_path': str(path.relative_to(out).as_posix()),
               'raw_sha256': sha256(path)}
        log.write(json.dumps(row) + '\n'); log.flush()
        print(f"{cid} offset {s['commanded_offset_hz']:+6d} Hz, rms {row['rms']:.0f}, clipping {row['clipping_fraction']}", flush=True)

    try:
        for _ in range(a.settle_buffers):
            radio.receive()
        idle = []
        for k in range(a.idle_captures):                # transmitter idle: noise floor for the SNR of every burst
            z = radio.receive(); path = out / 'raw' / f'idle_c{k}.npy'; np.save(path, z)
            idle.append({'raw_path': str(path.relative_to(out).as_posix()), 'raw_sha256': sha256(path),
                         'noise_power': float(np.mean(np.abs(z - z.mean()) ** 2)), 'clipping_fraction': clipping_fraction(z)})
        plan['idle_noise'] = idle
        plan['noise_power'] = float(np.median([r['noise_power'] for r in idle])) if idle else None
        save_json(out / 'plan.json', plan)
        radio.transmit(wave); time.sleep(a.settle_seconds)
        if natural:
            radio.set_rx_hz(a.tx_hz + a.rx_trim_hz); time.sleep(a.settle_seconds)
            for _ in range(a.settle_buffers):
                radio.receive()
            t_end, k = time.time() + 60 * a.minutes, 0
            while time.time() < t_end:
                take(f's000_c{k}', steps[0]); k += 1
                time.sleep(max(0., a.interval))
        else:
            for s in steps:
                radio.set_rx_hz(a.tx_hz - s['commanded_offset_hz'] + a.rx_trim_hz); time.sleep(a.settle_seconds)
                for _ in range(a.settle_buffers):
                    radio.receive()
                for k in range(s['captures']):
                    take(f"s{s['step']:03d}_c{k}", s)
    finally:
        log.close(); radio.close()
    print('RUN COMPLETE', out)


def probe(a):
    """Signal and noise levels, clipping and the pilot-measured offset; aim for about -15 dBFS."""
    from ota.process import analyze_burst
    wave, table = burst_train(a.seed, 1)
    radio = make_radio(a)
    dbfs = lambda r: 20 * np.log10(max(r, 1e-9) / FULL_SCALE)
    try:
        radio.set_rx_hz(a.tx_hz + a.rx_trim_hz)
        for _ in range(a.settle_buffers):
            radio.receive()
        idle = radio.receive(); radio.transmit(wave); time.sleep(a.settle_seconds)
        for _ in range(a.settle_buffers):
            radio.receive()
        z = radio.receive()
    finally:
        radio.close()
    zc, by_id, nus = z.astype(complex), {b['burst_id']: b for b in table}, []
    hits = detect(zc, max_nu=a.max_nu)
    for start, coarse, _ in hits[:20]:
        m = analyze_burst(zc, start, coarse)
        if m and m['header']['crc_ok'] and m['header']['burst_id'] in by_id:
            b = by_id[m['header']['burst_id']]; full = analyze_burst(zc, start, coarse, b['tail'] - b['preamble'])
            if full:
                nus.append(full['nu_long'])
    rms = float(np.sqrt(np.mean(np.abs(z) ** 2)))
    print(json.dumps({'noise_rms_dbfs': dbfs(float(np.sqrt(np.mean(np.abs(idle) ** 2)))), 'signal_rms_dbfs': dbfs(rms),
                      'clipping_fraction': clipping_fraction(z), 'sync_detections': len(hits),
                      'pilot_offset_hz': float(np.median(nus) * a.sample_rate) if nus else None,
                      'suggested_rx_gain_change_db': round(-15 - dbfs(rms), 1)}, indent=1))


def list_boards(a):
    import iio
    for uri, desc in iio.scan_contexts().items():
        print(uri, '|', desc)


def main():
    p = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    sub = p.add_subparsers(dest='cmd', required=True)
    sub.add_parser('list')
    for name in ('probe', 'natural', 'sweep'):
        q = sub.add_parser(name)
        q.add_argument('--sim', action='store_true', help='simulated link instead of boards')
        q.add_argument('--sim-snr', type=float, default=25.); q.add_argument('--sim-natural-hz', type=float, default=0.)
        q.add_argument('--uri', default='ip:192.168.2.1', help='transmitting board'); q.add_argument('--rx-uri', help='receiving board')
        q.add_argument('--rx-trim-hz', type=float, default=0., help='fixed receiver LO shift (letter: 44000)')
        q.add_argument('--tx-hz', type=int, default=2_483_000_000); q.add_argument('--sample-rate', type=int, default=1_000_000)
        q.add_argument('--rf-bandwidth', type=int, default=1_000_000)
        q.add_argument('--tx-gain', type=float, default=0.); q.add_argument('--rx-gain', type=float, default=56.)
        q.add_argument('--buffer', type=int, default=2 ** 18)
        q.add_argument('--settle-seconds', type=float, default=0.2); q.add_argument('--settle-buffers', type=int, default=4)
        q.add_argument('--seed', type=int, default=20261005, help='burst train and sweep order')
        q.add_argument('--max-nu', type=float, default=0.08, help='probe: sync search range, cycles per sample')
        if name == 'probe':
            continue
        q.add_argument('--run-id', required=True); q.add_argument('--out', default='captures')
        q.add_argument('--bursts-per-mod', type=int, default=4); q.add_argument('--idle-captures', type=int, default=10)
        q.add_argument('--notes', default='')
        if name == 'natural':
            q.add_argument('--minutes', type=float, default=5.); q.add_argument('--interval', type=float, default=5.)
        else:
            q.add_argument('--offsets', type=int, nargs='+', default=SWEEP_HZ)
            q.add_argument('--reference-every', type=int, default=4); q.add_argument('--captures-per-step', type=int, default=8)
    a = p.parse_args()
    {'list': list_boards, 'probe': probe, 'natural': run, 'sweep': run}[a.cmd](a)


if __name__ == '__main__':
    main()
