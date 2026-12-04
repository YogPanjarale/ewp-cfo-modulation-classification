"""Raw captures -> bursts and 128-sample frames:  python -m ota.process captures/<run-id>

Each burst's reference offset is refined in three stages: sync, whole preamble, then the phase step between the two
pilots. Frames are cut from the payload without correction. Writes captures/<run-id>/processed/.
"""
import argparse
import json
from pathlib import Path

import numpy as np

from data import CLASSES, DELAY, PULSE, SPS
from ota.burst import (FRAME, FRAME_MARGIN, HEADER_BITS, MODS, PILOT, SYNC, SYNC_TEMPLATE, detect, parse_header,
                       preamble_reference, shape)
from ota.capture import save_json, sha256


def estimate_from_reference(rx, reference, block=64):
    """Offset of rx against a known aligned reference: weighted slope of block-correlation phases (cycles/sample)."""
    k = len(rx) // block
    c = (rx[:k * block] * reference[:k * block].conj()).reshape(k, block).sum(1)
    centre = block * np.arange(k) + (block - 1) / 2
    phase = np.unwrap(np.angle(c)); w = np.abs(c)
    design = np.column_stack((centre, np.ones(k)))
    fit = np.linalg.lstsq(design * w[:, None], phase * w, rcond=None)[0]
    residual = phase - design @ fit
    return {'nu': float(fit[0] / (2 * np.pi)), 'phase_intercept_rad': float(fit[1]),
            'phase_residual_rms_rad': float(np.sqrt(np.average(residual ** 2, weights=w ** 2)))}


def symbols_at(seg, count, first=0):
    """Matched-filter a preamble-aligned segment and sample the symbol centres."""
    y = np.convolve(seg, PULSE[::-1].conj())
    idx = 2 * DELAY + (first + np.arange(count)) * SPS
    return y[idx[idx < len(y)]]


def analyze_burst(z, start, coarse_nu, tail_from_pre=None):
    """Measure the burst whose sync starts at z[start]; decode the header only if tail_from_pre is None."""
    n_pre = (SYNC.size + HEADER_BITS + PILOT.size) * SPS + 2 * DELAY
    if start + (tail_from_pre or n_pre) + PILOT.size * SPS + 2 * DELAY > len(z):
        return None
    derot = lambda seg, s0, nu: seg * np.exp(-2j * np.pi * nu * (s0 + np.arange(len(seg))))
    # stage 1: sync only, enough to decode the header coherently
    nu1 = coarse_nu + estimate_from_reference(derot(z[start:start + len(SYNC_TEMPLATE)], start, coarse_nu), SYNC_TEMPLATE)['nu']
    pre = derot(z[start:start + n_pre], start, nu1)
    y = symbols_at(pre, SYNC.size + HEADER_BITS)
    gain = np.vdot(SYNC, y[:SYNC.size]) / np.vdot(SYNC, SYNC)
    bits = (np.real(y[SYNC.size:] / gain) < 0).astype(int)
    header = parse_header(bits)
    if not header['crc_ok'] or tail_from_pre is None:
        return {'header': header}
    # stage 2: the whole known preamble
    ref = preamble_reference(bits)
    f2 = estimate_from_reference(pre[:len(ref)], ref)
    nu2 = nu1 + f2['nu']
    # stage 3: phase step between the preamble and the tail pilot
    tail_ref = shape(PILOT); tail_ref /= np.sqrt(np.mean(np.abs(tail_ref[2 * DELAY:-2 * DELAY]) ** 2))
    t0 = start + tail_from_pre
    tail = derot(z[t0:t0 + len(tail_ref)], t0, nu2)
    pre_d = derot(z[start:start + len(ref)], start, nu2)
    ph_pre = np.angle(np.vdot(ref, pre_d)); ph_tail = np.angle(np.vdot(tail_ref, tail))
    centre_gap = (t0 + len(tail_ref) / 2) - (start + len(ref) / 2)
    nu3 = nu2 + np.angle(np.exp(1j * (ph_tail - ph_pre))) / (2 * np.pi * centre_gap)
    # pilot SNR on the preamble symbols after the final derotation
    ys = symbols_at(derot(z[start:start + n_pre], start, nu3), SYNC.size + HEADER_BITS + PILOT.size)
    known = np.concatenate((SYNC, 1 - 2. * bits, PILOT))[:len(ys)]
    g = np.vdot(known, ys) / np.vdot(known, known)
    snr = 10 * np.log10(np.abs(g) ** 2 * np.mean(np.abs(known) ** 2) / max(np.mean(np.abs(ys - g * known) ** 2), 1e-20))
    return {'header': header, 'nu_coarse': coarse_nu, 'nu_sync': nu1, 'nu_preamble': nu2, 'nu_long': nu3,
            'pilot_phase_residual_rms_rad': f2['phase_residual_rms_rad'], 'pilot_snr_db': float(snr),
            'tail_phase_step_rad': float(np.angle(np.exp(1j * (ph_tail - ph_pre))))}


def base_record(plan, cap):
    return {'run_id': plan['run_id'], 'capture_id': cap['capture_id'], 'step': cap['step'], 'reference': cap['reference'],
            'modulation': None, 'tx_hz': cap['tx_hz'], 'rx_hz': cap['rx_hz'], 'sample_rate_hz': plan['sample_rate_hz'],
            'commanded_offset_hz': cap['commanded_offset_hz'], 'measured_offset_hz': None,
            'clipping_fraction': cap['clipping_fraction'], 'raw_path': cap['raw_path'], 'raw_sha256': cap['raw_sha256']}


def process(run_dir, threshold=0.5, max_nu=0.08):
    run_dir = Path(run_dir); plan = json.loads((run_dir / 'plan.json').read_text())
    caps = [json.loads(l) for l in (run_dir / 'captures.jsonl').read_text().splitlines() if l.strip()]
    fs = plan['sample_rate_hz']; table = {b['burst_id']: b for b in plan['bursts']}; noise = plan.get('noise_power')
    records, frames, meta = [], [], []
    for cap in caps:
        path = run_dir / cap['raw_path']
        if sha256(path) != cap['raw_sha256']:
            raise ValueError(f'hash mismatch {path}')
        z = np.load(path).astype(complex)
        hits = detect(z, max_nu=max_nu, threshold=threshold)
        for start, coarse, peak in hits:
            bad = lambda bid, note: records.append(dict(base_record(plan, cap), burst_id=bid, alignment_score=peak,
                                                        sync_index=start, notes=note))
            probe = analyze_burst(z, start, coarse)     # the tail position depends on the payload, known from the header
            if probe is None or not probe['header']['crc_ok']:
                bad(None, 'header CRC failed' if probe else 'truncated at capture edge'); continue
            h = probe['header']; b = table.get(h['burst_id'])
            if b is None or h['plan_tag'] != plan['plan_tag'] or MODS[h['mod_code']] != b['modulation']:
                bad(h['burst_id'], 'header disagrees with plan'); continue
            m = analyze_burst(z, start, coarse, b['tail'] - b['preamble'])
            if m is None:
                bad(b['burst_id'], 'tail outside capture'); continue
            pay0 = start + b['payload'] - b['preamble']
            lo, hi = pay0 + FRAME_MARGIN, pay0 + b['payload_len'] - FRAME_MARGIN
            starts = list(range(lo, hi - FRAME + 1, FRAME))
            power = float(np.mean(np.abs(z[lo:hi]) ** 2))
            snr_db = float(10 * np.log10(max(power - noise, 1e-12) / noise)) if noise else None
            records.append(dict(base_record(plan, cap), burst_id=b['burst_id'], modulation=b['modulation'],
                                measured_offset_hz=m['nu_long'] * fs, measured_nu=m['nu_long'], nu_preamble=m['nu_preamble'],
                                nu_coarse=m['nu_coarse'], pilot_phase_residual_rms_rad=m['pilot_phase_residual_rms_rad'],
                                pilot_snr_db=m['pilot_snr_db'], tail_phase_step_rad=m['tail_phase_step_rad'],
                                payload_power=power, snr_db=snr_db, alignment_score=peak, sync_index=start,
                                frames=len(starts), notes='', burst_key=f"{cap['capture_id']}:{start}"))
            for s in starts:
                frames.append(z[s:s + FRAME])
                meta.append((CLASSES.index(b['modulation']), cap['commanded_offset_hz'] / fs, m['nu_long'], len(records) - 1, s,
                             np.nan if snr_db is None else snr_db))
        print(cap['capture_id'], 'offset', cap['commanded_offset_hz'], 'detections', len(hits), flush=True)
    out = run_dir / 'processed'; out.mkdir(exist_ok=True)
    with (out / 'bursts.jsonl').open('w', encoding='utf-8') as f:
        for r in records:
            f.write(json.dumps(r) + '\n')
    meta = np.array(meta, float).reshape(-1, 6)
    np.savez_compressed(out / 'frames.npz', frames=np.array(frames, np.complex64).reshape(-1, FRAME),
                        label=meta[:, 0].astype(int), commanded_nu=meta[:, 1], measured_nu=meta[:, 2],
                        record=meta[:, 3].astype(int), sample_index=meta[:, 4].astype(int), snr_db=meta[:, 5])
    summary = summarize(records)
    save_json(out / 'summary.json', summary)
    print(json.dumps({k: v for k, v in summary.items() if k != 'per_step'}, indent=1))
    print('PROCESS COMPLETE', out)
    return summary


def summarize(records):
    good = [r for r in records if r.get('measured_nu') is not None]
    steps = {}
    for r in good:
        steps.setdefault(r['commanded_offset_hz'], []).append(r)
    per = []
    for f, rs in sorted(steps.items()):
        meas = np.array([r['measured_offset_hz'] for r in rs])
        per.append({'commanded_offset_hz': f, 'bursts': len(rs), 'measured_mean_hz': float(meas.mean()),
                    'measured_std_hz': float(meas.std()), 'error_mean_hz': float(meas.mean() - f),
                    'pilot_snr_db_median': float(np.median([r['pilot_snr_db'] for r in rs])),
                    'snr_db_median': float(np.median([r['snr_db'] for r in rs])) if rs[0].get('snr_db') is not None else None})
    fit = None
    if len(per) >= 2:
        c = np.array([p['commanded_offset_hz'] for p in per]); m = np.array([p['measured_mean_hz'] for p in per])
        slope, icpt = np.polyfit(c, m, 1); fit = {'slope': float(slope), 'intercept_hz': float(icpt)}
    snr = [r['snr_db'] for r in good if r.get('snr_db') is not None]
    return {'records': len(records), 'valid_bursts': len(good), 'invalid': len(records) - len(good),
            'invalid_reasons': {k: sum(r['notes'] == k for r in records) for k in {r['notes'] for r in records if r['notes']}},
            'frames': int(sum(r['frames'] for r in good)), 'measured_vs_commanded_fit': fit,
            'snr_db': {'median': float(np.median(snr)), 'p10_p90': [float(np.percentile(snr, q)) for q in (10, 90)]} if snr else None,
            'pilot_snr_db_median': float(np.median([r['pilot_snr_db'] for r in good])) if good else None,
            'per_step': per}


def main():
    p = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    p.add_argument('run_dir')
    p.add_argument('--threshold', type=float, default=0.5); p.add_argument('--max-nu', type=float, default=0.08)
    a = p.parse_args()
    process(a.run_dir, a.threshold, a.max_nu)


if __name__ == '__main__':
    main()
