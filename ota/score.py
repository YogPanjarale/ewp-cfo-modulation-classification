"""Over-the-air accuracy of every method (Table III, Fig. 4), from processed captures. Run from the repository root:

  python -m ota.score frames --net cnn2 --narrow <5 narrow best.pt> --wide <8 wide best.pt, seed order> \
      --runs captures/r01 ... captures/r16 --cache results/ota_natural.pt [--conds real syn syn12 syn9]
  python -m ota.score summary --cache results/ota_natural.pt [--per-step]

Frames: the four linear classes, every fifth frame of each burst (at most 7 per burst). Conditions:
  real          received frames, at the residual offset left after the trim (reference: the pilot-measured offset)
  syn           pilot-compensated frames with one new offset per burst, uniform in +-25 kHz
  syn12, syn9   syn with white noise added to E_s/N0 = 12 or 9 dB
Methods: nobank (zero-offset copy), power, phase, pool, ewp, oracle (copy nearest the reference offset) on the
narrow models; wide (median of the first five wide models) and ens (mean softmax of all wide models).
summary gives medians over seeds and 95% two-stage bootstrap intervals of EWP minus each method (runs, then bursts
within runs, with seeds resampled); --per-step splits a sweep by commanded offset (Fig. 4). The intervals draw from
one random stream over the networks in the order they were scored; the letter's order is cnn2 lstm adamr ffrcnet
resnet feat gtmhtcm kef dstcn. syn12 and syn9 noise depends on the device (the letter used a GPU).
"""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch

import data
import networks
from train import power_normalize

MODS = data.MODS
METHODS = ['nobank', 'power', 'phase', 'pool', 'ewp', 'oracle']


def load(runs):
    """Kept frames of the processed runs: frames, measured and commanded offset (cycles/sample), labels, burst, run."""
    X, nu, cmd, lab, burst, run, nb = [], [], [], [], [], [], 0
    for ri, r in enumerate(runs):
        z = np.load(Path(r) / 'processed' / 'frames.npz')
        cls = np.array(data.CLASSES)[z['label']]; rec = z['record']
        pos = np.zeros(len(rec), int)
        for i in range(1, len(rec)):
            pos[i] = pos[i - 1] + 1 if rec[i] == rec[i - 1] else 0
        keep = np.isin(cls, MODS) & (pos % 5 == 0)
        _, b = np.unique(rec[keep], return_inverse=True)
        X.append(z['frames'][keep]); nu.append(z['measured_nu'][keep]); cmd.append(z['commanded_nu'][keep])
        lab.append([MODS.index(c) for c in cls[keep]]); burst.append(b + nb); run.append(np.full(keep.sum(), ri))
        nb += b.max() + 1
    return tuple(np.concatenate(v) for v in (X, nu, cmd, lab, burst, run))


def frames(a):
    dev = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    cal = json.loads(Path(a.settings).read_text())['networks'][a.net]
    T, K, Tp = cal['T'], cal['kappa'], cal['pool_T']
    X, nu, cmd, lab, burst, run = load(a.runs); B = burst.max() + 1
    print(f'{len(a.runs)} runs, {B} bursts, {len(lab)} frames', flush=True)
    IDX = torch.tensor(data.IDX, device=dev)
    FS = torch.arange(-25000, 25001, 1000, device=dev, dtype=torch.float32) * 1e-6; J = len(FS)   # bank, cycles/sample
    kt = torch.arange(128, device=dev, dtype=torch.float32)
    x = torch.tensor(X, device=dev); nut = torch.tensor(nu, device=dev, dtype=torch.float32)
    clean = x * torch.exp(-2j * np.pi * nut[:, None] * kt[None])
    fsyn = (np.random.default_rng(19).uniform(-25000, 25000, B) * 1e-6)[burst]
    syn = clean * torch.exp(2j * np.pi * torch.tensor(fsyn, device=dev, dtype=torch.float32)[:, None] * kt[None])

    def noisy(v, esn0):                                 # per-sample SNR = E_s/N0 - 9 dB at 8 samples per symbol
        s2 = v.abs().pow(2).mean(1, keepdim=True) / 10 ** ((esn0 - 9) / 10)
        g = torch.Generator(device=dev).manual_seed(int(esn0))
        return v + torch.complex(torch.randn(v.shape, device=dev, generator=g),
                                 torch.randn(v.shape, device=dev, generator=g)) * (s2 / 2).sqrt()
    make = {'real': lambda: (x, nu), 'syn': lambda: (syn, fsyn), 'syn12': lambda: (noisy(syn, 12), fsyn),
            'syn9': lambda: (noisy(syn, 9), fsyn)}
    COND = {c: make[c]() for c in a.conds}

    def evidence(v):                                    # power score (ewp.power_score) and phase concentration, [N, J]
        xn = v / v.abs().pow(2).mean(1, keepdim=True).sqrt(); E = []
        for M in (4, 8):
            zz = xn ** M; zz = zz / zz.abs().pow(2).sum(1, keepdim=True).sqrt()
            E.append((zz @ torch.exp(-2j * np.pi * M * FS[:, None] * kt[None]).T).abs().pow(2))
        ph = []
        for j in range(J):
            ang = torch.angle(xn * torch.exp(-2j * np.pi * FS[j] * kt[None]))
            b = ((ang + np.pi) / (2 * np.pi) * 24).long().clamp(0, 23)
            p = torch.zeros(len(xn), 24, device=dev).scatter_add_(1, b, torch.ones_like(ang)); p = p / p.sum(1, keepdim=True)
            ph.append(1 + (p * torch.log(p + 1e-12)).sum(1) / np.log(24))
        return torch.stack(E, 2).max(2).values, torch.stack(ph, 1)
    EV = {c: evidence(v) for c, (v, _) in COND.items()}
    ORC = {c: (torch.tensor(ft, device=dev, dtype=torch.float32)[:, None] - FS[None]).abs().argmin(1) for c, (_, ft) in COND.items()}
    Y = torch.tensor(lab, device=dev)
    logits = lambda m, v: torch.cat([m(power_normalize(torch.stack((v[i:i + 2048].real, v[i:i + 2048].imag), 1)))[:, IDX].float()
                                     for i in range(0, len(v), 2048)])
    pick = lambda z, j: z[torch.arange(len(z), device=dev), j].argmax(1)

    cache = Path(a.cache)
    D = torch.load(cache, weights_only=False) if cache.exists() else {}
    if D and D['_runs'] != [str(r) for r in a.runs]:
        raise SystemExit(f'{cache} holds other runs; use another --cache')
    D.update(_runs=[str(r) for r in a.runs], _burst=torch.tensor(burst), _run=torch.tensor(run), _lab=torch.tensor(lab),
             _cmd_hz=torch.tensor(np.round(cmd * 1e6 / 1000) * 1000), _meas_hz=torch.tensor(nu * 1e6))
    entry = {'settings': cal, 'conds': list(a.conds), 'narrow': [], 'wide': [], 'sha256': {}}
    for role, ckpts in (('wide', a.wide), ('narrow', a.narrow)):
        for c in ckpts:
            entry['sha256'][str(c)] = hashlib.sha256(Path(c).read_bytes()).hexdigest()
            m = networks.make(a.net).to(dev)
            m.load_state_dict(torch.load(c, map_location=dev, weights_only=False)['state_dict']); m.eval(); o = {}
            with torch.inference_mode():
                for cond, (v, _) in COND.items():
                    if role == 'wide':
                        o[cond] = logits(m, v).cpu(); continue
                    z = torch.stack([logits(m, v * torch.exp(-2j * np.pi * FS[j] * kt)[None]) for j in range(J)], 1)
                    E, PH = EV[cond]
                    pred = {'nobank': z[:, J // 2].argmax(1), 'power': pick(z, E.argmax(1)), 'phase': pick(z, PH.argmax(1)),
                            'pool': torch.logsumexp(z / Tp, 1).argmax(1),
                            'ewp': torch.logsumexp(z / T + K * 128 * E[:, :, None], 1).argmax(1), 'oracle': pick(z, ORC[cond])}
                    for k, p in pred.items():
                        o[f'{cond}|{k}'] = (p == Y).cpu()
            entry[role].append(o); print(f'{a.net} {role} {c}: done', flush=True)
    D.setdefault('nets', {})[a.net] = entry
    cache.parent.mkdir(parents=True, exist_ok=True); torch.save(D, cache)
    print('written', cache)


def summary(a):
    D = torch.load(a.cache, weights_only=False)
    burst, run, Y = D['_burst'].numpy(), D['_run'].numpy(), D['_lab'].numpy()
    NB = burst.max() + 1; brun = np.zeros(NB, int); brun[burst] = run; NRUN = run.max() + 1
    cnt = lambda v: (np.bincount(burst, v.astype(float), NB), np.bincount(burst, None, NB))
    acc = lambda lst, bi: [100 * l[0][bi].sum() / l[1][bi].sum() for l in lst]

    def counts(e, c):
        C = {k: [cnt(o[f'{c}|{k}'].numpy()) for o in e['narrow']] for k in METHODS}
        C['wide'] = [cnt(o[c].argmax(1).numpy() == Y) for o in e['wide'][:5]]
        C['ens'] = [cnt(torch.stack([torch.softmax(o[c], 1) for o in e['wide']]).mean(0).argmax(1).numpy() == Y)]
        return C

    def interval(rng, C, k, groups):
        d = []
        for _ in range(a.draws):
            rr = rng.integers(0, len(groups), len(groups)); bi = np.concatenate([rng.choice(groups[r], len(groups[r])) for r in rr])
            sel = lambda lst: [lst[i] for i in rng.integers(0, len(lst), len(lst))]
            d.append(np.mean(acc(sel(C['ewp']), bi)) - np.mean(acc(sel(C[k]), bi)))
        return [round(float(np.percentile(d, 2.5)), 2), round(float(np.percentile(d, 97.5)), 2)]

    res = {'_runs': D['_runs'], '_frames': int(len(Y)), '_bursts': int(NB)}
    rng = np.random.default_rng(0); rb = [np.flatnonzero(brun == r) for r in range(NRUN)]; full = np.arange(NB)
    for net, e in D['nets'].items():
        for c in e['conds']:
            C = counts(e, c)
            for k, lst in C.items():
                res[f'{net}|{c}|{k}'] = {'median': float(np.median(acc(lst, full))), 'seeds': [round(v, 2) for v in acc(lst, full)],
                                         'per_run_mean_over_seeds': [round(float(np.mean(acc(lst, rb[r]))), 2) for r in range(NRUN)]}
            draws = {k: [] for k in ('wide', 'ens', 'power', 'phase', 'pool', 'nobank')}
            for _ in range(a.draws):                    # one draw serves all six differences, as in the letter
                rr = rng.integers(0, NRUN, NRUN); bi = np.concatenate([rng.choice(rb[r], len(rb[r])) for r in rr])
                sel = lambda lst: [lst[i] for i in rng.integers(0, len(lst), len(lst))]
                ewp_ = np.mean(acc(sel(C['ewp']), bi))
                for k in draws:
                    draws[k].append(ewp_ - np.mean(acc(sel(C[k]), bi)))
            for k, v in draws.items():
                res[f'{net}|{c}|ewp-{k}'] = {'mean_over_seeds': round(float(np.mean(acc(C['ewp'], full)) - np.mean(acc(C[k], full))), 2),
                                             'ci95': [round(float(np.percentile(v, 2.5)), 2), round(float(np.percentile(v, 97.5)), 2)]}
        print(f'\n{net}  ({" / ".join(e["conds"])}, median over seeds)')
        for k in ('wide', 'ens', 'nobank', 'power', 'phase', 'pool', 'ewp', 'oracle'):
            print(f'  {k:7s} ' + ' '.join(f'{res[f"{net}|{c}|{k}"]["median"]:6.1f}' for c in e['conds']))
        for k in ('wide', 'ens', 'power'):
            print(f'  ewp-{k:5s}' + '  '.join(f'{res[f"{net}|{c}|ewp-{k}"]["mean_over_seeds"]:+5.1f} {res[f"{net}|{c}|ewp-{k}"]["ci95"]}'
                                             for c in e['conds']))
    if a.per_step:                                      # Fig. 4: received frames by commanded offset
        cmd = D['_cmd_hz'].numpy(); bcmd = np.zeros(NB); bcmd[burst] = cmd; steps = sorted(set(cmd.tolist()))
        rng = np.random.default_rng(0); res['_per_step'] = {}
        meas = D['_meas_hz'].numpy()                    # pilot-measured offset, the x-axis of Fig. 4
        res['_measured_median_hz'] = {str(int(s)): round(float(np.median(meas[cmd == s])), 1) for s in steps}
        for net, e in D['nets'].items():
            C = counts(e, 'real'); out = {}
            for s in steps:
                sb = np.flatnonzero(bcmd == s); g = [b for b in (sb[brun[sb] == r] for r in range(NRUN)) if len(b)]
                row = {k: round(float(np.median(acc(lst, sb))), 2) for k, lst in C.items()}
                for k in ('wide', 'ens', 'power', 'nobank'):
                    row[f'ewp-{k}'] = {'mean_over_seeds': round(float(np.mean(acc(C['ewp'], sb)) - np.mean(acc(C[k], sb))), 2),
                                       'ci95': interval(rng, C, k, g)}
                out[str(int(s))] = row
            res['_per_step'][net] = out
            print(f'\n{net} by commanded offset (kHz) ' + ' '.join(f'{int(s) // 1000:+4d}' for s in steps))
            for k in ('ewp', 'wide', 'ens', 'power', 'nobank'):
                print(f'  {k:6s}                       ' + ' '.join(f'{out[str(int(s))][k]:4.0f}' for s in steps))
    out = Path(a.out or Path(a.cache).with_suffix('.json')); out.write_text(json.dumps(res, indent=1))
    print('\nwritten', out)


def main():
    p = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    sub = p.add_subparsers(dest='cmd', required=True)
    f = sub.add_parser('frames', help='score one network on the processed runs and add it to the cache')
    f.add_argument('--net', choices=sorted(networks.NETWORKS), required=True)
    f.add_argument('--narrow', nargs='+', required=True); f.add_argument('--wide', nargs='+', required=True)
    f.add_argument('--runs', nargs='+', required=True, help='capture folders, each with processed/frames.npz')
    f.add_argument('--cache', required=True); f.add_argument('--settings', default='settings/ewp_settings.json')
    f.add_argument('--conds', nargs='+', default=['real', 'syn', 'syn12', 'syn9'], choices=['real', 'syn', 'syn12', 'syn9'])
    s = sub.add_parser('summary', help='accuracies and bootstrap intervals from the cache')
    s.add_argument('--cache', required=True); s.add_argument('--out')
    s.add_argument('--per-step', action='store_true'); s.add_argument('--draws', type=int, default=2000)
    a = p.parse_args()
    (frames if a.cmd == 'frames' else summary)(a)


if __name__ == '__main__':
    main()
