"""Test accuracy of one network for every method of the letter.

  python evaluate.py --net cnn2 --narrow <narrow best.pt ...> --wide <wide best.pt ..., in seed order> [--test sim]
  python evaluate.py --net cnn2 --narrow ... --wide ... --test radioml --radioml RML2016.10a_dict.pkl (or train.py's .npz)

--test sim        simulator test frames (seed 23), 1,500 per class, E_s/N0 {30, 15, 12, 9, 6} dB, offsets in +-5 and
                  +-25 kHz; four-class decisions (Table I; with simulator-trained checkpoints, Table II).
--test radioml    RadioML2016.10a test split, BPSK/QPSK/8PSK/QAM16, SNR labels 18/10/4/0, offset injected uniform in
                  +-25 kHz; four-class decisions (Table II).
--test radioml11  the same with all eleven classes and eleven-way decisions; accuracy overall, on the four linear
                  classes and on the other seven.
Bank: 1 kHz steps over the offset range. Methods, accuracy in percent:
  wide    one wide model on the received frame, median over the first five wide checkpoints
  ens8    mean softmax of all wide models (eight in the letter)
  power   narrow model on the copy with the largest power score
  phase   narrow model on the copy with the most concentrated phase histogram (Wang et al., 2026)
  pool    EWP with kappa = 0 and pool_T
  ewp     EWP with the frozen (T, kappa)
Narrow-model rows are medians over the narrow checkpoints. --fp16 rounds logits and scores to half precision, as the
letter's pipeline stored them; without it, results can differ from the letter by a few frames (about 0.1 points). (T, kappa, pool_T) come from --settings; for
simulator-trained checkpoints, make that file with calibrate.py on them.
"""
import argparse
import json
import math
import statistics as st
from pathlib import Path

import torch

import data
import ewp
import networks

METHODS = ('wide', 'ens8', 'power', 'phase', 'pool', 'ewp')


def phase_score(x, f_hz, fs_hz, bins=24):
    """Phase-histogram concentration 1 - H/log(bins) of each derotated copy, in [0, 1]. x: [B, N] complex -> [B, J]."""
    n = torch.arange(x.shape[-1], device=x.device, dtype=torch.float32)
    xn = x / x.abs().pow(2).mean(1, keepdim=True).sqrt()
    out = []
    for f in f_hz.to(x.device) / fs_hz:
        a = torch.angle(xn * torch.exp(-2j * math.pi * f * n[None]))
        b = ((a + math.pi) / (2 * math.pi) * bins).long().clamp(0, bins - 1)
        p = torch.zeros(len(x), bins, device=x.device).scatter_add_(1, b, torch.ones_like(a))
        p = p / p.sum(1, keepdim=True)
        out.append(1 + (p * torch.log(p + 1e-12)).sum(1) / math.log(bins))
    return torch.stack(out, 1)


def test_frames(a):
    """{(snr, W): (complex64 frames [B, N], labels)} and whether decisions are eleven-way."""
    if a.test == 'sim':
        frames, _, y = data.sim_frames('test')
        return {k: (x, y) for k, x in frames.items()}, False
    x, y, snr, sp = data.load_radioml(a.radioml)
    if a.test == 'radioml':
        return {(s, 25000): v for s, v in data.radioml_test_frames(x, y, snr, sp['test']).items()}, False
    return {(s, 25000): v for s, v in data.radioml11_test_frames(x, y, snr, sp['test']).items()}, True


def load(net, path, dev):
    m = networks.make(net).to(dev)
    m.load_state_dict(torch.load(path, map_location=dev, weights_only=False)['state_dict'])
    return m.eval()


def main():
    p = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    p.add_argument('--net', choices=sorted(networks.NETWORKS), required=True)
    p.add_argument('--narrow', nargs='+', required=True, help='narrow checkpoints')
    p.add_argument('--wide', nargs='+', required=True, help='wide checkpoints, in seed order')
    p.add_argument('--test', choices=['sim', 'radioml', 'radioml11'], default='sim')
    p.add_argument('--radioml', help='RML2016.10a_dict.pkl or the .npz cache of train.py (--test radioml/radioml11)')
    p.add_argument('--settings', default='settings/ewp_settings.json')
    p.add_argument('--out', help='results JSON (default results/<net>_<test>.json)')
    p.add_argument('--fp16', action='store_true', help="round logits and scores to half precision, as in the letter")
    a = p.parse_args()
    if a.test != 'sim' and not a.radioml:
        p.error(f'--test {a.test} needs --radioml')
    cal = json.loads(Path(a.settings).read_text())['networks'][a.net]
    dev = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    tests, eleven = test_frames(a)
    cls = None if eleven else torch.tensor(data.IDX, device=dev)
    X = {k: torch.from_numpy(x).to(dev) for k, (x, _) in tests.items()}
    Y = {k: torch.as_tensor(y) for k, (_, y) in tests.items()}
    grid = {k: ewp.offset_grid(k[1]) for k in X}
    r = (lambda t: t.half().float().cpu()) if a.fp16 else (lambda t: t.cpu())
    E = {k: r(ewp.power_score(x, grid[k], data.FS)) for k, x in X.items()}
    PH = {k: r(phase_score(x, grid[k], data.FS)) for k, x in X.items()}
    Zn, Zw = [], []
    for c in a.narrow:
        m = load(a.net, c, dev); Zn.append({k: r(ewp.bank_logits(m, x, grid[k], data.FS, classes=cls)) for k, x in X.items()})
    for c in a.wide:
        m = load(a.net, c, dev); Zw.append({k: r(ewp.bank_logits(m, x, torch.zeros(1), data.FS, classes=cls)[:, 0]) for k, x in X.items()})

    def acc(pred, y):
        a_ = lambda mask: 100 * int((pred[mask] == y[mask]).sum()) / int(mask.sum())      # exact frame counts
        if not eleven:
            return a_(torch.ones_like(y, dtype=torch.bool))
        lin = torch.isin(y, torch.tensor(data.IDX))
        return {'all': a_(torch.ones_like(lin)), 'lin4': a_(lin), 'other7': a_(~lin)}

    def med(vals):
        return {q: st.median(v[q] for v in vals) for q in vals[0]} if eleven else st.median(vals)

    pick = lambda z, j: z[torch.arange(len(z)), j].argmax(1)
    res = {}
    for k in X:
        y = Y[k]; nar = lambda f: med([acc(f(z[k]), y) for z in Zn])
        res[f'{k[0]}_{k[1]}'] = {
            'wide': med([acc(z[k].argmax(1), y) for z in Zw[:5]]),
            'ens8': acc(torch.stack([torch.softmax(z[k], 1) for z in Zw]).mean(0).argmax(1), y),
            'power': nar(lambda z: ewp.power_decision(z, E[k])),
            'phase': nar(lambda z: pick(z, PH[k].argmax(1))),
            'pool': nar(lambda z: ewp.pool_decision(z, cal['pool_T'])),
            'ewp': nar(lambda z: ewp.ewp_decision(z, E[k], cal['T'], cal['kappa']))}

    out = Path(a.out or f'results/{a.net}_{a.test}.json'); out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({'net': a.net, 'test': a.test, 'fp16': a.fp16, 'settings': cal, 'narrow': a.narrow, 'wide': a.wide,
                               'results': res}, indent=1))
    for W in sorted({k[1] for k in X}):
        snrs = [k[0] for k in X if k[1] == W]
        print(f'{a.net}, {a.test}, offsets +-{W // 1000} kHz' + (', all classes' if eleven else '')
              + ''.join(f'{s:>7} dB' for s in snrs))
        for meth in METHODS:
            v = [res[f'{s}_{W}'][meth] for s in snrs]
            print(f'  {meth:10s}' + ''.join(f'{(x["all"] if eleven else x):10.1f}' for x in v))
    print('written', out)


if __name__ == '__main__':
    main()
