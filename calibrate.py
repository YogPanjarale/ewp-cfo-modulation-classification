"""Choose and freeze (T, kappa) for one network, as in the letter.

  python calibrate.py --net cnn2 --ckpt runs/radioml_cnn2_W5000_s30{1,2,3,4,5}/best.pt --out settings/my_settings.json

Calibration frames are simulator frames from their own seed (29; the test frames use 23), never used for results:
10 cells, E_s/N0 in {30, 15, 12, 9, 6} dB x offsets uniform in +-5 or +-25 kHz, 1,500 frames per class each. Every
narrow checkpoint is run on the bank of each cell (1 kHz steps over +-W) and (T, kappa) is the pair with the highest
mean four-class accuracy over all cells and checkpoints. pool_T is the best T with kappa = 0, for the pooling baseline.
The result is added to --out; an existing entry for the network is never overwritten (the freeze).
"""
import argparse
import json
from pathlib import Path

import torch

import data
import ewp
import networks


def cells(net, ckpts, dev):
    frames, _, y = data.sim_frames('cal')
    y = torch.as_tensor(y)
    E = {k: ewp.power_score(torch.from_numpy(x).to(dev), ewp.offset_grid(k[1]), data.FS).cpu() for k, x in frames.items()}
    out = []
    for c in ckpts:
        m = networks.make(net).to(dev)
        m.load_state_dict(torch.load(c, map_location=dev, weights_only=False)['state_dict']); m.eval()
        for k, x in frames.items():
            z = ewp.bank_logits(m, torch.from_numpy(x).to(dev), ewp.offset_grid(k[1]), data.FS,
                                classes=torch.tensor(data.IDX, device=dev)).cpu()
            out.append((z, E[k], y))
        print(f'{c}: bank logits done', flush=True)
    return out


def main():
    p = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    p.add_argument('--net', choices=sorted(networks.NETWORKS), required=True)
    p.add_argument('--ckpt', nargs='+', required=True, help='narrow checkpoints (best.pt from train.py)')
    p.add_argument('--out', default='settings/my_settings.json')
    a = p.parse_args()
    out = Path(a.out)
    s = json.loads(out.read_text()) if out.exists() else {'networks': {}}
    if a.net in s['networks']:
        raise SystemExit(f'{a.net} is already frozen in {out}; not overwriting')
    dev = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    cs = cells(a.net, a.ckpt, dev)
    T, kappa, acc = ewp.calibrate(cs)
    pool_T, _, pool_acc = ewp.calibrate(cs, kappas=(0,))
    edge = [n for n, c in (('T at grid edge', T in (0.1, 10.0)), ('kappa at grid maximum', kappa == 1),
                           ('kappa = 0, EWP equals pooling', kappa == 0)) if c]
    s['networks'][a.net] = {'T': T, 'kappa': kappa, 'pool_T': pool_T}
    out.parent.mkdir(parents=True, exist_ok=True); out.write_text(json.dumps(s, indent=1), encoding='utf-8')
    print(f'{a.net}: T = {T}, kappa = {kappa} (cal acc {100 * acc:.2f}%), pool_T = {pool_T} ({100 * pool_acc:.2f}%)'
          + (f'; check: {", ".join(edge)}' if edge else ''))


if __name__ == '__main__':
    main()
