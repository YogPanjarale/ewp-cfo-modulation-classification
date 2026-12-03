"""Train one network as in the letter, on RadioML2016.10a or on simulator frames.

  python train.py --data radioml --radioml RML2016.10a_dict.pkl --net cnn2 --width 5000 --seed 301    # narrow
  python train.py --data radioml --radioml RML2016.10a_dict.pkl --net cnn2 --width 25000 --seed 301   # wide
  python train.py --data sim --net cnn2 --width 25000 --seed 401

The letter uses narrow seeds 301-305 and wide seeds 301-308 on RadioML, and seeds 401-403 on simulator frames.
Offsets are uniform in +-width Hz at 1 MS/s. Adam (lr 1e-3), batch 512, gradient-norm clip 1.0, learning rate halved
after 3 epochs without improvement, early stop after 8, at most 100 epochs; the checkpoint with the lowest validation
cross-entropy is kept.
  RadioML: training split with a fresh offset per frame and batch, 3 warm-up epochs; validation split without offset.
  Simulator: 40,000 clean frames per class (seed 5001) with fresh offset, phase and E_s/N0 ~ U[0, 30] dB per batch;
             fixed validation set of 4,000 frames per class (seed 5002, impairments from seed 77).
A run counts as failed if its best validation loss exceeds 2.2 on RadioML (chance: ln 11 = 2.40) or 1.35 on simulator
frames (chance: ln 4 = 1.39). The letter retrains a failed RadioML seed s once as s + 1000.
Writes <out>/<name>/: config.json, history.jsonl, best.pt ({'state_dict', 'epoch', 'config', 'validation'}), summary.json.
"""
import argparse
import json
import random
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

import data
import networks

FAIL = {'radioml': 2.2, 'sim': 1.35}


def setup(seed):
    torch.set_num_threads(4)
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    torch.backends.cudnn.benchmark = True
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False
    return torch.device('cuda' if torch.cuda.is_available() else 'cpu')


def power_normalize(x):
    """Unit average power per frame, real I/Q [B, 2, N] (same as ewp.power_normalize, written as in the letter's runs)."""
    return x * (1.0 / (x.square().sum(1).mean(-1) + 1e-12).sqrt())[:, None, None]


def rotate(x, nu):
    """Real I/Q [B, 2, N] times exp(j 2 pi nu n), nu in cycles per sample [B]."""
    n = torch.arange(x.shape[-1], device=x.device, dtype=x.dtype)
    ph = 2 * torch.pi * nu.to(x.dtype)[..., None] * n
    c, s = ph.cos(), ph.sin()
    return torch.stack((x[:, 0] * c - x[:, 1] * s, x[:, 0] * s + x[:, 1] * c), 1)


def radioml_batches(a, dev):
    if a.cache and Path(a.cache).exists():
        with np.load(a.cache) as z:
            x, y, sp = z['x'], z['y'], {k: z[k] for k in ('train', 'val')}
    else:
        x, y, snr, sp = data.load_radioml(a.radioml)
        if a.cache:
            np.savez(a.cache, x=x, y=y, snr=snr, **sp)
    x = torch.tensor(x, device=dev); y = torch.as_tensor(y, dtype=torch.long, device=dev)
    tr, va = (torch.tensor(sp[k], device=dev) for k in ('train', 'val'))
    if a.smoke:
        tr, va = tr[::20], va[::10]
    nu = a.width * 1e-6

    def train():
        for ix in tr[torch.randperm(len(tr), device=dev)].split(a.batch):
            yield rotate(power_normalize(x[ix]), (torch.rand(len(ix), device=dev) * 2 - 1) * nu), y[ix]

    def val():
        for ix in va.split(1024):
            yield power_normalize(x[ix]), y[ix]
    return train, val, -(-len(tr) // a.batch), len(tr), len(va)


def sim_batches(a, dev):
    g = torch.Generator(device=dev).manual_seed(a.seed)
    xtr, ytr = data.clean_frames(a.n_train, 5001); xva, yva = data.clean_frames(a.n_val, 5002)
    xtr = torch.tensor(xtr, device=dev); ytr = torch.as_tensor(ytr, dtype=torch.long, device=dev)
    xva = power_normalize(data.impair(torch.tensor(xva, device=dev), a.width, torch.Generator(device=dev).manual_seed(77)))
    yva = torch.as_tensor(yva, dtype=torch.long, device=dev)

    def train():
        for ix in torch.randperm(len(xtr), device=dev, generator=g).split(a.batch):
            yield power_normalize(data.impair(xtr[ix], a.width, g)), ytr[ix]

    def val():
        for i in range(0, len(xva), 2048):
            yield xva[i:i + 2048], yva[i:i + 2048]
    return train, val, -(-len(xtr) // a.batch), len(xtr), len(xva)


def main():
    p = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    p.add_argument('--data', choices=['radioml', 'sim'], required=True)
    p.add_argument('--net', choices=sorted(networks.NETWORKS), required=True)
    p.add_argument('--width', type=float, required=True, help='training offset half-width in Hz (letter: 5000 or 25000)')
    p.add_argument('--seed', type=int, required=True)
    p.add_argument('--radioml', help='path to RML2016.10a_dict.pkl (--data radioml)')
    p.add_argument('--cache', help='optional .npz written on the first run and read afterwards (--data radioml)')
    p.add_argument('--n_train', type=int, default=40000, help='clean frames per class (--data sim)')
    p.add_argument('--n_val', type=int, default=4000, help='validation frames per class (--data sim)')
    p.add_argument('--epochs', type=int, default=100)
    p.add_argument('--patience', type=int, default=8)
    p.add_argument('--sched_patience', type=int, default=3)
    p.add_argument('--batch', type=int, default=512)
    p.add_argument('--lr', type=float, default=1e-3)
    p.add_argument('--clip', type=float, default=1.0)
    p.add_argument('--smoke', action='store_true', help='RadioML only: 1/20 of the training split, 2 epochs')
    p.add_argument('--out', default='runs')
    a = p.parse_args()
    if a.data == 'radioml' and not (a.radioml or (a.cache and Path(a.cache).exists())):
        p.error('--data radioml needs --radioml (or an existing --cache)')
    warmup = 3 if a.data == 'radioml' else 0
    if a.smoke:
        a.epochs = 2

    dev = setup(a.seed)
    name = f'{a.data}_{a.net}_W{a.width:g}_s{a.seed}' + ('_smoke' if a.smoke else '')
    run = Path(a.out) / name
    if (run / 'config.json').exists() and not a.smoke:
        raise FileExistsError(f'{run} exists: use another seed or delete it')
    run.mkdir(parents=True, exist_ok=True)
    train, val, steps_per_epoch, n_tr, n_va = (radioml_batches if a.data == 'radioml' else sim_batches)(a, dev)

    model = networks.make(a.net).to(dev)
    opt = torch.optim.Adam(model.parameters(), lr=a.lr)
    sched = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, factor=0.5, patience=a.sched_patience)
    config = {**vars(a), 'warmup_epochs': warmup, 'torch': torch.__version__, 'device': str(dev),
              'params': sum(v.numel() for v in model.parameters())}
    (run / 'config.json').write_text(json.dumps(config, indent=1), encoding='utf-8')

    aux = getattr(model, 'aux_weight', 0.0)          # AD-AMR Net adds its denoising loss
    best, stale, best_epoch, step, t0 = float('inf'), 0, 0, 0, time.perf_counter()
    for epoch in range(1, a.epochs + 1):
        model.train(); tl = tc = 0.0
        for xb, yb in train():
            step += 1
            if step <= warmup * steps_per_epoch:
                for grp in opt.param_groups:
                    grp['lr'] = a.lr * step / (warmup * steps_per_epoch)
            out = model(xb)
            loss = F.cross_entropy(out, yb)
            if aux:
                loss = loss + aux * model.aux_loss(xb)
            if not torch.isfinite(loss):
                raise FloatingPointError('non-finite training loss')
            opt.zero_grad(set_to_none=True); loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), a.clip); opt.step()
            tl += float(loss) * len(yb); tc += float((out.argmax(1) == yb).sum())
        model.eval(); vl = torch.zeros((), device=dev); vc = 0.0
        with torch.no_grad():
            for xb, yb in val():
                o = model(xb); vl += F.cross_entropy(o, yb, reduction='sum'); vc += float((o.argmax(1) == yb).sum())
        vl = float(vl / n_va)
        if epoch > warmup:
            sched.step(vl)
        row = {'epoch': epoch, 'train_loss': tl / n_tr, 'train_acc': tc / n_tr, 'val_loss': vl, 'val_acc': vc / n_va,
               'lr': opt.param_groups[0]['lr'], 'seconds': time.perf_counter() - t0}
        if vl < best:
            best, stale, best_epoch = vl, 0, epoch
            torch.save({'state_dict': model.state_dict(), 'epoch': epoch, 'config': config, 'validation': row}, run / 'best.pt')
        else:
            stale += 1
        with (run / 'history.jsonl').open('a', encoding='utf-8') as f:
            f.write(json.dumps(row) + '\n')
        print(json.dumps(row), flush=True)
        if stale >= a.patience:
            break
    summary = {'epochs_run': epoch, 'best_epoch': best_epoch, 'best_val_loss': best, 'failed': best > FAIL[a.data],
               'seconds': time.perf_counter() - t0}
    (run / 'summary.json').write_text(json.dumps(summary, indent=1), encoding='utf-8')
    print('done', run, summary, flush=True)


if __name__ == '__main__':
    main()
