"""EWP end to end on a few simulator frames, on CPU in under a minute.

  python example.py                       # untrained CNN2: shows the calls and shapes only
  python example.py runs/<narrow run>/best.pt --net cnn2      # a trained narrow checkpoint from train.py

1) The power score alone finds the offset of BPSK/QPSK frames.
2) (T, kappa) is chosen on calibration frames, then EWP, pooling and the power estimate are scored on test frames.
"""
import argparse

import torch

import data
import ewp
import networks

p = argparse.ArgumentParser()
p.add_argument('ckpt', nargs='?', help='narrow checkpoint (best.pt); omitted: untrained network')
p.add_argument('--net', default='cnn2', choices=sorted(networks.NETWORKS))
a = p.parse_args()

W, SNR = 25000, 15                                          # offsets uniform in +-25 kHz, E_s/N0 = 15 dB
f = ewp.offset_grid(W)                                      # bank: 1 kHz steps, J = 51 copies
cal, _, y_cal = data.sim_frames('cal', per_class=250)
test, f_true, y = data.sim_frames('test', per_class=250)
x_cal, x = torch.from_numpy(cal[(SNR, W)]), torch.from_numpy(test[(SNR, W)])
y_cal, y = torch.as_tensor(y_cal), torch.as_tensor(y)

E_cal, E = ewp.power_score(x_cal, f, data.FS), ewp.power_score(x, f, data.FS)       # [B, J]
err = (f[E.argmax(1)] - torch.from_numpy(f_true[W])).abs()[y < 2]                     # BPSK and QPSK frames
print(f'power-score offset error, BPSK/QPSK at {SNR} dB: median {err.median():.0f} Hz, '
      f'within 2 kHz for {100 * (err <= 2000).float().mean():.0f}% of frames')

model = networks.make(a.net).eval()
if a.ckpt:
    model.load_state_dict(torch.load(a.ckpt, map_location='cpu', weights_only=False)['state_dict'])
four = torch.tensor(data.IDX)                               # keep the BPSK, QPSK, 8PSK, QAM16 outputs
z_cal = ewp.bank_logits(model, x_cal, f, data.FS, classes=four)                      # [B, J, 4]
z = ewp.bank_logits(model, x, f, data.FS, classes=four)

T, kappa, _ = ewp.calibrate([(z_cal, E_cal, y_cal)])
pool_T, _, _ = ewp.calibrate([(z_cal, E_cal, y_cal)], kappas=(0,))
acc = lambda pred: 100 * (pred == y).float().mean()
print(f'{a.net} ({"trained" if a.ckpt else "untrained"}), T = {T}, kappa = {kappa}: '
      f'EWP {acc(ewp.ewp_decision(z, E, T, kappa)):.1f}%, pool {acc(ewp.pool_decision(z, pool_T)):.1f}%, '
      f'power {acc(ewp.power_decision(z, E)):.1f}%')
