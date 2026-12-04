"""Fig. 2: share of RadioML2016.10a test frames, per class, whose power-score peak lies within +-1 kHz of the injected
offset (18 dB label, all eleven classes, offset uniform in +-25 kHz). No network involved. Run from the repository root:

  python figures/score_hit.py --radioml rml.npz        # or RML2016.10a_dict.pkl; writes figures/score_hit.pdf and .png
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import data
import ewp
import style

p = argparse.ArgumentParser(description=__doc__.split('\n')[0])
p.add_argument('--radioml', required=True); p.add_argument('--snr', type=int, default=18)
a = p.parse_args()
x, y, snr, split = data.load_radioml(a.radioml)
frames, lab = data.radioml11_test_frames(x, y, snr, split['test'], labels=(a.snr,))[a.snr]
ids = np.sort(split['test'][snr[split['test']] == a.snr])
f_true = np.random.default_rng(43).uniform(-25000, 25000, len(ids))       # the offsets radioml11_test_frames injected
f = ewp.offset_grid(25e3, 1e3)
peak = f[ewp.power_score(torch.tensor(frames), f, fs_hz=1e6).argmax(1)].numpy()
hit = np.abs(peak - f_true) <= 1000 + 1e-6
hits = {c: 100 * hit[lab == i].mean() for i, c in enumerate(data.CLASSES)}
print({c: round(v, 1) for c, v in hits.items()})

plt = style.pyplot()
order = sorted(hits, key=hits.get)
fig, ax = plt.subplots(figsize=(3.5, 1.75))
for i, c in enumerate(order):
    lin = c in data.MODS
    ax.barh(i, hits[c], height=0.62, color=style.BLUE if lin else style.ORANGE, hatch=None if lin else '////',
            edgecolor='white', linewidth=0)
    ax.text(hits[c] + 1.5, i, str(int(hits[c] + 0.5)), va='center', fontsize=6.5, color=style.INK2)
ax.set_yticks(range(len(order))); ax.set_yticklabels(order); ax.tick_params(axis='y', length=0)
ax.set_xlim(0, 112); ax.set_xticks([0, 25, 50, 75, 100])
ax.set_xlabel(r'Frames with score peak within $\pm$1 kHz of the offset (%)')
style.clean(ax, grid='x')
from matplotlib.patches import Patch
ax.legend(handles=[Patch(facecolor=style.BLUE, label="in this letter's four classes"),
                   Patch(facecolor=style.ORANGE, hatch='////', edgecolor='white', label='other RadioML classes')],
          loc='lower right', frameon=False, handlelength=1.4)
fig.tight_layout(pad=0.3)
out = Path(__file__).with_suffix('.pdf'); fig.savefig(out); fig.savefig(out.with_suffix('.png'), dpi=220); print('written', out, 'and .png')
