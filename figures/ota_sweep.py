"""Fig. 4: over-the-air sweep, accuracy on the received frames at each step against the pilot-measured offset, mean
over the networks scored (top), and EWP minus one wide model and minus the eight-model ensemble (bottom). Input: the
JSON of `ota.score summary --per-step` on the sweep runs. Run from the repository root:

  python figures/ota_sweep.py results/ota_sweep.json    # writes figures/ota_sweep.pdf and .png
"""
import json
import sys
from pathlib import Path

import numpy as np

import style

j = json.loads(Path(sys.argv[1]).read_text())
P = j['_per_step']; nets = list(P); steps = list(j['_measured_median_hz'])
x = np.array([j['_measured_median_hz'][s] for s in steps]) / 1e3
m = {k: np.mean([[P[n][s][k] for s in steps] for n in nets], 0) for k in ('ewp', 'wide', 'ens', 'nobank')}

plt = style.pyplot()


def clean(ax):
    style.clean(ax)
    ax.axvspan(25, 27, color=style.GRID, lw=0); ax.axvspan(-27, -25, color=style.GRID, lw=0)   # outside the bank


fig, (a1, a2) = plt.subplots(2, 1, figsize=(3.5, 2.35), sharex=True, gridspec_kw={'height_ratios': [2.1, 1]})
kw = dict(ms=4.0, markeredgecolor='white', markeredgewidth=0.4)
a1.fill_between(x, m['wide'], m['ewp'], color=style.BLUE, alpha=0.12, lw=0)
a1.plot(x, m['nobank'], color=style.GREY, ls=':', marker='v', lw=0.7, label='Narrow, no bank', **kw)
a1.plot(x, m['ens'], color=style.GREEN, ls='-.', marker='^', lw=0.7, label='Eight-model ensemble', **kw)
a1.plot(x, m['wide'], color=style.ORANGE, ls='--', marker='s', lw=0.7, label='One wide model', **kw)
a1.plot(x, m['ewp'], color=style.BLUE, ls='-', marker='o', lw=1.2, label='EWP', zorder=5, **kw)
a1.set_ylabel('Accuracy (%)'); clean(a1)
h, l = a1.get_legend_handles_labels()
a1.legend(h[::-1], l[::-1], loc='lower left', ncol=2, frameon=False, handlelength=2.4, columnspacing=1.0)
a1.set_title(f'Received frames, mean over the {({9: "nine"}).get(len(nets), len(nets))} networks', fontsize=7, pad=2)

a2.axhline(0, color=style.INK2, lw=0.6)
a2.plot(x, m['ewp'] - m['wide'], color=style.ORANGE, ls='--', marker='s', lw=0.7,
        label=r'$\Delta_1$: EWP $-$ one wide model', **kw)
a2.plot(x, m['ewp'] - m['ens'], color=style.GREEN, ls='-.', marker='^', lw=0.7,
        label=r'$\Delta_8$: EWP $-$ eight-model ensemble', **kw)
a2.set_ylabel('Difference (points)'); clean(a2)
a2.legend(loc='upper left', frameon=False, handlelength=2.4)
a2.set_ylim(min(-0.5, float((m['ewp'] - m['ens']).min()) - 0.5), float((m['ewp'] - m['wide']).max()) * 1.9)
a2.set_xlim(-26, 26); a2.set_xlabel('CFO measured from pilots (kHz)')
fig.tight_layout(pad=0.3, h_pad=0.5)
out = Path(__file__).with_suffix('.pdf'); fig.savefig(out); fig.savefig(out.with_suffix('.png'), dpi=220); print('written', out, 'and .png')
