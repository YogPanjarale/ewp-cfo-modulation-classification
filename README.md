# Evidence-weighted frequency-offset pooling (EWP)

Code for the letter *Evidence-Weighted Frequency-Offset Pooling for Short-Frame Modulation Classification*.

EWP makes a modulation classifier that was trained over a narrow carrier-frequency-offset (CFO) range work over a
wide one, without retraining. The frame is derotated by every offset of a bank, the frozen classifier scores
each copy, and the copies are pooled with weights from the classical fourth/eighth-power offset score:

$$\hat c=\arg\max_c \log\sum_i \exp\!\left(\frac{z_{ci}}{T}+\kappa N E_i\right)$$

$z_{ci}$ is the logit of class $c$ on copy $i$, $E_i\in[0,N]$ is the power-law score of copy $i$, and $N$ is the
number of samples per frame. Only the temperature $T$ and weight $\kappa$ are tuned. $\kappa=0$ gives logit
pooling, and a large $\kappa$ gives estimate-then-classify.

![EWP block diagram](figures/ewp_diagram.png)

## Files

| File | Contents |
|---|---|
| `ewp.py` | offset bank, derotation, power-law score, bank logits, EWP / pooling / power decisions, $(T,\kappa)$ calibration |
| `data.py` | simulator frames, RadioML2016.10a loading and split, offset injection |
| `train.py` | training on RadioML2016.10a or simulator frames, settings of the letter |
| `calibrate.py` | chooses and freezes $(T,\kappa)$ for one network on calibration frames |
| `evaluate.py` | test accuracy of all methods: simulator frames (Tables I, II), RadioML with four or all eleven classes |
| `example.py` | EWP end to end on a few simulator frames (CPU, under a minute) |
| `networks.py` | `make(name)` for the nine networks of the letter |
| `ota/` | over-the-air capture, processing and scoring (see `ota/README.md`) |
| `figures/` | scripts for Fig. 2 (`score_hit.py`) and Fig. 4 (`ota_sweep.py`), and the figures shown below |
| `nets/` | one file per network, our implementations from the papers (no trained weights) |
| `settings/ewp_settings.json` | frozen $(T,\kappa)$ for the nine networks of the letter |
| `tests/` | checks on the networks: `python tests/test_networks.py` |

## Usage

```python
import ewp, networks
f = ewp.offset_grid(25e3, 1e3)                    # bank: +-25 kHz in 1 kHz steps (J = 51)
E = ewp.power_score(x, f, fs_hz=1e6)              # x: complex frames [B, N]  ->  [B, J]
model = networks.make('cnn2').eval()              # then load your trained weights
z = ewp.bank_logits(model, x, f, fs_hz=1e6)       # model: real I/Q [B, 2, N] -> logits [B, C]
T, kappa, _ = ewp.calibrate([(z_cal, E_cal, y_cal)])   # on labelled frames kept apart from the test set
y_hat = ewp.ewp_decision(z, E, T, kappa, N=x.shape[1])
```

`bank_logits` scales every copy to unit average power before it enters the network, as in the letter.

## Reproducing the letter

Download `RML2016.10a_dict.pkl` (RadioML2016.10a). The commands are for one network; repeat them for
`cnn2 resnet lstm feat adamr ffrcnet gtmhtcm kef dstcn`.

```bash
NET=cnn2
# 1. train: narrow (+-5 kHz) seeds 301-305, wide (+-25 kHz) seeds 301-308; the first run caches the data in rml.npz
for s in 301 302 303 304 305; do
  python train.py --data radioml --radioml RML2016.10a_dict.pkl --cache rml.npz --net $NET --width 5000 --seed $s; done
for s in 301 302 303 304 305 306 307 308; do
  python train.py --data radioml --cache rml.npz --net $NET --width 25000 --seed $s; done
# 2. freeze (T, kappa) on the calibration frames
python calibrate.py --net $NET --ckpt runs/radioml_${NET}_W5000_s30{1..5}/best.pt --out settings/my_settings.json
# 3. Table I; for RadioML add --test radioml (or radioml11) --radioml rml.npz
python evaluate.py --net $NET --narrow runs/radioml_${NET}_W5000_s30{1..5}/best.pt \
  --wide runs/radioml_${NET}_W25000_s30{1..8}/best.pt --settings settings/my_settings.json
```

A run with `"failed": true` in `summary.json` is retrained once as seed + 1000 and takes the place of the failed
seed. For the simulator-trained models of Table II, train with `--data sim --width 5000` and `--width 25000`, seeds
401-403, calibrate them into a separate settings file, and evaluate with `--test sim` and `--test radioml`.

All runs of the letter took about 89 GPU-hours on a laptop RTX 4060; KEF, FEA-T and AD-AMR take the longest.
Retrained networks may not match our numbers exactly, since GPU training is not bit-reproducible. The over-the-air
captures are not in this repository.

## Figures

**Fig. 2.** How often the power-score peak lands within ±1 kHz of the true offset, per RadioML class (18 dB label).
The score finds the offset for BPSK, QPSK, PAM4 and AM-DSB, but rarely for 8PSK and QAM16.
`python figures/score_hit.py --radioml rml.npz`

![Score peak hit rate per RadioML class](figures/score_hit.png)

**Fig. 4.** Over-the-air sweep: accuracy on the received frames at each receiver offset, mean over the nine networks,
and EWP's margin over one wide model and the eight-model ensemble.
`python figures/ota_sweep.py results/ota_sweep.json` (from `ota.score summary --per-step` on the sweep runs)

![Over-the-air sweep](figures/ota_sweep.png)

## Requirements

Python 3.9+, PyTorch 2.x, NumPy. A GPU is optional.

## License

MIT, see `LICENSE`.
