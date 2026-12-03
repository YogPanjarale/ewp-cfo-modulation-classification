# Evidence-weighted frequency-offset pooling (EWP)

Code for the letter *Evidence-Weighted Frequency-Offset Pooling for Short-Frame Modulation Classification*.

EWP makes a modulation classifier that was trained over a narrow carrier-frequency-offset (CFO) range work over a
wide one, without retraining. The frame is derotated by every offset of a bank, the frozen classifier scores
each copy, and the copies are pooled with weights from the classical fourth/eighth-power offset score:

$$\hat c=\arg\max_c \log\sum_i \exp\!\left(\frac{z_{ci}}{T}+\kappa N E_i\right)$$

$z_{ci}$ is the logit of class $c$ on copy $i$, $E_i\in[0,N]$ is the power-law score of copy $i$, and $N$ is the
number of samples per frame. Only the temperature $T$ and weight $\kappa$ are tuned. $\kappa=0$ gives logit
pooling, and a large $\kappa$ gives estimate-then-classify.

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

## Requirements

Python 3.9+, PyTorch 2.x. A GPU is optional.

## License

MIT, see `LICENSE`.
