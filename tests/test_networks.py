"""Checks for networks.py / nets/. Run from the repo root:  python -m pytest tests  (or python tests/test_networks.py)."""
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import networks  # noqa: E402
from nets.ffrcnet import FFRCNet  # noqa: E402

NAMES = list(networks.NETWORKS)


def frames(b=8, seed=0):
    g = torch.Generator().manual_seed(seed)
    x = torch.randn(b, 2, 128, generator=g)
    return x / x.square().sum(1).mean(-1).sqrt()[:, None, None]


def test_shape_and_finite():
    x = frames()
    for n in NAMES:
        y = networks.make(n).eval()(x)
        assert y.shape == (8, 11) and torch.isfinite(y).all(), n


def test_eval_is_deterministic_and_per_frame():
    """Same input, same output; and a frame's logits do not depend on the rest of the batch."""
    x = frames()
    for n in NAMES:
        torch.manual_seed(0); m = networks.make(n).eval()
        with torch.no_grad():
            a, b, one = m(x), m(x), m(x[:1])
        assert torch.equal(a, b), n
        assert torch.allclose(a[:1], one, atol=1e-5), n


def test_every_parameter_gets_a_gradient():
    x, y = frames(16), torch.arange(16) % 11
    for n in NAMES:
        torch.manual_seed(0); m = networks.make(n).train()
        loss = torch.nn.functional.cross_entropy(m(x), y)
        if n == 'adamr': loss = loss + m.aux_weight * m.aux_loss(x)
        loss.backward()
        dead = [k for k, p in m.named_parameters() if p.grad is None or not torch.isfinite(p.grad).all()]
        assert not dead, (n, dead)


def test_training_fits_a_fixed_batch():
    """30 Adam steps on one batch of 32 frames lower the training loss (train mode, so BN uses batch statistics)."""
    x, y = frames(32, seed=1), torch.arange(32) % 11
    for n in NAMES:
        torch.manual_seed(0); m = networks.make(n).train()
        opt = torch.optim.Adam(m.parameters(), 1e-3)
        losses = []
        for _ in range(30):
            opt.zero_grad()
            loss = torch.nn.functional.cross_entropy(m(x), y); loss.backward(); opt.step()
            losses.append(loss.item())
        assert sum(losses[-5:]) < sum(losses[:5]), (n, losses[0], losses[-1])


def test_ffrcnet_fused_matches():
    torch.manual_seed(0); m = FFRCNet()
    m.train()
    for _ in range(3): m(frames(64))                       # move BN running stats away from their init
    m.eval(); f = m.deploy(); x = frames()
    with torch.no_grad(): assert torch.allclose(m(x), f(x), atol=1e-5)
    assert sum(p.numel() for p in f.parameters()) < sum(p.numel() for p in m.parameters())


def test_names_match_settings():
    p = Path(__file__).resolve().parents[1] / 'settings' / 'ewp_settings.json'
    if p.exists():
        import json
        assert set(json.loads(p.read_text())['networks']) == set(NAMES)


if __name__ == '__main__':
    for k, f in list(globals().items()):
        if k.startswith('test_'):
            f(); print('ok  ', k)
    for n in NAMES:
        print(f'{n:8s} params {sum(p.numel() for p in networks.make(n).parameters()):>9,}')
