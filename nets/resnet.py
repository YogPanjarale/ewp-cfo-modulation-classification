"""ResNet (O'Shea, Roy and Clancy, IEEE J. Sel. Topics Signal Process., 2018)."""
import torch.nn as nn
import torch.nn.functional as F

from .common import NUM_CLASSES, N


class ResUnit(nn.Module):
    def __init__(self, ch, k=3):
        super().__init__()
        self.a = nn.Conv1d(ch, ch, k, padding=k // 2)
        self.b = nn.Conv1d(ch, ch, k, padding=k // 2)

    def forward(self, x):
        return F.relu(x + self.b(F.relu(self.a(x))))


class ResNetOShea(nn.Module):
    """Six residual stacks (1x1 conv, two residual units, max-pool 2) with 32 filters, then FC 128-128 (SELU)."""
    def __init__(self, n_classes=NUM_CLASSES, ch=32, stacks=6, dropout=0.3):
        super().__init__()
        layers, cin = [], 2
        for _ in range(stacks):
            layers += [nn.Conv1d(cin, ch, 1), ResUnit(ch), ResUnit(ch), nn.MaxPool1d(2)]
            cin = ch
        self.body = nn.Sequential(*layers)
        self.head = nn.Sequential(nn.Flatten(), nn.Linear(ch * (N >> stacks), 128), nn.SELU(), nn.AlphaDropout(dropout),
                                  nn.Linear(128, 128), nn.SELU(), nn.AlphaDropout(dropout), nn.Linear(128, n_classes))

    def forward(self, x):
        return self.head(self.body(x))
