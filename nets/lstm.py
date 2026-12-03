"""LSTM on amplitude and phase (Rajendran et al., IEEE Trans. Cogn. Commun. Netw., 2018)."""
import math

import torch
import torch.nn as nn

from .common import NUM_CLASSES


class LSTMAP(nn.Module):
    """Amplitude (L2-normalised per frame) and phase/pi into a two-layer, 128-cell LSTM."""
    def __init__(self, n_classes=NUM_CLASSES, hidden=128):
        super().__init__()
        self.lstm = nn.LSTM(2, hidden, num_layers=2, batch_first=True)
        self.fc = nn.Linear(hidden, n_classes)

    def forward(self, x):
        amp = torch.sqrt(x[:, 0] ** 2 + x[:, 1] ** 2 + 1e-12)
        amp = amp / (amp.norm(dim=1, keepdim=True) + 1e-12)
        ph = torch.atan2(x[:, 1], x[:, 0]) / math.pi
        out, _ = self.lstm(torch.stack((amp, ph), -1))
        return self.fc(out[:, -1])
