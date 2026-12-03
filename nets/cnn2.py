"""VT-CNN2 (O'Shea, Corgan and Clancy, 2016)."""
import torch.nn as nn
import torch.nn.functional as F

from .common import NUM_CLASSES, N


class CNN2(nn.Module):
    """VT-CNN2: Conv(256, 1x3) -> Conv(80, 2x3) -> Dense(256) -> Dense(11), dropout 0.5."""
    def __init__(self, n_classes=NUM_CLASSES, dropout=0.5):
        super().__init__()
        self.c1 = nn.Conv2d(1, 256, (1, 3), padding=(0, 2))
        self.c2 = nn.Conv2d(256, 80, (2, 3), padding=(0, 2))
        self.drop = nn.Dropout(dropout)
        self.fc1 = nn.Linear(80 * (N + 4 + 2 - 2), 256)
        self.fc2 = nn.Linear(256, n_classes)

    def forward(self, x):
        z = self.drop(F.relu(self.c1(x[:, None])))
        z = self.drop(F.relu(self.c2(z)))
        return self.fc2(self.drop(F.relu(self.fc1(z.flatten(1)))))
