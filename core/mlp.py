from torch import nn


class MLP(nn.Module):
    """Small neural net on 63 landmark features. ~50k params: fast on a laptop CPU."""

    def __init__(self, n_in, n_out):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(n_in, 256), nn.BatchNorm1d(256), nn.GELU(), nn.Dropout(0.3),
            nn.Linear(256, 128), nn.BatchNorm1d(128), nn.GELU(), nn.Dropout(0.2),
            nn.Linear(128, n_out))

    def forward(self, x):
        return self.net(x)
