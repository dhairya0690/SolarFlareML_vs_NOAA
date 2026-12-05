"""
PyTorch model definitions. Every model outputs a *logit* (a raw score); the sigmoid that
turns it into a probability is applied in the loss (BCEWithLogitsLoss) and at prediction time.
That split is more numerically stable than putting a sigmoid inside the model.

    MLP   one day's feature vector -> P(>=M flare tomorrow)          (step 1)
    (1D CNN and LSTM/GRU are added here in step 4)
"""
from __future__ import annotations

import torch
from torch import nn


class MLP(nn.Module):
    """Multilayer perceptron: Linear -> ReLU -> Dropout, repeated, then one output.

    hidden  : neurons per hidden layer, e.g. (64, 32) = two layers
    dropout : share of neurons randomly switched off during training (fights overfitting)
    """

    def __init__(self, n_in: int, hidden=(64, 32), dropout: float = 0.2):
        super().__init__()
        layers, d = [], n_in
        for h in hidden:
            layers += [nn.Linear(d, h), nn.ReLU(), nn.Dropout(dropout)]
            d = h
        layers.append(nn.Linear(d, 1))
        self.net = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x).squeeze(-1)          # logit, shape (batch,)


# ----------------------------------------------------------------------------- step 4: sequence models
# Input shape for both: (batch, window_days, features). The last row of the window is day D.


class CNN1D(nn.Module):
    """1D CNN: small filters slide along the time axis and detect short patterns, such as
    "sunspot area grew for 3 days". Dilations 1, 2, 4 let the last layer see about 15 days.
    The output uses the newest day's pattern plus the strongest pattern anywhere in the window."""

    def __init__(self, n_in: int, channels: int = 32, dropout: float = 0.2, kernel: int = 3):
        super().__init__()
        k = kernel // 2
        self.conv = nn.Sequential(
            nn.Conv1d(n_in, channels, kernel, padding=k), nn.ReLU(),
            nn.Conv1d(channels, channels, kernel, padding=2 * k, dilation=2), nn.ReLU(),
            nn.Conv1d(channels, channels, kernel, padding=4 * k, dilation=4), nn.ReLU(),
        )
        self.head = nn.Sequential(nn.Dropout(dropout), nn.Linear(2 * channels, 1))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.conv(x.transpose(1, 2))                    # (batch, channels, days)
        z = torch.cat([h[:, :, -1], h.amax(dim=2)], dim=1)  # newest day + strongest anywhere
        return self.head(z).squeeze(-1)


class RNN(nn.Module):
    """LSTM or GRU: reads the window one day at a time, oldest first, keeping a running memory
    (the hidden state). The memory after reading day D is turned into the forecast."""

    def __init__(self, n_in: int, hidden: int = 64, dropout: float = 0.2, cell: str = "lstm"):
        super().__init__()
        layer = nn.LSTM if cell == "lstm" else nn.GRU
        self.rnn = layer(n_in, hidden, batch_first=True)
        self.head = nn.Sequential(nn.Dropout(dropout), nn.Linear(hidden, 1))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out, _ = self.rnn(x)                                # (batch, days, hidden)
        return self.head(out[:, -1]).squeeze(-1)            # memory after the newest day


# ----------------------------------------------------------------------------- 2D CNN on solar-disk maps


class MapCNN(nn.Module):
    """2D CNN on the solar-disk map + the 35 tabular features.

    Input: one flat vector per day = [map values (8 x 16 x 32), 35 features], so the shared training
    loop can treat it like the MLP's input. The model splits it back into the map and the features.

        map (8x16x32) -> Conv 3x3 (w filters) -> ReLU -> MaxPool 2x2   -> (w, 8, 16)
                      -> Conv 3x3 (2w)        -> ReLU -> MaxPool 2x2   -> (2w, 4, 8) -> flatten
        [flattened map features, 35 features] -> Linear(32) -> ReLU -> Linear(1) -> logit
    """

    def __init__(self, n_in: int, width: int = 8, dropout: float = 0.2, map_shape=(8, 16, 32), hidden: int = 32):
        super().__init__()
        c, h, w = map_shape
        self.map_shape, self.n_map = tuple(map_shape), c * h * w
        self.conv = nn.Sequential(
            nn.Conv2d(c, width, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(width, 2 * width, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
            nn.Flatten(),
        )
        n_conv = 2 * width * (h // 4) * (w // 4)
        self.head = nn.Sequential(
            nn.Dropout(dropout), nn.Linear(n_conv + n_in - self.n_map, hidden), nn.ReLU(),
            nn.Dropout(dropout), nn.Linear(hidden, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        maps = x[:, :self.n_map].reshape(-1, *self.map_shape)
        feats = x[:, self.n_map:]
        return self.head(torch.cat([self.conv(maps), feats], dim=1)).squeeze(-1)
