"""Model definitions. Input: log-mel batch (batch, 1, 64, 301). Output: one logit per clip.

A sigmoid of the logit gives the probability that the voice is AI-generated.
"""
import torch.nn as nn


def conv_block(c_in, c_out):
    """3x3 convolution, batch norm, ReLU, then 2x2 max-pool."""
    return nn.Sequential(
        nn.Conv2d(c_in, c_out, kernel_size=3, padding=1, bias=False),
        nn.BatchNorm2d(c_out),
        nn.ReLU(inplace=True),
        nn.MaxPool2d(2),
    )


def make_features(width, depth):
    """Stack of conv blocks; channels double each block."""
    chans = [width * (2 ** i) for i in range(depth)]
    layers, c_in = [], 1
    for c in chans:
        layers.append(conv_block(c_in, c))
        c_in = c
    return nn.Sequential(*layers), c_in


class CNN(nn.Module):
    """Conv blocks, global average pooling, dropout, one output."""

    def __init__(self, width=16, depth=4, dropout=0.3):
        super().__init__()
        self.features, c_out = make_features(width, depth)
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.head = nn.Sequential(nn.Dropout(dropout), nn.Linear(c_out, 1))

    def forward(self, x):
        z = self.pool(self.features(x)).flatten(1)
        return self.head(z).squeeze(1)


class CNNLSTM(nn.Module):
    """Conv blocks, then a bidirectional LSTM over time. This is the deployed model."""

    def __init__(self, width=16, depth=3, dropout=0.3, hidden=64):
        super().__init__()
        self.features, c_out = make_features(width, depth)
        self.lstm = nn.LSTM(input_size=c_out, hidden_size=hidden, batch_first=True, bidirectional=True)
        self.head = nn.Sequential(nn.Dropout(dropout), nn.Linear(2 * hidden, 1))

    def forward(self, x):
        f = self.features(x)
        f = f.mean(dim=2).permute(0, 2, 1)  # average over frequency, keep time
        out, _ = self.lstm(f)
        return self.head(out.mean(dim=1)).squeeze(1)


def build_model(cfg):
    """Create a model from a config dict (arch, width, depth, dropout)."""
    arch = cfg.get("arch", "cnn")
    if arch == "cnn":
        return CNN(cfg["width"], cfg["depth"], cfg["dropout"])
    if arch == "cnnlstm":
        return CNNLSTM(cfg["width"], cfg["depth"], cfg["dropout"])
    raise ValueError(f"unknown arch: {arch}")
