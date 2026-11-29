"""LCNN with two BLSTM layers, following the official ASVspoof 2021 LA LFCC-LCNN baseline.

Structure as in Baseline-LFCC-LCNN/project/baseline_LA/model.py (only read, not imported):
nine convolutions with max-feature-map (MFM) activations, four 2x2 max pools, affine-free
batch normalisation and dropout 0.7, then two BLSTM layers with a residual connection,
mean pooling over time and one linear output. The official front end and its sigmoid are
not used: the input is the cached 60-dimensional lfcc-4k + CMVN of the GMM route and the
output is a logit, higher meaning more bonafide (the sign convention of the GMM LLR).
"""

import numpy as np
import torch
from torch import nn


class MaxFeatureMap2D(nn.Module):
    """Element-wise maximum of the two channel halves."""

    def forward(self, x):
        a, b = x.chunk(2, dim=1)
        return torch.maximum(a, b)


class BLSTM(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.lstm = nn.LSTM(dim, dim // 2, batch_first=True, bidirectional=True)

    def forward(self, x):
        return self.lstm(x)[0]


def _conv(cin, cout, k):
    return [nn.Conv2d(cin, cout, k, 1, padding=k // 2), MaxFeatureMap2D()]


class LCNN(nn.Module):
    def __init__(self, dim=60, dropout=0.7):
        super().__init__()
        if dim < 16:
            raise ValueError("Feature dimension must survive four 2x2 pools")
        self.cnn = nn.Sequential(
            *_conv(1, 64, 5), nn.MaxPool2d(2, 2),
            *_conv(32, 64, 1), nn.BatchNorm2d(32, affine=False),
            *_conv(32, 96, 3), nn.MaxPool2d(2, 2), nn.BatchNorm2d(48, affine=False),
            *_conv(48, 96, 1), nn.BatchNorm2d(48, affine=False),
            *_conv(48, 128, 3), nn.MaxPool2d(2, 2),
            *_conv(64, 128, 1), nn.BatchNorm2d(64, affine=False),
            *_conv(64, 64, 3), nn.BatchNorm2d(32, affine=False),
            *_conv(32, 64, 1), nn.BatchNorm2d(32, affine=False),
            *_conv(32, 64, 3), nn.MaxPool2d(2, 2),
            nn.Dropout(dropout),
        )
        width = (dim // 16) * 32
        self.rnn = nn.Sequential(BLSTM(width), BLSTM(width))
        self.out = nn.Linear(width, 1)

    def forward(self, x):
        """x: [batch, frames, dim] with frames >= 16; returns [batch] logits."""
        h = self.cnn(x.unsqueeze(1))  # [B, 32, T/16, dim/16]
        h = h.permute(0, 2, 1, 3).flatten(2)  # [B, T/16, 32 * dim/16]
        return self.out((self.rnn(h) + h).mean(dim=1)).squeeze(1)


def parameter_count(model):
    return sum(p.numel() for p in model.parameters())


def state_arrays(model):
    """state_dict as numpy arrays for params.npz (loadable with allow_pickle=False)."""
    return {k: v.detach().cpu().numpy() for k, v in model.state_dict().items()}


def load_arrays(model, arrays):
    state = {k: torch.from_numpy(np.array(arrays[k])) for k in arrays.files}
    model.load_state_dict(state, strict=True)
    return model
