"""Tiny causal TCN physical world model + feed-forward baseline.

Both networks predict a *residual* on top of the last observed sensor frame
(prediction = last_frame + net(history)); this keeps the persistence prior as
the floor and makes the model robust to slow distribution drift.
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

N_SENSOR = 10  # ax,ay,az,gx,gy,gz,lux,ps,temp,humi


class PhysTCN(nn.Module):
    """Causal dilated TCN: 1 s of raw 100 Hz sensor history -> sensor residual."""

    def __init__(self, n_in: int = 12, n_out: int = N_SENSOR, hidden: int = 48,
                 kernel: int = 5, dilations=(1, 2, 4, 8), dropout: float = 0.0):
        super().__init__()
        self.convs = nn.ModuleList()
        self.pads = []
        c_in = n_in
        for d in dilations:
            self.convs.append(nn.Conv1d(c_in, hidden, kernel, dilation=d))
            self.pads.append((kernel - 1) * d)
            c_in = hidden
        self.drop = nn.Dropout(dropout) if dropout > 0 else nn.Identity()
        self.head = nn.Sequential(
            nn.Linear(hidden, hidden), nn.ReLU(), nn.Linear(hidden, n_out)
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: [B, C_in, W] -> residual [B, n_out]
        h = x
        for conv, pad in zip(self.convs, self.pads):
            h = torch.relu(conv(F.pad(h, (pad, 0))))
            h = self.drop(h)
        return self.head(h[:, :, -1])


class FlatMLP(nn.Module):
    """Feed-forward baseline on the same 1 s window (no temporal structure)."""

    def __init__(self, n_in: int = 12, n_out: int = N_SENSOR, window: int = 100,
                 hidden: int = 32):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(n_in * window, hidden), nn.ReLU(), nn.Linear(hidden, n_out)
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x.flatten(1))


def count_params(m: nn.Module) -> int:
    return sum(p.numel() for p in m.parameters())
