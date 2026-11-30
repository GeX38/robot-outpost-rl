"""Shared lane encoder and spatial dueling Q-network."""

import torch
from torch import nn

from recovery.vision import FEATURES


class Residual(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.block = nn.Sequential(
            nn.LayerNorm(width),
            nn.Linear(width, width),
            nn.ReLU(),
            nn.Linear(width, width),
        )

    def forward(self, x):
        return x + self.block(x)


class LaneQ(nn.Module):
    def __init__(self, compact=True, width=96):
        super().__init__()
        self.compact = compact
        self.lane = nn.Sequential(
            nn.Linear(7 * FEATURES + 8, width), nn.ReLU(), Residual(width), nn.ReLU()
        )
        self.context = nn.Sequential(
            nn.Linear(width * 2 + 8, width), nn.ReLU(), Residual(width), nn.ReLU()
        )
        self.adv = nn.Sequential(
            nn.Linear(width * 2, width),
            nn.ReLU(),
            nn.Linear(width, 4 if compact else 20),
        )
        self.wait = nn.Linear(width, 1)
        self.value = nn.Sequential(
            nn.Linear(width, width), nn.ReLU(), nn.Linear(width, 1)
        )

    def forward(self, tiles, hud):
        x = tiles.float() / 255
        x = x.flatten(start_dim=2)
        x = self.lane(torch.cat([x, hud[:, None, :].expand(-1, 5, -1)], dim=-1))
        g = self.context(torch.cat([x.mean(dim=1), x.amax(dim=1), hud], dim=-1))
        a = self.adv(torch.cat([x, g[:, None, :].expand(-1, 5, -1)], dim=-1))
        # Action order: wait, then type, lane, and optional cell.
        a = (
            a.reshape(-1, 5, 4, 1 if self.compact else 5)
            .permute(0, 2, 1, 3)
            .reshape(tiles.shape[0], -1)
        )
        a = torch.cat([self.wait(g), a], dim=1)
        return self.value(g) + a - a.mean(dim=1, keepdim=True)
