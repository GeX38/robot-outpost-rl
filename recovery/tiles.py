"""Sprite-template RGB features, action masking and shared-lane Q-network."""

from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch import nn


class BoardPixels:
    def __init__(self, use_mask=True):
        self.use_mask = use_mask
        self.rows = 7 + np.arange(5) * 14
        self.cols = 24 + np.arange(7) * 18
        self.patch_rows = (
            self.rows[:, None, None, None] + np.arange(4, 10)[None, None, :, None]
        )
        self.patch_cols = (
            self.cols[None, :, None, None] + np.arange(3, 10)[None, None, None, :]
        )
        self.bar_rows = self.rows[:, None, None] + 13
        self.bar_cols = self.cols[None, :, None] + np.arange(1, 11)
        self.templates = self._templates()

    def _templates(self):
        assets = Path(__file__).resolve().parent.parent / "env" / "textures"
        with Image.open(assets / "field_5x5.png") as source:
            board = source.convert("RGB").resize((320, 160), Image.Resampling.LANCZOS)
        with Image.open(assets / "sprites.png") as source:
            sheet = source.convert("RGBA")
        quadrants = (
            (0, 0, 656, 599),
            (656, 0, 1312, 599),
            (0, 599, 656, 1199),
            (656, 599, 1312, 1199),
        )
        references = [board]
        for quadrant in quadrants:
            sprite = sheet.crop(quadrant)
            sprite = sprite.crop(sprite.getchannel("A").getbbox())
            sprite = sprite.resize((24, 24), Image.Resampling.LANCZOS)
            reference = board.copy()
            for row in self.rows:
                for col in self.cols:
                    reference.paste(sprite, (2 * col + 1, 2 * row + 3), sprite)
            references.append(reference)
        images = np.stack(
            [
                np.asarray(image.resize((160, 80), Image.Resampling.LANCZOS))
                for image in references
            ]
        )
        return images[:, self.patch_rows, self.patch_cols].astype(np.float32)

    def encode(self, frame):
        image = frame.transpose(1, 2, 0)
        patch = image[self.patch_rows, self.patch_cols].astype(np.float32)
        distances = np.square(self.templates - patch).mean(axis=(3, 4, 5))
        tile = distances.argmin(axis=0)
        red, green, blue = np.moveaxis(image[self.bar_rows, self.bar_cols], -1, 0)
        alien_bar = ((red > 115) & (blue > 110) & (green < 125)).mean(axis=-1)
        generator_bar = ((red > 105) & (green > 90) & (blue < 105)).mean(axis=-1)
        blocker_bar = ((red > 110) & (green > 65) & (green < 145) & (blue < 95)).mean(
            axis=-1
        )
        coin_pixels = image[3, [6, 11, 17, 22, 28]]
        coins = np.count_nonzero((coin_pixels[:, 0] > 170) & (coin_pixels[:, 1] > 155))
        clock_pixels = image[3, 65:146]
        clock = np.count_nonzero(
            (clock_pixels[:, 1] > 130) & (clock_pixels[:, 2] > 125)
        )
        features = np.stack(
            (
                tile == 1,
                tile == 2,
                tile == 3,
                tile == 4,
                alien_bar,
                generator_bar,
                blocker_bar,
            ),
            axis=-1,
        )
        features = np.concatenate((features.ravel(), [coins / 5, clock / 80])).astype(
            np.float32
        )

        if not self.use_mask:
            return features, np.ones(101, dtype=bool)

        # Aliens can occlude occupied cells.
        occupied = (tile[:, :5] >= 1) & (tile[:, :5] <= 3)
        empty = (tile[:, :5] == 0).ravel()
        affordable = np.array([coins >= 3, coins >= 5, coins >= 2])
        place = (affordable[:, None] & empty).ravel()
        remove = occupied.ravel() & (occupied.sum() > 1)
        mask = np.concatenate(([True], place, remove))
        return features, mask


class QValues(nn.Module):
    def __init__(self):
        super().__init__()
        self.lane_encoder = nn.Sequential(
            nn.Linear(49, 64),
            nn.LayerNorm(64),
            nn.ReLU(),
            nn.Linear(64, 64),
            nn.ReLU(),
        )
        self.context = nn.Sequential(nn.Linear(130, 96), nn.ReLU())
        self.wait_and_value = nn.Linear(96, 2)
        self.board_advantage = nn.Sequential(
            nn.Linear(160, 96),
            nn.ReLU(),
            nn.Linear(96, 20),
        )

    def forward(self, observation):
        lanes = self.lane_encoder(observation[..., :-2].unflatten(-1, (5, 49)))
        pooled = torch.cat(
            (lanes.amax(dim=-2), lanes.mean(dim=-2), observation[..., -2:]), dim=-1
        )
        context = self.context(pooled)
        wait, value = self.wait_and_value(context).split(1, dim=-1)
        shared = context.unsqueeze(-2).expand(*lanes.shape[:-1], context.shape[-1])
        board = self.board_advantage(torch.cat((lanes, shared), dim=-1))
        board = board.unflatten(-1, (4, 5)).transpose(-3, -2).flatten(-3)
        advantage = torch.cat((wait, board), dim=-1)
        return value + advantage - advantage.mean(dim=-1, keepdim=True)


@torch.inference_mode()
def greedy(model, observation, mask, model_device):
    features = torch.as_tensor(observation, device=model_device)
    allowed = torch.as_tensor(mask, device=model_device)
    return model(features).masked_fill(~allowed, -torch.inf).argmax().item()
