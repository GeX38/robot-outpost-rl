"""Run a trained agent on RGB frames."""

import torch

from recovery.model import LaneQ
from recovery.tiles import BoardPixels, QValues, greedy
from recovery.vision import Vision


class RGBPolicy:
    def __init__(self, checkpoint, device="cpu"):
        self.device = torch.device(device)
        weights = torch.load(checkpoint, map_location=self.device, weights_only=True)
        if "compact" in weights:
            self.model = LaneQ(weights["compact"], weights["width"]).to(self.device)
            self.model.load_state_dict(weights["model"])
            self.vision = Vision(weights["compact"], weights["history"])
            self.pixels = None
        else:
            self.model = QValues().to(self.device)
            self.model.load_state_dict(weights.get("model", weights))
            self.vision = None
            self.pixels = BoardPixels(use_mask=weights.get("rgb_mask", True))
        self.model.eval()

    def reset(self):
        if self.vision is not None:
            self.vision.reset()

    @torch.inference_mode()
    def act(self, rgb):
        if self.pixels is not None:
            features, mask = self.pixels.encode(rgb)
            return greedy(self.model, features, mask, self.device)
        observation = self.vision(rgb)
        tiles = torch.as_tensor(observation.tiles[None], device=self.device)
        hud = torch.as_tensor(observation.hud[None], device=self.device)
        invalid = torch.as_tensor(observation.actions < 0, device=self.device)
        values = self.model(tiles, hud)[0].masked_fill(invalid, -torch.inf)
        return int(observation.actions[values.argmax().item()])
