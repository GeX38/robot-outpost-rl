"""Read the RGB board and map network outputs to game actions."""

from dataclasses import dataclass

import numpy as np

# Each lane includes two cells beyond the board.
ROWS = np.arange(5)[:, None] * 14 + np.arange(8, 21)[None, :]
COLS = np.arange(7)[:, None] * 18 + np.arange(24, 40)[None, :]
FEATURES = 17
COSTS = (3, 5, 2)


@dataclass
class Observation:
    tiles: np.ndarray  # (5,7,FEATURES), uint8
    hud: np.ndarray  # (8,), float32
    actions: np.ndarray  # abstract index -> environment action; -1 unavailable
    prior: np.ndarray  # exploration weights, not added to greedy Q


def pixels(rgb):
    rgb = np.asarray(rgb)
    if rgb.shape != (3, 80, 160) or rgb.dtype != np.uint8:
        raise ValueError("Expected original uint8 CHW RGB observation")
    im = rgb.transpose(1, 2, 0).astype(np.int16)
    r, g, b = im.transpose(2, 0, 1)
    yellow = (r > 95) & (g > 75) & (r - b > 40) & (g - b > 30) & (g > r * 0.72)
    cyan = (g > 95) & (b > 85) & (g - r > 45) & (b - r > 35) & (g > b * 0.85)
    orange = (r > 110) & (r - g > 35) & (g - b > 25) & (r > b + 50)
    pink = (r > 105) & (b > 75) & (r - g > 45) & (b - g > 30)
    masks = np.stack((yellow, cyan, orange, pink), axis=-1)
    crops = masks[ROWS[:, None, :, None], COLS[None, :, None, :]]
    bodies = crops[:, :, :11].sum(axis=(2, 3))
    bars = crops[:, :, 11:].sum(axis=(2, 3))
    patch = rgb.transpose(1, 2, 0)[ROWS[:, None, :, None], COLS[None, :, None, :]]
    means = patch.mean(axis=(2, 3)).astype(np.uint8)
    raw = np.concatenate(
        (np.minimum(bodies * 3, 255), np.minimum(bars * 10, 255), means), axis=-1
    ).astype(np.uint8)
    robots = bodies[:, :, :3] >= np.array([12, 14, 14])
    enemy = bodies[:, :, 3] >= 9
    coins = int(yellow[3, ((11.5 + 11 * np.arange(5)) / 2).astype(int)].sum())
    progress = np.flatnonzero(cyan[3, 65:147])
    time = float(np.clip(progress[-1] / 80 if progress.size else 0.0, 0, 1))
    return raw, robots[:, :5], enemy, coins, time


class Vision:
    def __init__(self, compact=True, history=True):
        self.compact = compact
        self.history = history
        self.previous = None

    def reset(self):
        self.previous = None

    def __call__(self, rgb):
        raw, robots, enemies, coins, time = pixels(rgb)
        prev = raw if self.previous is None or not self.history else self.previous
        # Encode zero change as 128.
        delta = np.clip(
            (raw[:, :, :4].astype(np.int16) - prev[:, :, :4].astype(np.int16)) / 2
            + 128,
            0,
            255,
        ).astype(np.uint8)
        valid_col = (
            np.broadcast_to((np.arange(7) < 5)[None, :, None], (5, 7, 1)).astype(
                np.uint8
            )
            * 255
        )
        position = np.broadcast_to(
            np.linspace(0, 255, 7, dtype=np.uint8)[None, :, None], (5, 7, 1)
        )
        tiles = np.concatenate((raw, delta, valid_col, position), axis=-1)
        assert tiles.shape[-1] == FEATURES
        self.previous = raw.copy()
        hud = np.array(
            [*(np.arange(6) == coins).astype(np.float32), time, (time * 100 % 15) / 15],
            dtype=np.float32,
        )
        occupied = robots.any(axis=-1)
        full = np.arange(101, dtype=np.int16)
        for k, cost in enumerate(COSTS):
            full[1 + 25 * k : 26 + 25 * k] = np.where(
                (~occupied).ravel() & (coins >= cost),
                full[1 + 25 * k : 26 + 25 * k],
                -1,
            )
        full[76:] = np.where(occupied.ravel() & (occupied.sum() > 1), full[76:], -1)
        prior = np.ones(101, dtype=np.float32)
        threat = enemies.any(axis=1)
        for lane in range(5):
            for col in range(5):
                i = lane * 5 + col
                prior[1 + i] = (2.5 if not threat[lane] else 0.5) * (
                    1.4 if col in (1, 2) else 0.7
                )
                prior[26 + i] = (6 if threat[lane] else 0.6) * (1.7 if col < 2 else 0.6)
                prior[51 + i] = 4 if threat[lane] else 0.3
                prior[76 + i] = 0.25
        prior[0] = 5
        if not self.compact:
            prior[full < 0] = 0
            return Observation(tiles, hud, full, prior)
        actions = np.full(21, -1, dtype=np.int16)
        actions[0] = 0
        weights = np.zeros(21, dtype=np.float32)
        weights[0] = 3
        for lane in range(5):
            free = np.flatnonzero(~occupied[lane])
            foes = np.flatnonzero(enemies[lane])
            nearest = int(foes[0]) if len(foes) else 7
            # Leave the back cells free for shooters.
            gen_order = [1, 2, 0, 3, 4]
            g = next((c for c in gen_order if c in free and c < nearest), None)
            if g is None and len(free):
                g = int(free[0])
            shoot = next((int(c) for c in free if c < nearest), None)
            if shoot is None and len(free):
                shoot = int(free[0])
            candidates = [int(c) for c in free if c <= nearest]
            block = (
                max(candidates)
                if candidates
                else (int(free[-1]) if len(free) else None)
            )
            rem = np.flatnonzero(occupied[lane])
            # Remove generators first, starting with the shortest bar.
            remove = (
                min(
                    rem,
                    key=lambda c: (
                        0 if robots[lane, c, 0] else 1 if robots[lane, c, 2] else 2,
                        raw[lane, c, 4],
                    ),
                )
                if len(rem)
                else None
            )
            for k, c in enumerate((g, shoot, block, remove)):
                if c is None:
                    continue
                a = 1 + 25 * k + 5 * lane + int(c)
                j = 1 + 5 * k + lane
                if full[a] >= 0:
                    actions[j] = a
                    weights[j] = prior[a]
        return Observation(tiles, hud, actions, weights)
