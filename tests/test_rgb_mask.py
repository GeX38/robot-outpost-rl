from pathlib import Path

import numpy as np
from PIL import Image

from recovery.tiles import BoardPixels


def test_mask_leaves_features_unchanged():
    path = Path(__file__).resolve().parents[1] / "docs/observations/step-00.png"
    with Image.open(path) as image:
        frame = np.array(image.convert("RGB")).transpose(2, 0, 1)
    features, mask = BoardPixels().encode(frame)
    unmasked_features, unmasked_actions = BoardPixels(use_mask=False).encode(frame)
    np.testing.assert_array_equal(features, unmasked_features)
    assert mask[0] and not mask[11]
    assert unmasked_actions.shape == (101,) and unmasked_actions.all()
