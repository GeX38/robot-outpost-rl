from pathlib import Path

import numpy as np
import torch
from PIL import Image

from recovery.model import LaneQ
from recovery.replay import NStep, Replay
from recovery.vision import FEATURES, Vision

ROOT = Path(__file__).resolve().parents[1]


def frame(n):
    return (
        np.array(
            Image.open(ROOT / "docs/observations" / f"step-{n}.png").convert("RGB")
        )
        .transpose(2, 0, 1)
        .copy()
    )


def test_vision():
    for compact in (True, False):
        v = Vision(compact)
        o = v(frame("00"))
        assert o.tiles.shape == (5, 7, FEATURES)
        assert o.hud[:6].argmax() == 5
        assert len(o.actions) == (21 if compact else 101)
        assert o.actions[0] == 0
        if not compact:
            assert (
                o.actions[11] == -1
                and o.actions[36] == -1
                and o.actions[61] == -1
                and (o.actions[76:] == -1).all()
            )
        o = v(frame("08"))
        assert o.hud[:6].argmax() == 3
        assert ((o.actions < 26) | (o.actions > 50)).all()
        v.reset()
        assert (v(frame("20")).tiles[:, :, 11:15] == 128).all()
        q = LaneQ(compact)(torch.as_tensor(o.tiles[None]), torch.as_tensor(o.hud[None]))
        assert q.shape == (1, len(o.actions))
        assert torch.isfinite(q).all()


def test_nstep():
    n = NStep(3, 0.9)
    assert not n.push("a", 0, 1, "b", False, False)
    assert not n.push("b", 1, 1, "c", False, False)
    out = n.push("c", 2, 0, "d", True, False)
    assert len(out) == 3
    assert np.isclose(out[0][2], 1.9)
    assert all(t[-1] == 0 for t in out)
    assert not n.queue
    n = NStep(3, 0.9)
    out = n.push("a", 0, 1, "b", False, True)
    assert np.isclose(out[0][-1], 0.9)


def test_replay():
    r = Replay(5, 21, np.random.default_rng(0))
    for i in range(10):
        r.add(i)
    assert len(r) == 5
    data, idx, w = r.sample(32, 0.4)
    assert set(data) <= set(range(5, 10))
    assert (w > 0).all()
    r.update(idx, np.arange(32))
    assert np.isclose(r.tree[1], r.tree[r.base :].sum())


def test_deployment_masks_both_checkpoint_formats(tmp_path):
    from recovery.policy import RGBPolicy
    from recovery.tiles import BoardPixels, QValues

    initial = frame("00")
    pixels = BoardPixels()
    features, mask = pixels.encode(initial)
    assert features.shape == (247,)
    assert mask[0] and not mask[11] and not mask[36] and not mask[61]
    assert not mask[76:].any()
    assert mask[26]

    template_path = tmp_path / "templates.pt"
    torch.save(QValues().state_dict(), template_path)
    prior_path = tmp_path / "compact.pt"
    torch.save(
        {
            "model": LaneQ(True, 32).state_dict(),
            "compact": True,
            "history": True,
            "width": 32,
        },
        prior_path,
    )
    for path in (template_path, prior_path):
        policy = RGBPolicy(path)
        policy.reset()
        assert mask[policy.act(initial)]
        policy.reset()
        assert mask[policy.act(initial)]


def test_unmasked_rgb_checkpoint(tmp_path):
    from recovery.policy import RGBPolicy
    from recovery.tiles import BoardPixels, QValues

    rgb = frame("00")
    masked_features, masked_actions = BoardPixels().encode(rgb)
    features, actions = BoardPixels(use_mask=False).encode(rgb)
    np.testing.assert_array_equal(features, masked_features)
    assert actions.shape == (101,) and actions.all()
    assert not masked_actions[11]

    checkpoint = tmp_path / "unmasked.pt"
    model = QValues()
    with torch.no_grad():
        for parameter in model.parameters():
            parameter.zero_()
        model.board_advantage[-1].bias[0] = 1
    torch.save({"model": model.state_dict(), "rgb_mask": False}, checkpoint)
    policy = RGBPolicy(checkpoint)
    assert policy.act(rgb) == 1
    assert not policy.pixels.use_mask
