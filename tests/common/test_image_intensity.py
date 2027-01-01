#!/usr/bin/env python3
from __future__ import annotations

import numpy as np
import pytest
import vedo


def _ramp(*channels):
    return np.arange(6 * 5 * int(np.prod(channels))).reshape(6, 5, *channels) % 200


def test_invert_grayscale_image_does_not_flip_it() -> None:
    img = vedo.Image(_ramp().astype(np.uint8))
    before = img.tonumpy()
    assert np.array_equal(img.invert().tonumpy(), 255 - before)


@pytest.mark.parametrize("n", [3, 4])
def test_invert_colors_only(n) -> None:
    arr = _ramp(n).astype(np.uint8)
    out = vedo.Image(arr, channels=n).invert().tonumpy()
    assert np.array_equal(out[:, :, :3], 255 - arr[:, :, :3])
    assert np.array_equal(out[:, :, 3:], arr[:, :, 3:])


def test_binarize_ignores_the_opacity() -> None:
    arr = np.full((6, 5, 4), 255, dtype=np.uint8)
    arr[:, :, :3] = 40
    arr[2, 3, :3] = 120
    out = vedo.Image(arr, channels=4).binarize(threshold=100).tonumpy()
    assert out[2, 3] == 255
    assert out.sum() == 255


def test_enhance_bright_image() -> None:
    arr = np.full((20, 20), 180, dtype=np.uint8)
    arr[5:15, 5:15] = 220
    out = vedo.Image(arr).enhance().tonumpy()
    assert np.all(out[0, 0, :3] == 0)
    assert np.all(out[10, 10, :3] == 255)
