#!/usr/bin/env python3
from __future__ import annotations

import numpy as np
import pytest
import vedo


@pytest.mark.parametrize(
    "margins, rows, cols",
    [
        (dict(top=3), slice(3, None), slice(None)),
        (dict(bottom=3), slice(None, -3), slice(None)),
        (dict(left=2, right=1), slice(None), slice(2, -1)),
        (dict(), slice(None), slice(None)),
    ],
)
def test_image_crop_pixels_with_some_margins(margins, rows, cols) -> None:
    arr = np.arange(10 * 8 * 3, dtype=np.uint8).reshape(10, 8, 3)
    img = vedo.Image(arr).crop(**margins, pixels=True)
    assert np.array_equal(img.tonumpy(), arr[rows, cols])


@pytest.mark.parametrize("vtk", [False, True])
def test_image_warp_with_a_transform(vtk) -> None:
    arr = np.arange(10 * 8 * 3, dtype=np.uint8).reshape(10, 8, 3)
    transform = vedo.LinearTransform().translate([2, 0, 0])
    img = vedo.Image(arr).warp(transform=transform.T if vtk else transform)
    out = img.tonumpy()[:, :, :3]
    assert np.array_equal(out[:, :6], arr[:, 2:])
    assert np.all(out[:, 6:] == 255)
