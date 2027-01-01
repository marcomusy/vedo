#!/usr/bin/env python3
from __future__ import annotations

import numpy as np
import pytest
import vedo


def _painted(image, x, y):
    """Color of a pixel, counted from the bottom left corner."""
    return image.tonumpy()[image.shape[1] - 1 - y, x].tolist()


def test_add_line_ends_at_the_given_points() -> None:
    # taller than wide
    img = vedo.Image(np.zeros((40, 20, 3), dtype=np.uint8))
    img.add_line([5, 30], [15, 35], c="#ff0000", lw=1)
    assert _painted(img, 5, 30) == [255, 0, 0]
    assert _painted(img, 15, 35) == [255, 0, 0]
    rows = np.flatnonzero(img.tonumpy().any(axis=(1, 2)))
    assert rows.min() >= 40 - 1 - 36 and rows.max() <= 40 - 1 - 29


def test_add_line_keeps_the_direction_outside_the_image() -> None:
    img = vedo.Image(np.zeros((20, 20, 3), dtype=np.uint8))
    img.add_line([0, 0], [20, 40], c="#ff0000", lw=1)
    assert _painted(img, 9, 18) == [255, 0, 0]


@pytest.mark.parametrize("shape", [(), (3,), (4,)])
@pytest.mark.parametrize("method", ["rectangle", "line", "triangle"])
def test_draw_on_images_with_any_channels(method, shape) -> None:
    img = vedo.Image(np.full((30, 20, *shape), 50, dtype=np.uint8), channels=4)
    if method == "rectangle":
        img.add_rectangle([5, 10], [12, 16], c="#ff0000")
    elif method == "line":
        img.add_line([5, 12], [10, 16], c="#ff0000")
    else:
        img.add_triangle([5, 12], [10, 12], [5, 16], c="#ff0000")
    opacity = [255] if shape == (4,) else []
    assert _painted(img, 5, 12) == [255, 0, 0, *opacity]
    assert set(_painted(img, 0, 0)) == {50}


def test_drawing_does_not_change_other_pixels() -> None:
    rng = np.random.default_rng(0)
    for _ in range(20):
        arr = rng.integers(0, 200, (60, 50, 3), dtype=np.uint8)
        out = vedo.Image(arr).add_rectangle([5, 10], [12, 16], c="#ff0000").tonumpy()
        arr[60 - 1 - 16 : 60 - 12, 5:11] = [255, 0, 0]
        assert np.array_equal(out, arr)
