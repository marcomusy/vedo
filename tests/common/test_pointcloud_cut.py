from __future__ import annotations

import pytest

from vedo import Grid, Points

SQUARE = [[-1, -1], [1, -1], [1, 1], [-1, 1]]


@pytest.mark.parametrize("points", [SQUARE, tuple(SQUARE), Points(SQUARE)])
def test_cut_with_line_keeps_the_inside(points) -> None:
    grid = Grid(s=(4, 4), res=(8, 8)).triangulate().cut_with_line(points)
    assert grid.bounds()[:4] == pytest.approx([-1, 1, -1, 1])
    assert grid.area() == pytest.approx(4)


def test_cut_with_line_inverted() -> None:
    grid = Grid(s=(4, 4), res=(8, 8)).cut_with_line(SQUARE, invert=True)
    assert grid.bounds()[:4] == pytest.approx([-2, 2, -2, 2])
    assert not any(max(abs(p[:2])) < 0.99 for p in grid.coordinates)


def test_cut_with_line_does_not_change_the_input() -> None:
    points = [list(p) for p in SQUARE]
    Grid(s=(4, 4)).cut_with_line(points)
    assert points == SQUARE
