from __future__ import annotations

import warnings

import numpy as np
import pytest

from vedo.utils import (
    line_line_distance,
    make3d,
    make_bands,
    otsu_threshold,
    precision,
    print_histogram,
    segment_segment_distance,
    triangle_solver,
)


@pytest.mark.parametrize(
    ("input_values", "expected"),
    [
        ([], np.array([])),
        ([0, 1], np.array([0, 1, 0])),
        ([[0, 1], [9, 8]], np.array([[0, 1, 0], [9, 8, 0]])),
        (
            [[0, 1], [6, 7], [6, 7], [6, 7]],
            np.array([[0, 1, 0], [6, 7, 0], [6, 7, 0], [6, 7, 0]]),
        ),
        ([0, 1, 2], np.array([0, 1, 2])),
        ([[0, 1, 2]], np.array([[0, 1, 2]])),
        ([[0, 1, 2], [6, 7, 8]], np.array([[0, 1, 2], [6, 7, 8]])),
        (
            [[0, 1, 2], [6, 7, 8], [6, 7, 9]],
            np.array([[0, 1, 2], [6, 7, 8], [6, 7, 9]]),
        ),
        (
            [[0, 1, 2], [6, 7, 8], [6, 7, 8], [6, 7, 4]],
            np.array([[0, 1, 2], [6, 7, 8], [6, 7, 8], [6, 7, 4]]),
        ),
    ],
)
def test_make3d(input_values, expected) -> None:
    result = make3d(input_values)
    assert np.array_equal(result, expected)


def test_line_line_distance() -> None:
    d, pt1, pt2, t1, t2 = line_line_distance([0, 0, 0], [1, 0, 0], [0, 5, 1], [0, 6, 1])
    assert np.isclose(d, 1.0)
    assert np.allclose(pt1, [0, 0, 0])
    assert np.allclose(pt2, [0, 0, 1])
    assert np.isclose(t1, 0.0)
    assert np.isclose(t2, -5.0)


def test_segment_segment_distance() -> None:
    d, pt1, pt2, t1, t2 = segment_segment_distance(
        [0, 0, 0], [1, 0, 0], [0.5, -1, 1], [0.5, 1, 1]
    )
    assert np.isclose(d, 1.0)
    assert np.allclose(pt1, [0.5, 0, 0])
    assert np.allclose(pt2, [0.5, 0, 1])
    assert np.isclose(t1, 0.5)
    assert np.isclose(t2, 0.5)


def test_triangle_solver_three_sides() -> None:
    # 3-4-5 right triangle: bc is opposite a, ac is opposite b
    t = triangle_solver(a=3, b=4, c=5)[0]
    assert np.isclose(t["ab"], np.pi / 2)
    assert np.isclose(t["bc"], np.arctan2(3, 4))
    assert np.isclose(t["ac"], np.arctan2(4, 3))

    # obtuse angle ac (opposite the longest side b)
    t = triangle_solver(a=1, b=1.9, c=1)[0]
    assert t["ac"] > np.pi / 2
    assert np.isclose(t["ab"] + t["bc"] + t["ac"], np.pi)

    # two sides and the included angle go through the same formulas
    t = triangle_solver(a=3, b=4, ab=np.pi / 2)[0]
    assert np.isclose(t["c"], 5)
    assert np.isclose(t["bc"], np.arctan2(3, 4))
    assert np.isclose(t["ac"], np.arctan2(4, 3))


def test_triangle_solver_side_b_and_two_angles() -> None:
    # equilateral triangle: b=1, all angles pi/3 -> a=1, c=1
    ang = np.pi / 3
    t = triangle_solver(b=1, bc=ang, ab=ang)[0]
    assert np.isclose(t["a"], 1.0)
    assert np.isclose(t["c"], 1.0)
    assert np.isclose(t["ac"], ang)

    # obtuse angle ab (2*pi/3): isosceles with a=b=1 -> c=sqrt(3)
    t = triangle_solver(b=1, bc=np.pi / 6, ab=2 * np.pi / 3)[0]
    assert np.isclose(t["a"], 1.0)
    assert np.isclose(t["c"], np.sqrt(3))

    # obtuse angle ac (2*pi/3): a=c=1, b=sqrt(3)
    t = triangle_solver(b=np.sqrt(3), ac=2 * np.pi / 3, bc=np.pi / 6)[0]
    assert np.isclose(t["a"], 1.0)
    assert np.isclose(t["c"], 1.0)


def test_otsu_threshold_initializes_the_whole_ratio() -> None:
    # np.divide with where= but no out= leaves the empty-denominator bins uninitialized,
    # and their values can win the argmax; numpy warns about it.
    rng = np.random.default_rng(0)
    image = np.concatenate([rng.normal(50, 5, 5000), rng.normal(200, 5, 5000)])
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        threshold = otsu_threshold(image)
    assert 60 < threshold < 190


def test_precision_non_finite():
    assert precision(np.inf, 3) == "inf"
    assert precision(-np.inf, 3) == "-inf"
    assert precision(np.nan, 3) == "NaN"
    assert precision([1.0, np.inf], 3) == "(1.00, inf)"


@pytest.mark.parametrize("values", [[5, 5, 5], [2.5]])
def test_make_bands_constant_input_keeps_length(values):
    out = make_bands(values, 3)
    np.testing.assert_allclose(out, values)


def test_print_histogram_minbin_skips_only_leading_bins(capsys) -> None:
    data = np.concatenate([np.full(5, 0.1), [1.1], np.full(2, 2.1), np.full(8, 3.9)])
    print_histogram(data, bins=4, height=8, minbin=1)
    rows = [ln for ln in capsys.readouterr().out.splitlines() if "|" in ln]
    # bins 1, 2 and 3 are kept, each labelled with its own left edge
    assert len(rows) == 3
    assert rows[0].startswith("1.05")
    assert rows[-1].startswith("2.95")
