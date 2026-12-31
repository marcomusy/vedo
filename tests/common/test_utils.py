from __future__ import annotations

import warnings

import numpy as np
import pytest

from vedo.utils import (
    closest,
    get_uv,
    is_ragged,
    line_line_distance,
    make3d,
    make_bands,
    otsu_threshold,
    precision,
    print_histogram,
    segment_segment_distance,
    string_match,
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


@pytest.mark.parametrize(
    ("values", "shallow", "deep"),
    [
        ([], False, False),
        ([1, 2, 3], False, False),
        ([[], []], False, False),
        ([[], 1], True, True),
        ([[1], [2, 3]], True, True),
        ([5, [1, 2]], True, True),
        ([[1, 2], [3, 4], 5], True, True),
        ([[[1], [2]], [[3], [4]]], False, False),
        ([[[1], [2, 3]], [[4], [5]]], False, True),
        ([[[[1], [2, 3]]]], False, True),
        ([[[1]], [[2, 3]]], False, True),
        ([[1, 2], [[3], [4]]], False, True),
        (np.arange(12).reshape(2, 2, 3), False, False),
    ],
)
def test_is_ragged(values, shallow, deep) -> None:
    assert is_ragged(values) is shallow
    assert is_ragged(values, deep=True) is deep


def test_circle_from_3points_integer_coordinates() -> None:
    from vedo.utils import circle_from_3points

    # The product of the squared edge lengths is 2**32.
    points = np.array([[0, 0, 3], [256, 0, 3], [0, 256, 3]], dtype=np.int32)
    np.testing.assert_allclose(circle_from_3points(*points), [128, 128, 3])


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


def test_triangle_solver_two_sides_and_opposite_angle() -> None:
    # 3-4-5 right triangle: with a > c (or b > c) only one triangle exists
    sols = triangle_solver(a=5, c=3, bc=np.pi / 2)
    assert len(sols) == 1
    assert np.isclose(sols[0]["b"], 4)
    assert np.isclose(sols[0]["ac"], np.arctan2(4, 3))
    assert np.isclose(sols[0]["ab"], np.arctan2(3, 4))

    sols = triangle_solver(b=5, c=3, ac=np.pi / 2)
    assert len(sols) == 1
    assert np.isclose(sols[0]["a"], 4)
    assert np.isclose(sols[0]["bc"], np.arctan2(4, 3))
    assert np.isclose(sols[0]["ab"], np.arctan2(3, 4))

    # equilateral: the other root has a zero side, up to rounding
    assert len(triangle_solver(a=2, c=2, bc=np.pi / 3)) == 1
    assert len(triangle_solver(b=2, c=2, ac=np.pi / 3)) == 1

    # genuinely ambiguous: both triangles are kept
    sols = triangle_solver(a=6, c=8, bc=np.pi / 6)
    assert np.allclose([s["b"] for s in sols], 4 * np.sqrt(3) + np.array([-1, 1]) * np.sqrt(20))
    sols = triangle_solver(b=6, c=8, ac=np.pi / 6)
    assert np.allclose([s["a"] for s in sols], 4 * np.sqrt(3) + np.array([-1, 1]) * np.sqrt(20))

    # an obtuse angle must face the longest side: no triangle exists
    assert triangle_solver(a=2.5, c=3, bc=3 * np.pi / 4) == []
    assert triangle_solver(b=2.5, c=3, ac=3 * np.pi / 4) == []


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


@pytest.mark.parametrize("scale", [1.0, 1e-4])
@pytest.mark.parametrize("plane", [[0, 1, 2], [0, 2, 1], [2, 1, 0]])
def test_get_uv_small_faces(scale, plane):
    # faces smaller than ~1e-3 picked a singular minor when lying in a coordinate plane
    uv = np.array([[0, 0], [1, 0], [0, 1]], dtype=float)
    x = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0]], dtype=float)[:, plane] * scale
    p = np.array([0.25, 0.5, 0])[plane] * scale
    np.testing.assert_allclose(get_uv(p, x, uv), [0.25, 0.5])


@pytest.mark.parametrize("minbin", [0, 1, 2, 3, 4, -2])
def test_print_histogram_minbin_skips_only_leading_bins(capsys, minbin):
    data = np.repeat([0.1, 1.1, 2.1, 3.9], [5, 1, 2, 8])
    result = print_histogram(data, bins=4, height=8, minbin=minbin, char="#", bold=False)
    rows = [line.split("|") for line in capsys.readouterr().out.splitlines() if "|" in line]
    expected_labels = ["0.10", "1.05", "2.00", "2.95"][minbin:]
    expected_lengths = [10, 2, 4, 16][minbin:]
    assert [label.strip() for label, _ in rows] == expected_labels
    assert [len(bar.strip()) for _, bar in rows] == expected_lengths
    np.testing.assert_array_equal(result, data)


def test_print_histogram_vertical_minbin(capsys):
    data = np.repeat([0.1, 1.1, 2.1, 3.9], [5, 1, 2, 8])
    print_histogram(data, bins=2, minbin=1, horizontal=False, bold=False)
    assert capsys.readouterr().out.strip().endswith("1.05...3.90")


@pytest.mark.parametrize(
    ("pattern", "text", "expected"),
    [
        ("Elephant?", "Elephant2", True),
        ("Elephant", "Elephant2", False),
        ("Eleph*nt*", "Elephao_nt25", True),
        ("Eleph[aeiou]nt", "Elephant", True),
        ("Eleph[aeiou]nt", "Elephynt", False),
        ("file[0-9]", "file5", True),
        ("file[0-9]", "file-", False),
        ("file[a-c]", "fileb", True),
        ("file[!0-9]", "filex", True),
        ("file[!0-9]", "file5", False),
    ],
)
def test_string_match(pattern, text, expected) -> None:
    assert string_match(pattern, text) is expected


def test_closest_returns_distances_of_the_closest_points() -> None:
    pytest.importorskip("scipy.spatial")
    points = np.array([[0, 0, 0], [5, 0, 0], [1, 0, 0], [3, 0, 0]], dtype=float)
    point = [0.2, 0, 0]

    dists, pts = closest(point, points, n=2)
    tree_dists, tree_pts = closest(point, points, n=2, use_tree=True)
    assert np.allclose(dists, [[0.2, 0.8]])
    assert np.allclose(dists, tree_dists)
    assert np.allclose(pts, tree_pts)

    dist, pt = closest(point, points)
    assert np.isclose(dist, 0.2)
    assert np.allclose(pt, [0, 0, 0])
