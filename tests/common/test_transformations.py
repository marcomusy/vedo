from __future__ import annotations

import numpy as np
import pytest

import vedo
from vedo import Assembly, Box, Ellipsoid, LinearTransform, NonLinearTransform, Sphere


# ── LinearTransform ──────────────────────────────────────────────────────────

def test_linear_transform_identity() -> None:
    lt = LinearTransform()
    assert lt.is_identity()
    pt = [1.0, 2.0, 3.0]
    assert np.allclose(lt.transform_point(pt), pt)


def test_linear_transform_translate() -> None:
    lt = LinearTransform().translate([10, 20, 30])
    result = lt.transform_point([1, 2, 3])
    assert np.allclose(result, [11, 22, 33])


def test_linear_transform_rotate_z() -> None:
    lt = LinearTransform().rotate_z(90)
    result = lt.transform_point([1, 0, 0])
    assert np.allclose(result, [0, 1, 0], atol=1e-6)


def test_linear_transform_rotate_x() -> None:
    lt = LinearTransform().rotate_x(90)
    result = lt.transform_point([0, 1, 0])
    assert np.allclose(result, [0, 0, 1], atol=1e-6)


def test_linear_transform_rotate_y() -> None:
    lt = LinearTransform().rotate_y(90)
    result = lt.transform_point([0, 0, 1])
    assert np.allclose(result, [1, 0, 0], atol=1e-6)


def test_transform_point_keeps_double_precision() -> None:
    point = [500000.123, 4000000.456, 100.789]
    nlt = NonLinearTransform()
    for transform in (LinearTransform().translate([1, 0, 0]), nlt):
        expected = np.add(point, [transform is not nlt, 0, 0])
        for result in (transform.transform_point(point), transform.move(point)):
            np.testing.assert_allclose(result, expected, rtol=0, atol=1e-8)


def test_linear_transform_scale() -> None:
    lt = LinearTransform().scale([2, 3, 4])
    result = lt.transform_point([1, 1, 1])
    assert np.allclose(result, [2, 3, 4], atol=1e-6)


def test_linear_transform_inverse() -> None:
    lt = LinearTransform().translate([5, 6, 7]).rotate_z(45)
    inv = lt.compute_inverse()
    pt = [1.0, 2.0, 0.0]
    roundtrip = inv.transform_point(lt.transform_point(pt))
    assert np.allclose(roundtrip, pt, atol=1e-6)


def test_linear_transform_concatenate() -> None:
    t1 = LinearTransform().translate([1, 0, 0])
    t2 = LinearTransform().translate([0, 2, 0])
    t1.concatenate(t2)
    result = t1.transform_point([0, 0, 0])
    assert np.allclose(result, [1, 2, 0], atol=1e-6)


def test_linear_transform_position_property() -> None:
    lt = LinearTransform().translate([3, 4, 5])
    assert np.allclose(lt.position, [3, 4, 5], atol=1e-6)


def test_linear_transform_matrix_roundtrip() -> None:
    lt = LinearTransform().rotate_z(30).translate([1, 2, 3])
    M = lt.matrix
    lt2 = LinearTransform(M)
    pt = [1.0, 0.0, 0.0]
    assert np.allclose(lt.transform_point(pt), lt2.transform_point(pt), atol=1e-6)


def test_linear_transform_applied_to_mesh() -> None:
    sp = Sphere(r=1)
    lt = LinearTransform().translate([5, 0, 0])
    sp.apply_transform(lt)
    assert np.allclose(sp.center_of_mass(), [5, 0, 0], atol=0.05)


def test_linear_transform_position_after_apply() -> None:
    sp = Sphere(r=1)
    sp.pos(3, 4, 5)
    assert np.allclose(sp.transform.position, [3, 4, 5], atol=1e-4)


def test_linear_transform_rad_mode() -> None:
    lt_deg = LinearTransform().rotate_z(90)
    lt_rad = LinearTransform().rotate_z(np.pi / 2, rad=True)
    pt = [1.0, 0.0, 0.0]
    assert np.allclose(lt_deg.transform_point(pt), lt_rad.transform_point(pt), atol=1e-6)


@pytest.mark.parametrize("matrix", [
    [[0.3, -0.2, 0.1], [0.4, 0.1, -0.3], [-0.1, 0.2, 0.4]],
    [[0.1, 0.2, 0.3], [0.2, 0.4, 0.6], [0.3, 0.6, 0.9]],
    np.diag([0.0, 2.0, 3.0]),
    np.zeros((3, 3)),
])
def test_linear_transform_main_axes_are_real_and_finite(matrix) -> None:
    matrix = np.asarray(matrix)
    axes = LinearTransform(matrix).translate([10, 20, 30]).compute_main_axes()

    assert axes.shape == (3, 3)
    assert np.isrealobj(axes)
    assert np.isfinite(axes).all()
    # The axes describe the same ellipsoid, regardless of their order or signs.
    np.testing.assert_allclose(axes.T @ axes, matrix @ matrix.T, atol=1e-14)
    gram = axes @ axes.T
    np.testing.assert_allclose(gram, np.diag(np.diag(gram)), atol=1e-14)


# ── NonLinearTransform ───────────────────────────────────────────────────────

def test_non_linear_transform_basic() -> None:
    src = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0]], dtype=float)
    tgt = np.array([[0, 0, 0], [2, 0, 0], [0, 2, 0]], dtype=float)
    nlt = NonLinearTransform()
    nlt.source_points = src
    nlt.target_points = tgt
    nlt.update()
    result = nlt.transform_point([1, 0, 0])
    assert np.allclose(result, [2, 0, 0], atol=0.1)


def test_non_linear_transform_position_always_zero() -> None:
    nlt = NonLinearTransform()
    assert np.allclose(nlt.position, [0, 0, 0])


def test_non_linear_transform_main_axes_are_real_and_finite() -> None:
    source = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 1]], dtype=float)
    transform = NonLinearTransform()
    transform.source_points = source
    transform.target_points = source * [2, 3, 4] + [10, 20, 30]
    transform.update()

    axes = transform.compute_main_axes()

    assert np.isrealobj(axes)
    assert np.isfinite(axes).all()
    np.testing.assert_allclose(axes.T @ axes, np.diag([4, 9, 16]), atol=1e-5)


def test_non_linear_transform_main_axes_match_the_linear_ones() -> None:
    matrix = np.array([[1, 1.5, 0], [0, 1, 0.2], [0.3, 0, 2]])
    source = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 1], [1, 1, 1]], dtype=float)
    transform = NonLinearTransform(source_points=source, target_points=source @ matrix.T)

    axes = transform.compute_main_axes()
    # The axes describe the same ellipsoid, regardless of their order or signs.
    np.testing.assert_allclose(axes.T @ axes, matrix @ matrix.T, atol=1e-4)


@pytest.mark.parametrize("rotation", [0, 40])
def test_assembly_reorient_matches_mesh(rotation) -> None:
    mesh = Box(length=4, width=2, height=0.1)
    asse = Assembly([mesh.clone()])
    for obj in (mesh, asse):
        # the later moves must keep the new orientation
        obj.rotate_z(30).pos(1, 1, 1)
        obj.reorient([0, 0, 1], [1, 2, 3], rotation=rotation).pos(3, 2, 1)
    np.testing.assert_allclose(asse.bounds(), mesh.bounds(), atol=1e-5)


@pytest.mark.parametrize("axis", ["x", "y", "z"])
@pytest.mark.parametrize("origin", [(0, 0, 0), (1, 2, 3)])
def test_assembly_rotation_around_a_point_matches_mesh(axis, origin) -> None:
    mesh = Box(length=4, width=2, height=0.1)
    asse = Assembly([mesh.clone()]).origin(origin)
    for obj in (mesh, asse):
        rotate = getattr(obj, f"rotate_{axis}")
        rotate(40, around=(5, 1, -2))
        rotate(np.pi / 6, rad=True, around=(0, 3, 1))
    np.testing.assert_allclose(asse.bounds(), mesh.bounds(), atol=1e-5)


@pytest.mark.parametrize("kind", [list, np.array, vedo.Points])
def test_align_with_landmarks_least_squares(kind) -> None:
    source = [[0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 1]]
    target = [[1, 2, 3], [3, 2, 3], [1.5, 3, 3], [1, 2, 4]]
    pts = vedo.Points(source)
    pts.align_with_landmarks(kind(source), kind(target), least_squares=True)
    assert np.allclose(pts.coordinates, target, atol=1e-6)


def test_align_to_invert_moves_source_onto_smaller_target() -> None:
    source = Ellipsoid(axis1=(1, 0, 0), axis2=(0, 2, 0), axis3=(0, 0, 3))
    # the target is only a part of the source
    target = source.clone().cut_with_plane(origin=(0, 0, -1), normal=(0, 0, 1))
    moved = source.clone().rotate_z(8).shift(0.2, 0.1, 0.05)

    moved.align_to(target, rigid=True, invert=True)

    assert np.allclose(moved.coordinates, source.coordinates, atol=0.01)


def test_linear_transform_product_keeps_the_factors() -> None:
    A = vedo.LinearTransform().translate([1, 0, 0])
    B = vedo.LinearTransform().scale(2)
    MA, MB = A.matrix, B.matrix
    assert np.allclose((A * B).matrix, MA @ MB)
    assert np.allclose((A * MB).matrix, MA @ MB)
    assert np.allclose((B * A).matrix, MB @ MA)
    assert np.allclose(A.matrix, MA)
    assert np.allclose(B.matrix, MB)


def test_reorient_applies_rotation_when_axes_are_equal() -> None:
    lt = LinearTransform().reorient([0, 0, 1], [0, 0, 1], rotation=90)
    assert np.allclose(lt.transform_point([1, 0, 0]), [0, 1, 0])

    lt = LinearTransform().reorient(
        [0, 0, 1], [0, 0, 2], around=[1, 0, 0], rotation=np.pi / 2, rad=True
    )
    assert np.allclose(lt.transform_point([2, 0, 0]), [1, 1, 0])

    assert LinearTransform().reorient([0, 0, 1], [0, 0, 1]).is_identity()
