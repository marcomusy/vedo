from __future__ import annotations

import numpy as np
import pytest

import vedo
import vedo.shapes.text_utils as text_utils
from vedo.shapes import (
    Arc,
    Arrow,
    Box,
    Cone,
    Cube,
    Cylinder,
    ConvexHull,
    CSpline,
    DashedLine,
    KSpline,
    Line,
    RoundedLine,
    Sphere,
    Spline,
    Text3D,
    Torus,
    Tube,
)
from vedo.pointcloud.fits import pca_ellipsoid


def test_arc_construction() -> None:
    arc = Arc(center=None, point1=(1, 1, 1), point2=None, normal=(0, 0, 1), angle=np.pi)
    assert isinstance(arc, Arc)


@pytest.mark.parametrize(
    "kwargs",
    [
        dict(center=(0, 0, 0), point1=(1, 0, 0), point2=(0, 1, 0)),
        dict(point1=(1, 0, 0), normal=(0, 0, 1), angle=90),
    ],
)
def test_arc_is_open_and_honors_color_and_alpha(kwargs) -> None:
    arc = Arc(**kwargs, res=100, c="red", alpha=0.3)
    assert not arc.is_closed
    assert np.allclose(arc.color(), vedo.colors.get_color("red"))
    assert np.isclose(arc.alpha(), 0.3)
    # a quarter circle of radius 1 from (1, 0, 0) to (0, 1, 0)
    assert np.isclose(arc.length(), np.pi / 2, rtol=1e-4)
    assert np.allclose(arc.eval(0.5), [np.sqrt(0.5), np.sqrt(0.5), 0], atol=1e-4)
    assert np.allclose(arc.eval(1), [0, 1, 0], atol=1e-4)


def test_sphere() -> None:
    sp = Sphere(r=2, res=12)
    assert sp.npoints > 0
    assert sp.ncells > 0
    assert np.allclose(sp.center_of_mass(), [0, 0, 0], atol=0.01)
    b = sp.bounds()
    assert np.allclose(b[0], -2, atol=0.05)
    assert np.allclose(b[1],  2, atol=0.05)


def test_box() -> None:
    b = Box(length=2, width=3, height=4)
    assert b.npoints > 0
    assert np.allclose(b.xbounds(), [-1, 1], atol=0.01)
    assert np.allclose(b.ybounds(), [-1.5, 1.5], atol=0.01)
    assert np.allclose(b.zbounds(), [-2, 2], atol=0.01)


def test_cube() -> None:
    c = Cube(side=3)
    assert c.npoints > 0
    assert np.allclose(c.diagonal_size(), 3 * np.sqrt(3), atol=0.1)


def test_convex_hull_skinny_points_matches_qhull() -> None:
    scipy_spatial = pytest.importorskip("scipy.spatial")
    points = np.array(
        [
            [99.74, 1.0001, 33.0479],
            [-12.6916, 1.0002, 3.44958],
            [-101.56, 1.0003, 26.5365],
            [4.35763, 1.2002, 1.29742],
            [97.9272, 1.40039, 31.4817],
        ]
    )
    points[:, 1] *= 10

    hull = ConvexHull(points)
    output_to_input = [
        int(np.argmin(np.linalg.norm(points - vertex, axis=1)))
        for vertex in hull.vertices
    ]
    output_faces = sorted(
        tuple(sorted(output_to_input[i] for i in face)) for face in hull.cells
    )
    expected_faces = sorted(
        tuple(sorted(int(i) for i in face))
        for face in scipy_spatial.ConvexHull(points).simplices
    )

    assert output_faces == expected_faces

    hull.compute_normals()
    center = hull.vertices.mean(axis=0)
    assert all(
        np.dot(normal, cell_center - center) > 0
        for normal, cell_center in zip(
            hull.celldata["Normals"], hull.cell_centers().points
        )
    )


def test_cylinder() -> None:
    cyl = Cylinder(pos=(0, 0, 0), r=1, height=4, res=16)
    assert cyl.npoints > 0
    zb = cyl.zbounds()
    assert np.allclose(zb, [-2, 2], atol=0.05)
    assert np.allclose(cyl.center_of_mass(), [0, 0, 0], atol=0.05)


def test_cone() -> None:
    cn = Cone(pos=(0, 0, 0), r=1, height=3, res=16)
    assert cn.npoints > 0
    zb = cn.zbounds()
    assert zb[0] < 0 < zb[1]


def test_torus() -> None:
    t = Torus(r1=3, r2=0.5, res=16)
    assert t.npoints > 0
    assert np.allclose(t.center_of_mass(), [0, 0, 0], atol=0.1)
    xb = t.xbounds()
    assert xb[0] < -3
    assert xb[1] > 3


@pytest.mark.parametrize("quads", [False, True])
@pytest.mark.parametrize("res", [16, (5, 7)])
def test_torus_is_closed_and_oriented(res, quads) -> None:
    t = Torus(r1=2, r2=0.5, res=res, quads=quads)
    # each edge is run through once in each direction by its two faces
    edges = [(f[i - 1], f[i]) for f in t.cells for i in range(len(f))]
    assert len(edges) == len(set(edges))
    assert set(edges) == {(j, i) for i, j in edges}
    assert t.npoints - len(edges) // 2 + t.ncells == 0
    assert len(np.unique(t.coordinates.round(5), axis=0)) == t.npoints

    # faces point away from the circle in the middle of the tube
    v = t.coordinates[np.array(t.cells)]
    centers = v.mean(axis=1)
    circle = centers * [1, 1, 0]
    circle *= 2 / np.linalg.norm(circle, axis=1, keepdims=True)
    normals = np.cross(v[:, 1] - v[:, 0], v[:, 2] - v[:, 0])
    assert ((centers - circle) * normals).sum(axis=1).min() > 0


def test_torus_has_smooth_shading() -> None:
    t = Torus(r1=2, r2=0.5)
    from_axis = t.coordinates * [1, 1, 0]
    circle = 2 * from_axis / np.linalg.norm(from_axis, axis=1, keepdims=True)
    np.testing.assert_allclose(t.pointdata["Normals"], (t.coordinates - circle) / 0.5, atol=0.01)


def test_ellipsoid_asphericity_error_fix() -> None:
    rng = np.random.default_rng(42)
    pts = rng.standard_normal((200, 3)) * [1, 2, 3]
    ell = pca_ellipsoid(pts)
    assert ell is not None
    err = ell.asphericity_error()
    assert isinstance(err, float)
    assert err >= 0
    # va_error, vb_error, vc_error should all be positive and independent
    assert ell.va_error > 0
    assert ell.vb_error > 0
    assert ell.vc_error > 0
    assert not np.isclose(ell.vb_error, ell.vc_error), (
        "vb_error == vc_error — the ec=b bug may have regressed"
    )


def test_line() -> None:
    ln = Line([0, 0, 0], [1, 2, 3])
    assert ln.npoints == 2
    assert np.allclose(ln.vertices[0], [0, 0, 0])
    assert np.allclose(ln.vertices[-1], [1, 2, 3])


@pytest.mark.parametrize("res", [1, 3])
def test_sweep_closed_line(res) -> None:
    square = [(0, 0, 0), (1, 0, 0), (1, 1, 0), (0, 1, 0)]
    surf = Line(square, closed=True).sweep((0, 0, 1), res=res)
    assert surf.ncells == 4 * res
    assert np.isclose(surf.area(), 4)
    # only the top and bottom outlines are open
    assert np.allclose(surf.boundaries().coordinates[:, 2] % 1, 0)
    assert np.isclose(Line(square).sweep((0, 0, 1), res=res).area(), 3)


def test_line_from_existing_line_object() -> None:
    pts = [[0, 0, 0], [1, 0, 0], [1, 1, 0]]
    source = Line(pts)
    ln = Line(source)
    assert ln.npoints == source.npoints
    assert np.allclose(ln.vertices, source.vertices)


def test_line_index_does_not_depend_on_other_searches() -> None:
    line = vedo.Line([[0, 0, 0], [1, 0, 0], [1, 1, 0], [1, 1, 1]])
    point = [1, 0.25, 0]
    assert line.find_index_at_position(point) == pytest.approx(1.25)
    # the line is a single cell
    assert line.closest_point(point, return_cell_id=True) == 0
    assert line.find_cells_along_line([0, 0, 0], [1, 0, 0]).tolist() == [0]
    assert line.find_index_at_position(point) == pytest.approx(1.25)
    assert line.find_cells_in_bounds([-1, 2], [-1, 2], [-1, 2]).tolist() == [0]
    assert line.find_index_at_position(point) == pytest.approx(1.25)


def test_line_eval2d_decreasing_x() -> None:
    line = Line([(2, 0, 0), (0, 2, 0)])
    assert np.allclose(line.eval2d(1), [1, 1])
    assert np.allclose(line.eval2d(2), [2, 0])
    assert np.allclose(line.eval2d(0), [0, 2])
    assert np.allclose(line.eval2d(3), [3, 0])
    assert np.allclose(line.eval2d(-1), [-1, 0])

    polyline = Line([(3, 0, 0), (1, 2, 0), (0, 2, 0)])
    assert np.allclose(polyline.eval2d(2), [2, 1])
    assert np.allclose(polyline.eval2d(0.5), [0.5, 2])

    increasing = Line([(0, 0, 0), (2, 2, 0)])
    assert np.allclose(increasing.eval2d(1), [1, 1])

    vertical = Line([(1, 5, 0), (1, 7, 0), (0, 0, 0)])
    assert np.allclose(vertical.eval2d(1), [1, 5])


@pytest.mark.parametrize("axis", ["x", "y", "z"])
def test_line_curvature_in_any_plane(axis) -> None:
    t = np.linspace(0, 5, 200)
    u, v, w = 2 * np.cos(t), 2 * np.sin(t), np.zeros_like(t)
    points = {"x": [w, u, v], "y": [u, w, v], "z": [u, v, w]}[axis]
    curvature = Line(np.transpose(points)).curvature()
    np.testing.assert_allclose(np.abs(curvature[2:-2]), 0.5, rtol=1e-3)


def test_tube() -> None:
    pts = [[0, 0, 0], [1, 0, 0], [1, 1, 0], [1, 1, 1]]
    tb = Tube(pts, r=0.1)
    assert tb.npoints > 0
    assert tb.ncells > 0


@pytest.mark.parametrize("points", [
    [(0, 0, 0), (10, 10, 0), (10, 10, 0), (20, 0, 0)],
    [(0, 0, 0), (0, 0, 0), (0, 0, 0), (10, 10, 0), (20, 0, 0)],
    [(0, 0, 0), (10, 10, 0), (10, 10, 0), (10, 10, 0), (20, 0, 0)],
    [(0, 0, 0), (10, 10, 0), (20, 0, 0), (20, 0, 0), (20, 0, 0)],
    np.array([(0, 0, 0), (10, 10, 0), (10, 10, 0), (20, 0, 0)]) + 1e6,
])
@pytest.mark.parametrize("as_line", [False, True])
def test_tube_keeps_colors_of_repeated_points(points, as_line):
    original = np.array(points, dtype=float)
    source = Line(points) if as_line else original
    colors = list(range(len(points)))
    radii = np.linspace(0.1, 0.2, len(points))
    if as_line:
        source.pointdata["SourceId"] = np.arange(len(points))

    tube = Tube(source, c=colors, r=radii)
    tube_colors = tube.pointdata["TubeColors"]
    for index, radius in enumerate(radii):
        mask = np.isclose(tube.pointdata["TubeRadius"], radius)
        expected = np.array(vedo.get_color(colors[index])) * 255
        assert mask.any()
        assert np.all(tube_colors[mask] == expected.astype(np.uint8))
        if as_line:
            assert np.all(tube.pointdata["SourceId"][mask] == index)

    if as_line:
        np.testing.assert_array_equal(source.coordinates, original)
        assert source.pointdata.keys() == ["SourceId"]
    else:
        np.testing.assert_array_equal(source, points)
    np.testing.assert_array_equal(tube.base, original[0])
    np.testing.assert_array_equal(tube.top, original[-1])


def test_tube_repeated_points_preserves_shared_line_vertices():
    points = [[0, 0, 0], [1, 0, 0], [1, 0, 0], [2, 0, 0], [1, 1, 0]]
    mesh = vedo.Mesh([points, [], [4, 0, 1, 2, 3, 2, 2, 4]])
    mesh.celldata["LineId"] = [0, 1]
    tube = Tube(mesh, c=list(range(len(points))), r=0.1)
    assert len(np.unique(tube.pointdata["TubeColors"], axis=0)) == len(points)
    np.testing.assert_array_equal(np.unique(tube.celldata["LineId"]), [0, 1])
    np.testing.assert_array_equal(mesh.coordinates, points)


def test_tube_repeated_points_at_large_coordinates():
    points = np.array([(0, 0, 0), (10, 10, 0), (10, 10, 0), (10, 10, 0), (20, 0, 0)]) + 1e15
    tube = Tube(points, c=list(range(len(points))), r=1)
    assert len(np.unique(tube.pointdata["TubeColors"], axis=0)) == len(points)


def test_tube_all_coincident_points():
    assert Tube([(0, 0, 0)] * 3, c=["r", "g", "b"]).npoints == 0


def test_dashed_line_between_two_points() -> None:
    dl = DashedLine((0, 0, 0), (1, 0, 0), spacing=1)
    x = dl.coordinates[:, 0].reshape(-1, 2)
    # half a dash at both ends
    expected = [[0, 0.05], [0.15, 0.25], [0.35, 0.45], [0.55, 0.65], [0.75, 0.85], [0.95, 1]]
    assert np.allclose(x, expected)


@pytest.mark.parametrize("n", [5, 50, 200, 1000, 5000])
def test_dashed_line_does_not_depend_on_the_resolution(n) -> None:
    # was empty when all segments are shorter than a dash
    t = np.linspace(0, np.pi, n)
    pts = np.c_[np.cos(t), np.sin(t)]
    length = np.linalg.norm(np.diff(pts, axis=0), axis=1).sum()
    dl = DashedLine(pts)
    dashes = np.linalg.norm(np.diff(dl.coordinates[np.array(dl.lines)], axis=1), axis=2)
    assert np.isclose(dashes.sum(), length / 2, rtol=0.02)
    assert np.allclose(dl.coordinates[0], [1, 0, 0])
    if n > 5:
        assert np.allclose(np.linalg.norm(dl.coordinates, axis=1), 1, atol=1e-3)


def test_spline() -> None:
    pts = [[0, 0, 0], [1, 1, 0], [2, 0, 0], [3, 1, 0]]
    sp = Spline(pts, res=20)
    assert sp.npoints >= 20


def test_spline_easing_in_cubic() -> None:
    # on a straight line the output x/2 is the eased parameter itself
    t = np.linspace(0.0, 1.0, 11)
    pts = [[0, 0, 0], [1, 0, 0], [2, 0, 0]]
    x = Spline(pts, res=11, easing="InCubic").coordinates[:, 0] / 2
    assert np.allclose(x, t**3)
    x2 = Spline(pts, res=11, easing="InQuad").coordinates[:, 0] / 2
    assert np.allclose(x2, t**2)


@pytest.mark.parametrize("spline_class", [Spline, KSpline, CSpline])
def test_closed_splines_duplicate_the_first_point(spline_class) -> None:
    pts = [[0, 0, 0], [1, 0, 0], [1, 1, 0], [0, 1, 0]]
    spline = spline_class(pts, closed=True)
    lines = spline.dataset.GetLines()
    lines.InitTraversal()
    ids = vedo.vtkclasses.new("IdList")
    assert lines.GetNextCell(ids)
    first = spline.dataset.GetPoint(ids.GetId(0))
    last = spline.dataset.GetPoint(ids.GetId(ids.GetNumberOfIds() - 1))
    assert np.allclose(first, last)


def test_arrow() -> None:
    ar = Arrow([0, 0, 0], [1, 0, 0])
    assert ar.npoints > 0
    xb = ar.xbounds()
    assert xb[0] >= -0.01
    assert xb[1] > 0.9


def test_text3d() -> None:
    tx = Text3D("Hello", pos=(1, 2, 3), s=0.5)
    assert tx.npoints > 0
    # anchor is at pos
    b = tx.bounds()
    assert b[0] >= 0.9  # xmin close to x=1
    assert tx.txt == "Hello"


def test_follow_camera_pivot_moves_with_the_object() -> None:
    tx = Text3D("Hello", pos=(1, 2, 3), justify="centered").follow_camera()
    tx.shift(10, 0, 0)
    assert np.allclose(tx.actor.GetOrigin(), [11, 2, 3])

    # an explicit origin, as set by flagpole(), follows the transformation too
    fp = Sphere().flagpole("North", point=(0, 0, 1)).scale(0.5, origin=False)
    assert np.allclose(fp.actor.GetOrigin(), [0, 0, 0.5])


def test_flagpole_scale_keeps_attachment_point() -> None:
    fp = Sphere().flagpole("North", rounded=True)
    tip = np.array([0, 0, 1])
    before = fp.vertices.copy()
    fp.scale(0.4).follow_camera()
    assert np.allclose(fp.actor.GetOrigin(), tip)
    assert np.allclose(fp.vertices, tip + 0.4 * (before - tip), atol=1e-7)


def test_text3d_missing_default_font_falls_back_to_local(monkeypatch) -> None:
    text_utils._load_font.cache_clear()

    def fail_download(*_args, **_kwargs):
        raise FileNotFoundError("offline")

    monkeypatch.setattr(vedo.settings, "default_font", "Meson")
    monkeypatch.setattr(vedo.file_io, "download", fail_download)

    try:
        tx = Text3D("Fallback")
    finally:
        text_utils._load_font.cache_clear()

    assert tx.npoints > 0


def test_text3d_justify() -> None:
    tx = Text3D("Hi", pos=(0, 0, 0), s=1, justify="centered")
    com = tx.center_of_mass()
    assert np.allclose(com[:2], [0, 0], atol=0.5)


def test_shape_color_and_alpha() -> None:
    sp = Sphere()
    sp.color("red")
    c = sp.color()
    assert c[0] > 0.8  # strong red component
    sp.alpha(0.3)
    assert np.isclose(sp.alpha(), 0.3)


def test_shape_pos_and_shift() -> None:
    sp = Sphere()
    sp.pos(5, 6, 7)
    assert np.allclose(sp.pos(), [5, 6, 7], atol=0.01)
    sp.shift(1, 0, 0)
    assert np.allclose(sp.pos(), [6, 6, 7], atol=0.01)
    sp.shift([0, 1, 0])
    assert np.allclose(sp.pos(), [6, 7, 7], atol=0.01)


@pytest.mark.parametrize("flip", [lambda ln: ln.reverse(), lambda ln: ln.mirror("x")])
def test_line_reverse_keeps_point_data_on_its_points(flip) -> None:
    ln = Line([[1, 0, 0], [2, 0, 0], [4, 0, 0]])
    ln.pointdata["x"] = [1.0, 2.0, 4.0]
    flip(ln)
    assert np.allclose(np.abs(ln.coordinates[:, 0]), [4, 2, 1])
    assert np.allclose(ln.pointdata["x"], [4, 2, 1])


def test_rounded_line_keeps_input_points() -> None:
    pts = np.array([[0.0, 0, 1], [1, 0, 2], [1, 1, 3]])
    original = pts.copy()
    line = RoundedLine(pts, 0.1)
    assert np.array_equal(pts, original)
    assert np.allclose(line.bounds()[4:], 0)
