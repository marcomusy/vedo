from __future__ import annotations

import numpy as np
import pytest
import vtk

from vedo import (
    Assembly, Box, Circle, Cone, Cube, Disc, Grid, Mesh, Plane, Points, Pyramid, Sphere, Star, Text3D, Volume,
    merge, transformations, vtk_version,
)


def test_intersect_with_tilted_planes() -> None:
    # Issue #696: cutting up these two planes ended Python or ran forever.
    faces = [[0, 1, 2], [1, 2, 3]]
    plane1 = Mesh([[
        [11076.22, 12622.3, 1646.08], [11052.6, 12625.15, 1664.37],
        [11057.87, 12614.88, 1623.54], [11034.25, 12617.73, 1641.82],
    ], faces])
    plane2 = Mesh([[
        [11065.05, 12630.82, 1659.35], [11057.58, 12636.54, 1630.86],
        [11052.89, 12603.49, 1657.05], [11045.42, 12609.21, 1628.56],
    ], faces])

    line = plane1.intersect_with(plane2)

    ends = [[11048.894, 12615.963, 1630.487], [11061.575, 12624.067, 1657.42]]
    np.testing.assert_allclose(line.bounds(), np.transpose(ends).ravel(), atol=0.01)


def _total_length(lines) -> float:
    segments = lines.coordinates[np.array(lines.lines, dtype=int).reshape(-1, 2)]
    return np.linalg.norm(segments[:, 1] - segments[:, 0], axis=1).sum()


def _assert_lines_lie_on_faces(lines, mesh, face_ids) -> None:
    assert len(face_ids) == lines.ncells
    faces = mesh.cells
    for (i, j), face_id in zip(lines.lines, face_ids):
        face = Mesh([mesh.coordinates[faces[face_id]], [list(range(len(faces[face_id])))]])
        for p in lines.coordinates[[i, j]]:
            assert np.linalg.norm(face.closest_point(p) - p) < 1e-5


def test_intersect_with_quad_meshes() -> None:
    cube, sphere = Cube(), Sphere(r=0.6)
    length = _total_length(cube.clone().triangulate().intersect_with(sphere))

    for a, b in [(cube, sphere), (sphere, cube)]:
        lines = a.intersect_with(b)
        assert _total_length(lines) == pytest.approx(length)
        _assert_lines_lie_on_faces(lines, a, lines.celldata["Input0CellID"])
        _assert_lines_lie_on_faces(lines, b, lines.celldata["Input1CellID"])
        assert lines.dataset.GetCellData().GetScalars() is None  # no colors by face


def test_intersect_with_coincident_quads() -> None:
    # On some systems VTK returns a few invalid face ids here.
    sphere = Sphere(res=16, quads=True)
    lines = sphere.intersect_with(sphere.clone().rotate_z(90))

    face_ids = lines.celldata["Input0CellID"]
    assert face_ids.min() >= -1
    assert face_ids.max() < sphere.ncells


def test_collide_with_skips_line_cells() -> None:
    # The filter reads three points of any cell as a triangle. It crashed if a line had only two.
    from vedo import Line

    sphere = Sphere(res=12)
    mixed = merge(sphere, Line([[1.2, -2, 0], [1.2, 2, 0], [1.2, 0, 2]]))
    other = sphere.clone().pos(0.7, 0, 0)

    assert mixed.ncells == sphere.ncells + 1
    assert mixed.collide_with(other).ncells == sphere.collide_with(other).ncells


def test_collide_with_quad_meshes() -> None:
    cube, sphere = Cube(), Sphere(r=0.6)
    n = cube.clone().triangulate().collide_with(sphere).ncells

    for a, b in [(cube, sphere), (sphere, cube)]:
        lines = a.collide_with(b)
        assert lines.ncells == n
        _assert_lines_lie_on_faces(lines, a, lines.metadata["ContactCells1"])
        _assert_lines_lie_on_faces(lines, b, lines.metadata["ContactCells2"])


@pytest.mark.parametrize("p0,p1,expected_y", [
    ([0, 0, 0], [0, 800, 0], [399.7766]),
    ([0, -800, 0], [0, 800, 0], [-399.7766, 399.7766]),
    ([0, 800, 0], [0, -800, 0], [399.7766, -399.7766]),
    ([800, 0, 0], [800, 800, 0], []),
    ([0, 0, 0], [0, 100, 0], []),
])
def test_intersect_with_line_sphere(p0, p1, expected_y) -> None:
    # Issue #1309: vtkOBBTree returns incorrect points with VTK 9.7.
    sphere = Sphere(r=400, res=48)
    points, cell_ids = sphere.intersect_with_line(p0, p1, return_ids=True)
    expected = np.zeros((len(expected_y), 3))
    expected[:, 1] = expected_y

    np.testing.assert_allclose(points, expected, atol=1e-3)
    assert cell_ids.shape == (len(expected_y),)
    assert np.all(cell_ids < sphere.ncells)
    for point, cell_id in zip(points, cell_ids):
        cell = sphere.dataset.GetCell(int(cell_id))
        closest = [0.0, 0.0, 0.0]
        sub_id, distance2 = vtk.reference(0), vtk.reference(0.0)
        cell.EvaluatePosition(
            point, closest, sub_id, [0.0, 0.0, 0.0], distance2,
            [0.0] * cell.GetNumberOfPoints(),
        )
        assert float(distance2) < 1e-6


def test_intersect_with_line_all_hits_open_surfaces() -> None:
    # Issue #875: all ten disks face the same way.
    disks = [Circle().z(i / 3).rotate_x(i).triangulate() for i in range(10)]
    mesh = merge(disks)
    a, b = (0.22, -0.18, 3.1), (-0.11, 0.6, -0.02)
    expected = np.vstack([disk.intersect_with_line(a, b) for disk in reversed(disks)])

    points, ids = mesh.intersect_with_line(a, b, all_hits=True, return_ids=True)
    assert points.shape == (10, 3)
    np.testing.assert_allclose(points, expected, atol=1e-6)
    np.testing.assert_array_equal(ids // disks[0].ncells, np.arange(9, -1, -1))
    # Switching modes must keep the two locator caches independent.
    assert len(mesh.intersect_with_line(a, b)) == 1
    reverse_points, reverse_ids = mesh.intersect_with_line(b, a, all_hits=True, return_ids=True)
    np.testing.assert_allclose(reverse_points, points[::-1])
    np.testing.assert_array_equal(reverse_ids, ids[::-1])


@pytest.mark.parametrize("xy", [(0.5, 0.5), (0, 0)])
def test_intersect_with_line_all_hits_shared_edge_or_vertex(xy) -> None:
    vertices = [[x, y, z] for z in (0, 2e-4) for x, y in ((0, 0), (1, 0), (1, 1), (0, 1))]
    mesh = Mesh([vertices, [[0, 1, 2], [0, 2, 3], [4, 5, 6], [4, 6, 7]]])
    points, ids = mesh.intersect_with_line(
        [*xy, -1], [*xy, 1], tol=1e-3, all_hits=True, return_ids=True,
    )
    np.testing.assert_allclose(points, [[*xy, 0], [*xy, 2e-4]], atol=1e-9)
    np.testing.assert_array_equal(ids // 2, [0, 1])


def test_intersect_with_line_preserves_close_crossings() -> None:
    mesh = Box(length=2, width=2, height=2e-4).triangulate()

    points = mesh.intersect_with_line([0.2, 0.3, -1], [0.2, 0.3, 1], tol=1e-3)

    np.testing.assert_allclose(
        points, [[0.2, 0.3, -1e-4], [0.2, 0.3, 1e-4]], atol=1e-8,
    )


def test_intersect_with_line_triangle_strips() -> None:
    cube = Cube(side=2).triangulate()
    stripper = vtk.vtkStripper()
    stripper.SetInputData(cube.dataset)
    stripper.Update()
    mesh = Mesh(stripper.GetOutput())

    points = mesh.intersect_with_line([0.2, 0.3, -2], [0.2, 0.3, 2])

    np.testing.assert_allclose(points, [[0.2, 0.3, -1], [0.2, 0.3, 1]], atol=1e-7)


@pytest.mark.parametrize("direction", [
    [-203.005549, 69.000135, 770.731943],
    [-128.134886, 284.730479, -736.552785],
])
def test_intersect_with_line_near_shared_edge(direction) -> None:
    sphere = Sphere(r=400, res=48)

    points, cell_ids = sphere.intersect_with_line([0, 0, 0], direction, return_ids=True)

    assert points.shape == (1, 3)
    assert cell_ids.shape == (1,)
    assert np.linalg.norm(points[0]) == pytest.approx(400, abs=0.5)


@pytest.mark.parametrize("height, expected_z", [(0, 0), (-1, -0.0001)])
def test_intersect_with_line_prefers_hit_over_near_miss(height, expected_z) -> None:
    vertices = [[0, 0, 0], [1, 0, 0], [0, 1, 0], [1, 1, height]]
    mesh = Mesh([vertices, [[0, 1, 2], [1, 3, 2]]])
    # Just past the shared edge x + y = 1, only the second triangle is hit.
    a, b = [0.5001, 0.5, 1], [0.5001, 0.5, -1]
    for p0, p1 in [(a, b), (b, a)]:
        points, ids = mesh.intersect_with_line(p0, p1, tol=1e-3, return_ids=True)
        np.testing.assert_allclose(points, [[0.5001, 0.5, expected_z]])
        np.testing.assert_array_equal(ids, [1])


@pytest.mark.skipif(
    not ((9, 7, 0) <= vtk_version <= (9, 7, 1)),
    reason="Exercises the StaticCellLocator duplicate filter",
)
def test_intersect_with_line_opposite_normals_keep_next_hit() -> None:
    # The lower pair shares an edge, the upper pair uses separate vertices.
    vertices = [
        [0, 0, 0], [1, 0, 0], [0, 1, 0], [1, 1, 0],
        [0, 0, 0.75], [1, 0, 0.75], [0, 1, 0.75],
        [1, 0, 0.75], [0, 1, 0.75], [1, 1, 0.75],
    ]
    mesh = Mesh([vertices, [[0, 1, 2], [1, 2, 3], [4, 5, 6], [7, 8, 9]]])
    a, b = [0.5001, 0.5, -1], [0.5001, 0.5, 1]
    points, ids = mesh.intersect_with_line(a, b, tol=1e-3, return_ids=True)
    np.testing.assert_array_equal(ids, [1, 3])
    np.testing.assert_allclose(points[:, 2], [0, 0.75])


@pytest.mark.skipif(
    not ((9, 7, 0) <= vtk_version <= (9, 7, 1)),
    reason="Exercises the StaticCellLocator duplicate filter",
)
def test_intersect_with_line_replacement_on_shared_edge() -> None:
    # After replacing the first near miss, the next two faces meet at one hit.
    vertices = [
        [0.5, -0.5, 0], [1.5, -0.5, 0], [0.5, 0.5, 0], [1.5, 0.5, 1], [0.5, 1.5, 0],
        [0, 0, 0.75], [1, 0, 0.75], [0, 1, 0.75],
        [1, 0, 0.75], [0, 1, 0.75], [1, 1, 0.75],
    ]
    mesh = Mesh([vertices, [[0, 2, 1], [1, 2, 3], [2, 3, 4], [5, 6, 7], [8, 9, 10]]])
    offset = 1 / 4096
    a, b = [0.5 + offset, 0.5, -1], [0.5 + offset, 0.5, 1]
    points, ids = mesh.intersect_with_line(a, b, tol=1e-3, return_ids=True)
    np.testing.assert_allclose(points[:, 2], [offset, 0.75])
    assert ids[0] in (1, 2)
    assert ids[1] == 4


@pytest.mark.skipif(
    not ((9, 7, 0) <= vtk_version <= (9, 7, 1)),
    reason="Exercises near-miss tolerance in the VTK 9.7.0–9.7.1 StaticCellLocator workaround",
)
def test_intersect_with_line_tolerance_changes() -> None:
    mesh = Mesh([[[0, 0, 0], [1, 0, 0], [0, 1, 0]], [[0, 1, 2]]])
    # The line just misses the triangle's hypotenuse. StaticCellLocator admits
    # this near miss with a larger tolerance; OBBTree does not.
    p0, p1 = [0.8, 0.2001, -1], [0.8, 0.2001, 1]

    assert mesh.intersect_with_line(p0, p1, tol=1e-8).shape == (0, 3)
    np.testing.assert_allclose(
        mesh.intersect_with_line(p0, p1, tol=1e-3), [[0.8, 0.2001, 0]], atol=1e-7,
    )
    assert mesh.intersect_with_line(p0, p1, tol=1e-8).shape == (0, 3)


def test_intersect_with_line_of_empty_mesh() -> None:
    nothing_left = Sphere().cut_with_plane(origin=(0, 0, 5), normal=(0, 0, 1))
    assert nothing_left.ncells == 0
    assert nothing_left.intersect_with_line([0, 0, -2], [0, 0, 2]).shape == (0, 3)

    points, ids = nothing_left.intersect_with_line([0, 0, -2], [0, 0, 2], return_ids=True)
    assert points.shape == (0, 3)
    assert ids.shape == (0,)


def test_intersect_with_line_points_input_and_mesh_update() -> None:
    sphere = Sphere(r=400, res=48)
    segment = Points([[0, 0, 0], [0, 800, 0]])
    np.testing.assert_allclose(
        sphere.intersect_with_line(segment), [[0, 399.7766, 0]], atol=1e-3,
    )

    sphere.vertices = sphere.vertices + [0, 100, 0]

    np.testing.assert_allclose(
        sphere.intersect_with_line(segment), [[0, 499.7766, 0]], atol=1e-3,
    )


@pytest.mark.parametrize("delete", ["delete_cells", "delete_cells_by_point_index"])
def test_intersect_with_line_after_deleting_cells(delete) -> None:
    mesh = Grid(res=(100, 1)).triangulate()  # x from -0.5 to 0.5
    left = [-0.403, 0.1, -1], [-0.403, 0.1, 1]
    center = [0.003, 0.1, -1], [0.003, 0.1, 1]
    assert len(mesh.intersect_with_line(*left)) == 1

    where = mesh.cell_centers() if delete == "delete_cells" else mesh
    getattr(mesh, delete)(np.flatnonzero(where.coordinates[:, 0] < -0.25))

    assert len(mesh.intersect_with_line(*left)) == 0
    assert len(mesh.intersect_with_line(*center)) == 1


def test_searches_after_triangulate() -> None:
    p0, p1 = [0.1, 0.2, -5], [0.1, 0.2, 5]
    fresh = Cube().triangulate()
    mesh = Cube()
    mesh.closest_point(p1, return_cell_id=True)
    mesh.intersect_with_line(p0, p1, return_ids=True)
    mesh.triangulate()

    assert mesh.closest_point(p1, return_cell_id=True) == fresh.closest_point(p1, return_cell_id=True)
    ids = mesh.intersect_with_line(p0, p1, return_ids=True)[1]
    assert list(ids) == list(fresh.intersect_with_line(p0, p1, return_ids=True)[1])


def test_lazy_vertex_normals_match_explicit_compute() -> None:
    sphere = Sphere(res=6).triangulate()
    vertices = np.asarray(sphere.vertices).copy()
    faces = np.asarray(sphere.cells).copy()

    lazy = Mesh([vertices, faces])
    explicit = Mesh([vertices, faces]).compute_normals()

    assert lazy.dataset.GetPointData().GetNormals() is None
    np.testing.assert_allclose(lazy.vertex_normals, explicit.vertex_normals)


def test_collide_with_a_mesh_that_is_not_touched() -> None:
    lines = Sphere().collide_with(Sphere().pos(5, 0, 0))

    assert lines.npoints == lines.ncells == 0
    assert len(lines.metadata["ContactCells1"]) == 0
    assert "ContactCells1" in str(lines)
    lines.metadata.clear()
    assert lines.metadata.keys() == []


def test_lazy_vertex_normals_for_point_mesh() -> None:
    angles = np.linspace(0, 2 * np.pi, 30, endpoint=False)
    points = np.column_stack((np.cos(angles), np.sin(angles), angles))

    mesh = Mesh([points])

    assert mesh.vertex_normals.shape == points.shape
    assert np.isfinite(mesh.vertex_normals).all()


def test_join_segments_uses_every_segment() -> None:
    # an open line, its first segment is in the middle
    half = Sphere(res=30).cut_with_plane(origin=(0, 0, 0.1), normal=(0, 0, 1))
    cut = half.intersect_with_plane(origin=(0.01, 0, 0), normal=(1, 0, 0))
    p = cut.coordinates[np.array(cut.lines)]
    lines = cut.join_segments(closed=False)
    assert len(lines) == 1
    assert lines[0].npoints == cut.clone().clean().npoints
    assert lines[0].length() == pytest.approx(np.linalg.norm(p[:, 1] - p[:, 0], axis=1).sum())

    # two squares that meet in a corner
    pts = [(0, 0), (1, 0), (1, 1), (0, 1), (2, 1), (2, 2), (1, 2)]
    squares = Mesh([pts, [(0, 1, 2, 3), (2, 4, 5, 6)]])
    lines = squares.boundaries().join_segments()
    assert [line.length() for line in lines] == pytest.approx([4, 4])


@pytest.mark.parametrize("position", [(0, 0, 0), (10, 20, 30)])
@pytest.mark.parametrize("direction,index", [
    ("left", 0), ("right", 1), ("back", 2),
    ("front", 3), ("bottom", 4), ("top", 5),
])
def test_crop_boundary_vertices(direction, index, position) -> None:
    cube = Cube(side=2).pos(position)
    cube.pointdata["x"] = cube.vertices[:, 0]
    cube.celldata["face_id"] = np.arange(cube.ncells)
    expected_bounds = cube.bounds().copy()
    expected_bounds[index] = position[index // 2]

    assert cube.crop(**{direction: 0.5}) is cube

    assert cube.npoints > 0
    assert cube.ncells > 0
    np.testing.assert_allclose(cube.bounds(), expected_bounds, atol=1e-6)
    np.testing.assert_allclose(cube.pointdata["x"], cube.vertices[:, 0], atol=1e-6)
    assert len(cube.celldata["face_id"]) == cube.ncells
    assert cube.triangulate().area() == pytest.approx(12)


def test_crop_explicit_bounds_on_translated_mesh() -> None:
    cube = Cube(side=2).pos(10, 20, 30)
    bounds = [10, 10.75, 19.25, 20.5, 29, 31]

    cube.crop(bounds=bounds)

    assert cube.ncells > 0
    np.testing.assert_allclose(cube.bounds(), bounds, atol=1e-6)
    assert cube.triangulate().area() == pytest.approx(2 * 0.75 * 1.25)


@pytest.mark.parametrize("bounds,area", [
    ([-1, 1, -1, 1, -1, 1], 24),  # the cube's own bounds
    ([-1, 2, -2, 2, -2, 2], 24),  # one face on a box plane
    ([0, 2, 0, 2, 0, 2], 3),  # three unit squares around one corner
])
def test_cut_with_box_keeps_faces_on_the_box(bounds, area) -> None:
    cube = Cube(side=2).cut_with_box(bounds)

    assert cube.triangulate().area() == pytest.approx(area)


def test_cut_with_box_has_sharp_corners() -> None:
    grid = Grid(s=(4, 4), res=(10, 10)).cut_with_box([-1, 1, -1, 1, -1, 1])

    assert grid.triangulate().area() == pytest.approx(4)


def test_surface_and_volume_regressions() -> None:
    cone = Cone(res=48)
    sphere = Sphere(res=24)

    cone.pointdata["parr"] = cone.vertices[:, 0]
    cone.celldata["carr"] = cone.cell_centers().coordinates[:, 2]

    sphere.pointdata["parr"] = sphere.vertices[:, 0]
    sphere.celldata["carr"] = sphere.cell_centers().coordinates[:, 2]
    sphere.pointdata["pvectors"] = np.sin(sphere.vertices)

    sphere.compute_elevation()
    cone.compute_normals()
    sphere.compute_normals()

    clone = cone.clone()
    assert cone.npoints == clone.npoints
    assert cone.ncells == clone.ncells

    merged = merge(sphere, cone)
    assert merged.npoints == cone.npoints + sphere.npoints
    assert merged.ncells == cone.ncells + sphere.ncells

    assert isinstance(cone.dataset, vtk.vtkPolyData)
    assert isinstance(cone.mapper, vtk.vtkPolyDataMapper)

    cone.pickable(False)
    cone.pickable(True)
    assert cone.pickable()

    cone.pos(1, 2, 3)
    assert np.allclose([1, 2, 3], cone.pos())
    cone.pos(5, 6)
    assert np.allclose([5, 6, 0], cone.pos())

    cone.pos(5, 6, 7).shift(3, 0, 0)
    assert np.allclose([8, 6, 7], cone.pos(), atol=0.001)

    cone.pos(10, 11, 12)
    cone.x(1.1)
    assert np.allclose([1.1, 11, 12], cone.pos(), atol=0.001)
    cone.y(1.2)
    assert np.allclose([1.1, 1.2, 12], cone.pos(), atol=0.001)
    cone.z(1.3)
    assert np.allclose([1.1, 1.2, 1.3], cone.pos(), atol=0.001)

    reoriented = cone.pos(0, 0, 0).clone().rotate(90, axis=(0, 1, 0))
    assert np.max(reoriented.vertices[:, 2]) < 1.01

    reoriented = cone.pos(0, 0, 0).clone().reorient([0, 0, 1], (1, 1, 0))
    assert np.max(reoriented.vertices[:, 2]) < 1.01

    reoriented.scale(5)
    assert np.max(reoriented.vertices[:, 2]) > 4.98

    bounds_box = cone.box()
    assert bounds_box.npoints == 24
    assert bounds_box.clean().npoints == 8

    transformed = cone.clone().rotate_x(10).rotate_y(10).rotate_z(10)
    assert isinstance(transformed.transform.T, vtk.vtkTransform)
    assert transformed.transform.T.GetNumberOfConcatenatedTransforms()

    assert "parr" in cone.pointdata.keys()
    assert "carr" in cone.celldata.keys()

    point_array = sphere.pointdata["parr"]
    assert len(point_array)
    assert np.max(point_array) > 0.99

    cell_array = sphere.celldata["carr"]
    assert len(cell_array)
    assert np.max(cell_array) > 0.99

    assert isinstance(cone + sphere, Assembly)

    shifted = sphere.clone()
    shifted.vertices = sphere.vertices + [1, 2, 3]
    assert np.allclose(shifted.vertices, sphere.vertices + [1, 2, 3], atol=0.001)

    assert np.array(sphere.cells).shape == (2112, 3)

    textured = sphere.clone().texture(np.full((8, 8, 3), 180, dtype=np.uint8))
    assert isinstance(textured.actor.GetTexture(), vtk.vtkTexture)

    trimmed = sphere.clone().delete_cells_by_point_index(range(100))
    assert trimmed.npoints == sphere.npoints
    assert trimmed.ncells < sphere.ncells

    quantized = sphere.clone().quantize(0.1)
    assert quantized.npoints == 834

    scaled_sphere = sphere.clone().scale([1, 2, 3])
    assert np.allclose(scaled_sphere.xbounds(), [-1, 1], atol=0.01)
    assert np.allclose(scaled_sphere.ybounds(), [-2, 2], atol=0.01)
    assert np.allclose(scaled_sphere.zbounds(), [-3, 3], atol=0.01)

    assert 9.9 < Sphere().scale(10).pos(1, 3, 7).average_size() < 10.1
    assert 3.3 < sphere.diagonal_size() < 3.5
    assert np.allclose(sphere.center_of_mass(), [0, 0, 0], atol=0.001)
    assert 4.1 < sphere.volume() < 4.2
    assert 12.5 < sphere.area() < 12.6

    point = [12, 34, 52]
    assert np.allclose(
        sphere.closest_point(point),
        [0.19883616, 0.48003298, 0.85441941],
        atol=0.001,
    )

    in_bounds = sphere.find_cells_in_bounds(xbounds=(-0.5, 0.5))
    assert len(in_bounds) == 1404

    transformed_sphere = Sphere().apply_transform(cone.clone().pos(35, 67, 87).transform)
    assert np.allclose(transformed_sphere.center_of_mass(), (35, 67, 87), atol=0.001)

    normalized = sphere.clone().pos(10, 20, 30).scale([7, 8, 9]).normalize()
    assert np.allclose(normalized.center_of_mass(), (10, 20, 30), atol=0.001)
    assert 0.9 < normalized.average_size() < 1.1

    cropped = cone.clone().crop(left=0.5)
    assert np.min(cropped.vertices[:, 0]) > -0.001

    subdivided = sphere.clone().subdivide(4)
    assert subdivided.npoints == 270338

    decimated = sphere.clone().decimate(0.2)
    assert decimated.npoints == 213

    assert np.allclose(
        sphere.vertex_normals[12],
        [9.97668684e-01, 1.01513637e-04, 6.82437494e-02],
        atol=0.001,
    )
    assert Sphere().contains([0.1, 0.2, 0.3])

    assembly = cone + sphere
    assert len(assembly.unpack()) == 2
    assert assembly.unpack(0) == cone
    assert assembly.unpack(1) == sphere
    assert 4.1 < assembly.diagonal_size() < 4.2

    x, y, z = np.mgrid[:30, :30, :30]
    scalar_field = ((x - 15) ** 2 + (y - 15) ** 2 + (z - 15) ** 2) / 225
    volume = Volume(scalar_field)
    volume_array = volume.pointdata[0]

    assert volume_array.shape[0] == 27000
    assert np.max(volume_array) == 3
    assert np.min(volume_array) == 0

    iso = volume.isosurface(1.0)
    assert 2540 < iso.area() < 3000

    coords = [5, 2, 3]
    coords = transformations.cart2spher(*coords)
    coords = transformations.spher2cart(*coords)
    assert np.allclose(coords, [5, 2, 3], atol=0.001)
    coords = transformations.cart2cyl(*coords)
    coords = transformations.cyl2cart(*coords)
    assert np.allclose(coords, [5, 2, 3], atol=0.001)
    coords = transformations.cart2cyl(*coords)
    coords = transformations.cyl2spher(*coords)
    coords = transformations.spher2cart(*coords)
    assert np.allclose(coords, [5, 2, 3], atol=0.001)
    coords = transformations.cart2spher(*coords)
    coords = transformations.spher2cyl(*coords)
    coords = transformations.cyl2cart(*coords)
    assert np.allclose(coords, [5, 2, 3], atol=0.001)


def test_volume_and_area_of_non_triangular_faces() -> None:
    box = Box(length=2, width=3, height=4)
    assert box.volume() == pytest.approx(24)
    assert box.area() == pytest.approx(52)
    assert box.ncells == 6  # the input mesh is not triangulated

    # square pyramid: quad base of side sqrt(2), height 1
    pyramid = Pyramid(s=1, height=1)
    assert pyramid.volume() == pytest.approx(2 / 3)
    assert pyramid.area() == pytest.approx(2 + 2 * np.sqrt(3))

    assert merge(Grid(res=(2, 2)), Box().triangulate()).area() == pytest.approx(7)

    stripper = vtk.vtkStripper()
    stripper.SetInputData(Cube(side=2).triangulate().dataset)
    stripper.Update()
    strips = Mesh(stripper.GetOutput())
    assert strips.volume() == pytest.approx(8)
    assert strips.area() == pytest.approx(24)


def test_merge_accepts_raw_vtk_polydata() -> None:
    # Issue #1239: merge() accepts raw vtkPolyData inputs (no vedo `.dataset`
    # attribute) through its AppendPolyData fallback, but crashed with
    # AttributeError when such an input came first, because properties were
    # copied unconditionally from objs[0].
    from vedo import utils

    raw = utils.buildPolyData([[0, 0, 0], [1, 0, 0], [0, 1, 0]], [[0, 1, 2]])
    assert not hasattr(raw, "dataset")

    sphere = Sphere(r=0.5)

    merged = merge(raw, sphere)
    assert isinstance(merged, Mesh)
    assert merged.npoints == sphere.npoints + 3
    assert merged.ncells == sphere.ncells + 1

    merged = merge(raw)
    assert merged.npoints == 3
    assert merged.ncells == 1

    merged = merge(raw, flag=True)
    assert merged.npoints == 3
    assert np.asarray(merged.pointdata["OriginalMeshID"]).size == 3


def test_loop_subdivide_after_deleting_cells() -> None:
    # A point that no cell uses made the result empty (see issue #813).
    mesh = Grid(res=(10, 10)).triangulate().delete_cells([0, 1])

    mesh.subdivide(method=0)

    assert mesh.ncells == 4 * 198


@pytest.mark.parametrize("plane,index", [("x", 0), ("y", 1), ("z", 2)])
def test_project_on_plane_cartesian_intercept(plane, index) -> None:
    # `point` is the intercept of the cartesian plane: it used to be ignored,
    # and the mesh was always flattened at its own position.
    sphere = Sphere().pos(1, 2, 3)
    others = [i for i in range(3) if i != index]

    projected = sphere.clone().project_on_plane(plane, point=5.0)
    np.testing.assert_allclose(projected.coordinates[:, index], 5.0)
    np.testing.assert_allclose(
        projected.coordinates[:, others], sphere.coordinates[:, others]
    )

    projected = sphere.clone().project_on_plane(plane, point=0)
    np.testing.assert_allclose(projected.coordinates[:, index], 0.0)

    # without an intercept the mesh is flattened at its current position
    projected = sphere.clone().project_on_plane(plane)
    np.testing.assert_allclose(projected.coordinates[:, index], index + 1.0)


def test_geodesic_on_quad_mesh() -> None:
    grid = Grid(s=(2, 2), res=(2, 2))
    path = grid.geodesic(0, grid.npoints - 1)
    ids = path.pointdata["VertexIDs"]

    assert (ids[0], ids[-1]) == (0, grid.npoints - 1)
    np.testing.assert_allclose(path.coordinates, grid.coordinates[ids])


@pytest.mark.parametrize("method", [0, 1])
def test_boolean_does_not_mutate_input_normals(method: int) -> None:
    # Part of #1174: boolean() must not add normals to input meshes in place,
    # which causes VTK to switch meshes without prior point normals from flat
    # to smooth Phong shading.
    a = Pyramid(pos=(0, 0, 0)).triangulate()
    b = Pyramid(pos=(0.3, 0.3, 0.2)).triangulate()
    a_interp = a.properties.GetInterpolation()
    b_interp = b.properties.GetInterpolation()
    a_mtime = a.dataset.GetMTime()
    b_mtime = b.dataset.GetMTime()

    assert a.dataset.GetPointData().GetNormals() is None
    assert a.dataset.GetCellData().GetNormals() is None
    assert b.dataset.GetPointData().GetNormals() is None
    assert b.dataset.GetCellData().GetNormals() is None

    result = a.boolean("plus", b, method=method)

    assert result.npoints > 0
    assert result.ncells > 0
    assert a.dataset.GetPointData().GetNormals() is None
    assert a.dataset.GetCellData().GetNormals() is None
    assert b.dataset.GetPointData().GetNormals() is None
    assert b.dataset.GetCellData().GetNormals() is None
    assert a.properties.GetInterpolation() == a_interp
    assert b.properties.GetInterpolation() == b_interp
    assert a.dataset.GetMTime() == a_mtime
    assert b.dataset.GetMTime() == b_mtime


def _signed_volume(mesh: Mesh) -> float:
    # Positive if all faces point outwards, wrong if only some of them do.
    # Without the offset, faces at z=0 would not count.
    mesh = mesh.clone().triangulate()
    points = mesh.coordinates.astype(float) + 10
    p0, p1, p2 = points[np.array(mesh.cells)].transpose(1, 0, 2)
    return np.einsum("ij,ij->", p0, np.cross(p1, p2)) / 6


@pytest.mark.parametrize("shift", [1.5, -1.5])
@pytest.mark.parametrize("method", ["extrude", "extrude_linear"])
@pytest.mark.parametrize(
    "shape",
    [Plane(s=(1, 2)), Star(n=5), Disc(r1=0.5, r2=1), Text3D("ab"), Text3D("w", font="Quikhand")],
    ids=["plane", "star", "ring", "text", "shape touching itself"],
)
def test_extruded_faces_point_outwards(shape: Mesh, method: str, shift: float) -> None:
    solid = getattr(shape, method)(shift)
    expected = pytest.approx(shape.area() * 1.5, rel=1e-3)
    assert _signed_volume(solid) == expected
    assert solid.volume() == expected


def test_trimmed_extrusion_faces_point_outwards() -> None:
    surface = Plane(pos=(0, 0, 3), s=(5, 5))
    solid = Plane(s=(1, 2)).extrude_and_trim_with(surface, strategy="bound")
    assert _signed_volume(solid) == pytest.approx(6, rel=1e-3)


def test_text_with_depth_has_faces_pointing_outwards() -> None:
    flat, solid = Text3D("ab"), Text3D("ab", depth=0.5)
    height = np.ptp(solid.coordinates[:, 2])
    assert _signed_volume(solid) == pytest.approx(flat.area() * height, rel=1e-3)
