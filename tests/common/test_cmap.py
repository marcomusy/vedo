import matplotlib
import numpy as np
import pytest
from vtkmodules.vtkCommonCore import vtkDataArray

from vedo import Lines, Mesh, Points, build_lut
from vedo.utils import numpy2vtk, vtk2numpy


BLACK = [0, 0, 0, 255]
RED = [255, 0, 0, 255]
WHITE = [255, 255, 255, 255]
PALETTE = ["black", "#ff0000", "white"]


def triangle():
    return Mesh([np.eye(3), [[0, 1, 2]]])


def mapped(obj):
    # Cell scalars and point clouds use vertex colors by default.
    colors = obj.mapper.MapScalars(1.0)
    assert colors is not None
    return vtk2numpy(colors).copy()


def texture(mesh, opacity=1.0):
    # Mesh uses a two-row texture, with extra texels for below/above range.
    mapper = mesh.mapper
    assert mapper.GetInterpolateScalarsBeforeMapping()
    assert mapper.MapScalars(opacity) is None
    coords = vtk2numpy(mapper.GetColorCoordinates()).copy()
    assert np.isfinite(coords).all()
    image = mapper.GetColorTextureMap()
    pixels = vtk2numpy(image.GetPointData().GetScalars()).reshape(2, -1, 4)
    return coords, pixels.copy()


def test_issue_1025_discrete_line_cell_colors():
    palette = ["black", "lightgreen", "orange", "yellow", "green",
               "lightblue", "pink", "red", "cyan", "yellow"]
    expected = [
        BLACK, [144, 238, 144, 255], [255, 165, 0, 255], [255, 255, 54, 255],
        [4, 127, 16, 255], [173, 216, 230, 255], [255, 192, 203, 255],
        [254, 30, 31, 255], [0, 255, 255, 255], [255, 255, 54, 255],
    ]
    xyz = np.column_stack((np.arange(11), np.ones((11, 2))))
    lines = Lines(np.stack((xyz[:-1], xyz[1:]), axis=1))
    lut = build_lut(list(enumerate(palette)), vmin=0, vmax=9, interpolate=False)
    for offset in (0, -1e-15, 1e-15):
        values = np.arange(10) + offset
        for cmap in (palette, lut):
            lines.cmap(cmap, values, on="cells")
            np.testing.assert_array_equal(mapped(lines), expected)


@pytest.mark.parametrize("interpolate", [False, True])
@pytest.mark.parametrize("bad", [np.nan, np.inf, -np.inf])
def test_nonfinite_controls_and_bounds(interpolate, bad):
    controls = [(0, "black"), (1, "red")]
    with pytest.raises(ValueError, match="finite"):
        build_lut([*controls, (bad, "white")], interpolate=interpolate)
    for key in ("vmin", "vmax"):
        with pytest.raises(ValueError, match="finite"):
            build_lut(controls, interpolate=interpolate, **{key: bad})
        with pytest.raises(ValueError, match="finite"):
            triangle().cmap(PALETTE, [0, 1, 2], **{key: bad})


def test_invalid_samples_keep_their_special_colors():
    lut = build_lut([(0, "black"), (1, "white")], below_color="#ff0000",
                    above_color="#0000ff", nan_color="#00ff00", nan_alpha=0.5)
    values = [-np.inf, 0, 1, np.inf, np.nan]
    points = Points(np.zeros((5, 3)))
    points.cmap(PALETTE, values)
    assert points.mapper.GetScalarRange() == (0, 1)
    points.cmap(lut, values)
    np.testing.assert_array_equal(mapped(points), [
        RED, BLACK, WHITE, [0, 0, 255, 255], [0, 255, 0, 128],
    ])


@pytest.mark.parametrize("keys, samples, expected", [
    ([1, 2, 3], [0, 1, 1.2, 2, 2.2, 3], [BLACK, BLACK, RED, RED, WHITE, WHITE]),
    ([0, 0.5, 1], [0, 0.2, 0.5, 0.8, 1], [BLACK, RED, RED, WHITE, WHITE]),
    ([0, 0.50001, 1], [0, 0.2, 0.50001, 0.8, 1], [BLACK, RED, RED, WHITE, WHITE]),
    ([0, 0.999999, 1], [0, 0.2, 0.999999, 1], [BLACK, RED, RED, WHITE]),
])
def test_discrete_upper_limits(keys, samples, expected):
    lut = build_lut(list(zip(keys, PALETTE)), vmin=0, vmax=keys[-1], interpolate=False)
    points = Points(np.zeros((len(samples), 3))).cmap(lut, samples)
    np.testing.assert_array_equal(mapped(points), expected)


def test_narrow_bins_survive_mesh_mapping():
    lut = build_lut([(0, "black"), (0.999999, "#ff0000"), (1, "white")])
    mesh = triangle().cmap(lut, [0, 0.999999, 1])
    np.testing.assert_array_equal(mapped(mesh), [BLACK, RED, WHITE])
    # Returning to an ordinary palette restores the mesh's texture preference.
    texture(mesh.cmap(PALETTE, [0, 0.5, 1]))
    with pytest.raises(ValueError, match="too close"):
        build_lut([(0, "black"), (1 - 1e-12, "white"), (1, "red")])


def test_unsorted_controls_and_clipped_range():
    controls = [(10, "white"), (0, "black"), (1, "black"), (1, "#ff0000", 0.5)]
    lut = build_lut(controls, vmin=0.5, vmax=2)
    points = Points(np.eye(3)).cmap(lut, [0.5, 1, 2])
    np.testing.assert_array_equal(mapped(points), [[255, 0, 0, 128], [255, 0, 0, 128], WHITE])


def test_interpolated_lut_sorts_colors_and_alpha_together():
    lut = build_lut([(3, "white", 1), (0, "black", 0), (1, "#ff0000", 0.5)], interpolate=True)
    points = Points(np.eye(3)).cmap(lut, [0, 1, 3])
    np.testing.assert_array_equal(mapped(points), [[0, 0, 0, 0], [255, 0, 0, 128], WHITE])


@pytest.mark.parametrize("n_colors", [1, 2, 256])
@pytest.mark.parametrize("length", [1, 2, 512])
def test_colormap_samples_and_opacities(n_colors, length):
    alpha = [0.25] if length == 1 else np.linspace(0, 1, length)
    mesh = triangle()
    viridis = matplotlib.colormaps["viridis"]
    for palette in ("viridis", viridis, PALETTE):
        mesh.cmap(palette, [0, 0.5, 1], n_colors=n_colors, alpha=alpha)
        coords, pixels = texture(mesh)
        if palette is PALETTE:
            expected = np.array([BLACK, RED, WHITE])
        else:
            samples = np.linspace(0, 1, n_colors)
            expected = (viridis(samples) * 255 + 0.5).astype(np.uint8)
        n = len(expected)
        expected[:, 3] = 64 if length == 1 else np.floor(np.linspace(0, 255, n) + 0.5)
        np.testing.assert_array_equal(pixels[0, 1:-1], expected)
        np.testing.assert_allclose(coords[:, 0], [1 / (n + 2), 0.5, (n + 1) / (n + 2)], atol=2e-6)


def test_lut_overrides_are_local_and_keep_special_colors():
    lut = build_lut([(1, "black"), (2, "white", 0.5), (3, "black")],
                    below_color="#ff0000", above_color="#0000ff", nan_color="#00ff00")
    mesh = triangle().cmap(lut, [1, 10, 100], vmax=100, logscale=True)
    local = mesh.mapper.GetLookupTable()
    assert local.GetTable() is not lut.GetTable()
    assert local.GetRange() == (1, 100)
    assert local.UsingLogScale()
    coords, pixels = texture(mesh)
    assert coords[1, 0] == pytest.approx(0.5)
    np.testing.assert_array_equal(pixels[0, [0, -1]], [RED, [0, 0, 255, 255]])
    np.testing.assert_array_equal(pixels[1, 0], [0, 255, 0, 255])
    np.testing.assert_array_equal(mesh.pointcolors, [BLACK, [255, 255, 255, 128], BLACK])
    assert lut.GetRange() == (1, 3)
    assert not lut.UsingLogScale()


def test_shared_lut_texture_opacity_is_local():
    lut = build_lut([(0, "black"), (1, "white")])
    a = triangle().cmap(lut, [0, 0.5, 1])
    b = triangle().cmap(lut, [0, 0.5, 1], vmin=0, vmax=1)
    for mesh in (a, b):
        assert mesh.mapper.GetLookupTable().GetTable() is lut.GetTable()
    _, pixels_a = texture(a, 0.2)
    _, pixels_b = texture(b)
    assert a.mapper.GetLookupTable().GetAlpha() == 0.2
    assert lut.GetAlpha() == b.mapper.GetLookupTable().GetAlpha() == 1
    assert pixels_a[0, 1, 3] == 51
    assert pixels_b[0, 1, 3] == 255


def test_supplied_magnitude_mode_and_component_override():
    values = [[0, 0, 10], [3, 4, 0], [0, 0, 0]]
    lut = build_lut([(0, "black"), (5, "#ff0000"), (10, "white")])
    lut.SetVectorModeToMagnitude()
    pts = Points(np.eye(3)).cmap(lut, values)
    np.testing.assert_array_equal(mapped(pts), [WHITE, RED, BLACK])
    lut.SetVectorModeToComponent()
    lut.SetVectorComponent(1)
    pts.cmap(lut, values, vmax=4)
    np.testing.assert_array_equal(mapped(pts), [BLACK, WHITE, BLACK])
    assert lut.GetRange() == (0, 10)
    assert lut.GetVectorComponent() == 1


@pytest.mark.parametrize("existing", [False, True])
def test_array_lut_override_preserves_metadata(existing):
    arr = numpy2vtk([0.0, 1.0], name="values")
    units = vtkDataArray.UNITS_LABEL()
    arr.GetInformation().Set(units, "m/s")
    arr.SetComponentName(0, "speed")
    lut = build_lut([(0, "white"), (1, "black")])
    arr.SetLookupTable(lut)
    pts = Points(np.zeros((2, 3)))
    data = pts.dataset.GetPointData()
    if existing:
        data.SetScalars(arr)
    pts.cmap(["black", "white"], "values" if existing else arr)
    np.testing.assert_array_equal(mapped(pts), [BLACK, WHITE])
    assert arr.GetLookupTable() is lut
    assert data.GetScalars().GetInformation().Get(units) == "m/s"
    assert data.GetScalars().GetComponentName(0) == "speed"


@pytest.mark.parametrize("name", ["velocity", "rgb_velocity"])
def test_active_vectors_and_magnitude_texture(name):
    mesh = triangle()
    mesh.pointdata["old"] = np.zeros((3, 3))
    mesh.cmap(PALETTE, [[0, 0, 10], [3, 4, 0], [0, 0, 0]], name=name)
    data = mesh.dataset.GetPointData()
    assert data.GetVectors() is data.GetArray(name)
    coords, pixels = texture(mesh)
    np.testing.assert_allclose(coords[:, 0], [0.8, 0.5, 0.2], atol=2e-6)
    np.testing.assert_array_equal(pixels[0, 1:-1], [BLACK, RED, WHITE])
    np.testing.assert_array_equal(mesh.pointcolors, [WHITE, RED, BLACK])
    assert data.GetVectors() is data.GetArray(name)
    mesh.cmap("viridis", np.eye(3), name="velocity")
    np.testing.assert_allclose(mesh.divergence(), [2, 2, 2])
    np.testing.assert_allclose(mesh.vorticity(), 0, atol=1e-12)


def test_boundary_labels_are_not_magnitudes_or_texture_coordinates():
    lines = Lines(np.eye(3), np.eye(3) + 1)
    labels = np.array([[3, 4], [4, 3], [5, 0]], dtype=np.int32)
    lines.celldata["BoundaryLabels"] = labels
    lut = build_lut([(3, "black"), (4, "#ff0000"), (5, "white")])
    for palette in (PALETTE, lut):
        lines.cmap(palette, "BoundaryLabels", on="cells")
        np.testing.assert_array_equal(mapped(lines), [BLACK, RED, WHITE])
        np.testing.assert_array_equal(lines.celldata["BoundaryLabels"], labels)
        assert lines.dataset.GetCellData().GetTCoords() is None
    assert lines.mapper.GetLookupTable() is lut


def test_rgb_bytes_do_not_replace_active_velocity():
    mesh = triangle().cmap(PALETTE, np.eye(3), name="velocity")
    rgb = np.array([[0, 3, 4], [1, 4, 3], [2, 0, 0]], dtype=np.uint8)
    mesh.cmap(PALETTE, rgb, name="RGB")
    np.testing.assert_array_equal(mesh.pointcolors, [BLACK, RED, WHITE])
    assert mesh.dataset.GetPointData().GetVectors().GetName() == "velocity"


@pytest.mark.parametrize("nc", [2, 3, 4, 9])
def test_explicit_lut_component_and_active_tensors(nc):
    values = np.zeros((3, nc))
    values[:, 0] = [0, 1, 2]
    values[:, 1] = [2, 0, 1]
    lut = build_lut([(0, "black"), (1, "#ff0000"), (2, "white")])
    lut.SetVectorModeToComponent()
    lut.SetVectorComponent(1)
    mesh = triangle().cmap(lut, values, name="field")
    coords, _ = texture(mesh)
    np.testing.assert_array_equal(mesh.pointcolors, [WHITE, BLACK, RED])
    np.testing.assert_allclose(coords[:, 0], [257 / 258, 1 / 258, 0.5], atol=2e-6)
    assert lut.GetVectorComponent() == 1
    if nc == 9:
        data = mesh.dataset.GetPointData()
        assert data.GetTensors() is data.GetArray("field")
    if nc != 3:
        mesh.cmap(PALETTE, "field")
        np.testing.assert_array_equal(mesh.pointcolors, [BLACK, RED, WHITE])


@pytest.mark.parametrize("on", ["points", "cells"])
def test_reading_colors_preserves_mapper_and_uint8_scalars(on):
    obj = triangle() if on == "points" else Lines(np.eye(3), np.eye(3) + 1)
    attr = "pointcolors" if on == "points" else "cellcolors"
    setattr(obj, attr, "white")
    values = numpy2vtk(np.array([0, 1, 2], dtype=np.uint8), name="labels")
    obj.cmap(PALETTE, values, on=on)
    data = obj.dataset.GetPointData() if on == "points" else obj.dataset.GetCellData()
    mapper = obj.mapper
    state = (mapper.GetMTime(), data.GetMTime(), mapper.GetLookupTable())
    np.testing.assert_array_equal(getattr(obj, attr), [BLACK, RED, WHITE])
    assert (mapper.GetMTime(), data.GetMTime(), mapper.GetLookupTable()) == state
    assert data.GetScalars() is values
    if on == "points":
        _, pixels = texture(obj)
        np.testing.assert_array_equal(pixels[0, 1:-1], [BLACK, RED, WHITE])
    else:
        np.testing.assert_array_equal(mapped(obj), [BLACK, RED, WHITE])


@pytest.mark.parametrize("attr", ["pointcolors", "cellcolors"])
def test_plain_color_reads_and_indexed_writes(attr):
    obj = triangle()
    before = obj.mapper.GetMTime(), obj.dataset.GetMTime()
    colors = getattr(obj, attr)
    assert before == (obj.mapper.GetMTime(), obj.dataset.GetMTime())
    colors.copy()[0] = BLACK
    assert before == (obj.mapper.GetMTime(), obj.dataset.GetMTime())
    colors[0][:] = RED
    np.testing.assert_array_equal(getattr(obj, attr)[0], RED)
    if attr == "pointcolors":
        obj.cmap(PALETTE, [0], on="cells")
    else:
        obj.cmap(PALETTE, [0, 1, 2], on="points")
    before = obj.mapper.GetMTime(), obj.dataset.GetMTime()
    np.testing.assert_array_equal(getattr(obj, attr)[0], RED)
    assert before == (obj.mapper.GetMTime(), obj.dataset.GetMTime())


def test_indexed_edit_materializes_current_mapped_colors():
    mesh = triangle().cmap(PALETTE, [0, 1, 2])
    mesh.pointcolors[1] = WHITE
    np.testing.assert_array_equal(mapped(mesh), [BLACK, WHITE, WHITE])


def test_negative_log_range_uses_exact_colors():
    mesh = triangle().cmap(PALETTE, [-100, -10, -1], logscale=True)
    np.testing.assert_array_equal(mapped(mesh), [BLACK, RED, WHITE])
    texture(mesh.cmap(PALETTE, [1, 10, 100], logscale=True))


def test_invalid_ranges_do_not_change_coloring():
    with pytest.raises(ValueError, match="vmin"):
        build_lut([(0, "black"), (1, "white")], vmin=2)
    mesh = triangle().cmap(PALETTE, [0, 1, 2])
    original = mesh.mapper.GetLookupTable()
    for palette in ("viridis", PALETTE, build_lut([(0, "white"), (2, "black")])):
        with pytest.raises(ValueError, match="vmin"):
            mesh.cmap(palette, [1, 2, 3], vmin=2, vmax=1)
        with pytest.raises(ValueError, match="zero"):
            mesh.cmap(palette, [-1, 0, 1], vmin=-1, vmax=1, logscale=True)
    assert mesh.mapper.GetLookupTable() is original
    np.testing.assert_array_equal(mesh.pointcolors, [BLACK, RED, WHITE])


@pytest.mark.parametrize("value", [-5.0, 0.0, 5.0])
def test_constant_scalars_have_finite_texture_coordinates(value):
    for palette in (PALETTE, build_lut([(value, "black")])):
        mesh = triangle().cmap(palette, [value] * 3)
        coords, pixels = texture(mesh)
        np.testing.assert_array_equal(coords[0], coords[1])
        np.testing.assert_array_equal(pixels[0, 1], BLACK)
        np.testing.assert_array_equal(mesh.pointcolors, [BLACK] * 3)
