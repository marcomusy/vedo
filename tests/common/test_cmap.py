import matplotlib
import numpy as np
import pytest

from vedo import Lines, Mesh, Points, build_lut
from vedo.utils import vtk2numpy


def test_discrete_line_colors():
    # Issue 1025: check the actual cell colors at every integer label.
    rgb = np.arange(30, 60).reshape(10, 3)
    xyz = np.column_stack((np.arange(10), np.zeros((10, 2))))
    lines = Lines(xyz, xyz + [0, 1, 0])
    lines.cmap(build_lut(enumerate(rgb)), np.arange(10), on="cells")
    np.testing.assert_array_equal(vtk2numpy(lines.mapper.MapScalars(1.0))[:, :3], rgb)


def test_discrete_limits_and_clipping():
    lut = build_lut([(3, "white"), (0.25, "black"), (2, "#ff0000", 0.5)],
                    vmin=0, vmax=2.5, below_color="#0000ff")
    pts = Points(np.eye(3)).cmap(lut, [-1, 0.25, 2])
    np.testing.assert_array_equal(vtk2numpy(pts.mapper.MapScalars(1.0)),
                                  [[0, 0, 255, 255], [0, 0, 0, 255], [255, 0, 0, 128]])
    assert lut.GetIndex(2.1) > lut.GetIndex(2)
    assert lut.GetTableValue(lut.GetIndex(2.1)) == (1, 1, 1, 1)


def test_discrete_resolution():
    lut = build_lut([(0, "black"), (0.999, "red"), (1, "white")])
    assert lut.GetIndex(0.999) < lut.GetIndex(1)
    with pytest.raises(ValueError, match="65536"):
        build_lut([(0, "black"), (0.999999, "red"), (1, "white")])


def test_interpolated_colors_and_alpha_stay_together():
    lut = build_lut([(3, "white", 1), (0, "black", 0), (1, "#ff0000", 0.5)], interpolate=True)
    np.testing.assert_allclose(lut.GetTableValue(lut.GetIndex(1)), [1, 0, 0, 0.5], atol=1/255)


@pytest.mark.parametrize("bounds", [(2, 1), (0, np.inf), (np.nan, 1)])
def test_invalid_bounds(bounds):
    with pytest.raises(ValueError):
        build_lut([(0, "black")], *bounds)
    with pytest.raises(ValueError):
        Points(np.eye(3)).cmap("viridis", [0, 1, 2], vmin=bounds[0], vmax=bounds[1])


def test_manual_alpha_uses_palette_length():
    for n in (1, 256):
        pts = Points(np.eye(3)).cmap(["black", "red", "white"], [0, 1, 2], n_colors=n, alpha=[0, 1])
        np.testing.assert_array_equal(vtk2numpy(pts.mapper.MapScalars(1.0))[:, 3], [0, 128, 255])


def test_named_palette_endpoints_and_finite_range():
    pts = Points(np.eye(3)).cmap("viridis", [2, np.inf, 3], n_colors=2)
    assert pts.mapper.GetScalarRange() == (2, 3)
    lut = pts.mapper.GetLookupTable()
    for i in (0, 1):
        np.testing.assert_allclose(lut.GetTableValue(i), matplotlib.colormaps["viridis"](float(i)),
                                   atol=1/255)


def test_supplied_lut_remains_live():
    lut = build_lut([(0, "black"), (1, "white")])
    mesh = Mesh([np.eye(3), [[0, 1, 2]]]).cmap(lut, [0, 0.5, 1])
    assert mesh.mapper.GetLookupTable() is lut
    lut.SetTableValue(0, 1, 0, 0, 1)
    np.testing.assert_array_equal(mesh.pointcolors[0], [255, 0, 0, 255])


def test_invalid_log_range_leaves_previous_colors_intact():
    pts = Points(np.eye(3)).cmap("viridis", [1, 2, 3])
    lut = pts.mapper.GetLookupTable()
    with pytest.raises(ValueError, match="zero"):
        pts.cmap("jet", [-1, 0, 1], logscale=True)
    assert pts.mapper.GetLookupTable() is lut
    np.testing.assert_array_equal(pts.pointdata["Scalars"], [1, 2, 3])
