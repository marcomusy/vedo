import numpy as np
import pytest
from vedo import Axes
from vedo.utils import make_ticks


@pytest.mark.parametrize(
    "start", [1000000000, 1700000000, -1700000060, -1000000010, 1000000003, -1000000001]
)
@pytest.mark.parametrize(("span", "step"), [(10, 2), (60, 10), (100, 20)])
def test_make_ticks_narrow_range_far_from_zero(start, span, step):
    stop = start + span
    ticks, strings = make_ticks(start, stop, n=5, useformat=":.0f")
    expected = sorted({start, stop, *range(-(-start // step) * step, stop, step)})
    np.testing.assert_allclose(ticks, (np.array(expected) - start) / span)
    assert strings == [*map(str, expected[:-1]), ""]


@pytest.mark.parametrize("start", [1700000000, -1700000060, 0])
@pytest.mark.parametrize("span", [60, 100])
def test_axes_has_numeric_labels(start, span):
    axes = Axes(
        xrange=(start, start + span),
        yrange=(0, 10),
        zrange=(0, 0),
        ztitle="",
        number_of_divisions=(5, 2, 1),
        digits=12,
        label_font="VTK",
        title_font="VTK",
    )
    labels = [a for a in axes.unpack() if a.name.startswith("xNumericLabel ")]
    expected_count = span // (10 if span == 60 else 20) - 1
    assert len(labels) == expected_count
    assert all(a.npoints > 0 for a in labels)


@pytest.mark.parametrize("start", [1000000, 2000000, -1000010, -2000010])
def test_axes_visible_label_positions(start):
    axes = Axes(
        xrange=(start, start + 10),
        yrange=(0, 3),
        zrange=(0, 0),
        ztitle="",
        number_of_divisions=(5, 2, 1),
        digits=12,
        label_font="VTK",
        title_font="VTK",
    )
    labels = [a for a in axes.unpack() if a.name.startswith("xNumericLabel ")]
    assert len(labels) == 4
    centers = []
    for label in labels:
        positions = np.asarray(label.vertices, dtype=float)[:, 0] - start
        assert np.ptp(positions) > 0
        centers.append((positions.min() + positions.max()) / 2)
    np.testing.assert_allclose(centers, [2, 4, 6, 8], atol=0.25)


@pytest.mark.parametrize("start", [1700000000, -1700000060, 0])
def test_scalar_bar_has_numeric_labels(start):
    from vedo import Plane
    from vedo.addons import ScalarBar3D

    plane = Plane(s=(2, 2), res=(1, 1))
    vals = np.linspace(start, start + 60, plane.npoints)
    plane.cmap("viridis", vals, vmin=start, vmax=start + 60)
    bar = ScalarBar3D(
        plane,
        pos=(0, 0, 0),
        size=(0.25, 4),
        nlabels=5,
        label_font="VTK",
        title_font="VTK",
        label_format=":.0f",
        nan_text="",
    )
    labels = [a for a in bar.unpack() if a.name == "Text3D"]
    assert len(labels) == 5
    centers = [(a.ybounds()[0] + a.ybounds()[1]) / 2 for a in labels]
    np.testing.assert_allclose(centers, np.linspace(-4 / 3, 4 / 3, 5), atol=0.01)
    assert all(a.npoints > 0 for a in labels)
