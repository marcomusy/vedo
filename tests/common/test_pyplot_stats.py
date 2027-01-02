from __future__ import annotations

import numpy as np
import pytest

from vedo.pyplot import CornerHistogram, violin, whisker
from vedo.utils import vtk2numpy


def test_pie_chart_single_fraction() -> None:
    from vedo.pyplot import pie_chart

    donut = pie_chart([1.0], labels=["all"])
    assert donut.name == "Donut"


def test_violin_unsplined_fill_is_centered_on_x_axis() -> None:
    hist = violin(
        np.array([0.0, 0.0, 1.0, 1.0]),
        bins=2,
        vlim=(0.0, 2.0),
        x=5.0,
        width=2.0,
        splined=False,
        centerline=False,
        c="t",
        lc="k",
    )

    rectangles = [part for part in hist.unpack() if part.name == "Rectangle"]

    assert len(rectangles) == 2
    for rectangle in rectangles:
        xmin, xmax = rectangle.bounds()[:2]
        assert np.isclose((xmin + xmax) / 2, 5.0)


@pytest.mark.parametrize("minbin", [0, 1, 2, 3, 4, -2])
@pytest.mark.parametrize("logscale", [False, True])
def test_corner_histogram_minbin_skips_only_leading_bins(minbin, logscale):
    data = np.repeat([0.1, 1.1, 2.1, 3.9], [5, 1, 2, 8])
    actor = CornerHistogram(data, bins=4, minbin=minbin, logscale=logscale)

    # Check the data stored in the actor, including the two-bin case.
    connection = actor.GetDataObjectInputConnection(0)
    field_data = connection.GetProducer().GetOutputDataObject(connection.GetIndex()).GetFieldData()
    xs = vtk2numpy(field_data.GetArray(0))
    ys = vtk2numpy(field_data.GetArray(1))
    expected_xs = np.array([0.575, 1.525, 2.475, 3.425])[minbin:]
    expected_ys = np.array([5, 1, 2, 8])[minbin:]
    if logscale:
        expected_ys = np.log10(expected_ys + 1)
    np.testing.assert_allclose(xs, expected_xs)
    np.testing.assert_allclose(ys, expected_ys)


def test_whisker_accepts_integer_data() -> None:
    data = [1, 2, 3, 4, 9]
    assert whisker(data).info == whisker(np.array(data, dtype=float)).info
