from __future__ import annotations

import numpy as np

import vedo.pyplot.stats as stats
from vedo.pyplot import CornerHistogram, violin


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


def test_corner_histogram_minbin_skips_only_leading_bins(monkeypatch) -> None:
    captured = {}
    real_corner_plot = stats.CornerPlot

    def fake_corner_plot(points, *args, **kwargs):
        captured["points"] = np.asarray(points)
        return real_corner_plot(points, *args, **kwargs)

    monkeypatch.setattr(stats, "CornerPlot", fake_corner_plot)
    values = np.concatenate([np.full(5, 0.1), [1.1], np.full(2, 2.1), np.full(8, 3.9)])
    CornerHistogram(values, bins=4, minbin=1)

    xs, ys = captured["points"].T
    # bins 1, 2 and 3 are kept, plotted at their own bin centers
    assert np.allclose(ys, [1, 2, 8])
    assert np.allclose(xs, [1.525, 2.475, 3.425])
