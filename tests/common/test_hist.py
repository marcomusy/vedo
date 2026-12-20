from __future__ import annotations

import numpy as np
import pytest

from vedo.pyplot import Histogram1D, Histogram2D


def test_histogram2d_default_bins_from_xy_arrays() -> None:
    x = np.linspace(-2.0, 2.0, 11)
    y = np.linspace(10.0, 20.0, 11)

    hist = Histogram2D(
        x,
        y,
        xlim=(None, None),
        ylim=(None, None),
        scalarbar=False,
        axes=False,
    )

    assert hist.entries == len(x)
    assert hist.frequencies.shape == (25, 25)
    assert hist.frequencies.sum() == len(x)
    assert np.allclose(hist.mean, (0.0, 15.0))
    assert np.allclose(hist.xlim, (-2.0, 2.0))
    assert np.allclose(hist.ylim, (10.0, 20.0))


@pytest.mark.parametrize("bins", [20, [-5, -1, 0, 1, 5]])
@pytest.mark.parametrize("weighted", [False, True])
def test_histogram1d_density_matches_numpy(bins, weighted) -> None:
    rng = np.random.default_rng(0)
    data = rng.normal(size=1000)
    weights = rng.uniform(0.5, 3, size=1000) if weighted else None

    hist = Histogram1D(data, bins=bins, weights=weights, density=True, axes=False)

    expected, edges = np.histogram(data, bins=bins, weights=weights, density=True)
    assert np.allclose(hist.edges, edges)
    assert np.allclose(hist.frequencies, expected)
    assert np.isclose(np.sum(hist.frequencies * np.diff(hist.edges)), 1)
