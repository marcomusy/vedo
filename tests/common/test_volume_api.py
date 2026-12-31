from __future__ import annotations

import numpy as np
import pytest

import vedo


def _make_vol(shape=(8, 8, 8)) -> vedo.Volume:
    rng = np.random.default_rng(0)
    return vedo.Volume(rng.uniform(0, 1, shape))


# ── Volume.shift ──────────────────────────────────────────────────────────────

def test_volume_shift_scalars() -> None:
    vol = _make_vol()
    orig = vol.origin().copy()
    vol.shift(1, 2, 3)
    assert np.allclose(vol.origin(), orig + [1, 2, 3], atol=1e-5)


def test_volume_shift_list() -> None:
    vol = _make_vol()
    orig = vol.origin().copy()
    vol.shift([4, 5, 6])
    assert np.allclose(vol.origin(), orig + [4, 5, 6], atol=1e-5)


def test_volume_shift_returns_self() -> None:
    vol = _make_vol()
    result = vol.shift(1, 0, 0)
    assert result is vol


def test_volume_shift_zero() -> None:
    vol = _make_vol()
    orig = vol.origin().copy()
    vol.shift(0, 0, 0)
    assert np.allclose(vol.origin(), orig)


# ── crop / slab when the extent does not start at 0 ───────────────────────────

def test_volume_crop_after_crop_or_pad() -> None:
    data = np.arange(10 * 10 * 10, dtype=np.float32).reshape(10, 10, 10)
    vol = vedo.Volume(data).crop(left=0.3).crop(top=0.3)
    assert np.array_equal(vol.tonumpy(), data[2:, :, :7])
    vol = vedo.Volume(data).pad(2).crop(left=0.3)
    assert np.array_equal(vol.tonumpy(), np.pad(data, 2)[3:])


def test_image_crop_after_crop() -> None:
    data = np.arange(10 * 8 * 3, dtype=np.uint8).reshape(10, 8, 3)
    img = vedo.Image(data).crop(left=0.3).crop(right=0.3)
    assert np.array_equal(img.tonumpy(), data[:, 2:6])
    img = vedo.Image(data).crop(left=0.3).crop(1, 1, 1, 1, pixels=True)
    assert np.array_equal(img.tonumpy(), data[1:-1, 3:-1])


@pytest.mark.parametrize("axis", [0, 1, 2])
def test_volume_slab_after_crop(axis) -> None:
    data = np.arange(6 * 6 * 6, dtype=np.float32).reshape(6, 6, 6)
    vol = vedo.Volume(data, spacing=(1, 2, 3)).crop(left=0.4, back=0.4, bottom=0.4)
    slab = vol.slab([0, 1], axis="xyz"[axis], operation="mean")
    expected = data[2:, 2:, 2:].take([0, 1], axis=axis).mean(axis=axis)
    assert np.allclose(np.sort(slab.pointdata[0]), np.sort(expected.ravel()))

    bounds = np.array(vol.bounds())
    bounds[2 * axis + 1] = bounds[2 * axis] + (1, 2, 3)[axis]
    assert np.allclose(slab.metadata["slab_bounding_box"], bounds)


# ── Volume.pos / origin ───────────────────────────────────────────────────────

def test_volume_pos_set_get() -> None:
    vol = _make_vol()
    vol.pos([3, 4, 5])
    assert np.allclose(vol.pos(), [3, 4, 5], atol=1e-5)


def test_volume_pos_returns_self() -> None:
    vol = _make_vol()
    result = vol.pos([1, 2, 3])
    assert result is vol


# ── Volume.operation ──────────────────────────────────────────────────────────

def test_volume_logic_operation_covers_both_inputs() -> None:
    data = np.ones((5, 5, 5), dtype=np.uint8)
    out = vedo.Volume(data).operation("or", vedo.Volume(data, origin=(10, 0, 0)))
    assert np.allclose(out.bounds(), [0, 14, 0, 4, 0, 4])
    values = out.tonumpy()
    assert values[0, 0, 0] and values[-1, -1, -1]


# ── Volume.threshold ─────────────────────────────────────────────────────────

def test_volume_threshold_single_value() -> None:
    labels = np.arange(27).reshape(3, 3, 3) % 4
    vol = vedo.Volume(labels).threshold(above=2, below=2, replace=1, replace_value=0)
    np.testing.assert_array_equal(vol.tonumpy(), labels == 2)


# ── Volume.color ──────────────────────────────────────────────────────────────

def test_volume_color_single_string() -> None:
    vol = _make_vol()
    vol.color("red")  # should not raise


def test_volume_color_list_of_colors() -> None:
    vol = _make_vol()
    vol.color(["red", "white", "blue"])  # should not raise


def test_volume_color_colormap_string() -> None:
    vol = _make_vol()
    vol.color("viridis")  # should not raise


def test_volume_color_matplotlib_cmap() -> None:
    import matplotlib.cm as cm
    vol = _make_vol()
    vol.color(cm.viridis)  # previously crashed with alpha.append on None


def test_volume_color_matplotlib_lsc() -> None:
    import matplotlib.cm as cm
    vol = _make_vol()
    vol.color(cm.hot)  # resampled path


# ── Volume.operation with a constant ──────────────────────────────────────────

def test_volume_multiply_by_zero() -> None:
    vol = _make_vol()
    vol.operation("*", 0)
    assert np.array_equal(vol.tonumpy(), np.zeros((8, 8, 8)))


# ── Volume.alpha ──────────────────────────────────────────────────────────────

def test_volume_alpha_list() -> None:
    vol = _make_vol()
    vol.alpha([0.0, 0.5, 1.0])  # should not raise


def test_volume_alpha_scalar() -> None:
    vol = _make_vol()
    vol.alpha(0.5)  # should not raise


# ── clone ─────────────────────────────────────────────────────────────────────

def _explicit_grid() -> vedo.ExplicitStructuredGrid:
    cube = np.array([
        (0, 0, 0), (1, 0, 0), (1, 1, 0), (0, 1, 0),
        (0, 0, 1), (1, 0, 1), (1, 1, 1), (0, 1, 1),
    ])
    return vedo.ExplicitStructuredGrid(cube, cells=np.arange(8)[None], dims=(2, 2, 2))


@pytest.mark.parametrize("make", [
    _make_vol,
    lambda: vedo.RectilinearGrid([np.arange(3.0)] * 3),
    lambda: vedo.StructuredGrid(np.meshgrid(*[np.arange(3.0)] * 3, indexing="ij")),
    _explicit_grid,
], ids=["volume", "rectilinear", "structured", "explicit"])
def test_clone_does_not_share_data(make) -> None:
    obj = make()
    obj.pointdata["a"] = np.zeros(obj.dataset.GetNumberOfPoints())
    clone = obj.clone()
    clone.pointdata["a"][:] = 1
    assert np.all(obj.pointdata["a"] == 0)
    assert np.all(clone.pointdata["a"] == 1)
