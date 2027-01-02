from __future__ import annotations

import numpy as np
import pytest

from vedo.utils import compute_hessian


def func(p):
    return p[0] ** 2 + p[0] * p[1] + 3 * p[1] ** 2 + 5 * p[0]


@pytest.mark.parametrize(
    "params",
    [[0.5, 0.5], [0.0, 0.5], [1.0, 0.5], [0.0, 1.0], [1.0, 1.0], [1e-9, 0.5]],
)
def test_hessian_with_bounds(params) -> None:
    visited = []

    def recorded(p):
        visited.append(np.array(p))
        return func(p)

    hessian = compute_hessian(
        recorded, params, bounds=[(0, 1), (0, 1)], epsilon=1e-3, verbose=False
    )

    assert np.allclose(hessian, [[2, 1], [1, 6]], atol=1e-4)
    assert np.min(visited) >= 0
    assert np.max(visited) <= 1


def test_hessian_without_bounds() -> None:
    hessian = compute_hessian(func, [0.0, 0.5], epsilon=1e-3, verbose=False)
    assert np.allclose(hessian, [[2, 1], [1, 6]], atol=1e-4)


def test_hessian_with_a_fixed_parameter() -> None:
    hessian = compute_hessian(
        func, [0.5, 0.5], bounds=[(0, 1), (0.5, 0.5)], epsilon=1e-3, verbose=False
    )
    assert np.allclose(hessian, [[2, 0], [0, 0]], atol=1e-4)
