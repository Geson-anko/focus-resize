"""Integration + parity tests for ``build_sampling_grid`` / ``SamplingGrid``.

Builds grids through the binding on real parameter sets and checks them against
the NumPy POC: coordinates to atol=1e-9, the ``kept`` mask exactly.
"""

from __future__ import annotations

from typing import Any, Callable

import numpy as np
import pytest

from focus_resize import ExponentialFoveation, build_sampling_grid


def test_filling_grid_matches_poc(
    poc_build_sampling_grid: Callable[..., Any],
) -> None:
    args = dict(retention_radius=80.0, cutoff_radius=820.0, out_size=(256, 256))
    grid = build_sampling_grid((300.0, 200.0), **args)
    ref = poc_build_sampling_grid((300.0, 200.0), **args)

    np.testing.assert_allclose(grid.sample_x, ref.sample_x, atol=1e-9, rtol=0.0)
    np.testing.assert_allclose(grid.sample_y, ref.sample_y, atol=1e-9, rtol=0.0)
    np.testing.assert_array_equal(grid.kept, ref.kept)


def test_spotlight_grid_matches_poc(
    poc_build_sampling_grid: Callable[..., Any],
) -> None:
    args = dict(
        retention_radius=10.0, cutoff_radius=60.0, out_size=(200, 200), decay_rate=0.04
    )
    grid = build_sampling_grid((100.0, 100.0), **args)
    ref = poc_build_sampling_grid((100.0, 100.0), **args)

    np.testing.assert_allclose(grid.sample_x, ref.sample_x, atol=1e-9, rtol=0.0)
    np.testing.assert_allclose(grid.sample_y, ref.sample_y, atol=1e-9, rtol=0.0)
    np.testing.assert_array_equal(grid.kept, ref.kept)
    # Spotlight with R < half-diagonal must reject some pixels.
    assert not bool(grid.kept.all())


def test_grid_shape_is_height_by_width() -> None:
    grid = build_sampling_grid((50.0, 50.0), 10.0, 200.0, (128, 96))
    # out_size = (width=128, height=96) -> arrays shaped (height, width).
    assert grid.sample_x.shape == (96, 128)
    assert grid.sample_y.shape == (96, 128)
    assert grid.kept.shape == (96, 128)


def test_grid_dtypes() -> None:
    grid = build_sampling_grid((50.0, 50.0), 10.0, 200.0, (64, 64))
    assert grid.sample_x.dtype == np.float64
    assert grid.sample_y.dtype == np.float64
    assert grid.kept.dtype == np.bool_


def test_grid_foveation_is_exponential_foveation() -> None:
    grid = build_sampling_grid((50.0, 50.0), 10.0, 200.0, (64, 64))
    assert isinstance(grid.foveation, ExponentialFoveation)
    # Filling mode solved a positive decay rate.
    assert grid.foveation.decay_rate > 0.0
    assert grid.foveation.retention_radius == 10.0
    assert grid.foveation.cutoff_radius == 200.0


def test_filling_precondition_raises_value_error() -> None:
    # out (4,3) half-diagonal ~1.803 < r=5 -> filling precondition fails.
    with pytest.raises(ValueError):
        build_sampling_grid((0.0, 0.0), 5.0, 100.0, (4, 3))


def test_spotlight_precondition_raises_value_error() -> None:
    # r >= R in spotlight mode.
    with pytest.raises(ValueError):
        build_sampling_grid((0.0, 0.0), 100.0, 50.0, (64, 64), decay_rate=0.02)


@pytest.mark.parity
def test_grid_parity_across_focus_positions(
    poc_build_sampling_grid: Callable[..., Any],
) -> None:
    focuses = [(128.0, 128.0), (10.0, 250.0), (-50.0, 60.0), (600.0, 600.0)]
    for focus in focuses:
        args = dict(retention_radius=20.0, cutoff_radius=300.0, out_size=(128, 128))
        grid = build_sampling_grid(focus, **args)
        ref = poc_build_sampling_grid(focus, **args)
        np.testing.assert_allclose(grid.sample_x, ref.sample_x, atol=1e-9, rtol=0.0)
        np.testing.assert_allclose(grid.sample_y, ref.sample_y, atol=1e-9, rtol=0.0)
        np.testing.assert_array_equal(grid.kept, ref.kept)
