"""Parity suite: Rust ``focus_resize`` output vs the NumPy POC oracle.

Spec §6 tolerance bands:
  - grid coords: atol=1e-9 (covered in test_sampling_grid.py)
  - ``kept``: exact
  - float output (f32/f64): rtol/atol ~1e-6 (f64 tighter)
  - integer output (uint8/uint16): max abs diff <= 1 LSB

Both modes, four dtypes, 2D and 3D, several focus positions, and R inside /
beyond the image are exercised. The POC is imported directly as the reference;
it is never mocked.
"""

from __future__ import annotations

from typing import Any, Callable

import numpy as np
import pytest
from numpy.typing import NDArray

from focus_resize import focus_resize

SceneFactory = Callable[..., NDArray[Any]]

pytestmark = pytest.mark.parity

# (focus, retention, cutoff, out_size, note)
GEOMETRIES = [
    ((200.0, 150.0), 30.0, 250.0, (160, 160), "centered, R inside"),
    ((60.0, 60.0), 20.0, 400.0, (128, 128), "off-center, R beyond edge"),
    ((10.0, 10.0), 15.0, 300.0, (96, 96), "near corner, R beyond edge"),
    ((-40.0, 80.0), 10.0, 200.0, (96, 96), "focus outside image"),
]


def _assert_parity(rust: NDArray[Any], poc: NDArray[Any], dtype: Any) -> None:
    assert rust.dtype == poc.dtype == np.dtype(dtype)
    assert rust.shape == poc.shape
    if np.issubdtype(np.dtype(dtype), np.integer):
        diff = np.abs(rust.astype(np.int64) - poc.astype(np.int64))
        assert int(diff.max()) <= 1, f"max integer diff {int(diff.max())} > 1 LSB"
    elif np.dtype(dtype) == np.float32:
        np.testing.assert_allclose(rust, poc, rtol=1e-6, atol=1e-6)
    else:  # float64
        np.testing.assert_allclose(rust, poc, atol=1e-9, rtol=0.0)


@pytest.mark.parametrize("dtype", [np.uint8, np.uint16, np.float32, np.float64])
@pytest.mark.parametrize("ndim", [2, 3])
@pytest.mark.parametrize("geom", GEOMETRIES, ids=lambda g: g[4])
def test_filling_parity(
    scene_factory: SceneFactory,
    poc_focus_resize: Callable[..., NDArray[Any]],
    dtype: Any,
    ndim: int,
    geom: tuple[Any, ...],
) -> None:
    focus, r, R, out_size, _note = geom
    scene = scene_factory(300, 300, 150.0, 150.0)
    image = (scene if ndim == 3 else scene[..., 0]).astype(dtype)

    rust = focus_resize(image, focus, r, R, out_size)
    poc = poc_focus_resize(image, focus, r, R, out_size)
    _assert_parity(rust, poc, dtype)


@pytest.mark.parametrize("dtype", [np.uint8, np.uint16, np.float32, np.float64])
@pytest.mark.parametrize("ndim", [2, 3])
def test_spotlight_parity(
    scene_factory: SceneFactory,
    poc_focus_resize: Callable[..., NDArray[Any]],
    dtype: Any,
    ndim: int,
) -> None:
    focus, r, R, beta, out_size = (150.0, 150.0), 15.0, 60.0, 0.04, (160, 160)
    scene = scene_factory(300, 300, 150.0, 150.0)
    image = (scene if ndim == 3 else scene[..., 0]).astype(dtype)

    rust = focus_resize(image, focus, r, R, out_size, decay_rate=beta)
    poc = poc_focus_resize(image, focus, r, R, out_size, decay_rate=beta)
    _assert_parity(rust, poc, dtype)


def test_spotlight_kept_zero_region_parity(
    scene_factory: SceneFactory,
    poc_focus_resize: Callable[..., NDArray[Any]],
) -> None:
    # The rejected (zeroed) region must coincide exactly with the POC's.
    scene = scene_factory(300, 300, 150.0, 150.0).astype(np.uint8)
    args = dict(
        focus=(150.0, 150.0),
        retention_radius=10.0,
        cutoff_radius=40.0,
        out_size=(160, 160),
        decay_rate=0.05,
    )
    rust = focus_resize(scene, **args)
    poc = poc_focus_resize(scene, **args)
    rust_zero = rust.sum(axis=-1) == 0
    poc_zero = poc.sum(axis=-1) == 0
    np.testing.assert_array_equal(rust_zero, poc_zero)
