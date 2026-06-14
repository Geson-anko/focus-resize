"""Integration tests for the public ``focus_resize`` through the binding.

Real numpy arrays round-trip through the ``_core`` extension; we observe dtype
preservation, output shape, 2D/3D handling, spotlight zero-fill, OOB focus, and
the error/edge contract from spec §5. Parity against the POC lives in
``test_parity.py``.
"""

from __future__ import annotations

from typing import Any, Callable

import numpy as np
import pytest
from numpy.typing import NDArray

from focus_resize import focus_resize

SceneFactory = Callable[..., NDArray[Any]]

SUPPORTED_DTYPES = [np.uint8, np.uint16, np.float32, np.float64]


@pytest.mark.parametrize("dtype", SUPPORTED_DTYPES)
def test_dtype_preserved(scene_factory: SceneFactory, dtype: Any) -> None:
    image = scene_factory(400, 300, 200.0, 150.0).astype(dtype)
    out = focus_resize(image, (200.0, 150.0), 20.0, 180.0, (128, 128))
    assert out.dtype == np.dtype(dtype)


def test_output_shape_2d(scene_factory: SceneFactory) -> None:
    image = scene_factory(400, 300, 200.0, 150.0)[..., 0].copy()
    out = focus_resize(image, (200.0, 150.0), 20.0, 180.0, (160, 96))
    # out_size = (width=160, height=96) -> shape (96, 160).
    assert out.shape == (96, 160)


def test_output_shape_3d_preserves_channels(scene_factory: SceneFactory) -> None:
    image = scene_factory(400, 300, 200.0, 150.0)
    out = focus_resize(image, (200.0, 150.0), 20.0, 180.0, (160, 96))
    assert out.shape == (96, 160, 3)


def test_filling_mode_keeps_everything() -> None:
    # Constant interior is preserved at full intensity; with R inside the image
    # there is no OOB, so no zero pixels appear.
    image = np.full((300, 300, 3), 200, np.uint8)
    out = focus_resize(image, (150.0, 150.0), 20.0, 140.0, (128, 128))
    assert (out > 0).all()


def test_spotlight_mode_zero_fills_outside_cutoff() -> None:
    image = np.full((300, 300, 3), 200, np.uint8)
    out = focus_resize(image, (150.0, 150.0), 10.0, 40.0, (128, 128), decay_rate=0.05)
    # Corners are beyond the cutoff -> zeroed; the center samples the focus.
    assert (out[0, 0] == 0).all()
    assert (out[64, 64] > 0).all()


def test_focus_outside_image_zero_fills_without_error() -> None:
    image = np.full((100, 100, 3), 200, np.uint8)
    out = focus_resize(image, (500.0, 500.0), 10.0, 200.0, (64, 64))
    # Every sample lands outside the source -> all-zero output, no crash.
    assert out.shape == (64, 64, 3)
    assert (out == 0).all()


def test_focus_near_edge_partial_zero_fill() -> None:
    # R reaching beyond the image edge: some output pixels sample OOB -> 0.
    image = np.full((200, 200, 3), 200, np.uint8)
    out = focus_resize(image, (10.0, 10.0), 20.0, 300.0, (128, 128))
    assert (out == 0).any()
    assert (out > 0).any()


def test_non_contiguous_input(
    scene_factory: SceneFactory,
    poc_focus_resize: Callable[..., NDArray[Any]],
) -> None:
    # A transposed / sliced (non C-contiguous) view must still produce correct
    # output matching the POC on the same array.
    base = scene_factory(400, 300, 200.0, 150.0)
    view = base[::1, ::2, :]  # stride-2 columns -> non-contiguous
    assert not view.flags["C_CONTIGUOUS"]
    out = focus_resize(view, (100.0, 150.0), 20.0, 120.0, (96, 96))
    ref = poc_focus_resize(view, (100.0, 150.0), 20.0, 120.0, (96, 96))
    assert np.max(np.abs(out.astype(np.int64) - ref.astype(np.int64))) <= 1


# ----- error / edge contract (spec §5) -------------------------------------


def test_unsupported_dtype_raises_type_error(scene_factory: SceneFactory) -> None:
    image = scene_factory(200, 200, 100.0, 100.0)[..., 0].astype(np.int32)
    with pytest.raises(TypeError) as info:
        focus_resize(image, (100.0, 100.0), 20.0, 120.0, (64, 64))
    # Message names the supported set.
    assert "uint8" in str(info.value)


def test_bad_ndim_raises() -> None:
    image = np.zeros((4, 4, 4, 4), np.uint8)
    with pytest.raises((ValueError, TypeError)):
        focus_resize(image, (2.0, 2.0), 1.0, 3.0, (8, 8), decay_rate=0.1)


def test_filling_precondition_value_error_message(scene_factory: SceneFactory) -> None:
    image = scene_factory(50, 50, 25.0, 25.0)
    # out (4,3) half-diagonal ~1.803; r=5 violates r < half-diagonal.
    with pytest.raises(ValueError):
        focus_resize(image, (25.0, 25.0), 5.0, 100.0, (4, 3))


def test_spotlight_precondition_value_error(scene_factory: SceneFactory) -> None:
    image = scene_factory(50, 50, 25.0, 25.0)
    with pytest.raises(ValueError):
        focus_resize(image, (25.0, 25.0), 100.0, 50.0, (64, 64), decay_rate=0.02)


def test_one_by_one_filling_raises(scene_factory: SceneFactory) -> None:
    # out (1,1): half-diagonal 0, so 0 < 0 < R is false -> ValueError.
    image = scene_factory(50, 50, 25.0, 25.0)
    with pytest.raises(ValueError):
        focus_resize(image, (25.0, 25.0), 1.0, 30.0, (1, 1))


def test_one_by_one_spotlight_samples_focus() -> None:
    image = np.full((50, 50, 3), 123, np.uint8)
    out = focus_resize(image, (25.0, 25.0), 1.0, 30.0, (1, 1), decay_rate=0.05)
    assert out.shape == (1, 1, 3)
    # out_radius 0 -> radial_scale 0 -> sample at focus (constant 123).
    assert (out == 123).all()
