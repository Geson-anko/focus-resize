"""Foveated focus resize.

Keep the neighborhood of a focus point ``P`` at 1:1 scale and exponentially
compress the periphery (rejecting beyond the cutoff radius), then crop to a
target size. The radial profile (:class:`ExponentialFoveation`) is separated
from image resampling (:func:`focus_resize` / :func:`build_sampling_grid`) so the
latter can produce a differentiable grid for e.g. ``torch.nn.functional.grid_sample``.

The heavy work runs in the Rust extension ``focus_resize._core``; this module is
a thin wrapper that re-exports the native functions and packs the raw grid arrays
into the :class:`SamplingGrid` dataclass.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

# `_build_sampling_grid` is private to the `_core` extension by design; the public
# `build_sampling_grid` wrapper below packs its raw arrays into `SamplingGrid`.
from focus_resize._core import (
    ExponentialFoveation,
    _build_sampling_grid,  # pyright: ignore[reportPrivateUsage]
    focus_resize as _focus_resize,
)

if TYPE_CHECKING:
    import numpy as np
    from numpy.typing import NDArray

    type FloatArray = NDArray[np.float64]
    type BoolArray = NDArray[np.bool_]

type Point = tuple[float, float]  # (x, y) pixel coords; x = column, y = row
type Size = tuple[int, int]  # (width, height)

__all__ = [
    "focus_resize",
    "build_sampling_grid",
    "ExponentialFoveation",
    "SamplingGrid",
    "Point",
    "Size",
]


@dataclass(frozen=True, slots=True)
class SamplingGrid:
    """Inverse-mapping sample coordinates and the cutoff rejection mask.

    ``sample_x`` / ``sample_y`` are source-image pixel coordinates. Pixels where
    ``kept`` is ``False`` lie outside the cutoff radius (rejected, zero-filled).
    For PyTorch, normalize the coordinates to ``[-1, 1]`` and multiply by
    ``kept`` as a mask.

    Attributes:
        sample_x: Source-image x (column) sample coords, shape ``(out_h, out_w)``.
        sample_y: Source-image y (row) sample coords, shape ``(out_h, out_w)``.
        kept: ``True`` where the sample is inside the cutoff, shape ``(out_h, out_w)``.
        foveation: The radial profile used to build the grid.
    """

    sample_x: FloatArray
    sample_y: FloatArray
    kept: BoolArray
    foveation: ExponentialFoveation


def focus_resize[Scalar: np.generic](
    image: NDArray[Scalar],
    focus: Point,
    retention_radius: float,
    cutoff_radius: float,
    out_size: Size,
    *,
    decay_rate: float | None = None,
) -> NDArray[Scalar]:
    """Keep ``P`` at 1:1, compress the periphery, and crop to ``out_size``.

    The input dtype is preserved (integers are rounded and saturated). See
    :func:`build_sampling_grid` for the argument semantics.

    Args:
        image: Source image ``(H, W)`` or ``(H, W, C)``; dtype one of
            ``uint8`` / ``uint16`` / ``float32`` / ``float64``.
        focus: Focus point ``P = (x, y)`` (x = column, y = row).
        retention_radius: 1:1 retention radius ``r`` [source px].
        cutoff_radius: Rejection radius ``R`` [source px].
        out_size: Output size ``(width, height)``.
        decay_rate: Decay rate ``beta``. ``None`` selects filling mode (``R``
            maps to the output half-diagonal); a value selects spotlight mode
            (beyond ``R`` is rejected).

    Returns:
        The resized image, same dtype and ndim as ``image``; shape
        ``(out_h, out_w)`` for 2D input or ``(out_h, out_w, C)`` for 3D input.

    Raises:
        TypeError: ``image`` is not one of the supported dtypes (``uint8`` /
            ``uint16`` / ``float32`` / ``float64``); dtypes are never silently cast.
        ValueError: ``image`` is neither 2D nor 3D, or a mode precondition fails
            (filling: ``retention_radius < output half-diagonal < cutoff_radius``;
            spotlight: ``retention_radius < cutoff_radius``).

    Example:
        >>> out = focus_resize(img, focus=(1300, 400), retention_radius=80,
        ...                    cutoff_radius=820, out_size=(512, 512))
    """
    return _focus_resize(
        image,
        focus,
        retention_radius,
        cutoff_radius,
        out_size,
        decay_rate=decay_rate,
    )


def build_sampling_grid(
    focus: Point,
    retention_radius: float,
    cutoff_radius: float,
    out_size: Size,
    *,
    decay_rate: float | None = None,
) -> SamplingGrid:
    """Build the source-image sample coordinates for each output grid point.

    Args:
        focus: Focus point ``P = (x, y)`` (x = column, y = row).
        retention_radius: 1:1 retention radius ``r`` [source px].
        cutoff_radius: Rejection radius ``R`` [source px].
        out_size: Output size ``(width, height)``.
        decay_rate: Decay rate ``beta``. ``None`` selects filling mode (``R``
            maps to the output corner); a value makes it spotlight-like, with
            everything beyond ``R`` rejected.

    Returns:
        A :class:`SamplingGrid` with the sample coordinates, the ``kept`` mask,
        and the :class:`ExponentialFoveation` used to build it.

    Raises:
        ValueError: A mode precondition fails (filling:
            ``retention_radius < output half-diagonal < cutoff_radius``, where the
            half-diagonal is derived from ``out_size``; spotlight:
            ``retention_radius < cutoff_radius``). Non-finite radii also fail these
            comparisons and raise.
    """
    sample_x, sample_y, kept, foveation = _build_sampling_grid(
        focus,
        retention_radius,
        cutoff_radius,
        out_size,
        decay_rate=decay_rate,
    )
    return SamplingGrid(
        sample_x=sample_x,
        sample_y=sample_y,
        kept=kept,
        foveation=foveation,
    )
