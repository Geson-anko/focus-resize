"""Type stub mirroring the Rust ``focus_resize._core`` extension surface.

Kept in sync by hand with the pyo3 ``#[pymodule]`` (pyo3 does not autogenerate
stubs). ``py.typed`` makes pyright trust this file.
"""

from __future__ import annotations

from typing import Any

import numpy as np
from numpy.typing import NDArray

def focus_resize(
    image: NDArray[Any],
    focus: tuple[float, float],
    retention_radius: float,
    cutoff_radius: float,
    out_size: tuple[int, int],
    *,
    decay_rate: float | None = None,
) -> NDArray[Any]: ...
def _build_sampling_grid(
    focus: tuple[float, float],
    retention_radius: float,
    cutoff_radius: float,
    out_size: tuple[int, int],
    *,
    decay_rate: float | None = None,
) -> tuple[
    NDArray[np.float64],
    NDArray[np.float64],
    NDArray[np.bool_],
    ExponentialFoveation,
]: ...

class ExponentialFoveation:
    """Exponential-decay radial foveation map (frozen)."""

    def __init__(
        self,
        retention_radius: float,
        cutoff_radius: float,
        decay_rate: float,
    ) -> None: ...
    @classmethod
    def filling(
        cls,
        retention_radius: float,
        cutoff_radius: float,
        out_half_diagonal: float,
    ) -> ExponentialFoveation: ...
    def to_source_distance(
        self, out_radius: NDArray[np.float64]
    ) -> NDArray[np.float64]: ...
    def to_out_radius(
        self, source_distance: NDArray[np.float64]
    ) -> NDArray[np.float64]: ...
    @property
    def retention_radius(self) -> float: ...
    @property
    def cutoff_radius(self) -> float: ...
    @property
    def decay_rate(self) -> float: ...
