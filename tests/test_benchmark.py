"""End-to-end throughput benchmark through the binding (spec §7.2/§7.3).

Times ``focus_resize`` (Rust ``_core`` path) on the demo case
(1920x1080 -> 512x512, filling, focus=(1300,400), r=80, R=820) and asserts the
Rust median beats the NumPy POC with margin. The POC is the parity oracle and
the timing baseline; nothing is mocked.
"""

from __future__ import annotations

import time
from typing import Any, Callable

import numpy as np
import pytest
from numpy.typing import NDArray

from focus_resize import focus_resize

DEMO_ARGS: dict[str, Any] = dict(
    focus=(1300.0, 400.0),
    retention_radius=80.0,
    cutoff_radius=820.0,
    out_size=(512, 512),
)

# Non-flaky relative floor: Rust median must be at most this fraction of the
# POC median (the documented target is >= 3x faster, i.e. ratio <= 0.33).
_RATIO_FLOOR = 0.7


def _median_seconds(fn: Callable[[], Any], runs: int = 5) -> float:
    times: list[float] = []
    for _ in range(runs):
        start = time.perf_counter()
        fn()
        times.append(time.perf_counter() - start)
    return float(np.median(times))


@pytest.mark.benchmark
@pytest.mark.parity
@pytest.mark.parametrize("dtype", [np.uint8, np.float32])
def test_throughput_beats_poc(
    benchmark: Any,
    demo_image: NDArray[np.uint8],
    poc_focus_resize: Callable[..., NDArray[Any]],
    dtype: Any,
) -> None:
    image = demo_image.astype(dtype)

    # Sanity: the timed path agrees with the POC before we trust the timing.
    rust_once = focus_resize(image, **DEMO_ARGS)
    poc_once = poc_focus_resize(image, **DEMO_ARGS)
    assert rust_once.shape == poc_once.shape
    if np.issubdtype(np.dtype(dtype), np.integer):
        diff = np.abs(rust_once.astype(np.int64) - poc_once.astype(np.int64))
        assert int(diff.max()) <= 1
    else:
        np.testing.assert_allclose(rust_once, poc_once, rtol=1e-6, atol=1e-6)

    # Measure the Rust binding end-to-end via the benchmark fixture.
    benchmark(lambda: focus_resize(image, **DEMO_ARGS))
    rust_median = benchmark.stats.stats.median

    # Baseline: the POC on the identical input (median over a few runs).
    poc_median = _median_seconds(lambda: poc_focus_resize(image, **DEMO_ARGS))

    assert rust_median < poc_median * _RATIO_FLOOR, (
        f"Rust median {rust_median:.4f}s not clearly below POC "
        f"{poc_median:.4f}s (floor x{_RATIO_FLOOR}); documented target is >=3x"
    )
