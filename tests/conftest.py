"""Shared pytest fixtures for the focus_resize Python test suite.

Provides real numpy arrays, a radial synthetic scene (POC ``radial_scene``
style), and the NumPy POC loaded directly as the parity oracle. Nothing here is
mocked: numpy, the ``focus_resize._core`` extension, and the POC are all real.
"""

from __future__ import annotations

import importlib.util
import sys
from collections.abc import Callable
from pathlib import Path
from types import ModuleType
from typing import Any

import numpy as np
import pytest
from numpy.typing import NDArray

_REPO_ROOT = Path(__file__).resolve().parent.parent
_POC_DIR = _REPO_ROOT / "focus_resize_poc"


def _load_poc() -> ModuleType:
    """Import the NumPy POC `focus_resize.py` under a private module name.

    Loaded from an explicit path so it never collides with the installed
    `focus_resize` package; the POC is a test-only reference oracle.
    """
    spec = importlib.util.spec_from_file_location(
        "_poc_focus_resize", _POC_DIR / "focus_resize.py"
    )
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    # Ensure the POC's own absolute imports (numpy) resolve normally.
    sys.modules.setdefault("_poc_focus_resize", module)
    spec.loader.exec_module(module)
    return module


@pytest.fixture(scope="session")
def poc() -> ModuleType:
    """The NumPy POC module (parity oracle)."""
    return _load_poc()


@pytest.fixture(scope="session")
def poc_focus_resize(poc: ModuleType) -> Callable[..., NDArray[Any]]:
    """POC `focus_resize` callable (reference output)."""
    return poc.focus_resize


@pytest.fixture(scope="session")
def poc_build_sampling_grid(poc: ModuleType) -> Callable[..., Any]:
    """POC `build_sampling_grid` callable (reference grid)."""
    return poc.build_sampling_grid


def _radial_scene(
    width: int, height: int, cx: float, cy: float, *, with_grid: bool = False
) -> NDArray[np.uint8]:
    """POC-style radial scene: concentric rings + angular spokes (uint8 RGB)."""
    ys, xs = np.mgrid[0:height, 0:width]
    radius = np.hypot(xs - cx, ys - cy)
    angle = np.arctan2(ys - cy, xs - cx)
    rings = 0.5 + 0.5 * np.cos(radius / 18.0)
    spokes = 0.5 + 0.5 * np.cos(angle * 12.0)
    image = np.stack([rings * 255, spokes * 255, (1 - rings) * 200], axis=-1).astype(
        np.uint8
    )
    if with_grid:
        mask = (xs % 50 == 0) | (ys % 50 == 0)
        image[mask] = (255, 255, 255)
    return image


@pytest.fixture(scope="session")
def demo_image() -> NDArray[np.uint8]:
    """The README/benchmark demo source: 1920x1080 uint8 RGB radial scene."""
    return _radial_scene(1920, 1080, 960.0, 540.0)


@pytest.fixture
def scene_factory() -> Callable[..., NDArray[np.uint8]]:
    """Factory fixture producing ad-hoc radial scenes inside a test.

    Returns a callable ``(width, height, cx, cy, *, with_grid=False)`` so tests
    can build the exact source they need without a module-level helper import.
    """

    def _make(
        width: int, height: int, cx: float, cy: float, *, with_grid: bool = False
    ) -> NDArray[np.uint8]:
        return _radial_scene(width, height, cx, cy, with_grid=with_grid)

    return _make
