"""Public API contract pins (spec §1).

These are contract pins, NOT behavior tests: they fix the public names,
signatures, keyword-only markers, dataclass fields, and type aliases that
external callers depend on (Hyrum's-law mitigation per the testing strategy).
They intentionally avoid asserting behavior.
"""

from __future__ import annotations

import inspect

import pytest

import focus_resize as pkg
from focus_resize import (
    ExponentialFoveation,
    Point,
    SamplingGrid,
    Size,
    build_sampling_grid,
    focus_resize,
)

pytestmark = pytest.mark.api_contract


def test_all_exports_exact() -> None:
    # Contract pin: the public surface is exactly these six names.
    assert set(pkg.__all__) == {
        "focus_resize",
        "build_sampling_grid",
        "ExponentialFoveation",
        "SamplingGrid",
        "Point",
        "Size",
    }


def test_focus_resize_signature() -> None:
    # Contract pin: name order, keyword-only decay_rate, its default.
    sig = inspect.signature(focus_resize)
    params = list(sig.parameters.values())
    assert [p.name for p in params] == [
        "image",
        "focus",
        "retention_radius",
        "cutoff_radius",
        "out_size",
        "decay_rate",
    ]
    decay = sig.parameters["decay_rate"]
    assert decay.kind is inspect.Parameter.KEYWORD_ONLY
    assert decay.default is None


def test_build_sampling_grid_signature() -> None:
    sig = inspect.signature(build_sampling_grid)
    assert [p.name for p in sig.parameters.values()] == [
        "focus",
        "retention_radius",
        "cutoff_radius",
        "out_size",
        "decay_rate",
    ]
    decay = sig.parameters["decay_rate"]
    assert decay.kind is inspect.Parameter.KEYWORD_ONLY
    assert decay.default is None


def test_exponential_foveation_constructor_signature() -> None:
    sig = inspect.signature(ExponentialFoveation)
    assert [p.name for p in sig.parameters.values()] == [
        "retention_radius",
        "cutoff_radius",
        "decay_rate",
    ]


def test_exponential_foveation_public_methods_exist() -> None:
    # Contract pin: the documented public surface of the class.
    assert hasattr(ExponentialFoveation, "filling")
    for name in ("to_source_distance", "to_out_radius"):
        assert callable(getattr(ExponentialFoveation, name))
    for prop in ("retention_radius", "cutoff_radius", "decay_rate"):
        assert hasattr(ExponentialFoveation, prop)


def test_sampling_grid_fields() -> None:
    # Contract pin: the dataclass field order/names of the public aggregate.
    fields = SamplingGrid.__dataclass_fields__
    assert list(fields.keys()) == ["sample_x", "sample_y", "kept", "foveation"]


def test_type_aliases_are_exported() -> None:
    # Point / Size are part of __all__ and resolvable. Their definition as
    # tuple[...] aliases is pinned structurally where introspectable.
    assert Point is not None
    assert Size is not None
