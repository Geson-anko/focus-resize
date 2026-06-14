"""Integration + parity tests for the public ``ExponentialFoveation``.

Exercises the Rust ``#[pyclass]`` through real numpy float64 arrays and compares
against the NumPy POC (parity oracle). The radial maps and bisection solver run
natively; we verify behavior and parity, not field round-trips.
"""

from __future__ import annotations

from types import ModuleType

import numpy as np
import pytest

from focus_resize import ExponentialFoveation


def test_to_source_distance_matches_poc(poc: ModuleType) -> None:
    fov = ExponentialFoveation(10.0, 400.0, 0.034129488082953616)
    poc_fov = poc.ExponentialFoveation(10.0, 400.0, 0.034129488082953616)
    out_radius = np.linspace(0.0, 38.0, 40)
    np.testing.assert_allclose(
        fov.to_source_distance(out_radius),
        poc_fov.to_source_distance(out_radius),
        atol=1e-9,
        rtol=0.0,
    )


def test_to_out_radius_matches_poc(poc: ModuleType) -> None:
    fov = ExponentialFoveation(10.0, 400.0, 0.034129488082953616)
    poc_fov = poc.ExponentialFoveation(10.0, 400.0, 0.034129488082953616)
    distance = np.linspace(0.0, 120.0, 50)
    np.testing.assert_allclose(
        fov.to_out_radius(distance),
        poc_fov.to_out_radius(distance),
        atol=1e-9,
        rtol=0.0,
    )


def test_maps_preserve_input_shape() -> None:
    fov = ExponentialFoveation(10.0, 400.0, 0.03)
    out_radius = np.linspace(0.0, 30.0, 12).reshape(3, 4)
    assert fov.to_source_distance(out_radius).shape == (3, 4)
    assert fov.to_out_radius(out_radius).shape == (3, 4)


def test_filling_solves_beta_matching_poc(poc: ModuleType) -> None:
    # 512x512 demo: out half-diagonal = hypot(255.5, 255.5).
    half_diag = float(np.hypot(255.5, 255.5))
    fov = ExponentialFoveation.filling(80.0, 820.0, half_diag)
    poc_fov = poc.ExponentialFoveation.filling(80.0, 820.0, half_diag)
    assert fov.decay_rate == pytest.approx(poc_fov.decay_rate, abs=1e-9)


def test_filling_closes_filling_condition() -> None:
    # G(R) must equal the target out half-diagonal in filling mode.
    half_diag = float(np.hypot(255.5, 255.5))
    fov = ExponentialFoveation.filling(80.0, 820.0, half_diag)
    g_at_cutoff = float(fov.to_out_radius(np.array([820.0]))[0])
    assert g_at_cutoff == pytest.approx(half_diag, abs=1e-6)


def test_roundtrip_inverse_of_forward() -> None:
    # f(G(d)) ~ d to ~1e-13 inside the well-posed domain d in [r, R).
    half_diag = float(np.hypot(255.5, 255.5))
    fov = ExponentialFoveation.filling(80.0, 820.0, half_diag)
    d = np.linspace(80.0, 819.0, 200)
    np.testing.assert_allclose(
        fov.to_source_distance(fov.to_out_radius(d)), d, atol=1e-12, rtol=0.0
    )


def test_filling_precondition_raises_value_error() -> None:
    # half-diagonal below retention radius: cannot fill.
    with pytest.raises(ValueError):
        ExponentialFoveation.filling(100.0, 400.0, 5.0)
