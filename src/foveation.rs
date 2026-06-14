//! Pure radial foveation profile: the exponential-decay forward/inverse maps and
//! the bisection solver for the filling-mode decay rate.
//!
//! This module carries no pyo3 in its signatures (ndarray / slices / f64 only)
//! so `tests/*.rs` can exercise it directly via `use _core::foveation::...`.

use ndarray::{ArrayD, ArrayViewD};

/// Number of bisection iterations for the filling-mode decay-rate solve.
///
/// Fixed to match the POC `_solve_decay_rate(iterations=100)`; this is part of
/// the parity contract (same iteration count yields bit-identical beta).
const SOLVE_ITERATIONS: usize = 100;

/// Errors from the mode preconditions. Mapped to `PyValueError` by the binding.
#[derive(Debug, Clone, PartialEq)]
pub enum FoveationError {
    /// Filling-mode precondition `r < target_out_radius < R` violated.
    FillingPrecondition {
        retention_radius: f64,
        target_out_radius: f64,
        cutoff_radius: f64,
    },
    /// Spotlight-mode precondition `r < R` violated.
    SpotlightPrecondition {
        retention_radius: f64,
        cutoff_radius: f64,
    },
}

impl FoveationError {
    /// English message conveying the required ordering and the offending values.
    pub fn message(&self) -> String {
        match self {
            FoveationError::FillingPrecondition {
                retention_radius,
                target_out_radius,
                cutoff_radius,
            } => format!(
                "retention_radius < target_out_radius < cutoff_radius required: \
                 r={retention_radius}, target={target_out_radius}, R={cutoff_radius}"
            ),
            FoveationError::SpotlightPrecondition {
                retention_radius,
                cutoff_radius,
            } => format!(
                "retention_radius < cutoff_radius required: \
                 r={retention_radius}, R={cutoff_radius}"
            ),
        }
    }
}

impl std::fmt::Display for FoveationError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(&self.message())
    }
}

impl std::error::Error for FoveationError {}

/// Exponential-decay radial foveation map (a pure 1-D radius mapping).
///
/// Keeps a disk of radius `retention_radius` at 1:1 scale and compresses the
/// periphery with decay rate `decay_rate`, rejecting beyond `cutoff_radius`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ExponentialFoveation {
    retention_radius: f64,
    cutoff_radius: f64,
    decay_rate: f64,
}

impl ExponentialFoveation {
    /// Construct from the three radial parameters directly.
    pub fn new(retention_radius: f64, cutoff_radius: f64, decay_rate: f64) -> ExponentialFoveation {
        ExponentialFoveation {
            retention_radius,
            cutoff_radius,
            decay_rate,
        }
    }

    /// Filling mode: solve the decay rate so `R` maps to `out_half_diagonal`.
    pub fn filling(
        retention_radius: f64,
        cutoff_radius: f64,
        out_half_diagonal: f64,
    ) -> Result<ExponentialFoveation, FoveationError> {
        let decay_rate = solve_decay_rate(retention_radius, cutoff_radius, out_half_diagonal)?;
        Ok(ExponentialFoveation::new(
            retention_radius,
            cutoff_radius,
            decay_rate,
        ))
    }

    pub fn retention_radius(&self) -> f64 {
        self.retention_radius
    }

    pub fn cutoff_radius(&self) -> f64 {
        self.cutoff_radius
    }

    pub fn decay_rate(&self) -> f64 {
        self.decay_rate
    }

    /// Inverse map f: output radius rho -> source distance d.
    ///
    /// `rho <= r` returns `rho`; else `r - ln(clip(1 - beta(rho - r), 1e-12, +inf)) / beta`.
    pub fn to_source_distance_scalar(&self, out_radius: f64) -> f64 {
        let r = self.retention_radius;
        let beta = self.decay_rate;
        if out_radius <= r {
            out_radius
        } else {
            let inner = (1.0 - beta * (out_radius - r)).max(1e-12);
            r - inner.ln() / beta
        }
    }

    /// Forward map G: source distance d -> output radius rho.
    ///
    /// `d <= r` returns `d`; else `r - expm1(-beta(d - r)) / beta`.
    pub fn to_out_radius_scalar(&self, source_distance: f64) -> f64 {
        let r = self.retention_radius;
        let beta = self.decay_rate;
        if source_distance <= r {
            source_distance
        } else {
            r - (-beta * (source_distance - r)).exp_m1() / beta
        }
    }

    /// Apply the inverse map f elementwise, preserving the input shape.
    pub fn to_source_distance_array(&self, out_radius: ArrayViewD<f64>) -> ArrayD<f64> {
        out_radius.mapv(|rho| self.to_source_distance_scalar(rho))
    }

    /// Apply the forward map G elementwise, preserving the input shape.
    pub fn to_out_radius_array(&self, source_distance: ArrayViewD<f64>) -> ArrayD<f64> {
        source_distance.mapv(|d| self.to_out_radius_scalar(d))
    }
}

/// Solve `G(R) = target_out_radius` for `beta > 0` by bisection.
///
/// With `span = R - r` and `target = target_out_radius - r`,
/// `phi(beta) = (1 - exp(-beta*span)) / beta` is monotonically decreasing in
/// beta, so `phi(beta) = target` has a unique root for `0 < target < span`.
/// Mirrors the POC `_solve_decay_rate` exactly (constants, iteration count).
pub fn solve_decay_rate(
    retention_radius: f64,
    cutoff_radius: f64,
    target_out_radius: f64,
) -> Result<f64, FoveationError> {
    let span = cutoff_radius - retention_radius;
    let target = target_out_radius - retention_radius;
    // NaN-bearing comparisons are false, so non-finite radii fail this guard.
    if !(0.0 < target && target < span) {
        return Err(FoveationError::FillingPrecondition {
            retention_radius,
            target_out_radius,
            cutoff_radius,
        });
    }

    // phi(beta) = -expm1(-beta*span) / beta == (1 - exp(-beta*span)) / beta.
    let phi = |beta: f64| -(-beta * span).exp_m1() / beta;

    let mut low = 1e-8;
    let mut high = 1.0;
    while phi(high) > target {
        high *= 2.0;
    }
    for _ in 0..SOLVE_ITERATIONS {
        let mid = 0.5 * (low + high);
        if phi(mid) > target {
            low = mid;
        } else {
            high = mid;
        }
    }
    Ok(0.5 * (low + high))
}
