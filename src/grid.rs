//! Pure sampling-grid construction: for each output pixel, the source-image
//! coordinate to sample from (inverse radial map) plus the cutoff `kept` mask.
//!
//! No pyo3 in signatures; `tests/*.rs` exercise this via `use _core::grid::...`.

use ndarray::parallel::prelude::*;
use ndarray::{Array2, ArrayD, Axis, IxDyn};

use crate::foveation::{ExponentialFoveation, FoveationError};

/// Tolerance added to the cutoff when deciding `kept` (keeps pixels exactly at
/// the cutoff). Carried verbatim from the POC.
const KEPT_TOLERANCE: f64 = 1e-6;

/// Guard radius below which the center-collapse path is taken to avoid 0/0.
/// Carried verbatim from the POC.
const CENTER_GUARD: f64 = 1e-12;

/// Owned 2-D grid arrays, all shape `(out_h, out_w)`.
pub struct GridArrays {
    pub sample_x: ArrayD<f64>,
    pub sample_y: ArrayD<f64>,
    pub kept: ArrayD<bool>,
}

/// Build the inverse-mapping sampling grid for an `out_size = (out_w, out_h)`
/// output, plus the foveation profile used.
///
/// Filling mode (`decay_rate is None`) solves the decay rate so the output
/// half-diagonal corresponds to `R`. Spotlight mode (`decay_rate` given)
/// requires `r < R` and rejects beyond `R`.
///
/// Parallelized by output row (per-row writes are disjoint); deterministic.
pub fn build_sampling_grid(
    focus: (f64, f64),
    retention_radius: f64,
    cutoff_radius: f64,
    out_size: (usize, usize),
    decay_rate: Option<f64>,
) -> Result<(GridArrays, ExponentialFoveation), FoveationError> {
    let (out_w, out_h) = out_size;
    let center_x = (out_w as f64 - 1.0) / 2.0;
    let center_y = (out_h as f64 - 1.0) / 2.0;
    let out_half_diagonal = center_x.hypot(center_y);

    let foveation = match decay_rate {
        None => ExponentialFoveation::filling(retention_radius, cutoff_radius, out_half_diagonal)?,
        Some(beta) => {
            // Spotlight precondition `r < R`. Using `partial_cmp(...) != Some(Less)`
            // preserves the POC's NaN semantics (`not r < R` is true when either is
            // NaN, since NaN comparisons are false) while satisfying clippy.
            if retention_radius.partial_cmp(&cutoff_radius) != Some(std::cmp::Ordering::Less) {
                return Err(FoveationError::SpotlightPrecondition {
                    retention_radius,
                    cutoff_radius,
                });
            }
            ExponentialFoveation::new(retention_radius, cutoff_radius, beta)
        }
    };

    let (focus_x, focus_y) = focus;

    let mut sample_x = Array2::<f64>::zeros((out_h, out_w));
    let mut sample_y = Array2::<f64>::zeros((out_h, out_w));
    let mut kept = Array2::<bool>::default((out_h, out_w));

    // Each output row is independent: read-only foveation, disjoint per-row writes.
    sample_x
        .axis_iter_mut(Axis(0))
        .into_par_iter()
        .zip(sample_y.axis_iter_mut(Axis(0)).into_par_iter())
        .zip(kept.axis_iter_mut(Axis(0)).into_par_iter())
        .enumerate()
        .for_each(|(row, ((mut sx_row, mut sy_row), mut kept_row))| {
            let offset_y = row as f64 - center_y;
            for col in 0..out_w {
                let offset_x = col as f64 - center_x;
                let out_radius = offset_x.hypot(offset_y);
                let source_distance = foveation.to_source_distance_scalar(out_radius);
                let radial_scale = if out_radius > CENTER_GUARD {
                    source_distance / out_radius
                } else {
                    0.0
                };
                sx_row[col] = focus_x + offset_x * radial_scale;
                sy_row[col] = focus_y + offset_y * radial_scale;
                kept_row[col] = source_distance <= cutoff_radius + KEPT_TOLERANCE;
            }
        });

    let grid = GridArrays {
        sample_x: sample_x.into_dimensionality::<IxDyn>().unwrap(),
        sample_y: sample_y.into_dimensionality::<IxDyn>().unwrap(),
        kept: kept.into_dimensionality::<IxDyn>().unwrap(),
    };
    Ok((grid, foveation))
}
