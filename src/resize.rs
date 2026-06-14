//! Pure focus-resize pipeline (f64 throughout) plus the dtype-restore rule.
//!
//! No pyo3 in signatures; `tests/*.rs` exercise this via `use _core::resize::...`.

use ndarray::{ArrayD, ArrayViewD, ArrayViewMutD, Axis};

use crate::foveation::FoveationError;
use crate::grid::build_sampling_grid;
use crate::sampling::bilinear_sample;

/// Run the full foveated-resize pipeline on an f64 source, returning the f64
/// output (dtype restore is applied by the binding via [`RestoreDtype`]).
///
/// 1. build the inverse-mapping grid, 2. bilinear-sample (OOB = 0),
/// 3. zero out pixels rejected by the cutoff (`kept`).
pub fn focus_resize_pipeline(
    image: ArrayViewD<f64>,
    focus: (f64, f64),
    retention_radius: f64,
    cutoff_radius: f64,
    out_size: (usize, usize),
    decay_rate: Option<f64>,
) -> Result<ArrayD<f64>, FoveationError> {
    let (grid, _foveation) =
        build_sampling_grid(focus, retention_radius, cutoff_radius, out_size, decay_rate)?;

    let sample_x = grid
        .sample_x
        .view()
        .into_dimensionality::<ndarray::Ix2>()
        .expect("2-D sample_x");
    let sample_y = grid
        .sample_y
        .view()
        .into_dimensionality::<ndarray::Ix2>()
        .expect("2-D sample_y");

    let mut sampled = bilinear_sample(image, sample_x, sample_y);

    apply_kept_mask(&mut sampled, &grid.kept);
    Ok(sampled)
}

/// Zero out rejected pixels in place, broadcasting `kept` over a channel axis.
fn apply_kept_mask(sampled: &mut ArrayD<f64>, kept: &ArrayD<bool>) {
    match sampled.ndim() {
        2 => zero_rejected(sampled.view_mut(), kept),
        3 => {
            let channels = sampled.shape()[2];
            for ch in 0..channels {
                zero_rejected(sampled.index_axis_mut(Axis(2), ch), kept);
            }
        }
        other => panic!("focus_resize_pipeline expects a 2-D or 3-D image, got ndim={other}"),
    }
}

/// Set entries of `plane` to 0 wherever the aligned `kept` mask is false.
fn zero_rejected(mut plane: ArrayViewMutD<f64>, kept: &ArrayD<bool>) {
    ndarray::Zip::from(&mut plane)
        .and(kept)
        .for_each(|v, &keep| {
            if !keep {
                *v = 0.0;
            }
        });
}

/// Restore an f64 result value to the target dtype, mirroring the POC
/// `_restore_dtype`: integers are round-half-to-even then clipped to the dtype
/// range; floats pass through (narrowing cast for f32).
pub trait RestoreDtype: Copy {
    fn restore(value: f64) -> Self;
}

/// Round-half-to-even then saturate to `[min, max]`. Matches `np.rint` + clip.
#[inline]
fn rint_clip(value: f64, min: f64, max: f64) -> f64 {
    let rounded = round_half_to_even(value);
    rounded.clamp(min, max)
}

/// Round to nearest, ties to even (banker's rounding), matching `np.rint`.
#[inline]
fn round_half_to_even(value: f64) -> f64 {
    let floor = value.floor();
    let diff = value - floor;
    if diff < 0.5 {
        floor
    } else if diff > 0.5 {
        floor + 1.0
    } else {
        // Exactly halfway: pick the even neighbor.
        if (floor as i64) % 2 == 0 {
            floor
        } else {
            floor + 1.0
        }
    }
}

impl RestoreDtype for u8 {
    #[inline]
    fn restore(value: f64) -> Self {
        rint_clip(value, u8::MIN as f64, u8::MAX as f64) as u8
    }
}

impl RestoreDtype for u16 {
    #[inline]
    fn restore(value: f64) -> Self {
        rint_clip(value, u16::MIN as f64, u16::MAX as f64) as u16
    }
}

impl RestoreDtype for f32 {
    #[inline]
    fn restore(value: f64) -> Self {
        value as f32
    }
}

impl RestoreDtype for f64 {
    #[inline]
    fn restore(value: f64) -> Self {
        value
    }
}
