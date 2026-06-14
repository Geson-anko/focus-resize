//! Pure-logic unit + parity tests for `_core::resize`.
//!
//! Covers the full f64 pipeline (`focus_resize_pipeline`) and the dtype-restore
//! semantics (round-half-to-even + saturate for integers, passthrough for
//! floats). Restore is tested via the `RestoreDtype` trait surface; see the
//! handoff note for the assumed signature.

mod common;

use approx::assert_abs_diff_eq;
use ndarray::ArrayD;

use _core::resize::{focus_resize_pipeline, RestoreDtype};

use common::{radial_scene_2d, radial_scene_3d};

/// A constant source resized in filling mode is constant in the interior
/// (no OOB, kept everywhere). POC: focus_resize(full(200,200,100), (100,100),
/// 10, 90, (64,64)) is 100 across the interior.
#[test]
fn pipeline_constant_image_filling() {
    let image = ArrayD::from_elem(ndarray::IxDyn(&[200, 200]), 100.0);
    let out = focus_resize_pipeline(image.view(), (100.0, 100.0), 10.0, 90.0, (64, 64), None)
        .expect("preconditions hold");
    assert_eq!(out.shape(), &[64, 64]);
    // Interior pixels (away from any cutoff edge) equal the constant value.
    for row in 20..44 {
        for col in 20..44 {
            assert_abs_diff_eq!(out[[row, col]], 100.0, epsilon = 1e-9);
        }
    }
}

/// Spotlight mode zeroes pixels beyond the cutoff; the center (sampled at the
/// constant focus) is preserved. POC: corner -> 0, center -> 100.
#[test]
fn pipeline_spotlight_zero_fills_outside_cutoff() {
    let image = ArrayD::from_elem(ndarray::IxDyn(&[200, 200]), 100.0);
    let out = focus_resize_pipeline(image.view(), (100.0, 100.0), 5.0, 20.0, (64, 64), Some(0.1))
        .expect("r < R");
    assert_abs_diff_eq!(out[[0, 0]], 0.0, epsilon = 1e-12);
    assert_abs_diff_eq!(out[[32, 32]], 100.0, epsilon = 1e-9);
}

/// 3D source produces a 3D output with the channel axis preserved.
#[test]
fn pipeline_preserves_channel_axis() {
    let image = radial_scene_3d(120, 120, 60.0, 60.0).into_dyn();
    let out = focus_resize_pipeline(image.view(), (60.0, 60.0), 8.0, 50.0, (32, 32), None)
        .expect("preconditions hold");
    assert_eq!(out.shape(), &[32, 32, 3]);
}

/// 2D radial scene resizes to the requested shape without panicking and stays
/// within the source's value range (bilinear of values in [0, 255]).
#[test]
fn pipeline_2d_radial_scene_shape_and_range() {
    let image = radial_scene_2d(160, 160, 80.0, 80.0).into_dyn();
    let out = focus_resize_pipeline(image.view(), (80.0, 80.0), 10.0, 70.0, (48, 48), None)
        .expect("preconditions hold");
    assert_eq!(out.shape(), &[48, 48]);
    assert!(out.iter().all(|&v| (0.0..=255.0).contains(&v)));
}

/// Pipeline propagates the filling precondition error.
#[test]
fn pipeline_propagates_precondition_error() {
    let image = ArrayD::from_elem(ndarray::IxDyn(&[10, 10]), 1.0);
    // out (4,3): half-diagonal ~1.803; r = 5 violates r < half-diagonal.
    assert!(focus_resize_pipeline(image.view(), (5.0, 5.0), 5.0, 100.0, (4, 3), None).is_err());
}

// ----- dtype restore (round-half-to-even + saturate for ints) --------------

/// Integer restore rounds half-to-even then saturates to the dtype range.
/// Cross-checked with POC `_restore_dtype(..., uint8)`:
///   0.5 -> 0, 1.5 -> 2, 2.5 -> 2, -3 -> 0, 300 -> 255, 254.5 -> 254, 255.4 -> 255
#[test]
fn restore_u8_rounds_half_to_even_and_saturates() {
    let cases: [(f64, u8); 7] = [
        (0.5, 0),
        (1.5, 2),
        (2.5, 2),
        (-3.0, 0),
        (300.0, 255),
        (254.5, 254),
        (255.4, 255),
    ];
    for (value, want) in cases {
        let got: u8 = RestoreDtype::restore(value);
        assert_eq!(got, want, "restore u8 of {value}");
    }
}

/// uint16 saturates at 65535 and rounds half-to-even.
#[test]
fn restore_u16_rounds_and_saturates() {
    assert_eq!(<u16 as RestoreDtype>::restore(0.5), 0);
    assert_eq!(<u16 as RestoreDtype>::restore(2.5), 2);
    assert_eq!(<u16 as RestoreDtype>::restore(70000.0), 65535);
    assert_eq!(<u16 as RestoreDtype>::restore(-1.0), 0);
    assert_eq!(<u16 as RestoreDtype>::restore(123.4), 123);
}

/// Float restore is a passthrough cast (no rounding, no clip). f64 is identity;
/// f32 is the standard narrowing cast.
#[test]
fn restore_float_is_passthrough() {
    assert_eq!(<f64 as RestoreDtype>::restore(123.456), 123.456);
    assert_eq!(<f64 as RestoreDtype>::restore(-7.0), -7.0);
    assert_abs_diff_eq!(<f32 as RestoreDtype>::restore(1.5), 1.5_f32, epsilon = 0.0);
    // A value outside u8 range is NOT clipped for floats.
    assert_eq!(<f64 as RestoreDtype>::restore(300.0), 300.0);
}
