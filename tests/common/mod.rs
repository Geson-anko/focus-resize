//! Shared helpers for the Rust integration tests (`tests/*.rs`).
//!
//! These tests exercise the pure-logic layer (`_core::foveation` / `_core::grid`
//! / `_core::sampling` / `_core::resize`) directly through the `rlib`, with no
//! pyo3 in the path. Reference values are derived from the NumPy POC
//! (`focus_resize_poc/focus_resize.py`); the derivation is noted at each use.

#![allow(dead_code)]

use ndarray::{Array2, Array3, ArrayD, IxDyn};

/// Synthetic radial scene as an `f64` 2D array, mirroring the POC `radial_scene`
/// brightness ring (`0.5 + 0.5*cos(radius/18)`), scaled to `0..255`. Used as a
/// source image for bilinear / pipeline tests where smooth gradients make
/// interpolation error visible.
pub fn radial_scene_2d(height: usize, width: usize, cx: f64, cy: f64) -> Array2<f64> {
    Array2::from_shape_fn((height, width), |(y, x)| {
        let radius = ((x as f64 - cx).powi(2) + (y as f64 - cy).powi(2)).sqrt();
        let rings = 0.5 + 0.5 * (radius / 18.0).cos();
        (rings * 255.0).round()
    })
}

/// Three-channel variant of [`radial_scene_2d`]: channel 0 = rings, channel 1 =
/// angular spokes, channel 2 = inverse rings, matching the POC stack order.
pub fn radial_scene_3d(height: usize, width: usize, cx: f64, cy: f64) -> Array3<f64> {
    Array3::from_shape_fn((height, width, 3), |(y, x, c)| {
        let dx = x as f64 - cx;
        let dy = y as f64 - cy;
        let radius = (dx * dx + dy * dy).sqrt();
        let angle = dy.atan2(dx);
        match c {
            0 => (0.5 + 0.5 * (radius / 18.0).cos()) * 255.0,
            1 => (0.5 + 0.5 * (angle * 12.0).cos()) * 255.0,
            _ => (1.0 - (0.5 + 0.5 * (radius / 18.0).cos())) * 200.0,
        }
    })
}

/// A small, fully specified `f64` image as a dynamic-dim array, for taps whose
/// expected value is hand-computed in the test.
pub fn small_image_2d() -> ArrayD<f64> {
    // [[ 0, 10, 20],
    //  [30, 40, 50],
    //  [60, 70, 80]]
    ArrayD::from_shape_vec(
        IxDyn(&[3, 3]),
        vec![0.0, 10.0, 20.0, 30.0, 40.0, 50.0, 60.0, 70.0, 80.0],
    )
    .expect("3x3 image")
}
