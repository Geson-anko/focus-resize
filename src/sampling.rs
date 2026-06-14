//! Pure bilinear sampler with out-of-bounds taps treated as 0.
//!
//! Operates on an f64 source (the binding converts dtype -> f64 first). Supports
//! 2-D `(H, W)` and 3-D `(H, W, C)` sources. Mirrors the POC `_bilinear_sample`
//! exactly, including the clip-then-mask tap order required for bit parity.

use ndarray::parallel::prelude::*;
use ndarray::{Array2, Array3, ArrayD, ArrayView2, ArrayViewD, Axis, IxDyn};

/// Bilinear-sample `image` at the given output sample coordinates.
///
/// `sample_x` / `sample_y` are shape `(out_h, out_w)`. Output is
/// `(out_h, out_w)` for a 2-D source or `(out_h, out_w, C)` for a 3-D source.
/// Out-of-bounds taps contribute 0. Parallelized by output row.
pub fn bilinear_sample(
    image: ArrayViewD<f64>,
    sample_x: ArrayView2<f64>,
    sample_y: ArrayView2<f64>,
) -> ArrayD<f64> {
    let height = image.shape()[0] as isize;
    let width = image.shape()[1] as isize;
    let (out_h, out_w) = sample_x.dim();

    match image.ndim() {
        2 => {
            let src = image
                .view()
                .into_dimensionality::<ndarray::Ix2>()
                .expect("2-D image view");
            let mut out = Array2::<f64>::zeros((out_h, out_w));
            out.axis_iter_mut(Axis(0))
                .into_par_iter()
                .enumerate()
                .for_each(|(row, mut out_row)| {
                    for col in 0..out_w {
                        let sx = sample_x[(row, col)];
                        let sy = sample_y[(row, col)];
                        out_row[col] = sample_pixel_2d(&src, width, height, sx, sy);
                    }
                });
            out.into_dimensionality::<IxDyn>().unwrap()
        }
        3 => {
            let channels = image.shape()[2];
            let src = image
                .view()
                .into_dimensionality::<ndarray::Ix3>()
                .expect("3-D image view");
            let mut out = Array3::<f64>::zeros((out_h, out_w, channels));
            out.axis_iter_mut(Axis(0))
                .into_par_iter()
                .enumerate()
                .for_each(|(row, mut out_row)| {
                    for col in 0..out_w {
                        let sx = sample_x[(row, col)];
                        let sy = sample_y[(row, col)];
                        let mut out_px = out_row.index_axis_mut(Axis(0), col);
                        sample_pixel_3d(
                            &src,
                            width,
                            height,
                            sx,
                            sy,
                            out_px.as_slice_mut().expect("contiguous channel slice"),
                        );
                    }
                });
            out.into_dimensionality::<IxDyn>().unwrap()
        }
        other => panic!("bilinear_sample expects a 2-D or 3-D image, got ndim={other}"),
    }
}

/// Clip an integer tap index into `[0, width) x [0, height)` for a valid read,
/// returning the clamped `(col, row)` plus whether the original index was inside.
/// The clip-then-mask order (read a clamped pixel, then zero if it was outside)
/// is required for bit parity with the POC.
#[inline]
fn clip_index(width: isize, height: isize, ix: isize, iy: isize) -> (bool, usize, usize) {
    let inside = ix >= 0 && ix < width && iy >= 0 && iy < height;
    let cx = ix.clamp(0, width - 1) as usize;
    let cy = iy.clamp(0, height - 1) as usize;
    (inside, cx, cy)
}

/// `inside & clipped-read` for one integer tap on a 2-D source.
#[inline]
fn tap_2d(src: &ArrayView2<f64>, width: isize, height: isize, ix: isize, iy: isize) -> f64 {
    let (inside, cx, cy) = clip_index(width, height, ix, iy);
    if inside {
        src[(cy, cx)]
    } else {
        0.0
    }
}

#[inline]
fn sample_pixel_2d(src: &ArrayView2<f64>, width: isize, height: isize, sx: f64, sy: f64) -> f64 {
    let x0 = sx.floor() as isize;
    let y0 = sy.floor() as isize;
    let frac_x = sx - x0 as f64;
    let frac_y = sy - y0 as f64;

    let top = tap_2d(src, width, height, x0, y0) * (1.0 - frac_x)
        + tap_2d(src, width, height, x0 + 1, y0) * frac_x;
    let bottom = tap_2d(src, width, height, x0, y0 + 1) * (1.0 - frac_x)
        + tap_2d(src, width, height, x0 + 1, y0 + 1) * frac_x;
    top * (1.0 - frac_y) + bottom * frac_y
}

/// Read one channel from an integer tap on a 3-D source (clip-then-mask).
#[inline]
fn tap_3d(
    src: &ndarray::ArrayView3<f64>,
    width: isize,
    height: isize,
    ix: isize,
    iy: isize,
    ch: usize,
) -> f64 {
    let (inside, cx, cy) = clip_index(width, height, ix, iy);
    if inside {
        src[(cy, cx, ch)]
    } else {
        0.0
    }
}

#[inline]
fn sample_pixel_3d(
    src: &ndarray::ArrayView3<f64>,
    width: isize,
    height: isize,
    sx: f64,
    sy: f64,
    out: &mut [f64],
) {
    let x0 = sx.floor() as isize;
    let y0 = sy.floor() as isize;
    let frac_x = sx - x0 as f64;
    let frac_y = sy - y0 as f64;

    // Mirror the POC's top/bottom intermediate structure per channel so the FP
    // evaluation order matches the 2-D path and the reference.
    for (ch, out_ch) in out.iter_mut().enumerate() {
        let top = tap_3d(src, width, height, x0, y0, ch) * (1.0 - frac_x)
            + tap_3d(src, width, height, x0 + 1, y0, ch) * frac_x;
        let bottom = tap_3d(src, width, height, x0, y0 + 1, ch) * (1.0 - frac_x)
            + tap_3d(src, width, height, x0 + 1, y0 + 1, ch) * frac_x;
        *out_ch = top * (1.0 - frac_y) + bottom * frac_y;
    }
}
