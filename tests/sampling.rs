//! Pure-logic unit + parity tests for `_core::sampling::bilinear_sample`.
//!
//! Reference taps are hand-computed and cross-checked against the POC
//! `_bilinear_sample`. Out-of-bounds taps contribute 0 (clip-then-mask, per
//! spec §2.3).

mod common;

use approx::assert_abs_diff_eq;
use ndarray::{array, ArrayD, IxDyn};

use _core::sampling::bilinear_sample;

use common::small_image_2d;

/// Known 2D taps against a fully specified 3x3 image. Values cross-checked with
/// POC `_bilinear_sample`:
///   (0.5, 0.0) -> midpoint of img[0,0]=0 and img[0,1]=10 = 5.0
///   (1.5, 1.0) -> midpoint of img[1,1]=40 and img[1,2]=50 = 45.0
///   (-0.5, 0.0) -> left tap OOB (0), right tap img[0,0]=0 weighted 0.5 = 0.0
///   (2.5, 2.0) -> left tap img[2,2]=80 weighted 0.5, right tap OOB = 40.0
#[test]
fn bilinear_2d_known_taps() {
    let image = small_image_2d();
    let sample_x = array![[0.5, 1.5, -0.5, 2.5]];
    let sample_y = array![[0.0, 1.0, 0.0, 2.0]];

    let out = bilinear_sample(image.view(), sample_x.view(), sample_y.view());
    assert_eq!(out.shape(), &[1, 4]);

    let flat: Vec<f64> = out.iter().copied().collect();
    let expected = [5.0, 45.0, 0.0, 40.0];
    for (got, want) in flat.iter().zip(expected.iter()) {
        assert_abs_diff_eq!(got, want, epsilon = 1e-12);
    }
}

/// Sampling exactly on an integer pixel returns that pixel (fractions are 0).
#[test]
fn bilinear_exact_pixel() {
    let image = small_image_2d();
    let sample_x = array![[1.0]];
    let sample_y = array![[2.0]];
    let out = bilinear_sample(image.view(), sample_x.view(), sample_y.view());
    // img[2, 1] = 70.
    assert_abs_diff_eq!(out[[0, 0]], 70.0, epsilon = 1e-12);
}

/// A fully out-of-bounds sample contributes 0 (all four taps masked).
#[test]
fn bilinear_out_of_bounds_is_zero() {
    let image = small_image_2d();
    let sample_x = array![[-5.0, 100.0]];
    let sample_y = array![[-5.0, 100.0]];
    let out = bilinear_sample(image.view(), sample_x.view(), sample_y.view());
    assert_abs_diff_eq!(out[[0, 0]], 0.0, epsilon = 1e-12);
    assert_abs_diff_eq!(out[[0, 1]], 0.0, epsilon = 1e-12);
}

/// 3D source: taps read a length-C vector per pixel; bilinear is per channel.
/// 2x2x3 image, sample (0.5, 0.5) is the mean of the four corner pixels per
/// channel. POC reference: center -> [15, 16, 17], exact[0,1] -> [10, 11, 12],
/// OOB -> [0, 0, 0].
#[test]
fn bilinear_3d_per_channel() {
    let image = ArrayD::from_shape_vec(
        IxDyn(&[2, 2, 3]),
        vec![
            0.0, 1.0, 2.0, // [0,0]
            10.0, 11.0, 12.0, // [0,1]
            20.0, 21.0, 22.0, // [1,0]
            30.0, 31.0, 32.0, // [1,1]
        ],
    )
    .expect("2x2x3 image");

    let center = bilinear_sample(image.view(), array![[0.5]].view(), array![[0.5]].view());
    assert_eq!(center.shape(), &[1, 1, 3]);
    assert_abs_diff_eq!(center[[0, 0, 0]], 15.0, epsilon = 1e-12);
    assert_abs_diff_eq!(center[[0, 0, 1]], 16.0, epsilon = 1e-12);
    assert_abs_diff_eq!(center[[0, 0, 2]], 17.0, epsilon = 1e-12);

    let exact = bilinear_sample(image.view(), array![[1.0]].view(), array![[0.0]].view());
    assert_abs_diff_eq!(exact[[0, 0, 0]], 10.0, epsilon = 1e-12);
    assert_abs_diff_eq!(exact[[0, 0, 1]], 11.0, epsilon = 1e-12);
    assert_abs_diff_eq!(exact[[0, 0, 2]], 12.0, epsilon = 1e-12);

    let oob = bilinear_sample(image.view(), array![[-1.0]].view(), array![[-1.0]].view());
    assert_abs_diff_eq!(oob[[0, 0, 0]], 0.0, epsilon = 1e-12);
    assert_abs_diff_eq!(oob[[0, 0, 1]], 0.0, epsilon = 1e-12);
    assert_abs_diff_eq!(oob[[0, 0, 2]], 0.0, epsilon = 1e-12);
}

/// A partial out-of-bounds tap (one neighbor inside, one outside) still reads
/// the clipped in-range pixel and zeroes only the OOB contribution. Sampling at
/// x = -0.5 on a single in-range row: left tap OOB, right tap img[y,0] weighted
/// frac = 0.5 -> 0.5 * img[y,0].
#[test]
fn bilinear_partial_oob_zeroes_only_outside_tap() {
    let image = small_image_2d(); // row 1 = [30, 40, 50]
    let out = bilinear_sample(image.view(), array![[-0.5]].view(), array![[1.0]].view());
    // left neighbor x=-1 OOB (0), right neighbor x=0 -> img[1,0]=30, weight 0.5.
    assert_abs_diff_eq!(out[[0, 0]], 15.0, epsilon = 1e-12);
}
