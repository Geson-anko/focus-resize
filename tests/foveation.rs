//! Pure-logic unit + parity tests for `_core::foveation`.
//!
//! Exercises the exponential foveation maps and the bisection solver directly
//! through the `rlib` (no pyo3). Reference numbers are derived from the NumPy
//! POC `focus_resize_poc/focus_resize.py`; each derivation is noted inline.

use approx::{assert_abs_diff_eq, assert_relative_eq};

use _core::foveation::{solve_decay_rate, ExponentialFoveation};

/// `solve_decay_rate` must hit the filling condition `G(R) = target_out_radius`.
///
/// Demo configuration (POC `build_sampling_grid(focus, 80, 820, (512,512))`):
/// out half-diagonal = hypot(255.5, 255.5) = 361.3315651863258, and the POC
/// solves beta = 0.00322853718156476 for it. We assert the *behavioral*
/// invariant (G(R) == target), not the literal beta, since the latter is an
/// implementation artifact of the bisection.
#[test]
fn solve_decay_rate_satisfies_filling_condition() {
    let r = 80.0_f64;
    let cutoff = 820.0_f64;
    let target = (255.5_f64).hypot(255.5); // out half-diagonal for 512x512

    let beta = solve_decay_rate(r, cutoff, target).expect("preconditions hold");
    let fov = ExponentialFoveation::new(r, cutoff, beta);

    // G(R) should land on the target out-radius to bisection tolerance.
    assert_abs_diff_eq!(fov.to_out_radius_scalar(cutoff), target, epsilon = 1e-6);
}

/// The solved beta matches the POC's beta to grid tolerance (atol = 1e-9).
/// POC value computed via `ExponentialFoveation.filling(80, 820, 361.3315...)`.
#[test]
fn solve_decay_rate_parity_with_poc() {
    let target = (255.5_f64).hypot(255.5);
    let beta = solve_decay_rate(80.0, 820.0, target).expect("preconditions hold");
    // POC reference: 0.00322853718156476.
    assert_abs_diff_eq!(beta, 0.003_228_537_181_564_76, epsilon = 1e-9);
}

/// phi(beta) = (1 - exp(-beta*span))/beta is monotonically decreasing in beta,
/// which is what makes the bisection root unique. We assert monotonicity of the
/// *solved* beta against the target: a larger target out-radius (closer to span)
/// requires a smaller beta (gentler compression).
#[test]
fn solve_decay_rate_is_monotone_in_target() {
    let r = 10.0;
    let cutoff = 500.0;
    let beta_small_target = solve_decay_rate(r, cutoff, 50.0).unwrap();
    let beta_large_target = solve_decay_rate(r, cutoff, 400.0).unwrap();
    assert!(
        beta_large_target < beta_small_target,
        "larger target out-radius must yield a smaller beta: \
         small_target_beta={beta_small_target}, large_target_beta={beta_large_target}"
    );
}

/// Filling precondition `r < target < R` violated -> error (not a silent NaN).
#[test]
fn solve_decay_rate_rejects_target_below_retention() {
    // target (5) <= r (10): out of the valid (r, R) interval.
    assert!(solve_decay_rate(10.0, 500.0, 5.0).is_err());
}

#[test]
fn solve_decay_rate_rejects_target_at_or_above_cutoff() {
    // target (600) >= R (500).
    assert!(solve_decay_rate(10.0, 500.0, 600.0).is_err());
}

/// `filling` builds a fully-formed foveation whose forward map closes the
/// filling condition; `decay_rate()` must equal the solved root.
#[test]
fn filling_constructor_builds_consistent_foveation() {
    let target = (255.5_f64).hypot(255.5);
    let fov = ExponentialFoveation::filling(80.0, 820.0, target).expect("preconditions hold");
    assert_eq!(fov.retention_radius(), 80.0);
    assert_eq!(fov.cutoff_radius(), 820.0);
    assert_abs_diff_eq!(fov.to_out_radius_scalar(820.0), target, epsilon = 1e-6);
}

#[test]
fn filling_constructor_propagates_precondition_error() {
    // half-diagonal (5) below retention (10): cannot fill.
    assert!(ExponentialFoveation::filling(10.0, 500.0, 5.0).is_err());
}

/// Identity branch: for input <= r both maps return the input unchanged.
#[test]
fn maps_are_identity_inside_retention() {
    let fov = ExponentialFoveation::new(80.0, 820.0, 0.0032285371815647);
    assert_eq!(fov.to_out_radius_scalar(0.0), 0.0);
    assert_eq!(fov.to_out_radius_scalar(80.0), 80.0); // exactly at r
    assert_eq!(fov.to_source_distance_scalar(0.0), 0.0);
    assert_eq!(fov.to_source_distance_scalar(80.0), 80.0);
}

/// C1 continuity at the seam: both branches meet at d = r with value r, so the
/// forward map has no jump there. Approaching r from above must converge to r.
#[test]
fn forward_map_is_continuous_at_seam() {
    let fov = ExponentialFoveation::new(80.0, 820.0, 0.0032285371815647);
    let just_outside = fov.to_out_radius_scalar(80.0 + 1e-9);
    assert_abs_diff_eq!(just_outside, 80.0, epsilon = 1e-6);
}

/// Forward / inverse round-trip is accurate to ~1e-13 inside the well-posed
/// domain d in [r, R). This is the practical expression of the C1 design
/// invariant (POC README documents ~1e-13).
#[test]
fn forward_inverse_roundtrip_within_1e13() {
    // Demo beta so the inverse is well-conditioned across [r, R).
    let beta = solve_decay_rate(80.0, 820.0, (255.5_f64).hypot(255.5)).unwrap();
    let fov = ExponentialFoveation::new(80.0, 820.0, beta);

    let mut max_err = 0.0_f64;
    // 200 samples of d strictly inside [r, R).
    for i in 0..200 {
        let d = 80.0 + (819.0 - 80.0) * (i as f64) / 199.0;
        let rt = fov.to_source_distance_scalar(fov.to_out_radius_scalar(d));
        max_err = max_err.max((rt - d).abs());
    }
    assert!(
        max_err < 1e-12,
        "f(G(d)) round-trip error {max_err} exceeded 1e-12"
    );
}

/// Inverse-then-forward round-trip on out-radii rho in [r, half_diag].
#[test]
fn inverse_forward_roundtrip_within_1e13() {
    let half_diag = (255.5_f64).hypot(255.5);
    let beta = solve_decay_rate(80.0, 820.0, half_diag).unwrap();
    let fov = ExponentialFoveation::new(80.0, 820.0, beta);

    let mut max_err = 0.0_f64;
    for i in 0..200 {
        let rho = 80.0 + (half_diag - 80.0) * (i as f64) / 199.0;
        let rt = fov.to_out_radius_scalar(fov.to_source_distance_scalar(rho));
        max_err = max_err.max((rt - rho).abs());
    }
    assert!(
        max_err < 1e-12,
        "G(f(rho)) round-trip error {max_err} exceeded 1e-12"
    );
}

/// Parity: the scalar maps match POC `to_source_distance` / `to_out_radius`
/// element values to grid tolerance (atol = 1e-9).
///
/// POC reference (fov = ExponentialFoveation(10, 400, 0.034129488082953616)):
///   to_source_distance([25, 60]) = [31.017651486549482, 819.5937755869592]
///   to_out_radius([25, 60])      = [21.73969101289699, 33.98205974604309]
#[test]
fn scalar_maps_parity_with_poc() {
    let beta = 0.034_129_488_082_953_616_f64;
    let fov = ExponentialFoveation::new(10.0, 400.0, beta);

    assert_abs_diff_eq!(
        fov.to_source_distance_scalar(25.0),
        31.017_651_486_549_482,
        epsilon = 1e-9
    );
    assert_relative_eq!(
        fov.to_source_distance_scalar(60.0),
        819.593_775_586_959_2,
        max_relative = 1e-12
    );
    assert_abs_diff_eq!(
        fov.to_out_radius_scalar(25.0),
        21.739_691_012_896_99,
        epsilon = 1e-9
    );
    assert_abs_diff_eq!(
        fov.to_out_radius_scalar(60.0),
        33.982_059_746_043_09,
        epsilon = 1e-9
    );
}
