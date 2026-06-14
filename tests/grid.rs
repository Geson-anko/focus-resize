//! Pure-logic unit + parity tests for `_core::grid::build_sampling_grid`.
//!
//! Reference grids are computed from the NumPy POC `build_sampling_grid`; the
//! exact call is noted at each fixture. Grid coordinates match to atol = 1e-9
//! (spec §6); the `kept` mask must match exactly.

use approx::assert_abs_diff_eq;

use _core::grid::build_sampling_grid;

/// Filling mode, out_size (w=4, h=3), focus=(100, 50), r=0.5, R=10.
/// POC: `build_sampling_grid((100,50), 0.5, 10, (4,3), decay_rate=None)`.
/// Output arrays are shape (h, w) = (3, 4).
#[test]
fn filling_grid_parity_with_poc() {
    let (grid, _fov) =
        build_sampling_grid((100.0, 50.0), 0.5, 10.0, (4, 3), None).expect("preconditions hold");

    assert_eq!(grid.sample_x.shape(), &[3, 4]);
    assert_eq!(grid.sample_y.shape(), &[3, 4]);

    // POC sample_x reference (rows x cols).
    let expected_x = [
        [
            91.679_497_056_621_83,
            99.401_749_771_222_17,
            100.598_250_228_777_83,
            108.320_502_943_378_17,
        ],
        [97.600_552_461_261_3, 99.5, 100.5, 102.399_447_538_738_7],
        [
            91.679_497_056_621_83,
            99.401_749_771_222_17,
            100.598_250_228_777_83,
            108.320_502_943_378_17,
        ],
    ];
    let expected_y = [
        [
            44.452_998_037_747_89,
            48.803_499_542_444_35,
            48.803_499_542_444_35,
            44.452_998_037_747_89,
        ],
        [50.0, 50.0, 50.0, 50.0],
        [
            55.547_001_962_252_11,
            51.196_500_457_555_65,
            51.196_500_457_555_65,
            55.547_001_962_252_11,
        ],
    ];

    for row in 0..3 {
        for col in 0..4 {
            assert_abs_diff_eq!(
                grid.sample_x[[row, col]],
                expected_x[row][col],
                epsilon = 1e-9
            );
            assert_abs_diff_eq!(
                grid.sample_y[[row, col]],
                expected_y[row][col],
                epsilon = 1e-9
            );
        }
    }

    // All pixels kept (R reaches every output corner in filling mode).
    assert!(grid.kept.iter().all(|&k| k));
}

/// The exact output center collapses to `focus` (radial_scale 0 at the center
/// guard). out (5,5) has integer center (2,2); spotlight mode keeps it simple.
/// POC: `build_sampling_grid((10,10), 2, 5, (5,5), decay_rate=0.3)`.
#[test]
fn center_pixel_samples_focus() {
    let (grid, _fov) =
        build_sampling_grid((10.0, 10.0), 2.0, 5.0, (5, 5), Some(0.3)).expect("r < R");
    assert_abs_diff_eq!(grid.sample_x[[2, 2]], 10.0, epsilon = 1e-12);
    assert_abs_diff_eq!(grid.sample_y[[2, 2]], 10.0, epsilon = 1e-12);
}

/// Spotlight mode rejects pixels beyond the cutoff. out (7,7), r=1, R=3,
/// beta=0.5: POC reports 21 of 49 pixels kept, corners rejected, center kept.
/// `kept` must match the POC exactly.
#[test]
fn spotlight_kept_mask_parity_with_poc() {
    let (grid, _fov) =
        build_sampling_grid((10.0, 10.0), 1.0, 3.0, (7, 7), Some(0.5)).expect("r < R");

    let kept_count = grid.kept.iter().filter(|&&k| k).count();
    assert_eq!(kept_count, 21, "POC keeps 21 of 49 pixels");
    assert!(!grid.kept[[0, 0]], "corner is rejected (beyond cutoff)");
    assert!(grid.kept[[3, 3]], "center is kept");

    // A specific rejected-corner coordinate still has a defined sample value.
    assert_abs_diff_eq!(
        grid.sample_x[[0, 0]],
        -29.783_271_585_550_075,
        epsilon = 1e-9
    );
    assert_abs_diff_eq!(
        grid.sample_y[[0, 0]],
        -29.783_271_585_550_075,
        epsilon = 1e-9
    );
}

/// Spotlight precondition `r < R` violated -> error.
#[test]
fn spotlight_rejects_non_increasing_radii() {
    assert!(build_sampling_grid((0.0, 0.0), 100.0, 50.0, (64, 64), Some(0.02)).is_err());
}

/// Filling precondition `r < out_half_diagonal < R` violated -> error.
/// out (4,3): half-diagonal = hypot(1.5, 1.0) ≈ 1.803; r = 5 > half-diagonal.
#[test]
fn filling_rejects_retention_above_half_diagonal() {
    assert!(build_sampling_grid((0.0, 0.0), 5.0, 100.0, (4, 3), None).is_err());
}
