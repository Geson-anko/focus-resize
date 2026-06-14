//! Criterion throughput benchmarks for the pure kernels (no pyo3 in the path).
//!
//! Benchmarks the `rlib` layer directly: `build_sampling_grid` (grid only) and
//! `focus_resize_pipeline` (grid + bilinear), on the demo case
//! 1920x1080 -> 512x512 (filling mode, focus=(1300,400), r=80, R=820) plus a
//! 3-channel variant and an optional 4K case. `Throughput::Elements` reports
//! output pixels/s.
//!
//! The implementer adds the `[[bench]] name = "throughput", harness = false`
//! entry to `Cargo.toml` only once this file exists.

use criterion::{criterion_group, criterion_main, BenchmarkId, Criterion, Throughput};
use ndarray::{ArrayD, IxDyn};
use std::hint::black_box;

use _core::grid::build_sampling_grid;
use _core::resize::focus_resize_pipeline;

/// Smooth f64 source so bilinear taps do real work (not a constant fast-path).
fn radial_source(height: usize, width: usize, channels: Option<usize>) -> ArrayD<f64> {
    let cx = width as f64 / 2.0;
    let cy = height as f64 / 2.0;
    let fill = |y: usize, x: usize| -> f64 {
        let radius = ((x as f64 - cx).powi(2) + (y as f64 - cy).powi(2)).sqrt();
        (0.5 + 0.5 * (radius / 18.0).cos()) * 255.0
    };
    match channels {
        None => ArrayD::from_shape_fn(IxDyn(&[height, width]), |idx| fill(idx[0], idx[1])),
        Some(c) => ArrayD::from_shape_fn(IxDyn(&[height, width, c]), |idx| fill(idx[0], idx[1])),
    }
}

struct Case {
    label: &'static str,
    height: usize,
    width: usize,
    channels: Option<usize>,
    focus: (f64, f64),
    retention: f64,
    cutoff: f64,
    out_w: usize,
    out_h: usize,
}

const DEMO: Case = Case {
    label: "demo_1920x1080_to_512_gray",
    height: 1080,
    width: 1920,
    channels: None,
    focus: (1300.0, 400.0),
    retention: 80.0,
    cutoff: 820.0,
    out_w: 512,
    out_h: 512,
};

const DEMO_RGB: Case = Case {
    label: "demo_1920x1080x3_to_512_rgb",
    height: 1080,
    width: 1920,
    channels: Some(3),
    focus: (1300.0, 400.0),
    retention: 80.0,
    cutoff: 820.0,
    out_w: 512,
    out_h: 512,
};

const FOUR_K: Case = Case {
    label: "4k_3840x2160_to_1024_gray",
    height: 2160,
    width: 3840,
    channels: None,
    focus: (2600.0, 800.0),
    retention: 160.0,
    cutoff: 1640.0,
    out_w: 1024,
    out_h: 1024,
};

fn bench_kernels(c: &mut Criterion) {
    let cases = [DEMO, DEMO_RGB, FOUR_K];

    // Grid-only kernel: depends on out_size / params, not the source pixels.
    let mut grid_group = c.benchmark_group("build_sampling_grid");
    for case in &cases {
        let out_pixels = (case.out_w * case.out_h) as u64;
        grid_group.throughput(Throughput::Elements(out_pixels));
        grid_group.bench_with_input(BenchmarkId::from_parameter(case.label), case, |b, case| {
            b.iter(|| {
                build_sampling_grid(
                    black_box(case.focus),
                    black_box(case.retention),
                    black_box(case.cutoff),
                    black_box((case.out_w, case.out_h)),
                    black_box(None),
                )
                .expect("filling preconditions hold")
            });
        });
    }
    grid_group.finish();

    // Full pipeline: grid + bilinear over a real source.
    let mut pipe_group = c.benchmark_group("focus_resize_pipeline");
    for case in &cases {
        let source = radial_source(case.height, case.width, case.channels);
        let channel_factor = case.channels.unwrap_or(1) as u64;
        let out_elements = (case.out_w * case.out_h) as u64 * channel_factor;
        pipe_group.throughput(Throughput::Elements(out_elements));
        pipe_group.bench_with_input(BenchmarkId::from_parameter(case.label), case, |b, case| {
            b.iter(|| {
                focus_resize_pipeline(
                    black_box(source.view()),
                    black_box(case.focus),
                    black_box(case.retention),
                    black_box(case.cutoff),
                    black_box((case.out_w, case.out_h)),
                    black_box(None),
                )
                .expect("filling preconditions hold")
            });
        });
    }
    pipe_group.finish();
}

criterion_group!(benches, bench_kernels);
criterion_main!(benches);
