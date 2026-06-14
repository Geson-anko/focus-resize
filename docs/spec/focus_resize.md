# focus_resize — Implementation Specification

Status: authoritative spec for the implementation phase. This document pins the
public surface, the Rust module decomposition, the math, dtype/error/parity
rules, and the throughput + acceptance criteria for the Rust-accelerated port of
the NumPy POC at `focus_resize_poc/focus_resize.py`.

This spec contains no code. Function signatures below are given as
natural-language type signatures (name + argument types + return type) and as
math formulas. The POC at `focus_resize_poc/focus_resize.py` is the **parity
oracle**: every numeric result must match it within the tolerances in §6.

Scope is fixed by the completed scaffolding phase (see `Cargo.toml`,
`pyproject.toml`, `justfile`, `src/lib.rs`, `src/focus_resize/_core.pyi`). Do not
re-litigate the dependency pins, crate-type, lib name (`_core`), the
`.cargo/config.toml` link flags, or the `just` recipes — they are established and
verified.

Conventions reference: `CLAUDE.md`. Skills:
`.claude/skills/rust-python-extension/SKILL.md` (extension build, dtype dispatch,
GIL/rayon), `.claude/skills/testing-strategy/SKILL.md` (4 test classes, parity
oracle, throughput mandate). Owner responses are Japanese; all deliverables
(code, comments, docstrings, commit messages, identifiers) are English.

---

## 0. Ownership map (who builds what)

Per `CLAUDE.md`'s ownership table. The two build agents (implementer +
test-author) consume THIS spec as the single shared input and run in parallel.

| Deliverable | Owner |
|---|---|
| `src/foveation.rs`, `src/grid.rs`, `src/sampling.rs`, `src/resize.rs` (pure logic) | `spec-driven-implementer` |
| `src/lib.rs` (or `src/bindings.rs`) — pyo3 binding layer | `spec-driven-implementer` |
| `src/focus_resize/__init__.py` — thin Python wrapper, `SamplingGrid` dataclass, `__all__`, type aliases | `spec-driven-implementer` |
| `src/focus_resize/_core.pyi` — type stub mirroring the Rust surface | `spec-driven-implementer` |
| `Cargo.toml` build config: `[dev-dependencies]`, `[[bench]]`, `[[test]]` harness entries | `spec-driven-implementer` |
| `pyproject.toml` build config (markers already registered) | `spec-driven-implementer` |
| `examples/` runnable samples | `spec-driven-implementer` |
| `tests/foveation.rs`, `tests/grid.rs`, `tests/sampling.rs`, `tests/resize.rs`, `tests/common/mod.rs` (bodies) | `spec-test-author` |
| `tests/test_*.py` (+ `tests/focus_resize/`, `tests/conftest.py`) bodies | `spec-test-author` |
| `benches/throughput.rs` body | `spec-test-author` |

Hard rules:
- The implementer never touches test/bench bodies; the test-author never touches
  `src/` production code.
- The `[[bench]]` / `[[test]]` harness entries in `Cargo.toml` are added by the
  implementer **only after** the corresponding bench/test file exists (an empty
  harness declaration breaks `cargo build`).
- The Rust public surface and `_core.pyi` are kept in sync in the same commit
  (single implementer owns both to prevent drift).

---

## 1. PUBLIC PYTHON API

The public API is **identical in name, signature, and semantics** to the POC.
Importing from the top-level `focus_resize` package must give callers exactly the
POC surface, just faster.

### 1.1 Representation decision (where each symbol lives)

| Symbol | Representation | Lives in |
|---|---|---|
| `focus_resize(...)` | Rust `#[pyfunction]` re-exported by `__init__.py` | `src/lib.rs` + `__init__.py` re-export |
| `build_sampling_grid(...)` | Thin Python wrapper around a Rust `#[pyfunction]` that returns the three arrays + the foveation object | `__init__.py` wraps `_core._build_sampling_grid(...)` |
| `ExponentialFoveation` | Rust `#[pyclass]` (frozen) | `src/lib.rs` |
| `SamplingGrid` | Frozen Python dataclass | `__init__.py` |
| `Point`, `Size` | Python type aliases | `__init__.py` |

Rationale:
- `ExponentialFoveation` is a Rust `#[pyclass]` so its array methods
  (`to_source_distance`, `to_out_radius`) run as native f64 ufuncs and its
  `filling` constructor runs the bisection in Rust. This is the differentiable /
  reusable radial profile object; keeping it native makes both its construction
  and elementwise evaluation fast.
- `build_sampling_grid` / `focus_resize` are Rust `#[pyfunction]`s for the heavy
  per-pixel work. `focus_resize` is re-exported directly. `build_sampling_grid`
  is wrapped by a tiny Python function because its public return type is the
  `SamplingGrid` **dataclass** (a Python type), which the Rust function cannot
  itself construct without coupling Rust to the Python dataclass. The Rust side
  returns the raw arrays + an `ExponentialFoveation`; the Python wrapper packs
  them into `SamplingGrid`.
- `SamplingGrid` is a frozen Python dataclass so it stays a plain, introspectable
  aggregate matching the POC (and so `api_contract` tests can pin its fields
  trivially).

### 1.2 Type aliases (defined in `__init__.py`, mirrored in `_core.pyi`)

```
Point = tuple[float, float]    # (x, y) pixel coords; x = column, y = row
Size  = tuple[int, int]        # (width, height)
```

These must be the exact names `Point` and `Size`, both re-exported in `__all__`.
Internally the wrapper/stub may also use `FloatArray = NDArray[np.float64]` and
`BoolArray = NDArray[np.bool_]` but those are NOT part of `__all__`.

### 1.3 Public signatures (copy-pasteable — both build agents key off these)

`focus_resize`:
- `focus_resize(image, focus, retention_radius, cutoff_radius, out_size, *, decay_rate=None)`
- Param types: `image: NDArray[Scalar]`, `focus: Point`, `retention_radius: float`,
  `cutoff_radius: float`, `out_size: Size`, `decay_rate: float | None = None`
- Returns: `NDArray[Scalar]` (same dtype and ndim as `image`; shape `(out_h, out_w)`
  for 2D input, `(out_h, out_w, C)` for 3D input, where `out_size = (out_w, out_h)`)
- `decay_rate` is keyword-only.

`build_sampling_grid`:
- `build_sampling_grid(focus, retention_radius, cutoff_radius, out_size, *, decay_rate=None)`
- Param types: `focus: Point`, `retention_radius: float`, `cutoff_radius: float`,
  `out_size: Size`, `decay_rate: float | None = None`
- Returns: `SamplingGrid`
- `decay_rate` is keyword-only.

`ExponentialFoveation` (constructor + classmethod + two methods):
- `ExponentialFoveation(retention_radius, cutoff_radius, decay_rate)`
  - Param types: `retention_radius: float`, `cutoff_radius: float`, `decay_rate: float`
  - All three are positional-or-keyword (match POC dataclass order).
- `ExponentialFoveation.filling(retention_radius, cutoff_radius, out_half_diagonal)`
  - classmethod; param types: `retention_radius: float`, `cutoff_radius: float`,
    `out_half_diagonal: float`
  - Returns: `ExponentialFoveation`
- `instance.to_source_distance(out_radius)`
  - Param type: `out_radius: NDArray[np.float64]` (inverse map f: ρ → d)
  - Returns: `NDArray[np.float64]`
- `instance.to_out_radius(source_distance)`
  - Param type: `source_distance: NDArray[np.float64]` (forward map G: d → ρ)
  - Returns: `NDArray[np.float64]`
- Read-only public properties exposing the three constructor params:
  `retention_radius: float`, `cutoff_radius: float`, `decay_rate: float`.
  (These exist so `SamplingGrid.foveation` is introspectable and so round-trip
  detection use cases in the README work. The `#[pyclass]` is `frozen`.)

`SamplingGrid` (frozen Python dataclass aggregate):
- Fields, in this order:
  - `sample_x: NDArray[np.float64]` — source-image x (column) sample coords,
    shape `(out_h, out_w)`
  - `sample_y: NDArray[np.float64]` — source-image y (row) sample coords,
    shape `(out_h, out_w)`
  - `kept: NDArray[np.bool_]` — True where the sample is inside the cutoff
    (kept), False where rejected (will be zeroed), shape `(out_h, out_w)`
  - `foveation: ExponentialFoveation` — the radial profile used to build the grid
- `frozen=True`. `slots=True` is allowed (matches POC) but not required by the
  contract; if `slots=True` is used, ensure it does not break pyright strict.

### 1.4 `__all__` (pinned by an `api_contract` test)

`focus_resize.__all__` must equal exactly (order not semantically significant,
but list all six):

```
__all__ = [
    "focus_resize",
    "build_sampling_grid",
    "ExponentialFoveation",
    "SamplingGrid",
    "Point",
    "Size",
]
```

The legacy `hello`/`hello_from_bin` stubs are removed in the implementation phase
(they are not part of the public surface).

### 1.5 `_core.pyi` (Rust surface stub)

`src/focus_resize/_core.pyi` mirrors the Rust `#[pymodule]` surface exactly
(pyo3 does not autogenerate stubs; `py.typed` makes pyright trust this file).
It must declare:
- `focus_resize(image, focus, retention_radius, cutoff_radius, out_size, *, decay_rate=None) -> NDArray[Any]`
- the raw grid builder exposed by Rust, named `_build_sampling_grid(focus, retention_radius, cutoff_radius, out_size, *, decay_rate=None) -> tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.bool_], ExponentialFoveation]`
  (returns `(sample_x, sample_y, kept, foveation)`; the Python wrapper packs
  these into `SamplingGrid`)
- `class ExponentialFoveation:` with the constructor, `filling` classmethod,
  `to_source_distance`, `to_out_radius`, and the three read-only properties.

Naming note: the Rust-exposed grid builder is `_core._build_sampling_grid`
(underscore-prefixed, private to `_core`) so the public `build_sampling_grid`
name belongs to the Python wrapper. If the implementer instead constructs
`SamplingGrid` indirectly, the only hard requirement is: the public
`build_sampling_grid` returns a `SamplingGrid` dataclass instance with the four
fields above, and the public name/signature in §1.3 is exact.

### 1.6 pyright strict

The public Python surface must pass `pyright` strict (`strict = ["src/focus_resize"]`).
Fully annotate `__init__.py`; keep `_core.pyi` consistent so attribute access and
import resolution type-check.

---

## 2. RUST MODULE DECOMPOSITION

Pure logic carries no pyo3 in its signatures (ndarray / slices / f64 only) and is
`pub` so `tests/*.rs` can call it via `use _core::<module>::...`. The binding
layer holds all pyo3 types and contains no numerics beyond dispatch + GIL
management. Internal fields/helpers that tests do not need are `pub(crate)` or
module-private (encapsulation rule in `CLAUDE.md`).

### 2.1 `foveation.rs` (pure)

Data type:
- `pub struct ExponentialFoveation { retention_radius: f64, cutoff_radius: f64, decay_rate: f64 }`
  (fields module-private; expose via accessors as needed by the binding/tests).
  Construct with a `pub fn new(retention_radius: f64, cutoff_radius: f64, decay_rate: f64) -> ExponentialFoveation`.

Elementwise maps (operate on `f64` scalars; the binding/`grid.rs` apply them over
arrays — keep a scalar core so it is trivially testable and vectorizable):
- `pub fn to_source_distance_scalar(&self, out_radius: f64) -> f64`
  — inverse map f. For `ρ ≤ r` returns `ρ`; else `r - ln(clip(1 - β(ρ - r), 1e-12, +∞)) / β`.
- `pub fn to_out_radius_scalar(&self, source_distance: f64) -> f64`
  — forward map G. For `d ≤ r` returns `d`; else `r - expm1(-β(d - r)) / β`.
- Provide array-facing helpers (whichever shape the implementer prefers) that map
  the scalar core over an `ndarray::ArrayViewD<f64>` / slice and return an owned
  `ArrayD<f64>` (or fill a provided output slice). The binding's `to_source_distance`
  / `to_out_radius` `#[pymethods]` call these. These must preserve input shape.

Bisection solver:
- `pub fn solve_decay_rate(retention_radius: f64, cutoff_radius: f64, target_out_radius: f64) -> Result<f64, FoveationError>`
  — solves `G(R) = target_out_radius` for `β > 0` by bisection (see §3.4).
  Fixed `iterations = 100`. Returns `Err` when the precondition
  `0 < (target − r) < (R − r)` is violated (i.e. `r < target_out_radius < R`),
  so the binding can raise `ValueError`.
- Define `pub enum FoveationError { ... }` (or equivalent) with at least a
  `FillingPrecondition` variant carrying r / target / R, and a
  `SpotlightPrecondition` variant carrying r / R, each able to produce a message
  string. The binding maps these to `PyValueError`. (Keep messages English; see
  §3.6 / §5 for required content.)

Constructor for filling mode:
- `pub fn filling(retention_radius: f64, cutoff_radius: f64, out_half_diagonal: f64) -> Result<ExponentialFoveation, FoveationError>`
  — calls `solve_decay_rate`, returns a fully-built struct.

Accessors (read-only) as needed: `pub fn retention_radius(&self) -> f64`, etc.

### 2.2 `grid.rs` (pure)

- `pub struct GridArrays { sample_x: ArrayD<f64>, sample_y: ArrayD<f64>, kept: ArrayD<bool> }`
  (or return a 3-tuple of owned arrays). All three are 2D, shape `(out_h, out_w)`.
- `pub fn build_sampling_grid(focus: (f64, f64), retention_radius: f64, cutoff_radius: f64, out_size: (usize, usize), decay_rate: Option<f64>) -> Result<(GridArrays, ExponentialFoveation), FoveationError>`
  — given `out_size = (out_w, out_h)`:
  1. `center_x = (out_w − 1) / 2`, `center_y = (out_h − 1) / 2`,
     `out_half_diagonal = hypot(center_x, center_y)`.
  2. If `decay_rate is None` → `ExponentialFoveation::filling(r, R, out_half_diagonal)`
     (filling mode). Else require `r < R` (else `Err(SpotlightPrecondition)`) and
     build `ExponentialFoveation::new(r, R, β)`.
  3. For each output pixel `(row, col)`: `offset_x = col − center_x`,
     `offset_y = row − center_y`, `out_radius = hypot(offset_x, offset_y)`.
  4. `source_distance = foveation.to_source_distance_scalar(out_radius)`.
  5. `kept = source_distance ≤ R + 1e-6`.
  6. `radial_scale = source_distance / out_radius` when `out_radius > 1e-12`, else `0`.
  7. `sample_x = focus_x + offset_x * radial_scale`,
     `sample_y = focus_y + offset_y * radial_scale`.
  - Returns the three arrays + the `ExponentialFoveation` so the binding can hand
    the foveation back to Python.
  - This function must be parallelizable by output row (rayon) without changing
    results (per-row writes are disjoint). Determinism is required for parity.

### 2.3 `sampling.rs` (pure)

- `pub fn bilinear_sample(image: ArrayViewD<f64>, sample_x: ArrayView2<f64>, sample_y: ArrayView2<f64>) -> ArrayD<f64>`
  — bilinear interpolation with out-of-bounds = 0. Input `image` is the source as
  f64 (the binding converts dtype → f64 before this call). Supports 2D `(H, W)`
  and 3D `(H, W, C)` source: output is `(out_h, out_w)` or `(out_h, out_w, C)`.
  Mirror the POC `_bilinear_sample` exactly:
  - `x0 = floor(sample_x)`, `y0 = floor(sample_y)` (as integer index, `intp`/`isize`),
    `frac_x = sample_x − x0`, `frac_y = sample_y − y0`.
  - A "tap" at integer `(ix, iy)` reads `image[clip(iy,0,H−1), clip(ix,0,W−1)]`
    (per channel for 3D) and multiplies by an `inside` indicator
    `(0 ≤ ix < W) & (0 ≤ iy < H)` (so out-of-bounds taps contribute 0).
  - `top = tap(x0, y0)·(1−frac_x) + tap(x0+1, y0)·frac_x`,
    `bottom = tap(x0, y0+1)·(1−frac_x) + tap(x0+1, y0+1)·frac_x`,
    `result = top·(1−frac_y) + bottom·frac_y`.
  - The clip-then-mask order matters for bit-parity: clip the index into range to
    read a valid pixel, then zero the contribution if the original index was
    out of bounds (do NOT skip the read). This matches the POC.
  - Parallelize by output row (rayon); reads are shared-immutable on `image`,
    writes are disjoint per row.

Generic vs dispatched dtype: `bilinear_sample` works on f64 only (single
monomorphization). The dtype generality lives in the binding (§2.5) and in
`resize.rs`'s dtype restore.

### 2.4 `resize.rs` (pure)

- `pub fn focus_resize_pipeline(image: ArrayViewD<f64>, focus: (f64, f64), retention_radius: f64, cutoff_radius: f64, out_size: (usize, usize), decay_rate: Option<f64>) -> Result<ArrayD<f64>, FoveationError>`
  — the full pipeline in f64:
  1. `grid = build_sampling_grid(...)` (from `grid.rs`); propagate `Err`.
  2. `sampled = bilinear_sample(image, grid.sample_x, grid.sample_y)`.
  3. Multiply by `kept` (broadcast over channels for 3D): zero out rejected pixels.
  4. Return `sampled` (still f64). dtype restore happens in the binding's generic
     restore step (next).
- `pub fn restore_dtype<T>(value: f64) -> T` family OR a free function the binding
  uses. The semantics (mirror POC `_restore_dtype`):
  - For integer target `T`: `clip(rint(value), T::MIN, T::MAX)` then cast to `T`,
    where `rint` is round-half-to-even (banker's rounding) to match `np.rint`.
  - For float target `T` (f32/f64): plain cast (passthrough; f64 → f32 is a
    narrowing cast, f64 → f64 is identity).
  - This is applied elementwise by the binding when converting the f64 output
    array back to the input dtype. The implementer may express it as a trait
    (`trait RestoreDtype { fn restore(value: f64) -> Self; }`) implemented for
    `u8`, `u16`, `f32`, `f64`, or as a per-dtype closure in the binding. Either
    is acceptable as long as the rounding rule above holds.

### 2.5 Binding layer (`lib.rs` or `bindings.rs`)

Responsibilities (no numerics beyond dispatch + conversion + GIL):

dtype dispatch:
- `#[pyfunction] focus_resize(...)` and `#[pyfunction] _build_sampling_grid(...)`.
- `focus_resize` inspects the input array dtype by `downcast::<PyArrayDyn<T>>()`
  for `T ∈ {u8, u16, f32, f64}` in turn; on the first match it runs a generic
  `run_dtype::<T>` that: converts the source view → owned `ArrayD<f64>` (under GIL),
  releases the GIL, calls `focus_resize_pipeline`, re-acquires GIL, restores dtype
  `T` elementwise via §2.4, and returns a `PyArray`.
- No match → `PyTypeError::new_err("image dtype must be uint8, uint16, float32, or float64")`.
- `_build_sampling_grid` does not touch the image dtype (it only depends on
  `out_size`/params), so it just calls the pure `grid.rs` builder and returns
  `(sample_x, sample_y, kept, ExponentialFoveation)`.

ExponentialFoveation `#[pyclass]`:
- Wraps the pure `foveation::ExponentialFoveation`. `frozen`.
- `#[new]` constructor `(retention_radius, cutoff_radius, decay_rate)`.
- `#[classmethod] filling(retention_radius, cutoff_radius, out_half_diagonal)` →
  maps `FoveationError::FillingPrecondition` to `PyValueError`.
- `to_source_distance(out_radius: PyReadonlyArrayDyn<f64>) -> PyArrayDyn<f64>` and
  `to_out_radius(source_distance: PyReadonlyArrayDyn<f64>) -> PyArrayDyn<f64>`:
  convert view → f64 array, apply the elementwise scalar core, return a new array.
  Preserve input shape. (These accept float64 arrays; non-f64 input is the
  caller's responsibility — match POC, which assumes float64.)
- Read-only getters for `retention_radius`, `cutoff_radius`, `decay_rate`.

GIL release + rayon:
- Wrap the heavy work (`build_sampling_grid` over all pixels, `bilinear_sample`,
  the full `focus_resize_pipeline`) in `py.allow_threads(|| ...)`.
- Inside `allow_threads`, touch NO Python objects (`Bound`, `Py<…>`, `PyArray`).
  Copy needed data into owned ndarrays (`mapv(|v| v.to_f64())` / `to_owned`)
  BEFORE entering the closure.
- Pure kernels use rayon (`ndarray::parallel`) to parallelize by output row:
  shared-immutable reads of source/grid, disjoint per-row writes. No shared
  mutable state; determinism preserved for parity.

ndarray ↔ PyArray + contiguity:
- Receive via `PyReadonlyArray::as_array()` → `ArrayView`. Guarantee C-order
  before per-pixel/rayon work: `as_standard_layout().to_owned()` (no copy when
  already standard layout). The pure layer assumes a C-contiguous owned f64 array.
- Return via `PyArray::from_owned_array(py, owned)` (zero-copy move for large
  outputs).
- Handle 2D `(H, W)` and 3D `(H, W, C)`; the channel axis is innermost
  (C-contiguous). Output ndim matches input ndim.

Module registration:
- `#[pymodule] fn _core(m)` adds `focus_resize`, `_build_sampling_grid`, and the
  `ExponentialFoveation` class. Keep the function name `_core` (matches
  `lib.name` and `module-name`).

---

## 3. MATH (carried exactly from the POC)

All formulas are evaluated in f64. `r = retention_radius`, `R = cutoff_radius`,
`β = decay_rate`, `d = source_distance` (distance in source image from focus),
`ρ = out_radius` (distance in output from center).

### 3.1 Forward map G (d → ρ), `to_out_radius`

```
G(d) = d                                  for d ≤ r
G(d) = r − expm1(−β (d − r)) / β          for d > r
     = r + (1 − exp(−β (d − r))) / β
```

Use `expm1` for the `d > r` branch (numerical accuracy near `d = r`), matching
the POC which uses `np.expm1`.

### 3.2 Inverse map f (ρ → d), `to_source_distance`

```
f(ρ) = ρ                                          for ρ ≤ r
f(ρ) = r − ln( clip(1 − β (ρ − r), 1e-12, +∞) ) / β   for ρ > r
```

The inner `clip(..., 1e-12, +∞)` (lower bound only, no upper bound) guards the log
argument from reaching ≤ 0 (which would occur at/beyond the cutoff). This matches
the POC's `np.clip(1.0 - beta * (out_radius - r), 1e-12, None)`.

Branch selection is by the **input** value (`d ≤ r` for G, `ρ ≤ r` for f), exactly
as the POC's `np.where(... <= r, identity, mapped)`. Note both branches are
computed and selected (no short-circuit); selecting by branch vs computing both
is numerically equivalent here, but the clip must be applied so the `ρ > r`
branch never NaNs even where it is not selected.

### 3.3 Local resolution dρ/dd (documentation invariant)

```
dρ/dd = 1                  for d ≤ r
dρ/dd = exp(−β (d − r))    for d > r
```

At `d = r` both branches equal 1 (C1 continuity). This is not a separate code
path; it is the design invariant that justifies the maps. Tests may assert the
round-trip `f(G(d)) ≈ d` and `G(f(ρ)) ≈ ρ` to ~1e-13 (see §6) as the practical
expression of this.

### 3.4 Bisection for β (filling mode)

Solve `G(R) = target_out_radius` for `β > 0`. Let `span = R − r`,
`target = target_out_radius − r`. Define

```
φ(β) = (1 − exp(−β · span)) / β = −expm1(−β · span) / β
```

`φ(β)` is **monotonically decreasing** in β (φ(β) → span as β → 0⁺, → 0 as
β → ∞), so `φ(β) = target` has a unique root for `0 < target < span`.

Algorithm (exactly the POC `_solve_decay_rate`):
1. Precondition: require `0 < target < span` (i.e. `r < target_out_radius < R`);
   else error (§3.6 / §5).
2. `low = 1e-8`, `high = 1.0`. While `φ(high) > target`: `high *= 2.0`
   (double `high` until `φ(high) ≤ target`).
3. Repeat `iterations = 100` times: `mid = 0.5 (low + high)`; if `φ(mid) > target`
   then `low = mid` else `high = mid`.
4. Return `0.5 (low + high)`.

Use `expm1` for `φ`. `iterations` is fixed at 100 (do not expose as a public
parameter; the POC's `iterations` kwarg is private). Determinism is required:
identical inputs must yield bit-identical β to the POC (same formula, same
constants, same iteration count) — this drives the ~1e-9 grid parity.

### 3.5 kept mask and radial scale

```
kept       = (source_distance ≤ R + 1e-6)       elementwise, dtype bool
radial_scale = source_distance / out_radius      where out_radius > 1e-12
radial_scale = 0                                  where out_radius ≤ 1e-12  (center guard)
sample_x   = focus_x + offset_x · radial_scale
sample_y   = focus_y + offset_y · radial_scale
```

The `out_radius > 1e-12` guard avoids 0/0 at the exact output center; there
`offset_x = offset_y = 0` so the sample collapses to `focus` regardless (scale 0).
The `+ 1e-6` tolerance on `kept` matches the POC (keeps pixels exactly at the
cutoff). Both constants are carried verbatim.

### 3.6 Mode preconditions

- **Filling mode** (`decay_rate is None`): require `r < out_half_diagonal < R`,
  where `out_half_diagonal = hypot((out_w−1)/2, (out_h−1)/2)`. Equivalent to
  `0 < (out_half_diagonal − r) < (R − r)`. Violation → `ValueError`. The message
  must convey the required ordering and include the three values (r,
  target_out_radius = out_half_diagonal, R). POC message content:
  "retention_radius < target_out_radius < cutoff_radius が必要" with the values —
  the Rust/English message must be semantically equivalent and include r /
  target / R; tests assert on a substring (see §6/§5), not exact text.
- **Spotlight mode** (`decay_rate` given): require `r < R`. Violation →
  `ValueError` whose message conveys `r < R` is required and includes r and R.

These are the only two `ValueError` cases (everything else is `TypeError` for
bad dtype, or normal behavior). Negative/zero/non-finite radii and
`decay_rate ≤ 0` are covered in §5.

---

## 4. DTYPE SUPPORT

Supported input dtypes (minimum, and the exact set the binding dispatches):
`uint8`, `uint16`, `float32`, `float64`. This covers 8-bit and 16-bit images plus
differentiable / high-precision float use.

Output dtype = input dtype (preserved). Restore semantics (mirror POC
`_restore_dtype`):
- **Integer dtypes** (`uint8`, `uint16`): `clip(rint(value), info.min, info.max)`
  then cast. `rint` = **round-half-to-even** (banker's rounding) to match
  `np.rint`. The clip bounds are the dtype's min/max (`0..255` for uint8,
  `0..65535` for uint16). Saturating cast: values below min → min, above max →
  max. This ordering (round, then clip, then cast) is mandatory.
- **Float dtypes** (`float32`, `float64`): passthrough cast (no rounding, no clip).
  f64 → f64 is identity; f64 → f32 is the standard narrowing cast (round-to-
  nearest-even per IEEE-754, which is the default Rust `as f32` / numpy astype
  behavior — they agree).

Unsupported dtype (e.g. `int8`, `int16`, `int32`, `int64`, `uint32`, `uint64`,
`float16`, `complex*`, `bool`) → `TypeError` with a clear message naming the
supported set, e.g. "image dtype must be uint8, uint16, float32, or float64".
Do not silently cast.

Channel handling:
- 2D grayscale `(H, W)` → output `(out_h, out_w)`.
- 3D `(H, W, C)` → output `(out_h, out_w, C)`. The `kept` mask and bilinear taps
  broadcast over the channel axis (the POC multiplies by `kept[..., None]` and
  reads `image[iy, ix]` as a length-C vector). Any C ≥ 1 is supported.
- ndim other than 2 or 3 → `ValueError` (or `TypeError`) with a message stating
  the image must be 2D `(H, W)` or 3D `(H, W, C)`. (The POC implicitly assumes
  this via `image.shape[:2]` and `image.ndim == 3`; the Rust binding makes it an
  explicit error since ndarray shapes are checked.)

Note on `to_source_distance` / `to_out_radius`: these `ExponentialFoveation`
methods operate on `float64` arrays only (the POC assumes float64 radius arrays).
They are not part of the image dtype dispatch.

---

## 5. ERROR / EDGE CASES

| Case | Required behavior |
|---|---|
| Filling-mode precondition `r < out_half_diagonal < R` violated | `ValueError` (§3.6). E.g. `r ≥ out_half_diagonal` or `R ≤ out_half_diagonal`. |
| Spotlight-mode precondition `r < R` violated | `ValueError` (§3.6). |
| Unsupported image dtype | `TypeError` naming the supported set (§4). |
| Image ndim ∉ {2, 3} | Error (ValueError/TypeError) stating 2D or 3D required (§4). |
| Focus outside the image (incl. far outside) | No error. Samples that fall outside source bounds contribute 0 (out-of-bounds bilinear taps are zeroed). Output regions sampling outside become 0-filled. Matches POC. |
| `R` reaching beyond the image edge (focus near border) | No error. Pixels whose source sample is outside the image are 0-filled by the bilinear OOB rule; `kept` may still be True (kept is about the cutoff radius, not image bounds). Matches POC. |
| `out_size` with a zero dimension (e.g. `(0, 512)`) | Produces an empty output array with that zero dimension; no crash. `out_half_diagonal` computed from `(w−1)/2` with `w=0` gives a negative-ish center but the grid is empty so no sampling occurs. Spec target: do not panic; return an empty array of the right shape/dtype. (This is degenerate; a 0-size axis means no pixels. If `out_w·out_h = 0`, short-circuit to an empty array before any precondition check that would divide by it — but the filling precondition uses `out_half_diagonal`, which is still finite for `w=0,h=1` etc. Keep parity with POC where the POC would also produce an empty array via `np.mgrid`.) |
| `out_size` = `(1, 1)` | `center = (0, 0)`, `out_half_diagonal = 0`. Filling mode: `0 < 0` is false → `ValueError` (cannot fill a single pixel in filling mode). Spotlight mode: single pixel sampled at `focus` (out_radius = 0 → radial_scale 0 → sample = focus). Matches POC. |
| Non-finite radius (`r` or `R` is NaN/inf) | The POC does not guard these; comparisons with NaN make the filling precondition `0 < target < span` false (NaN comparisons are false) → `ValueError`. Spec target: surface a `ValueError` (precondition path) rather than silently producing NaN grids. Do not add bespoke NaN handling beyond what the precondition comparisons already give; document that non-finite radii fail the precondition. |
| Non-positive radius (`r ≤ 0` or `R ≤ 0`) | Not separately validated. Flows through the preconditions: filling needs `r < out_half_diagonal < R`, spotlight needs `r < R`. E.g. `r ≤ 0 < R` with valid diagonal is allowed (the retention disk degenerates); `R ≤ 0` fails `r < R`. Match POC (no extra guard). |
| `decay_rate ≤ 0` (spotlight) | The POC does not validate `β > 0` in spotlight mode; it is used directly. A non-positive β makes `φ`/maps ill-defined (division by β, log of values ≥ 1). Spec target: **match the POC's lack of validation** — do not add a guard the POC lacks (parity requires identical behavior). The maps will produce NaN/inf which propagate; this is acceptable parity-wise because the POC does the same. (If the orchestrator wants a guard, that is a deviation from parity and must be decided explicitly — see open questions.) |
| Empty/degenerate source image (e.g. `(0, W)` or `(H, 0)`) | All bilinear taps are out of bounds → output is all 0 (then dtype-restored). No crash. Matches POC's OOB rule. |
| 1×1 source image | Only index (0,0) is ever inside; bilinear reduces to that single pixel weighted, with OOB neighbors zeroed. Matches POC. |

General rule: **do not add validation the POC does not have.** Parity requires
identical numeric behavior including in degenerate cases. The only explicit
errors are the two `ValueError` preconditions (§3.6), the dtype `TypeError`, and
the ndim error. Everything else follows from the math + the OOB-zero bilinear
rule. Where the POC would produce NaN/inf (non-positive β, non-finite radii not
caught by a precondition), the Rust port produces the same — tests assert parity,
not a "nicer" error.

---

## 6. PARITY TOLERANCES vs the POC oracle

The POC (`focus_resize_poc/focus_resize.py`) is imported in tests as the
reference. Three distinct tolerance bands:

| Comparison | Tolerance | Rationale |
|---|---|---|
| Grid coordinates `sample_x`, `sample_y` (and `to_source_distance` / `to_out_radius` outputs, and solved β) | `atol = 1e-9`, `rtol = 0` (use `np.allclose(..., atol=1e-9, rtol=0)` / Rust `approx::assert_abs_diff_eq!(epsilon = 1e-9)`) | Same f64 formulas, same bisection (100 iters, same constants). Differences only from FP evaluation order; ~1e-9 is comfortably loose. |
| `kept` mask | **exact** (`array_equal` / element-wise bool equality) | Boolean from the same `≤ R + 1e-6` comparison; must match bit-for-bit. |
| Float-image output (`float32`, `float64`) | relative `~1e-6` (`np.allclose(rtol=1e-6, atol=1e-6)`); for f64 the tighter `atol≈1e-9` is expected to pass and may be used | Bilinear in f64 then cast; only ordering/rounding noise. f32 output carries f32 rounding so use `1e-6`. |
| Integer-image output (`uint8`, `uint16`) | **±1 LSB** acceptable (`np.abs(rust − poc) ≤ 1`, and the fraction of differing pixels should be small; target: max abs diff ≤ 1). Implementer must hit this. | Round-half-to-even + saturate is specified to match `np.rint`; in principle exact, but FP evaluation-order differences before rounding can flip a value sitting exactly on a `.5` boundary. ±1 LSB absorbs that without masking real bugs. |

Target the implementer must hit:
- Grid: `atol = 1e-9` (expect actual ≪ that).
- f64 output: `atol = 1e-9` (treat like grid).
- f32 output: `rtol = 1e-6, atol = 1e-6`.
- Integer output: max abs diff ≤ 1 across the whole image; aim for the vast
  majority of pixels exactly equal. If the implementer's evaluation order
  reproduces the POC's, integer output will be exact — ±1 is the allowed slack,
  not a license to be sloppy.

Parity test coverage (test-author): both modes (filling + spotlight), all four
dtypes, 2D and 3D, several focus positions (center, off-center, near edge,
outside image), `R` inside the image and `R` reaching beyond it. Marker:
`@pytest.mark.parity`. Rust-side parity (`tests/*.rs`) compares pure-module
output against POC-derived reference values documented in comments (with the
computation source noted), using `approx` at the bands above.

---

## 7. THROUGHPUT

The library's reason to exist is being faster than the NumPy POC end-to-end.
Throughput tests are **mandatory** (not optional). Two suites.

### 7.1 Rust criterion — `benches/throughput.rs` (pure kernel, no binding)

Benchmarks the pure layer (`build_sampling_grid` + `bilinear_sample`, and the
full `focus_resize_pipeline`) directly via the `rlib`, bypassing pyo3.

Required cases:
- **Demo case**: source `1920×1080` → `out_size (512, 512)`, filling mode,
  `focus = (1300, 400)`, `r = 80`, `R = 820`. Run for the representative dtypes
  by feeding the pipeline an f64 source (the pure kernel is f64; dtype restore is
  benched implicitly). Provide at least two kernel cases: `build_sampling_grid`
  alone, and `focus_resize_pipeline` (grid + bilinear) — so the grid vs sampling
  split is visible.
- **3-channel demo**: same as above but `(1920, 1080, 3)` source → `(512, 512, 3)`,
  to capture per-channel cost.
- **4K case** (optional but recommended): source `3840×2160` → `(1024, 1024)`,
  filling mode, scaled focus/radii (e.g. `focus = (2600, 800)`, `r = 160`,
  `R = 1640`). Demonstrates scaling.

Use `criterion`'s `Throughput::Elements(output_pixel_count)` so px/s is readable.
Runs under `just bench` (= `cargo bench`) with the release profile
(`lto = true`, `codegen-units = 1`). The `[[bench]] name = "throughput"
harness = false` entry in `Cargo.toml` is added by the implementer only after
`benches/throughput.rs` exists.

### 7.2 Python pytest-benchmark — `tests/test_benchmark.py` (end-to-end through binding)

Measures `focus_resize` (Rust `_core` path) round-tripping a real numpy array,
and compares against the POC on the identical input.

Required case (matches §7.1 demo and the README): source `1920×1080`,
`out_size (512, 512)`, filling mode, `focus = (1300, 400)`, `r = 80`, `R = 820`.
Run for `uint8` (image) and at least one float dtype. Marker
`@pytest.mark.benchmark` (also `@pytest.mark.parity` when it uses the POC as the
comparison baseline).

Pattern: time the Rust binding via the `benchmark` fixture; time the POC over a
few runs (median, no fixture); assert the Rust median is below the POC median
with margin.

### 7.3 Documented success criterion (concrete expectation)

On the demo case (`1920×1080 → 512×512`, filling mode), the Rust path must beat
the NumPy POC end-to-end. **Documented expectation: Rust ≥ 3× faster** than the
POC end-to-end on the demo case (median wall time). The pure criterion kernel is
expected to be substantially faster still (the binding adds dtype conversion +
PyArray↔ndarray copy overhead). The implementer / test-author records the
measured ratio.

The hard pass/fail gate the test enforces is the **relative** comparison
(`rust_median < poc_median`, with a comfortable margin so CI noise does not
flake); the ≥3× figure is the documented target the team aims for and reports.
Absolute px/s thresholds are advisory only (environment-dependent). If the
measured ratio is below 3× but Rust still clearly beats the POC, the test passes
but the gap is reported to the orchestrator as a result to investigate (it should
not silently pass a 1.05× "win" — keep the margin meaningful, e.g. require Rust
median ≤ POC median × 0.7 as a non-flaky floor while documenting 3× as the goal).

---

## 8. ACCEPTANCE CRITERIA (checklist)

The feature is done when ALL of these hold:

1. `just run` is green: `format` → `lint` → `build` → `test` → `type` all pass.
   - `cargo fmt` clean, `cargo clippy --all-targets -- -D warnings` clean.
   - `ruff format` / `ruff check` clean.
   - `maturin develop` builds `focus_resize._core` into the venv.
   - `cargo test` (Rust pure-logic unit + parity) green.
   - `uv run pytest` (integration + parity + benchmark + api_contract) green.
   - `uv run pyright` strict on `src/focus_resize` green.
2. Public API matches §1 exactly: names, signatures, keyword-only `decay_rate`,
   return types, `SamplingGrid` fields, `ExponentialFoveation` methods/properties,
   `Point`/`Size` aliases. Pinned by an `@pytest.mark.api_contract` test in
   `tests/test_api_contract.py` (via `inspect.signature` + `__all__` check).
3. `focus_resize.__all__` equals the six names in §1.4 (pinned by the
   `api_contract` test).
4. `src/focus_resize/_core.pyi` is in sync with the Rust `#[pymodule]` surface
   (pyright resolves all attribute/import access; no stub-vs-impl drift).
5. Parity tests pass within §6 tolerances: grid `atol=1e-9`, `kept` exact, float
   output `~1e-6` (f64 ~1e-9), integer output ±1 LSB — across both modes, all four
   dtypes, 2D and 3D, multiple focus positions.
6. dtype support: `uint8`, `uint16`, `float32`, `float64` all round-trip with
   dtype preserved; unsupported dtype raises `TypeError` with the supported-set
   message; integer restore is round-half-to-even + saturate.
7. Both throughput suites run: criterion (`just bench`) reports the pure-kernel
   demo (and 4K) cases; pytest-benchmark reports the end-to-end demo case AND
   asserts the Rust path beats the POC with margin (documented target ≥3×). The
   measured ratio is recorded.
8. Error/edge behavior per §5: the two `ValueError` preconditions fire with
   informative (substring-testable) messages; OOB focus / R-beyond-image produce
   0-fill not crashes; no validation beyond what the POC has (parity preserved).
9. Encapsulation honored: pure-layer signatures carry no pyo3; internal Rust
   fields are module-private / `pub(crate)` except what `tests/*.rs` must call;
   Python `_`-private where untested per `CLAUDE.md`.

---

## 9. Open questions for the orchestrator

1. **Non-positive `decay_rate` in spotlight mode**: the POC does not validate
   `β > 0`; this spec matches that (no guard) to preserve parity, accepting that
   `β ≤ 0` yields NaN/inf that propagate identically to the POC. If the
   orchestrator prefers a defensive `ValueError` for `β ≤ 0`, that is a
   deliberate deviation from strict POC parity and must be decided explicitly
   (and the parity tests adjusted to not feed `β ≤ 0`).
2. **ndim error class**: the POC never explicitly errors on ndim ∉ {2,3} (it
   would fail implicitly). This spec requires an explicit error; the choice
   between `ValueError` and `TypeError` for "image must be 2D or 3D" is left to
   the implementer unless the orchestrator pins it. (Recommendation: `ValueError`,
   since the dtype is fine but the shape is wrong.)
3. **Zero-size `out_size` axis**: spec says return an empty array without
   panicking and without tripping the filling precondition's divide. If the
   orchestrator wants a hard `ValueError` for empty output instead, say so; the
   POC would produce an empty array via `np.mgrid`, so "empty array" is the
   parity-preserving choice and the default here.
