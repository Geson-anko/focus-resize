# focus_resize

A **foveated resize** for images: keep a disk around a chosen focus point at 1:1
scale, smoothly compress the periphery with exponential decay, reject everything
beyond a cutoff radius, and inverse-map/bilinear-resample into the target size.
It is a "focus on point `P`" crop-and-warp, like the human eye's fovea.

This is a **Rust-accelerated** Python library (a [pyo3](https://pyo3.rs) +
[maturin](https://www.maturin.rs) extension) that ports the NumPy proof of
concept in [`focus_resize_poc/`](./focus_resize_poc/). The Rust kernels stay
numerically equivalent to the POC (parity is a test requirement) while running
the heavy resampling loops with the GIL released.

| source 1920x1080                     | naive downscale 512x512     | `focus_resize` 512x512     |
| :----------------------------------: | :-------------------------: | :------------------------: |
| ![demo](./focus_resize_poc/demo.png) | region near `P` collapses   | `P` is enlarged & centered |

Near `P` (yellow marker) the naive downscale crushes detail, whereas
`focus_resize` enlarges that region, places it at the center, and smoothly
compresses the surroundings.

## How it works

A radial warp by inverse mapping. We design a map between the output radius
`ρ` (distance from the output center) and the source radius `d` (distance from
`P` in the source image), then bilinearly sample the source for every output
pixel.

The local resolution `dρ/dd` is `1` (1:1) inside the retention radius `r`, and
decays exponentially outside it:

$$
\frac{d\rho}{dd} =
\begin{cases}
1 & d \le r \\
e^{-\beta (d - r)} & d > r
\end{cases}
$$

Because the value is `1` at `d = r`, the slope is continuous (C1-continuous) and
there is no kink at the seam. Integrating gives the forward map and its
closed-form inverse:

$$
\rho = G(d) = r + \frac{1 - e^{-\beta (d - r)}}{\beta},
\qquad
d = f(\rho) = r - \frac{\ln\!\bigl(1 - \beta (\rho - r)\bigr)}{\beta}
$$

`f` and `G` are mutual inverses (round-trip error ~1e-13), so a detection in the
output can be mapped back to source coordinates via `G`.

See [`focus_resize_poc/mapping.png`](./focus_resize_poc/mapping.png) for the
mapping profile.

### Two modes

| mode      | parameter         | behavior                                                        | constraint      |
| --------- | ----------------- | --------------------------------------------------------------- | --------------- |
| filling   | `decay_rate=None` | fills the output with no margin (`R` maps to the output corner) | `r < ρ_out < R` |
| spotlight | `decay_rate=β`    | rejects (zeros) everything beyond `R`                           | `r < R`         |

In **filling** mode the decay rate `β` is solved automatically by bisection from
the condition `G(R) = ρ_out`, where `ρ_out` is the output half-diagonal. `G(R)`
is monotonic in `β`, so the solution is unique — you only specify `r`, `R`, and
the output size.

In **spotlight** mode you pass `β` explicitly and set `R < ρ_out` so the
periphery is rejected (zeroed). See
[`focus_resize_poc/spotlight.png`](./focus_resize_poc/spotlight.png).

## Usage

```python
import numpy as np
from focus_resize import focus_resize

img = ...  # (H, W) or (H, W, C); the input dtype is preserved

# filling mode (β auto): enlarge around P and completely fill 512x512
out = focus_resize(
    img,
    focus=(1300, 400),
    retention_radius=80,
    cutoff_radius=820,
    out_size=(512, 512),
)

# spotlight mode (β explicit): reject everything beyond R (black)
spot = focus_resize(
    img,
    focus=(960, 540),
    retention_radius=60,
    cutoff_radius=240,
    out_size=(512, 512),
    decay_rate=0.02,
)
```

### Public API

- `focus_resize(image, focus, retention_radius, cutoff_radius, out_size, *, decay_rate=None) -> ndarray`
  — the end-to-end resize; preserves the input dtype.
- `build_sampling_grid(focus, retention_radius, cutoff_radius, out_size, *, decay_rate=None) -> SamplingGrid`
  — just the inverse-mapping sample coordinates, so you can feed them to e.g.
  PyTorch's `grid_sample` for a differentiable, batched warp.
- `ExponentialFoveation(retention_radius, cutoff_radius, decay_rate)` — the pure
  1-D radial map, with `.filling(retention_radius, cutoff_radius, out_half_diagonal)`,
  `.to_source_distance(arr)` (inverse `f`), and `.to_out_radius(arr)` (forward `G`).
- `SamplingGrid` — holds `sample_x`, `sample_y`, `kept` (cutoff mask), and the
  `foveation` used to build it.

Type aliases: `Point = tuple[float, float]` (x = column, y = row),
`Size = tuple[int, int]` (width, height).

`build_sampling_grid` exposes the sampling coordinates and the `kept` mask
directly, so normalizing the coordinates to `[-1, 1]` lets you pass them to a
differentiable resampler and multiply by `kept` to reject the periphery.

## Development setup

This repository uses [uv](https://docs.astral.sh/uv/) for the Python side,
[`just`](https://github.com/casey/just) as the task runner, and `maturin` to
build the Rust extension into the virtualenv.

```sh
uv sync          # create the venv and install dev dependencies
just build       # uv run maturin develop — build the _core extension into the venv
just test        # cargo test + pytest
just run         # the pre-commit gate: format → lint → build → test → type
```

Other useful recipes:

| recipe        | what it does                                               |
| ------------- | --------------------------------------------------------- |
| `just setup`  | `uv sync` plus build the extension into the venv          |
| `just format` | `cargo fmt` + `ruff format`/`ruff check --fix`            |
| `just lint`   | `clippy --all-targets -- -D warnings` + `ruff check`       |
| `just type`   | `uv run pyright` (strict)                                 |
| `just bench`  | `cargo bench` (criterion throughput benchmarks)           |

### Interactive UI

```sh
just ui                       # synthetic radial scene (default 1000x1000)
just ui --image photo.jpg     # load a real image (PIL-readable)
just ui --size 1200 1200      # synthetic scene at a custom size
```

Launches the interactive explorer in
[`examples/interactive_focus_resize.py`](./examples/interactive_focus_resize.py)
(install the `ui` extra for matplotlib / Pillow; `just ui` forwards any extra
arguments). The window shows the source image (with the focus marker and the
lime `r` / dashed-red `R` circles), the live `focus_resize` output, and a
resolution-profile panel (`dρ/dd` vs output radius) titled with the solved/used
`β`.

Controls:

- **Click** anywhere on the source image to set the focus point `P`.
- **retention r** / **cutoff R** sliders set the radii.
- **mode** radio: `filling` (`β` auto-solved by bisection; the `β` slider is
  greyed out) vs `spotlight` (`β` taken from the slider).
- **decay β** slider sets `β` in spotlight mode.

Invalid combinations (filling needs `r < output half-diagonal < R`; both modes
need `r < R`) are caught and shown as a message on the output panel instead of
crashing. The output size is fixed at 512x512.

For a headless single-frame render (CI / smoke test, no GUI), use `--smoke`:

```sh
MPLBACKEND=Agg uv run python examples/interactive_focus_resize.py \
    --smoke out.png
```

## Installation

`focus_resize` is **not published to PyPI yet**. Until then, build from source:

```sh
uv sync
just build   # builds and installs focus_resize._core into the active venv
```

## License

MIT.
