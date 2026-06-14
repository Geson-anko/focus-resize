set shell := ["bash", "-uc"]

# Default: list available recipes.
default:
    @just --list

# ===== Environment setup ================================================

# `uv sync` resolves the dev group AND builds the extension into the venv via the
# maturin editable backend; the follow-up `just build` guarantees a fresh debug
# `.so` in place. Idempotent.
#
# First-time setup: sync the uv environment and build the Rust extension so that
# `import focus_resize` works immediately.
setup:
    uv sync
    just build

# `--skip-install` builds the extension module in place without re-resolving the
# project's dependencies (that is `setup`'s job via `uv sync`); it also avoids
# maturin shelling out to `uv pip install --group`, which older uv versions reject.
# `--no-sync` keeps this fast by not re-checking the lockfile on every rebuild.
#
# Build the `focus_resize._core` extension in place; the inner-loop command to
# re-run after editing any `src/*.rs`.
build:
    uv run --no-sync maturin develop --skip-install

# ===== Rust (src/, tests/*.rs, benches/) ================================

# Format Rust sources with rustfmt.
rust-fmt:
    cargo fmt

# Lint Rust with clippy; warnings are errors and all targets are checked.
# `--features extension-module` so the pyo3 `mod binding` surface is lint-gated too.
rust-lint:
    cargo clippy --all-targets --features extension-module -- -D warnings

# Run Rust tests (pure-logic unit tests in tests/*.rs against the rlib).
rust-test:
    cargo test

# Run criterion throughput benchmarks (pure-kernel; benches/).
bench:
    cargo bench

# ===== Python (src/focus_resize/, tests/test_*.py) =====================

# Format Python: ruff format, then ruff check with autofix.
py-fmt:
    uv run ruff format
    uv run ruff check --fix

# Lint Python with ruff (no fixes; report only).
py-lint:
    uv run ruff check

# Run the Python test suite (integration / parity / benchmark) via pytest.
py-test:
    uv run pytest

# Type-check the Python surface with pyright (strict on src/focus_resize).
py-type:
    uv run pyright

# Run the interactive focus_resize explorer (pass-through ARGS, e.g. `just ui --image photo.jpg`).
ui ARGS="":
    uv run python examples/interactive_focus_resize.py {{ARGS}}

# ===== Cross-cutting aggregates =========================================

# Format every language (Rust + Python).
format: rust-fmt py-fmt

# Lint every language (Rust + Python).
lint: rust-lint py-lint

# Run every test suite (Rust + Python).
test: rust-test py-test

# Type-check the project (Python only; Rust types are checked by the compiler).
type: py-type

# Pre-commit gate: format -> lint -> build -> test -> type, in order.
run: format lint build test type
