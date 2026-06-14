//! pyo3 binding layer for `focus_resize._core`.
//!
//! Holds all pyo3/numpy types and contains no numerics beyond dtype dispatch,
//! ndarray <-> PyArray conversion, and GIL management. All computation is
//! delegated to the pure modules (`foveation`, `grid`, `sampling`, `resize`).

// The pyo3 0.22 `#[pyfunction]` / `#[pymethods]` macro expansions emit an
// `.into()` on the returned `PyResult`, which clippy mis-flags as
// `useless_conversion` and attributes to the user's return-type span. None of
// the hand-written code in the pure modules performs such a conversion, so
// allowing it at the crate root only silences the macro false positive.
#![allow(clippy::useless_conversion)]

pub mod foveation;
pub mod grid;
pub mod resize;
pub mod sampling;

// The pyo3 binding surface is only compiled when the `extension-module` feature
// is on (maturin enables it; see Cargo.toml). A bare `cargo test` / `cargo bench`
// builds without it and links only the pure modules above into the rlib, so the
// standalone harness binaries do not pull in pyo3's libpython-bound type-object
// statics and start cleanly under the release-profile bench harness.
#[cfg(feature = "extension-module")]
mod binding {
    use ndarray::ArrayD;
    use numpy::{PyArray2, PyArrayDyn, PyArrayMethods, PyReadonlyArrayDyn};
    use pyo3::exceptions::{PyTypeError, PyValueError};
    use pyo3::prelude::*;
    use pyo3::types::PyTuple;

    use crate::foveation::FoveationError;
    use crate::resize::{focus_resize_pipeline, RestoreDtype};

    const DTYPE_MESSAGE: &str = "image dtype must be uint8, uint16, float32, or float64";
    const NDIM_MESSAGE: &str = "image must be 2D (H, W) or 3D (H, W, C)";

    /// Map a pure-layer `FoveationError` to a Python `ValueError`.
    fn to_py_value_error(err: FoveationError) -> PyErr {
        PyValueError::new_err(err.message())
    }

    /// Foveated focus resize: keep the focus disk at 1:1 and exponentially compress
    /// the periphery, then crop to `out_size`. Output dtype matches the input.
    #[pyfunction]
    #[pyo3(signature = (image, focus, retention_radius, cutoff_radius, out_size, *, decay_rate=None))]
    fn focus_resize<'py>(
        py: Python<'py>,
        image: &Bound<'py, PyAny>,
        focus: (f64, f64),
        retention_radius: f64,
        cutoff_radius: f64,
        out_size: (usize, usize),
        decay_rate: Option<f64>,
    ) -> PyResult<Bound<'py, PyAny>> {
        // Dispatch on the first matching dtype; each arm runs the same generic
        // `run_dtype::<T>` pipeline on the downcast array.
        macro_rules! dispatch {
            ($($ty:ty),+ $(,)?) => {
                $(
                    if let Ok(arr) = image.downcast::<PyArrayDyn<$ty>>() {
                        return run_dtype::<$ty>(
                            py,
                            arr.readonly(),
                            focus,
                            retention_radius,
                            cutoff_radius,
                            out_size,
                            decay_rate,
                        );
                    }
                )+
            };
        }
        dispatch!(u8, u16, f32, f64);
        Err(PyTypeError::new_err(DTYPE_MESSAGE))
    }

    /// Generic per-dtype pipeline: source view -> owned f64 (under GIL), release GIL
    /// for the heavy pipeline, restore dtype `T` elementwise, return a `PyArray`.
    fn run_dtype<'py, T>(
        py: Python<'py>,
        image: PyReadonlyArrayDyn<'py, T>,
        focus: (f64, f64),
        retention_radius: f64,
        cutoff_radius: f64,
        out_size: (usize, usize),
        decay_rate: Option<f64>,
    ) -> PyResult<Bound<'py, PyAny>>
    where
        T: numpy::Element + Copy + RestoreDtype,
        f64: From<T>,
    {
        let view = image.as_array();
        if view.ndim() != 2 && view.ndim() != 3 {
            return Err(PyValueError::new_err(NDIM_MESSAGE));
        }
        // Copy into a C-contiguous owned f64 array under the GIL; the pipeline then
        // runs GIL-free on this owned data (no Python objects cross the boundary).
        let src: ArrayD<f64> = view.as_standard_layout().to_owned().mapv(|v| f64::from(v));

        let pipeline_result = py.allow_threads(|| {
            focus_resize_pipeline(
                src.view(),
                focus,
                retention_radius,
                cutoff_radius,
                out_size,
                decay_rate,
            )
        });
        let out: ArrayD<f64> = match pipeline_result {
            Ok(out) => out,
            Err(err) => return Err(to_py_value_error(err)),
        };

        let restored: ArrayD<T> = out.mapv(|v| T::restore(v));
        let pyarray = PyArrayDyn::<T>::from_owned_array_bound(py, restored);
        Ok(pyarray.into_any())
    }

    /// Raw grid builder exposed to Python as `_core._build_sampling_grid`.
    ///
    /// Returns `(sample_x, sample_y, kept, foveation)`; the Python wrapper packs
    /// these into the public `SamplingGrid` dataclass.
    #[pyfunction]
    #[pyo3(signature = (focus, retention_radius, cutoff_radius, out_size, *, decay_rate=None))]
    fn _build_sampling_grid<'py>(
        py: Python<'py>,
        focus: (f64, f64),
        retention_radius: f64,
        cutoff_radius: f64,
        out_size: (usize, usize),
        decay_rate: Option<f64>,
    ) -> PyResult<Bound<'py, PyTuple>> {
        let build_result = py.allow_threads(|| {
            crate::grid::build_sampling_grid(
                focus,
                retention_radius,
                cutoff_radius,
                out_size,
                decay_rate,
            )
        });
        let (grid, foveation) = match build_result {
            Ok(pair) => pair,
            Err(err) => return Err(to_py_value_error(err)),
        };

        let sample_x = dyn_f64_to_py(py, grid.sample_x);
        let sample_y = dyn_f64_to_py(py, grid.sample_y);
        let kept = PyArrayDyn::<bool>::from_owned_array_bound(py, grid.kept);
        let fov = Bound::new(py, ExponentialFoveation { inner: foveation })?;

        Ok(PyTuple::new_bound(
            py,
            [
                sample_x.into_any(),
                sample_y.into_any(),
                kept.into_any(),
                fov.into_any(),
            ],
        ))
    }

    /// Move an owned 2-D-as-dyn f64 array into a numpy array (zero-copy).
    fn dyn_f64_to_py(py: Python<'_>, arr: ArrayD<f64>) -> Bound<'_, PyArray2<f64>> {
        let arr2 = arr
            .into_dimensionality::<ndarray::Ix2>()
            .expect("grid arrays are 2-D");
        numpy::PyArray2::<f64>::from_owned_array_bound(py, arr2)
    }

    /// Exponential-decay radial foveation map exposed to Python (frozen).
    #[pyclass(frozen, module = "focus_resize._core")]
    #[derive(Clone)]
    struct ExponentialFoveation {
        inner: crate::foveation::ExponentialFoveation,
    }

    #[pymethods]
    impl ExponentialFoveation {
        #[new]
        fn new(retention_radius: f64, cutoff_radius: f64, decay_rate: f64) -> Self {
            ExponentialFoveation {
                inner: crate::foveation::ExponentialFoveation::new(
                    retention_radius,
                    cutoff_radius,
                    decay_rate,
                ),
            }
        }

        /// Filling mode: solve the decay rate so `R` maps to `out_half_diagonal`.
        #[classmethod]
        fn filling(
            _cls: &Bound<'_, pyo3::types::PyType>,
            retention_radius: f64,
            cutoff_radius: f64,
            out_half_diagonal: f64,
        ) -> PyResult<Self> {
            match crate::foveation::ExponentialFoveation::filling(
                retention_radius,
                cutoff_radius,
                out_half_diagonal,
            ) {
                Ok(inner) => Ok(ExponentialFoveation { inner }),
                Err(err) => Err(to_py_value_error(err)),
            }
        }

        /// Inverse map f: output radius rho -> source distance d (elementwise).
        fn to_source_distance<'py>(
            &self,
            py: Python<'py>,
            out_radius: PyReadonlyArrayDyn<'py, f64>,
        ) -> Bound<'py, PyArrayDyn<f64>> {
            let view = out_radius.as_array();
            let src = view.as_standard_layout().to_owned();
            let inner = self.inner;
            let result: ArrayD<f64> =
                py.allow_threads(|| inner.to_source_distance_array(src.view()));
            PyArrayDyn::<f64>::from_owned_array_bound(py, result)
        }

        /// Forward map G: source distance d -> output radius rho (elementwise).
        fn to_out_radius<'py>(
            &self,
            py: Python<'py>,
            source_distance: PyReadonlyArrayDyn<'py, f64>,
        ) -> Bound<'py, PyArrayDyn<f64>> {
            let view = source_distance.as_array();
            let src = view.as_standard_layout().to_owned();
            let inner = self.inner;
            let result: ArrayD<f64> = py.allow_threads(|| inner.to_out_radius_array(src.view()));
            PyArrayDyn::<f64>::from_owned_array_bound(py, result)
        }

        #[getter]
        fn retention_radius(&self) -> f64 {
            self.inner.retention_radius()
        }

        #[getter]
        fn cutoff_radius(&self) -> f64 {
            self.inner.cutoff_radius()
        }

        #[getter]
        fn decay_rate(&self) -> f64 {
            self.inner.decay_rate()
        }
    }

    /// The `focus_resize._core` extension module.
    #[pymodule]
    fn _core(m: &Bound<'_, PyModule>) -> PyResult<()> {
        m.add_function(wrap_pyfunction!(focus_resize, m)?)?;
        m.add_function(wrap_pyfunction!(_build_sampling_grid, m)?)?;
        m.add_class::<ExponentialFoveation>()?;
        Ok(())
    }
} // mod binding
