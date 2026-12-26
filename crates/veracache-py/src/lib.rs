//! Python bindings for veracache.
//!
//! JSON text crosses the boundary, and every call blocks without holding the
//! interpreter lock. `python/veracache/__init__.py` makes the calls async and
//! is the package's public API.

#![warn(missing_docs)]

use pyo3::exceptions::{PyRuntimeError, PyValueError};
use pyo3::prelude::*;
use tokio::runtime::Runtime;
use veracache::{Error, JsonCache};

/// A cache that takes and returns JSON text.
#[pyclass(frozen)]
struct NativeCache {
    cache: JsonCache,
    runtime: Runtime,
}

#[pymethods]
impl NativeCache {
    #[new]
    fn new(py: Python<'_>, settings: &str) -> PyResult<Self> {
        py.detach(|| {
            let runtime = Runtime::new()?;
            let cache = runtime.block_on(JsonCache::create(settings));
            let cache = cache.map_err(to_python)?;
            Ok(Self { cache, runtime })
        })
    }

    fn get(&self, py: Python<'_>, request: &str) -> PyResult<Option<String>> {
        self.run(py, self.cache.get(request))
    }

    fn set(&self, py: Python<'_>, request: &str, response: String, options: &str) -> PyResult<()> {
        self.run(py, self.cache.set(request, response, options))
    }

    fn feedback(&self, py: Python<'_>, report: &str) -> PyResult<bool> {
        self.run(py, self.cache.feedback(report))
    }

    fn delete(&self, py: Python<'_>, filter: &str) -> PyResult<u64> {
        self.run(py, self.cache.delete(filter))
    }

    fn purge_expired(&self, py: Python<'_>) -> PyResult<u64> {
        self.run(py, self.cache.purge_expired())
    }

    #[getter]
    fn error_count(&self) -> u64 {
        self.cache.error_count()
    }
}

impl NativeCache {
    fn run<T: Send>(
        &self,
        py: Python<'_>,
        call: impl Future<Output = veracache::Result<T>> + Send,
    ) -> PyResult<T> {
        py.detach(|| self.runtime.block_on(call)).map_err(to_python)
    }
}

fn to_python(error: Error) -> PyErr {
    match error {
        Error::Config(_) | Error::Request(_) => PyValueError::new_err(error.to_string()),
        _ => PyRuntimeError::new_err(error.to_string()),
    }
}

#[pymodule]
fn _native(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_class::<NativeCache>()
}
