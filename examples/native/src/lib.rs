#![forbid(unsafe_code)]

pub mod core;

#[cfg(feature = "python")]
mod python {
    use crate::core;
    use pyo3::exceptions::PyValueError;
    use pyo3::prelude::*;
    use pyo3::types::PyModule;

    fn convert<T>(result: core::BridgeResult<T>) -> PyResult<T> {
        result.map_err(PyValueError::new_err)
    }

    #[pyfunction]
    fn standardize(x: Vec<Vec<f64>>) -> PyResult<Vec<Vec<f64>>> { convert(core::standardize(&x)) }

    #[pyfunction]
    fn minmax(x: Vec<Vec<f64>>) -> PyResult<Vec<Vec<f64>>> { convert(core::minmax(&x)) }

    #[pyfunction]
    fn row_l2(x: Vec<Vec<f64>>) -> PyResult<Vec<Vec<f64>>> { convert(core::row_l2(&x)) }

    #[pyfunction]
    fn linear_scores(x: Vec<Vec<f64>>, weights: Vec<f64>, bias: f64) -> PyResult<Vec<f64>> { convert(core::linear_scores(&x, &weights, bias)) }

    #[pyfunction]
    fn clip_vector(x: Vec<f64>, lo: f64, hi: f64) -> PyResult<Vec<f64>> { convert(core::clip_vector(&x, lo, hi)) }

    #[pyfunction]
    fn moving_average(x: Vec<f64>, window: i64) -> PyResult<Vec<f64>> { convert(core::moving_average(&x, window)) }

    #[pymodule]
    fn rustbridge_native(m: &Bound<'_, PyModule>) -> PyResult<()> {
        m.add_function(wrap_pyfunction!(standardize, m)?)?;
        m.add_function(wrap_pyfunction!(minmax, m)?)?;
        m.add_function(wrap_pyfunction!(row_l2, m)?)?;
        m.add_function(wrap_pyfunction!(linear_scores, m)?)?;
        m.add_function(wrap_pyfunction!(clip_vector, m)?)?;
        m.add_function(wrap_pyfunction!(moving_average, m)?)?;
        Ok(())
    }
}
