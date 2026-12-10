use numpy::ndarray::{Ix1, Ix2};
use numpy::{get_array_module, AllowTypeChange, PyArray1, PyArrayLikeDyn};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::{PyAny, PyAnyMethods, PyBool, PyInt, PyModule};

use crate::kernels;

fn value_error(error: impl std::fmt::Display) -> PyErr {
    PyValueError::new_err(error.to_string())
}

fn float_array<'py>(
    value: &Bound<'py, PyAny>,
) -> PyResult<PyArrayLikeDyn<'py, f64, AllowTypeChange>> {
    value.extract().map_err(value_error)
}

fn vector(value: &Bound<'_, PyAny>) -> PyResult<Vec<f64>> {
    let array = float_array(value)?;
    let view = array
        .as_array()
        .into_dimensionality::<Ix1>()
        .map_err(value_error)?;
    Ok(view.iter().copied().collect())
}

fn matrix(value: &Bound<'_, PyAny>) -> PyResult<(Vec<f64>, usize, usize)> {
    let array = float_array(value)?;
    let view = array
        .as_array()
        .into_dimensionality::<Ix2>()
        .map_err(value_error)?;
    let (rows, cols) = view.dim();
    Ok((view.iter().copied().collect(), rows, cols))
}

fn python_float(py: Python<'_>, value: &Bound<'_, PyAny>) -> PyResult<f64> {
    py.import("builtins")
        .and_then(|builtins| builtins.getattr("float"))
        .and_then(|float| float.call1((value,)))
        .and_then(|result| result.extract())
        .map_err(value_error)
}

fn strict_int(py: Python<'_>, value: &Bound<'_, PyAny>) -> PyResult<i64> {
    if value.is_instance_of::<PyBool>() {
        return Err(value_error("expected an integer"));
    }
    let is_numpy_integer = get_array_module(py)
        .and_then(|numpy| numpy.getattr("integer"))
        .and_then(|integer| value.is_instance(&integer))
        .map_err(value_error)?;
    if !value.is_instance_of::<PyInt>() && !is_numpy_integer {
        return Err(value_error("expected an integer"));
    }
    value
        .extract()
        .map_err(|_| value_error("expected an integer"))
}

fn checked_index(value: i64, low: usize, high: usize, name: &str) -> PyResult<usize> {
    let converted = usize::try_from(value).map_err(|_| value_error("integer out of range"))?;
    if converted < low || converted > high {
        return Err(value_error(format!("{name} is outside the declared range")));
    }
    Ok(converted)
}

#[pyfunction]
fn detect_peaks<'py>(
    py: Python<'py>,
    x: &Bound<'py, PyAny>,
    threshold: &Bound<'py, PyAny>,
    refractory: &Bound<'py, PyAny>,
) -> PyResult<Bound<'py, PyArray1<i64>>> {
    let values = vector(x)?;
    let threshold = python_float(py, threshold)?;
    let refractory = checked_index(strict_int(py, refractory)?, 0, values.len(), "refractory")?;
    let output = py
        .detach(|| kernels::detect_peaks(&values, threshold, refractory))
        .map_err(value_error)?;
    Ok(PyArray1::from_vec(py, output))
}

#[pyfunction]
fn haversine_km<'py>(
    py: Python<'py>,
    lat1: &Bound<'py, PyAny>,
    lon1: &Bound<'py, PyAny>,
    lat2: &Bound<'py, PyAny>,
    lon2: &Bound<'py, PyAny>,
) -> PyResult<Bound<'py, PyArray1<f64>>> {
    let lat1 = vector(lat1)?;
    let lon1 = vector(lon1)?;
    let lat2 = vector(lat2)?;
    let lon2 = vector(lon2)?;
    let output = py
        .detach(|| kernels::haversine_km(&lat1, &lon1, &lat2, &lon2))
        .map_err(value_error)?;
    Ok(PyArray1::from_vec(py, output))
}

#[pyfunction]
fn knn_mean_distance<'py>(
    py: Python<'py>,
    points: &Bound<'py, PyAny>,
    k: &Bound<'py, PyAny>,
) -> PyResult<Bound<'py, PyArray1<f64>>> {
    let (points, rows, cols) = matrix(points)?;
    let maximum = rows.saturating_sub(1);
    let k = checked_index(strict_int(py, k)?, 1, maximum, "k")?;
    let output = py
        .detach(|| kernels::knn_mean_distance(&points, rows, cols, k))
        .map_err(value_error)?;
    Ok(PyArray1::from_vec(py, output))
}

#[pymodule]
fn signal_features_rs(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_function(wrap_pyfunction!(detect_peaks, module)?)?;
    module.add_function(wrap_pyfunction!(haversine_km, module)?)?;
    module.add_function(wrap_pyfunction!(knn_mean_distance, module)?)?;
    Ok(())
}
