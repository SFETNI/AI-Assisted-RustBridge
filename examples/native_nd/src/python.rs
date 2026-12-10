use numpy::ndarray::{Ix1, Ix2};
use numpy::{
    get_array_module, AllowTypeChange, IntoPyArray, PyArray1, PyArray2, PyArrayLikeDyn,
    PyReadonlyArrayDyn,
};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::{PyAny, PyAnyMethods, PyInt, PyModule};

use crate::kernels;

fn value_error(error: impl std::fmt::Display) -> PyErr {
    PyValueError::new_err(error.to_string())
}

fn float_array<'py>(
    value: &Bound<'py, PyAny>,
) -> PyResult<PyArrayLikeDyn<'py, f64, AllowTypeChange>> {
    value.extract().map_err(value_error)
}

fn integer_array<'py>(
    py: Python<'py>,
    value: &Bound<'py, PyAny>,
) -> PyResult<PyArrayLikeDyn<'py, i64, AllowTypeChange>> {
    let array = get_array_module(py)
        .map_err(value_error)?
        .call_method1("asarray", (value,))
        .map_err(value_error)?;
    let ndim: usize = array
        .getattr("ndim")
        .and_then(|item| item.extract())
        .map_err(value_error)?;
    let size: usize = array
        .getattr("size")
        .and_then(|item| item.extract())
        .map_err(value_error)?;
    let kind: String = array
        .getattr("dtype")
        .and_then(|dtype| dtype.getattr("kind"))
        .and_then(|item| item.extract())
        .map_err(value_error)?;
    if ndim != 1 || size == 0 || (kind != "i" && kind != "u") {
        return Err(PyValueError::new_err("expected a nonempty integer vector"));
    }
    value.extract().map_err(value_error)
}

fn python_float(py: Python<'_>, value: &Bound<'_, PyAny>) -> PyResult<f64> {
    py.import("builtins")
        .and_then(|builtins| builtins.getattr("float"))
        .and_then(|float| float.call1((value,)))
        .and_then(|result| result.extract())
        .map_err(value_error)
}

fn python_window(value: &Bound<'_, PyAny>) -> PyResult<usize> {
    if !value.is_exact_instance_of::<PyInt>() {
        return Err(PyValueError::new_err("invalid window"));
    }
    value
        .extract()
        .map_err(|_| PyValueError::new_err("invalid window"))
}

fn vector_view<'a>(
    array: &'a PyReadonlyArrayDyn<'_, f64>,
) -> PyResult<numpy::ndarray::ArrayView1<'a, f64>> {
    array
        .as_array()
        .into_dimensionality::<Ix1>()
        .map_err(value_error)
}

fn matrix_view<'a>(
    array: &'a PyReadonlyArrayDyn<'_, f64>,
) -> PyResult<numpy::ndarray::ArrayView2<'a, f64>> {
    array
        .as_array()
        .into_dimensionality::<Ix2>()
        .map_err(value_error)
}

#[pyfunction]
fn standardize<'py>(py: Python<'py>, x: &Bound<'py, PyAny>) -> PyResult<Bound<'py, PyArray2<f64>>> {
    let array = float_array(x)?;
    let output = kernels::standardize(matrix_view(&array)?).map_err(value_error)?;
    Ok(output.into_pyarray(py))
}

#[pyfunction]
fn minmax<'py>(py: Python<'py>, x: &Bound<'py, PyAny>) -> PyResult<Bound<'py, PyArray2<f64>>> {
    let array = float_array(x)?;
    let output = kernels::minmax(matrix_view(&array)?).map_err(value_error)?;
    Ok(output.into_pyarray(py))
}

#[pyfunction]
fn row_l2<'py>(py: Python<'py>, x: &Bound<'py, PyAny>) -> PyResult<Bound<'py, PyArray2<f64>>> {
    let array = float_array(x)?;
    let output = kernels::row_l2(matrix_view(&array)?).map_err(value_error)?;
    Ok(output.into_pyarray(py))
}

#[pyfunction]
fn linear_scores<'py>(
    py: Python<'py>,
    x: &Bound<'py, PyAny>,
    weights: &Bound<'py, PyAny>,
    bias: &Bound<'py, PyAny>,
) -> PyResult<Bound<'py, PyArray1<f64>>> {
    let values = float_array(x)?;
    let weights = float_array(weights)?;
    let bias = python_float(py, bias)?;
    let output = kernels::linear_scores(matrix_view(&values)?, vector_view(&weights)?, bias)
        .map_err(value_error)?;
    Ok(output.into_pyarray(py))
}

#[pyfunction]
fn clip_vector<'py>(
    py: Python<'py>,
    x: &Bound<'py, PyAny>,
    lo: &Bound<'py, PyAny>,
    hi: &Bound<'py, PyAny>,
) -> PyResult<Bound<'py, PyArray1<f64>>> {
    let values = float_array(x)?;
    let low = python_float(py, lo)?;
    let high = python_float(py, hi)?;
    let output = kernels::clip_vector(vector_view(&values)?, low, high).map_err(value_error)?;
    Ok(output.into_pyarray(py))
}

#[pyfunction]
fn moving_average<'py>(
    py: Python<'py>,
    x: &Bound<'py, PyAny>,
    window: &Bound<'py, PyAny>,
) -> PyResult<Bound<'py, PyArray1<f64>>> {
    let values = float_array(x)?;
    let output = kernels::moving_average(vector_view(&values)?, python_window(window)?)
        .map_err(value_error)?;
    Ok(output.into_pyarray(py))
}

#[pyfunction]
fn ewma<'py>(
    py: Python<'py>,
    x: &Bound<'py, PyAny>,
    alpha: &Bound<'py, PyAny>,
) -> PyResult<Bound<'py, PyArray1<f64>>> {
    let values = float_array(x)?;
    let values_view = vector_view(&values)?;
    let alpha = python_float(py, alpha)?;
    let output = kernels::ewma(values_view, alpha).map_err(value_error)?;
    Ok(output.into_pyarray(py))
}

#[pyfunction]
fn dtw_distance<'py>(
    py: Python<'py>,
    a: &Bound<'py, PyAny>,
    b: &Bound<'py, PyAny>,
) -> PyResult<f64> {
    let left = float_array(a)?;
    let right = float_array(b)?;
    let left_view = vector_view(&left)?;
    let right_view = vector_view(&right)?;
    py.detach(|| kernels::dtw_distance(left_view, right_view))
        .map_err(value_error)
}

#[pyfunction]
#[allow(clippy::too_many_arguments)]
fn tree_predict<'py>(
    py: Python<'py>,
    x: &Bound<'py, PyAny>,
    feature: &Bound<'py, PyAny>,
    threshold: &Bound<'py, PyAny>,
    left: &Bound<'py, PyAny>,
    right: &Bound<'py, PyAny>,
    value: &Bound<'py, PyAny>,
) -> PyResult<Bound<'py, PyArray1<f64>>> {
    let values = float_array(x)?;
    let feature = integer_array(py, feature)?;
    let threshold = float_array(threshold)?;
    let left = integer_array(py, left)?;
    let right = integer_array(py, right)?;
    let leaf_value = float_array(value)?;
    let feature_view = feature
        .as_array()
        .into_dimensionality::<Ix1>()
        .map_err(value_error)?;
    let left_view = left
        .as_array()
        .into_dimensionality::<Ix1>()
        .map_err(value_error)?;
    let right_view = right
        .as_array()
        .into_dimensionality::<Ix1>()
        .map_err(value_error)?;
    let values_view = matrix_view(&values)?;
    let threshold_view = vector_view(&threshold)?;
    let leaf_value_view = vector_view(&leaf_value)?;
    let output = kernels::tree_predict(
        values_view,
        feature_view,
        threshold_view,
        left_view,
        right_view,
        leaf_value_view,
    )
    .map_err(value_error)?;
    Ok(output.into_pyarray(py))
}

#[pyfunction]
fn rolling_max<'py>(
    py: Python<'py>,
    x: &Bound<'py, PyAny>,
    window: &Bound<'py, PyAny>,
) -> PyResult<Bound<'py, PyArray1<f64>>> {
    let values = float_array(x)?;
    let values_view = vector_view(&values)?;
    let window = python_window(window)?;
    let output = kernels::rolling_max(values_view, window).map_err(value_error)?;
    Ok(output.into_pyarray(py))
}

#[pymodule]
fn rustbridge_nd(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_function(wrap_pyfunction!(standardize, module)?)?;
    module.add_function(wrap_pyfunction!(minmax, module)?)?;
    module.add_function(wrap_pyfunction!(row_l2, module)?)?;
    module.add_function(wrap_pyfunction!(linear_scores, module)?)?;
    module.add_function(wrap_pyfunction!(clip_vector, module)?)?;
    module.add_function(wrap_pyfunction!(moving_average, module)?)?;
    module.add_function(wrap_pyfunction!(ewma, module)?)?;
    module.add_function(wrap_pyfunction!(dtw_distance, module)?)?;
    module.add_function(wrap_pyfunction!(tree_predict, module)?)?;
    module.add_function(wrap_pyfunction!(rolling_max, module)?)?;
    Ok(())
}
