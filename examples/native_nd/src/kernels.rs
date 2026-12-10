use numpy::ndarray::{Array1, Array2, ArrayView1, ArrayView2};

pub type BridgeResult<T> = Result<T, &'static str>;

const LIMIT: f64 = 1e6;
const MAX_DTW_LEN: usize = 2000;
const MAX_TREE_NODES: usize = 10_000;
const PAIRWISE_BLOCK: usize = 128;

fn bounded(value: f64) -> bool {
    value.is_finite() && value.abs() <= LIMIT
}

fn validate_vector(values: ArrayView1<'_, f64>) -> BridgeResult<()> {
    let invalid = if let Some(slice) = values.as_slice() {
        slice.iter().copied().any(|value| !bounded(value))
    } else {
        values.iter().copied().any(|value| !bounded(value))
    };
    if values.is_empty() || invalid {
        return Err("expected a nonempty finite vector with abs(x) <= 1e6");
    }
    Ok(())
}

fn validate_matrix(values: ArrayView2<'_, f64>) -> BridgeResult<()> {
    let invalid = if let Some(slice) = values.as_slice() {
        slice.iter().copied().any(|value| !bounded(value))
    } else {
        values.iter().copied().any(|value| !bounded(value))
    };
    if values.is_empty() || invalid {
        return Err("expected a nonempty finite matrix with abs(x) <= 1e6");
    }
    Ok(())
}

fn pairwise_sum<F>(len: usize, value: F) -> f64
where
    F: Fn(usize) -> f64 + Copy,
{
    pairwise_sum_range(0, len, value)
}

fn pairwise_sum_range<F>(start: usize, len: usize, value: F) -> f64
where
    F: Fn(usize) -> f64 + Copy,
{
    if len < 8 {
        return (0..len).fold(-0.0, |sum, index| sum + value(start + index));
    }
    if len <= PAIRWISE_BLOCK {
        let mut sums = [
            value(start),
            value(start + 1),
            value(start + 2),
            value(start + 3),
            value(start + 4),
            value(start + 5),
            value(start + 6),
            value(start + 7),
        ];
        let mut index = 8;
        while index + 7 < len {
            for (lane, sum) in sums.iter_mut().enumerate() {
                *sum += value(start + index + lane);
            }
            index += 8;
        }
        let mut total = ((sums[0] + sums[1]) + (sums[2] + sums[3]))
            + ((sums[4] + sums[5]) + (sums[6] + sums[7]));
        while index < len {
            total += value(start + index);
            index += 1;
        }
        return total;
    }
    let mut split = len / 2;
    split -= split % 8;
    pairwise_sum_range(start, split, value) + pairwise_sum_range(start + split, len - split, value)
}

pub fn standardize(values: ArrayView2<'_, f64>) -> BridgeResult<Array2<f64>> {
    validate_matrix(values)?;
    let (rows, cols) = values.dim();
    let mut means = vec![0.0; cols];
    let mut scales = vec![0.0; cols];
    let mut constant = vec![true; cols];

    for col in 0..cols {
        let first = values[[0, col]];
        let mut sum = -0.0;
        for row in 0..rows {
            sum += values[[row, col]];
            constant[col] &= values[[row, col]] == first;
        }
        means[col] = sum / rows as f64;

        let mut square_sum = -0.0;
        for row in 0..rows {
            let delta = values[[row, col]] - means[col];
            square_sum += delta * delta;
        }
        let scale = (square_sum / rows as f64).sqrt();
        scales[col] = if scale == 0.0 { 1.0 } else { scale };
    }

    Ok(Array2::from_shape_fn((rows, cols), |(row, col)| {
        if constant[col] {
            0.0
        } else {
            (values[[row, col]] - means[col]) / scales[col]
        }
    }))
}

pub fn minmax(values: ArrayView2<'_, f64>) -> BridgeResult<Array2<f64>> {
    validate_matrix(values)?;
    let (rows, cols) = values.dim();
    let mut lows = vec![0.0; cols];
    let mut spans = vec![0.0; cols];
    for col in 0..cols {
        let mut low = values[[0, col]];
        let mut high = low;
        for row in 1..rows {
            let value = values[[row, col]];
            if value < low {
                low = value;
            }
            if value > high {
                high = value;
            }
        }
        lows[col] = low;
        let span = high - low;
        spans[col] = if span == 0.0 { 1.0 } else { span };
    }
    Ok(Array2::from_shape_fn((rows, cols), |(row, col)| {
        (values[[row, col]] - lows[col]) / spans[col]
    }))
}

pub fn row_l2(values: ArrayView2<'_, f64>) -> BridgeResult<Array2<f64>> {
    validate_matrix(values)?;
    let (rows, cols) = values.dim();
    let norms: Vec<f64> = (0..rows)
        .map(|row| {
            let norm = pairwise_sum(cols, |col| {
                let value = values[[row, col]];
                value * value
            })
            .sqrt();
            if norm == 0.0 {
                1.0
            } else {
                norm
            }
        })
        .collect();
    Ok(Array2::from_shape_fn((rows, cols), |(row, col)| {
        values[[row, col]] / norms[row]
    }))
}

pub fn linear_scores(
    values: ArrayView2<'_, f64>,
    weights: ArrayView1<'_, f64>,
    bias: f64,
) -> BridgeResult<Array1<f64>> {
    validate_matrix(values)?;
    validate_vector(weights)?;
    if values.ncols() != weights.len() || !bounded(bias) {
        return Err("incompatible weights or invalid bias");
    }
    Ok(Array1::from_shape_fn(values.nrows(), |row| {
        (0..weights.len()).fold(-0.0, |sum, col| sum + values[[row, col]] * weights[col]) + bias
    }))
}

pub fn clip_vector(values: ArrayView1<'_, f64>, low: f64, high: f64) -> BridgeResult<Array1<f64>> {
    validate_vector(values)?;
    if !bounded(low) || !bounded(high) || low > high {
        return Err("invalid clipping interval");
    }
    Ok(values.mapv(|value| {
        if value < low {
            low
        } else if value > high {
            high
        } else {
            value
        }
    }))
}

pub fn moving_average(values: ArrayView1<'_, f64>, window: usize) -> BridgeResult<Array1<f64>> {
    validate_vector(values)?;
    if window == 0 || window > values.len() {
        return Err("invalid window");
    }
    Ok(Array1::from_shape_fn(values.len() - window + 1, |start| {
        pairwise_sum(window, |offset| values[start + offset]) / window as f64
    }))
}

pub fn ewma(values: ArrayView1<'_, f64>, alpha: f64) -> BridgeResult<Array1<f64>> {
    if values.is_empty() {
        return Err("expected a nonempty finite vector with abs(x) <= 1e6");
    }
    let owned;
    let values = if let Some(slice) = values.as_slice() {
        slice
    } else {
        owned = values.iter().copied().collect::<Vec<_>>();
        &owned
    };
    let mut output = Vec::with_capacity(values.len());
    let mut accumulator = values[0];
    if !bounded(accumulator) {
        return Err("expected a nonempty finite vector with abs(x) <= 1e6");
    }
    output.push(accumulator);
    for &value in &values[1..] {
        if !bounded(value) {
            return Err("expected a nonempty finite vector with abs(x) <= 1e6");
        }
        accumulator = alpha * value + (1.0 - alpha) * accumulator;
        output.push(accumulator);
    }
    if !alpha.is_finite() || !(0.0 < alpha && alpha <= 1.0) {
        return Err("alpha must be in (0, 1]");
    }
    Ok(Array1::from_vec(output))
}

pub fn dtw_distance(left: ArrayView1<'_, f64>, right: ArrayView1<'_, f64>) -> BridgeResult<f64> {
    validate_vector(left)?;
    validate_vector(right)?;
    if left.len() > MAX_DTW_LEN || right.len() > MAX_DTW_LEN {
        return Err("sequences longer than 2000 are out of contract");
    }
    let left_owned;
    let left = if let Some(slice) = left.as_slice() {
        slice
    } else {
        left_owned = left.iter().copied().collect::<Vec<_>>();
        &left_owned
    };
    let right_owned;
    let right = if let Some(slice) = right.as_slice() {
        slice
    } else {
        right_owned = right.iter().copied().collect::<Vec<_>>();
        &right_owned
    };
    let mut previous = vec![f64::INFINITY; right.len() + 1];
    previous[0] = 0.0;
    let mut current = vec![f64::INFINITY; right.len() + 1];
    for &left_value in left {
        current[0] = f64::INFINITY;
        let mut current_left = f64::INFINITY;
        let mut previous_diagonal = previous[0];
        for (right_index, &right_value) in right.iter().enumerate() {
            let col = right_index + 1;
            let previous_above = previous[col];
            let mut best = previous_above;
            if current_left < best {
                best = current_left;
            }
            if previous_diagonal < best {
                best = previous_diagonal;
            }
            let distance = (left_value - right_value).abs() + best;
            current[col] = distance;
            current_left = distance;
            previous_diagonal = previous_above;
        }
        std::mem::swap(&mut previous, &mut current);
    }
    Ok(previous[right.len()])
}

pub fn tree_predict(
    values: ArrayView2<'_, f64>,
    feature: ArrayView1<'_, i64>,
    threshold: ArrayView1<'_, f64>,
    left: ArrayView1<'_, i64>,
    right: ArrayView1<'_, i64>,
    leaf_value: ArrayView1<'_, f64>,
) -> BridgeResult<Array1<f64>> {
    validate_matrix(values)?;
    validate_vector(threshold)?;
    validate_vector(leaf_value)?;
    let nodes = feature.len();
    if nodes == 0 {
        return Err("expected a nonempty integer vector");
    }
    if nodes > MAX_TREE_NODES
        || threshold.len() != nodes
        || left.len() != nodes
        || right.len() != nodes
        || leaf_value.len() != nodes
    {
        return Err("tree arrays must have equal length <= 10000");
    }
    let feature_owned;
    let feature = if let Some(slice) = feature.as_slice() {
        slice
    } else {
        feature_owned = feature.iter().copied().collect::<Vec<_>>();
        &feature_owned
    };
    let left_owned;
    let left = if let Some(slice) = left.as_slice() {
        slice
    } else {
        left_owned = left.iter().copied().collect::<Vec<_>>();
        &left_owned
    };
    let right_owned;
    let right = if let Some(slice) = right.as_slice() {
        slice
    } else {
        right_owned = right.iter().copied().collect::<Vec<_>>();
        &right_owned
    };
    let threshold_owned;
    let threshold = if let Some(slice) = threshold.as_slice() {
        slice
    } else {
        threshold_owned = threshold.iter().copied().collect::<Vec<_>>();
        &threshold_owned
    };
    let leaf_value_owned;
    let leaf_value = if let Some(slice) = leaf_value.as_slice() {
        slice
    } else {
        leaf_value_owned = leaf_value.iter().copied().collect::<Vec<_>>();
        &leaf_value_owned
    };

    struct TreeNode {
        feature: usize,
        left: usize,
        right: usize,
        value: f64,
    }

    let mut tree = Vec::with_capacity(nodes);
    for node in 0..nodes {
        if left[node] == -1 || right[node] == -1 {
            if left[node] != right[node] {
                return Err("a leaf must have left == right == -1");
            }
            tree.push(TreeNode {
                feature: 0,
                left: usize::MAX,
                right: usize::MAX,
                value: leaf_value[node],
            });
        } else {
            let indices = (
                usize::try_from(feature[node]).ok(),
                usize::try_from(left[node]).ok(),
                usize::try_from(right[node]).ok(),
            );
            let (feature_index, left_index, right_index) = match indices {
                (Some(feature_index), Some(left_index), Some(right_index))
                    if feature_index < values.ncols()
                        && left_index > node
                        && left_index < nodes
                        && right_index > node
                        && right_index < nodes =>
                {
                    (feature_index, left_index, right_index)
                }
                _ => return Err("invalid internal node"),
            };
            tree.push(TreeNode {
                feature: feature_index,
                left: left_index,
                right: right_index,
                value: threshold[node],
            });
        }
    }

    let cols = values.ncols();
    let values_owned;
    let values = if let Some(slice) = values.as_slice() {
        slice
    } else {
        values_owned = values.iter().copied().collect::<Vec<_>>();
        &values_owned
    };
    let mut output = Vec::with_capacity(values.len() / cols);
    for row in values.chunks_exact(cols) {
        let mut node = 0;
        loop {
            let current = &tree[node];
            if current.left == usize::MAX {
                output.push(current.value);
                break;
            }
            node = if row[current.feature] <= current.value {
                current.left
            } else {
                current.right
            };
        }
    }
    Ok(Array1::from_vec(output))
}

pub fn rolling_max(values: ArrayView1<'_, f64>, window: usize) -> BridgeResult<Array1<f64>> {
    validate_vector(values)?;
    if window == 0 || window > values.len() {
        return Err("invalid window");
    }
    let owned;
    let values = if let Some(slice) = values.as_slice() {
        slice
    } else {
        owned = values.iter().copied().collect::<Vec<_>>();
        &owned
    };
    let mut indices = vec![0; values.len()];
    let mut head = 0;
    let mut tail = 0;
    let mut output = Vec::with_capacity(values.len() - window + 1);
    for (index, &value) in values.iter().enumerate() {
        while head < tail && indices[head] + window <= index {
            head += 1;
        }
        while head < tail && values[indices[tail - 1]] <= value {
            tail -= 1;
        }
        indices[tail] = index;
        tail += 1;
        if index + 1 >= window {
            output.push(values[indices[head]]);
        }
    }
    Ok(Array1::from_vec(output))
}

#[cfg(test)]
mod tests {
    use super::*;
    use numpy::ndarray::array;

    #[test]
    fn core_functions() {
        let matrix = array![[1.0, 3.0], [3.0, 3.0]];
        assert_eq!(
            standardize(matrix.view()).unwrap(),
            array![[-1.0, 0.0], [1.0, 0.0]]
        );
        assert_eq!(
            minmax(matrix.view()).unwrap(),
            array![[0.0, 0.0], [1.0, 0.0]]
        );
        assert_eq!(
            row_l2(array![[3.0, 4.0]].view()).unwrap(),
            array![[0.6, 0.8]]
        );
        assert_eq!(
            linear_scores(array![[1.0, 2.0]].view(), array![2.0, -1.0].view(), 0.5).unwrap(),
            array![0.5]
        );
        assert_eq!(
            clip_vector(array![-2.0, 0.0, 3.0].view(), -1.0, 1.0).unwrap(),
            array![-1.0, 0.0, 1.0]
        );
        assert_eq!(
            moving_average(array![1.0, 2.0, 3.0].view(), 2).unwrap(),
            array![1.5, 2.5]
        );
    }

    #[test]
    fn loop_functions() {
        assert_eq!(
            ewma(array![1.0, 3.0, 5.0].view(), 0.5).unwrap(),
            array![1.0, 2.0, 3.5]
        );
        assert_eq!(
            dtw_distance(array![1.0, 2.0].view(), array![1.0, 3.0].view()).unwrap(),
            1.0
        );
        let prediction = tree_predict(
            array![[0.0], [2.0]].view(),
            array![0, -2, -2].view(),
            array![1.0, 0.0, 0.0].view(),
            array![1, -1, -1].view(),
            array![2, -1, -1].view(),
            array![0.0, -1.0, 1.0].view(),
        )
        .unwrap();
        assert_eq!(prediction, array![-1.0, 1.0]);
        assert_eq!(
            rolling_max(array![1.0, 3.0, 2.0, 4.0].view(), 2).unwrap(),
            array![3.0, 3.0, 4.0]
        );
    }

    #[test]
    fn rejects_invalid_inputs() {
        assert!(standardize(Array2::<f64>::zeros((0, 2)).view()).is_err());
        assert!(moving_average(array![1.0].view(), 0).is_err());
        assert!(ewma(array![1.0].view(), 0.0).is_err());
        assert!(dtw_distance(array![f64::NAN].view(), array![1.0].view()).is_err());
    }
}
