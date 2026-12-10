use std::cmp::Ordering;

pub type KernelResult<T> = Result<T, &'static str>;

const EARTH_RADIUS_KM: f64 = 6371.0088;

fn validate_vector(values: &[f64], low: f64, high: f64) -> KernelResult<()> {
    if values.is_empty()
        || values
            .iter()
            .any(|value| !value.is_finite() || *value < low || *value > high)
    {
        return Err("expected a nonempty finite vector in the declared range");
    }
    Ok(())
}

pub fn detect_peaks(values: &[f64], threshold: f64, refractory: usize) -> KernelResult<Vec<i64>> {
    validate_vector(values, -1.0e6, 1.0e6)?;
    if !threshold.is_finite() || threshold.abs() > 1.0e6 {
        return Err("threshold: expected a finite number with abs <= 1e6");
    }
    if refractory > values.len() {
        return Err("refractory is outside the declared range");
    }

    let mut peaks = Vec::new();
    let mut last = None;
    for (index, &value) in values.iter().enumerate() {
        if value <= threshold {
            continue;
        }
        let left = index
            .checked_sub(1)
            .map_or(f64::NEG_INFINITY, |left| values[left]);
        let right = values.get(index + 1).copied().unwrap_or(f64::NEG_INFINITY);
        let outside_refractory = last.is_none_or(|previous| index - previous > refractory);
        if value >= left && value > right && outside_refractory {
            peaks.push(index as i64);
            last = Some(index);
        }
    }
    Ok(peaks)
}

pub fn haversine_km(
    lat1: &[f64],
    lon1: &[f64],
    lat2: &[f64],
    lon2: &[f64],
) -> KernelResult<Vec<f64>> {
    validate_vector(lat1, -90.0, 90.0)?;
    validate_vector(lon1, -180.0, 180.0)?;
    validate_vector(lat2, -90.0, 90.0)?;
    validate_vector(lon2, -180.0, 180.0)?;
    if lat1.len() != lon1.len() || lat1.len() != lat2.len() || lat1.len() != lon2.len() {
        return Err("all coordinate vectors must have the same length");
    }

    Ok(lat1
        .iter()
        .zip(lon1)
        .zip(lat2)
        .zip(lon2)
        .map(|(((&lat1, &lon1), &lat2), &lon2)| {
            let phi1 = lat1.to_radians();
            let phi2 = lat2.to_radians();
            let delta_lambda = (lon2 - lon1).to_radians();
            let h = ((phi2 - phi1) / 2.0).sin().powi(2)
                + phi1.cos() * phi2.cos() * (delta_lambda / 2.0).sin().powi(2);
            2.0 * EARTH_RADIUS_KM * h.clamp(0.0, 1.0).sqrt().asin()
        })
        .collect())
}

pub fn knn_mean_distance(
    points: &[f64],
    rows: usize,
    cols: usize,
    k: usize,
) -> KernelResult<Vec<f64>> {
    if rows < 2
        || cols == 0
        || points.len() != rows.saturating_mul(cols)
        || points
            .iter()
            .any(|value| !value.is_finite() || value.abs() > 1.0e3)
    {
        return Err("points must be a finite matrix with n >= 2, d >= 1 and bounded values");
    }
    if k == 0 || k >= rows {
        return Err("k is outside the declared range");
    }

    let mut output = Vec::with_capacity(rows);
    let mut distances = Vec::with_capacity(rows - 1);
    for row_index in 0..rows {
        distances.clear();
        let row = &points[row_index * cols..(row_index + 1) * cols];
        for other_index in 0..rows {
            if row_index == other_index {
                continue;
            }
            let other = &points[other_index * cols..(other_index + 1) * cols];
            let squared = row.iter().zip(other).fold(0.0, |sum, (&left, &right)| {
                let difference = left - right;
                sum + difference * difference
            });
            distances.push(squared.sqrt());
        }
        if k < distances.len() {
            distances.select_nth_unstable_by(k - 1, |left, right| {
                left.partial_cmp(right).unwrap_or(Ordering::Equal)
            });
        }
        output.push(distances[..k].iter().sum::<f64>() / k as f64);
    }
    Ok(output)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn detects_greedy_peaks_and_edges() {
        assert_eq!(
            detect_peaks(&[3.0, 1.0, 4.0, 4.0, 2.0, 5.0], 2.0, 1).unwrap(),
            vec![0, 3, 5]
        );
        assert_eq!(detect_peaks(&[1.0], 1.0, 0).unwrap(), Vec::<i64>::new());
    }

    #[test]
    fn computes_known_haversine_distance() {
        let result = haversine_km(&[0.0], &[0.0], &[0.0], &[1.0]).unwrap();
        assert!((result[0] - 111.195_080_233_532_9).abs() < 1.0e-12);
    }

    #[test]
    fn computes_knn_means() {
        let result = knn_mean_distance(&[0.0, 0.0, 3.0, 4.0, 0.0, 4.0], 3, 2, 1).unwrap();
        assert_eq!(result, vec![4.0, 3.0, 3.0]);
    }

    #[test]
    fn rejects_invalid_kernel_inputs() {
        assert!(detect_peaks(&[], 0.0, 0).is_err());
        assert!(haversine_km(&[91.0], &[0.0], &[0.0], &[0.0]).is_err());
        assert!(knn_mean_distance(&[0.0], 1, 1, 1).is_err());
    }
}
