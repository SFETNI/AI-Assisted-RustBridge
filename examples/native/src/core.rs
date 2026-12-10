pub type BridgeResult<T> = Result<T, &'static str>;

fn bounded(x: f64) -> bool {
    x.is_finite() && x.abs() <= 1e6
}

fn vector(x: &[f64]) -> BridgeResult<()> {
    if x.is_empty() || x.iter().any(|&v| !bounded(v)) {
        return Err("expected a nonempty bounded finite vector");
    }
    Ok(())
}

fn matrix(x: &[Vec<f64>]) -> BridgeResult<usize> {
    let n = x.first().map_or(0, Vec::len);
    if n == 0 || x.iter().any(|row| row.len() != n || vector(row).is_err()) {
        return Err("expected a nonempty rectangular bounded finite matrix");
    }
    Ok(n)
}

pub fn standardize(x: &[Vec<f64>]) -> BridgeResult<Vec<Vec<f64>>> {
    let n = matrix(x)?;
    let m = x.len() as f64;
    let means: Vec<f64> = (0..n)
        .map(|j| x.iter().map(|r| r[j]).sum::<f64>() / m)
        .collect();
    let constant: Vec<bool> = (0..n).map(|j| x.iter().all(|r| r[j] == x[0][j])).collect();
    let scales: Vec<f64> = (0..n)
        .map(|j| {
            let std = (x.iter().map(|r| (r[j] - means[j]).powi(2)).sum::<f64>() / m).sqrt();
            if std == 0.0 { 1.0 } else { std }
        })
        .collect();
    Ok(x.iter().map(|r| (0..n).map(|j| if constant[j] { 0.0 } else { (r[j] - means[j]) / scales[j] }).collect()).collect())
}

pub fn minmax(x: &[Vec<f64>]) -> BridgeResult<Vec<Vec<f64>>> {
    let n = matrix(x)?;
    let bounds: Vec<(f64, f64)> = (0..n)
        .map(|j| {
            let lo = x.iter().map(|r| r[j]).fold(f64::INFINITY, f64::min);
            let hi = x.iter().map(|r| r[j]).fold(f64::NEG_INFINITY, f64::max);
            (lo, if hi == lo { 1.0 } else { hi - lo })
        })
        .collect();
    Ok(x.iter().map(|r| (0..n).map(|j| (r[j] - bounds[j].0) / bounds[j].1).collect()).collect())
}

pub fn row_l2(x: &[Vec<f64>]) -> BridgeResult<Vec<Vec<f64>>> {
    matrix(x)?;
    Ok(x.iter().map(|r| {
        let norm = r.iter().map(|v| v * v).sum::<f64>().sqrt();
        let denom = if norm == 0.0 { 1.0 } else { norm };
        r.iter().map(|v| v / denom).collect()
    }).collect())
}

pub fn linear_scores(x: &[Vec<f64>], weights: &[f64], bias: f64) -> BridgeResult<Vec<f64>> {
    let n = matrix(x)?;
    vector(weights)?;
    if n != weights.len() || !bounded(bias) {
        return Err("incompatible weights or invalid bias");
    }
    Ok(x.iter().map(|r| r.iter().zip(weights).map(|(a, b)| a * b).sum::<f64>() + bias).collect())
}

pub fn clip_vector(x: &[f64], lo: f64, hi: f64) -> BridgeResult<Vec<f64>> {
    vector(x)?;
    if !bounded(lo) || !bounded(hi) || lo > hi {
        return Err("invalid clipping interval");
    }
    Ok(x.iter().map(|v| v.clamp(lo, hi)).collect())
}

pub fn moving_average(x: &[f64], window: i64) -> BridgeResult<Vec<f64>> {
    vector(x)?;
    let w = usize::try_from(window).map_err(|_| "invalid window")?;
    if w == 0 || w > x.len() {
        return Err("invalid window");
    }
    Ok(x.windows(w).map(|chunk| chunk.iter().sum::<f64>() / w as f64).collect())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn simple_cases() {
        assert_eq!(standardize(&[vec![1.0, 3.0], vec![3.0, 3.0]]).unwrap(), vec![vec![-1.0, 0.0], vec![1.0, 0.0]]);
        assert_eq!(minmax(&[vec![1.0], vec![3.0]]).unwrap(), vec![vec![0.0], vec![1.0]]);
        assert_eq!(row_l2(&[vec![3.0, 4.0], vec![0.0, 0.0]]).unwrap(), vec![vec![0.6, 0.8], vec![0.0, 0.0]]);
        assert_eq!(linear_scores(&[vec![1.0, 2.0]], &[2.0, -1.0], 0.5).unwrap(), vec![0.5]);
        assert_eq!(clip_vector(&[-2.0, 0.0, 3.0], -1.0, 1.0).unwrap(), vec![-1.0, 0.0, 1.0]);
        assert_eq!(moving_average(&[1.0, 2.0, 3.0], 2).unwrap(), vec![1.5, 2.5]);
    }

    #[test]
    fn rejects_invalid_inputs() {
        assert!(standardize(&[]).is_err());
        assert!(minmax(&[vec![1.0], vec![1.0, 2.0]]).is_err());
        assert!(row_l2(&[vec![f64::NAN]]).is_err());
        assert!(linear_scores(&[vec![1.0]], &[1.0, 2.0], 0.0).is_err());
        assert!(clip_vector(&[0.0], 1.0, 0.0).is_err());
        assert!(moving_average(&[0.0], -1).is_err());
    }
}
