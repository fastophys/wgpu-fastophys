//! The numpy reductions that oasis calls, in float64 with numpy's order of operations: np.sum and np.mean by numpy's
//! pairwise summation, and np.nanpercentile with linear interpolation.

/// np.sum of float64 values: numpy's pairwise summation (pairwise_sum_DOUBLE), from 0. Blocks of up to 128 values sum
/// in 8 partial sums, larger ranges sum their two halves, the first half a multiple of 8 values long.
pub fn sum(values: &[f64]) -> f64 {
    let n = values.len();
    if n < 8 {
        let mut total = 0.0;
        for &value in values {
            total += value;
        }
        total
    } else if n <= 128 {
        let mut partial = [0.0; 8];
        partial.copy_from_slice(&values[..8]);
        let mut i = 8;
        while i < n - n % 8 {
            for j in 0..8 {
                partial[j] += values[i + j];
            }
            i += 8;
        }
        let mut total = ((partial[0] + partial[1]) + (partial[2] + partial[3]))
            + ((partial[4] + partial[5]) + (partial[6] + partial[7]));
        while i < n {
            total += values[i];
            i += 1;
        }
        total
    } else {
        let mut half = n / 2;
        half -= half % 8;
        sum(&values[..half]) + sum(&values[half..])
    }
}

/// np.mean of float64 values: their sum divided by their number
pub fn mean(values: &[f64]) -> f64 {
    sum(values) / values.len() as f64
}

/// np.dot of two vectors of the same length: the sum of the products by sum. numpy calls BLAS, whose order of the
/// additions differs
pub fn dot(a: &[f64], b: &[f64]) -> f64 {
    let products: Vec<f64> = a.iter().zip(b).map(|(x, y)| x * y).collect();
    sum(&products)
}

/// numpy's _lerp: a + (b - a) t, or b - (b - a) (1 - t) for t of at least 0.5
fn lerp(a: f64, b: f64, t: f64) -> f64 {
    let difference = b - a;
    if t >= 0.5 {
        b - difference * (1.0 - t)
    } else {
        a + difference * t
    }
}

/// np.nanpercentile(values, q) with numpy's default method, linear, for values without NaN: the sorted values at the
/// virtual index (n - 1) q / 100, interpolated
pub fn percentile(values: &[f64], q: f64) -> f64 {
    let mut sorted = values.to_vec();
    sorted.sort_by(|a, b| a.total_cmp(b));
    let n = sorted.len();
    let virtual_index = (n - 1) as f64 * (q / 100.0);
    let previous = virtual_index.floor();
    let below = previous as usize;
    let above = (below + 1).min(n - 1);
    lerp(sorted[below], sorted[above], virtual_index - previous)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sums_small_and_large_ranges() {
        let values: Vec<f64> = (0..1000).map(|i| (i as f64).sin()).collect();
        let simple: f64 = values.iter().sum();
        assert!((sum(&values) - simple).abs() < 1e-12);
        assert_eq!(sum(&values[..5]), (((values[0] + values[1]) + values[2]) + values[3]) + values[4]);
    }

    #[test]
    fn percentile_interpolates() {
        let values = [3.0, 1.0, 2.0, 4.0, 5.0];
        // index 0.6 between 1 and 2
        assert!((percentile(&values, 15.0) - 1.6).abs() < 1e-15);
    }
}
