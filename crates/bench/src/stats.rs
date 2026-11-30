//! Summary statistics of per-frame times. Pure.

/// Summary of a series of samples.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Summary {
    pub count: usize,
    pub mean: f64,
    pub median: f64,
    pub p95: f64,
    pub min: f64,
    pub max: f64,
    /// Population standard deviation.
    pub stddev: f64,
}

/// The `p`-th percentile (0..=100) of sorted `values`, nearest rank.
#[must_use]
pub fn percentile_sorted(values: &[f64], p: f64) -> f64 {
    if values.is_empty() {
        return f64::NAN;
    }
    let rank = ((p / 100.0) * values.len() as f64).ceil() as usize;
    values[rank.clamp(1, values.len()) - 1]
}

/// Summary of `values`; NaN samples are left out. Empty or all-NaN input
/// gives a zero count and NaN figures.
#[must_use]
pub fn summarize(values: &[f64]) -> Summary {
    let mut v: Vec<f64> = values.iter().copied().filter(|x| !x.is_nan()).collect();
    if v.is_empty() {
        return Summary {
            count: 0,
            mean: f64::NAN,
            median: f64::NAN,
            p95: f64::NAN,
            min: f64::NAN,
            max: f64::NAN,
            stddev: f64::NAN,
        };
    }
    v.sort_by(f64::total_cmp);
    let n = v.len() as f64;
    let mean = v.iter().sum::<f64>() / n;
    let var = v.iter().map(|x| (x - mean) * (x - mean)).sum::<f64>() / n;
    let mid = v.len() / 2;
    let median = if v.len() % 2 == 1 { v[mid] } else { f64::midpoint(v[mid - 1], v[mid]) };
    Summary {
        count: v.len(),
        mean,
        median,
        p95: percentile_sorted(&v, 95.0),
        min: v[0],
        max: v[v.len() - 1],
        stddev: var.sqrt(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn close(a: f64, b: f64) -> bool {
        (a - b).abs() < 1e-9
    }

    #[test]
    fn summary_of_known_series() {
        let s = summarize(&[4.0, 1.0, 3.0, 2.0]);
        assert_eq!(s.count, 4);
        assert!(close(s.mean, 2.5));
        assert!(close(s.median, 2.5));
        assert!(close(s.min, 1.0) && close(s.max, 4.0));
        assert!(close(s.stddev, 1.25f64.sqrt()));
        assert!(close(s.p95, 4.0));
        assert!(close(summarize(&[5.0, 1.0, 3.0]).median, 3.0));
    }

    #[test]
    fn percentile_nearest_rank() {
        let v: Vec<f64> = (1..=100).map(f64::from).collect();
        assert!(close(percentile_sorted(&v, 95.0), 95.0));
        assert!(close(percentile_sorted(&v, 50.0), 50.0));
        assert!(close(percentile_sorted(&v, 0.0), 1.0));
        assert!(close(percentile_sorted(&v, 100.0), 100.0));
        assert!(percentile_sorted(&[], 50.0).is_nan());
    }

    #[test]
    fn nan_samples_are_left_out() {
        let s = summarize(&[f64::NAN, 2.0, f64::NAN, 4.0]);
        assert_eq!(s.count, 2);
        assert!(close(s.mean, 3.0));
        let none = summarize(&[f64::NAN]);
        assert_eq!(none.count, 0);
        assert!(none.mean.is_nan());
        assert_eq!(summarize(&[]).count, 0);
    }
}
