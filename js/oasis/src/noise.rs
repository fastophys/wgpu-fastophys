//! oasis's GetSn: the noise sn of a trace, the square root of half the mean of the power spectral density of scipy's
//! welch with its defaults over the frequencies above 0.25 and below 0.5 of the frame rate.

use std::f64::consts::PI;

use crate::numpy::{mean, sum};

/// GetSn(y): welch's segments of min(256, n_frames) frames, half of them overlapping, each less its mean, times a
/// periodic Hann window, their power |X_k|^2 times scale = 1 / the sum of the squares of the window, doubled on one
/// side and averaged over the segments, then halved and averaged over the bins of the band. The bins by a direct DFT,
/// where scipy calls an FFT.
pub fn get_sn(y: &[f64]) -> f64 {
    let n_frames = y.len();
    let length = n_frames.min(256);
    let overlap = length / 2;
    let step = length - overlap;
    let n_segments = (n_frames - overlap) / step;
    // scipy's get_window("hann", length): 0.5 + 0.5 cos of the first length values of numpy's linspace(-pi, pi,
    // length + 1)
    let angle_step = (PI - -PI) / length as f64;
    let window: Vec<f64> = (0..length).map(|n| 0.5 + 0.5 * (n as f64 * angle_step + -PI).cos()).collect();
    let squares: Vec<f64> = window.iter().map(|w| w * w).collect();
    let scale = 1.0 / sum(&squares);
    // scipy's rfftfreq: the frequency of bin k is k * (1 / length)
    let unit = 1.0 / length as f64;
    let bins: Vec<usize> = (0..=length / 2)
        .filter(|&k| k as f64 * unit > 0.25 && k as f64 * unit < 0.5)
        .collect();
    let twiddles: Vec<(f64, f64)> = (0..length)
        .map(|j| {
            let angle = 2.0 * PI * j as f64 / length as f64;
            (angle.cos(), angle.sin())
        })
        .collect();

    // the power of each bin of the band in each segment, [bin][segment]
    let mut power = vec![vec![0.0; n_segments]; bins.len()];
    let mut segment = vec![0.0; length];
    for s in 0..n_segments {
        let values = &y[s * step..s * step + length];
        let segment_mean = mean(values);
        for n in 0..length {
            segment[n] = window[n] * (values[n] - segment_mean);
        }
        for (b, &k) in bins.iter().enumerate() {
            let (mut re, mut im) = (0.0, 0.0);
            for n in 0..length {
                let (cos, sin) = twiddles[k * n % length];
                re += segment[n] * cos;
                im -= segment[n] * sin;
            }
            power[b][s] = (re * re + im * im) * scale * 2.0;
        }
    }
    let halves: Vec<f64> = power.iter().map(|segments| mean(segments) / 2.0).collect();
    mean(&halves).sqrt()
}
