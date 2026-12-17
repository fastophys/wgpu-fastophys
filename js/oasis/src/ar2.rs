//! oasis's deconvolve with an AR(2) process in float64: GetSn, estimate_time_constant for p = 2 or tau_to_ar2, then
//! constrained_onnlsAR2 with the arguments of deconvolve (optimize_b, b_nonneg, optimize_g 0, decimate 5, shift 100,
//! the default window, tol 1e-9, max_iter 1, penalty 1), with onnls and _nnls. The steps and their order are those of
//! oasis's Python code, also on short traces, and its errors are returned as Error.

use crate::ar1::{constrained_oasis_ar1, oasis_ar1};
use crate::noise::get_sn;
use crate::numpy::{dot, mean};

/// oasis's decimate and shift, and the tol of onnls and _nnls
const DECIMATE: usize = 5;
const SHIFT: usize = 100;
const TOL: f64 = 1e-9;

/// the errors of oasis's Python code on a trace
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum Error {
    /// ValueError of math.sqrt or math.log: g whose roots are not real and positive
    MathDomain,
    /// ValueError of np.dot in the last window of onnls: a trace of 51 to 99 frames
    ShapesNotAligned,
    /// IndexError or an empty decimated trace: fewer than 5 frames
    TooFewFrames,
    /// ZeroDivisionError: a root of 1
    ZeroDivision,
}

impl Error {
    /// the code of the error for the JavaScript of the module
    pub fn code(self) -> u32 {
        match self {
            Error::MathDomain => 1,
            Error::ShapesNotAligned => 2,
            Error::TooFewFrames => 3,
            Error::ZeroDivision => 4,
        }
    }
}

/// the outputs of deconvolve: c, s, b, g, sn and lam
pub struct Deconvolution {
    pub c: Vec<f64>,
    pub s: Vec<f64>,
    pub b: f64,
    pub g: [f64; 2],
    pub sn: f64,
    pub lam: f64,
}

/// deconvolve(y, tau_d, tau_r, framerate) for AR(2): with tau_to_ar2 of the decay and the rise time for tau_d > 0,
/// else with g of estimate_time_constant, whose roots out of range take deviates in turn; sn of GetSn
pub fn deconvolve(
    y: &[f64],
    tau_d: f64,
    tau_r: f64,
    frame_rate: f64,
    deviates: [f64; 2],
) -> Result<Deconvolution, Error> {
    if y.len() < DECIMATE {
        return Err(Error::TooFewFrames);
    }
    let sn = get_sn(y);
    let g = if tau_d > 0.0 {
        tau_to_ar2(tau_d, tau_r, frame_rate)
    } else {
        estimate_g(y, sn, deviates)
    };
    let (c, s, b, lam) = constrained_onnls_ar2(y, g, sn)?;
    Ok(Deconvolution { c, s, b, g, sn, lam })
}

/// tau_to_ar2: g of the decay time and the rise time in s at the frame rate
pub fn tau_to_ar2(tau_d: f64, tau_r: f64, frame_rate: f64) -> [f64; 2] {
    let d = (-1.0 / (tau_d * frame_rate)).exp();
    let r = (-1.0 / (tau_r * frame_rate)).exp();
    [d + r, -d * r]
}

/// estimate_time_constant(y, 2, sn, 10, 0.98): the least squares g of (xc[i:i + 2] - sn^2 [i = 0, 1]) g = xc[i + 1]
/// for i = 0..11 from the autocovariance xc at 13 lags, the real parts of the roots of z^2 - g0 z - g1, a root above
/// 1 replaced by 0.95 and one below 0 by 0.15, each plus the next of deviates (numpy draws them), then the g of the
/// roots times 0.98 (np.poly)
pub fn estimate_g(y: &[f64], sn: f64, deviates: [f64; 2]) -> [f64; 2] {
    let n = y.len();
    let y_mean = mean(y);
    let centered: Vec<f64> = y.iter().map(|value| value - y_mean).collect();
    let mut xc = [0.0; 13];
    for (lag, value) in xc.iter_mut().enumerate() {
        if lag < n {
            *value = dot(&centered[lag..], &centered[..n - lag]) / n as f64;
        }
    }
    // scipy's toeplitz(xc[:12], xc[:2]) - sn^2 np.eye(12, 2)
    let mut a = [[0.0; 2]; 12];
    for (i, row) in a.iter_mut().enumerate() {
        row[0] = xc[i];
        row[1] = if i == 0 { xc[1] } else { xc[i - 1] };
    }
    a[0][0] -= sn * sn;
    a[1][1] -= sn * sn;
    let g = least_squares(&a, &xc[1..13]);

    let mut roots = real_roots(g);
    let mut next = 0;
    for root in roots.iter_mut() {
        if *root > 1.0 {
            *root = 0.95 + deviates[next];
            next += 1;
        }
    }
    for root in roots.iter_mut() {
        if *root < 0.0 {
            *root = 0.15 + deviates[next];
            next += 1;
        }
    }
    let (r0, r1) = (0.98 * roots[0], 0.98 * roots[1]);
    [r0 + r1, -(r0 * r1)]
}

/// the real parts of the roots of z^2 - g0 z - g1 (np.roots, then (roots + conj(roots)) / 2): g0 / 2 twice for complex
/// roots
fn real_roots(g: [f64; 2]) -> [f64; 2] {
    let discriminant = g[0] * g[0] + 4.0 * g[1];
    if discriminant < 0.0 {
        return [g[0] / 2.0; 2];
    }
    // the larger root without cancellation, the other from their product -g1
    let larger = (g[0] + discriminant.sqrt().copysign(g[0])) / 2.0;
    if larger == 0.0 {
        [0.0, 0.0]
    } else {
        [larger, -g[1] / larger]
    }
}

/// np.linalg.lstsq(a, b) for a of 12 rows and 2 columns: the solution of least norm by a Householder QR of a and a
/// Jacobi SVD of R, without the singular values below eps max(rows, columns) of the largest, as LAPACK's gelsd
fn least_squares(a: &[[f64; 2]; 12], b: &[f64]) -> [f64; 2] {
    let mut columns = [[0.0; 12]; 2];
    for (i, row) in a.iter().enumerate() {
        columns[0][i] = row[0];
        columns[1][i] = row[1];
    }
    let mut rhs = [0.0; 12];
    rhs.copy_from_slice(b);
    // the Householder reflections of the two columns, applied to the columns after them and to rhs
    for k in 0..2 {
        let norm = columns[k][k..].iter().map(|v| v * v).sum::<f64>().sqrt();
        if norm == 0.0 {
            continue;
        }
        let alpha = -norm.copysign(columns[k][k]);
        let mut v = [0.0; 12];
        v[k..].copy_from_slice(&columns[k][k..]);
        v[k] -= alpha;
        let vv: f64 = v[k..].iter().map(|x| x * x).sum();
        if vv == 0.0 {
            continue;
        }
        let reflect = |x: &mut [f64; 12]| {
            let factor = 2.0 * (k..12).map(|i| v[i] * x[i]).sum::<f64>() / vv;
            for i in k..12 {
                x[i] -= factor * v[i];
            }
        };
        for column in columns.iter_mut().skip(k) {
            reflect(column);
        }
        reflect(&mut rhs);
    }
    // R = [[p0, q0], [0, q1]]: the rotation of its columns that makes them orthogonal, R V = U Sigma
    let (p, q) = ([columns[0][0], 0.0], [columns[1][0], columns[1][1]]);
    let (alpha, beta, gamma) = (p[0] * p[0], q[0] * q[0] + q[1] * q[1], p[0] * q[0]);
    let (cos, sin) = if gamma == 0.0 {
        (1.0, 0.0)
    } else {
        let zeta = (beta - alpha) / (2.0 * gamma);
        let t = zeta.signum() / (zeta.abs() + (1.0 + zeta * zeta).sqrt());
        let cos = 1.0 / (1.0 + t * t).sqrt();
        (cos, cos * t)
    };
    let rotated = [
        [cos * p[0] - sin * q[0], cos * p[1] - sin * q[1]],
        [sin * p[0] + cos * q[0], sin * p[1] + cos * q[1]],
    ];
    let v = [[cos, -sin], [sin, cos]];
    let sigma = [rotated[0][0].hypot(rotated[0][1]), rotated[1][0].hypot(rotated[1][1])];
    let cutoff = f64::EPSILON * 12.0 * sigma[0].max(sigma[1]);
    let mut x = [0.0; 2];
    for i in 0..2 {
        if sigma[i] > cutoff {
            let coefficient = (rotated[i][0] * rhs[0] + rotated[i][1] * rhs[1]) / (sigma[i] * sigma[i]);
            x[0] += coefficient * v[i][0];
            x[1] += coefficient * v[i][1];
        }
    }
    x
}

/// the roots d >= r of z^2 - g0 z - g1 as oasis computes them, with math.sqrt's error for complex roots
fn get_roots(g: [f64; 2]) -> Result<(f64, f64), Error> {
    let discriminant = g[0] * g[0] + 4.0 * g[1];
    if discriminant < 0.0 {
        return Err(Error::MathDomain);
    }
    Ok(((g[0] + discriminant.sqrt()) / 2.0, (g[0] - discriminant.sqrt()) / 2.0))
}

/// h of the AR(2) process at w frames, the response of c to a spike: (d^k - r^k) / (d - r), or k d^k for d = r, k =
/// 1..w; math.log's error for a root <= 0
fn get_response(d: f64, r: f64, w: usize) -> Result<Vec<f64>, Error> {
    if d <= 0.0 || (d != r && r <= 0.0) {
        return Err(Error::MathDomain);
    }
    let (log_d, log_r) = (d.ln(), r.ln());
    Ok((1..=w)
        .map(|k| {
            let k = k as f64;
            if d == r {
                (log_d * k).exp() * k
            } else {
                ((log_d * k).exp() - (log_r * k).exp()) / (d - r)
            }
        })
        .collect())
}

/// constrained_onnlsAR2(y, g, sn) with the arguments of deconvolve: c, s, b and lam. lam and the mask of the positions
/// of the spikes come from constrained_oasisAR1 on y decimated by 5 frames and oasisAR1 on y, then onnls gives c and s
/// and one update of b and lam follows
pub fn constrained_onnls_ar2(y: &[f64], g: [f64; 2], sn: f64) -> Result<(Vec<f64>, Vec<f64>, f64, f64), Error> {
    let n = y.len();
    let (d, r) = get_roots(g)?;
    if d <= 0.0 {
        return Err(Error::MathDomain);
    }
    let log_d = d.ln();
    if log_d == 0.0 {
        return Err(Error::ZeroDivision);
    }
    // int(min(T, max(200, -5 / log(d))))
    let mut window = -5.0 / log_d;
    if !(window > 200.0) {
        window = 200.0;
    }
    if (n as f64) < window {
        window = n as f64;
    }
    let window = window as usize;
    // the response of the code before the first onnls, which only raises math.log's error here
    get_response(d, r, 1)?;
    let f_lam = 1.0 - g[0] - g[1];

    let decimated: Vec<f64> = y[..n / DECIMATE * DECIMATE].chunks(DECIMATE).map(mean).collect();
    let aa = d.powf(DECIMATE as f64);
    let (_, _, b, lam) = constrained_oasis_ar1(&decimated, aa, sn / (DECIMATE as f64).sqrt());
    let shifted: Vec<f64> = y.iter().map(|value| value - b).collect();
    let s = oasis_ar1(&shifted, d, lam * (1.0 - aa) / (1.0 - d)).1;
    let mut lam = lam * ((1.0 - d.powf(DECIMATE as f64)) / f_lam);
    // the positions from 2 before to 1 after each spike above a tenth of the largest
    let threshold = s.iter().cloned().fold(f64::NEG_INFINITY, f64::max) / 10.0;
    let mut mask = vec![false; n];
    for (t, &spike) in s.iter().enumerate() {
        if spike > threshold {
            for position in t.saturating_sub(2)..(t + 2).min(n) {
                mask[position] = true;
            }
        }
    }
    let mut b = b.max(0.0);
    let shifted: Vec<f64> = y.iter().map(|value| value - b).collect();
    let (c, s) = onnls(&shifted, g, lam, &mask, window)?;
    let residual: Vec<f64> = y.iter().zip(&c).map(|(value, c)| value - c).collect();
    let db = mean(&residual).max(0.0) - b;
    b += db;
    lam -= db / (1.0 - g[0] - g[1]);
    Ok((c, s, b, lam))
}

/// onnls(y, g, lam, mask=mask, shift=100, window=window, tol=1e-9): s by _nnls in windows of w frames, each SHIFT
/// frames after the one before, warm started from the windows before, each window less the c of the spikes of the
/// SHIFT frames before it; then the last frames, as Python slices them; and c, the sum of the responses of the spikes
/// truncated after w frames
fn onnls(y: &[f64], g: [f64; 2], lam: f64, mask: &[bool], window: usize) -> Result<(Vec<f64>, Vec<f64>), Error> {
    let n = y.len();
    let w = window.min(n);
    let mut y_: Vec<f64> = y.iter().map(|value| value - lam * (1.0 - g[0] - g[1])).collect();
    y_[n - 2] = y[n - 2] - lam * (1.0 - g[0]);
    y_[n - 1] = y[n - 1] - lam;
    let (d, r) = get_roots(g)?;
    let h = get_response(d, r, w)?;
    // KK = K^T K for K[row, col] = h[row - col]: KK[a, a + delta] = the sum of h[j + delta] h[j] for j < w - a - delta
    let mut kk = vec![0.0; w * w];
    for delta in 0..w {
        let mut total = 0.0;
        for j in 0..w - delta {
            total += h[j + delta] * h[j];
            let a = w - delta - j - 1;
            kk[a * w + a + delta] = total;
            kk[(a + delta) * w + a] = total;
        }
    }
    // K^T y_[start..start + length]
    let correlate = |y_: &[f64], start: usize, length: usize| -> Vec<f64> {
        (0..length)
            .map(|j| (j..length).map(|k| h[k - j] * y_[start + k]).sum())
            .collect()
    };

    let mut s = vec![0.0; n];
    let end = 1.max(n as isize - w as isize) as usize;
    let mut start = 0;
    let mut first = 0;
    while first < end {
        start = first;
        let ky = correlate(&y_, start, w);
        let solved = nnls(&kk, w, 0, &ky, &s[start..start + w], &mask[start..start + w]);
        s[start..start + w].copy_from_slice(&solved);
        // _y[i:i + w] -= K[:, :shift] s[i:i + shift]
        let columns = SHIFT.min(w).min(n - start);
        let fitted: Vec<f64> = (0..w)
            .map(|row| (0..columns.min(row + 1)).map(|col| h[row - col] * s[start + col]).sum())
            .collect();
        for (row, value) in fitted.iter().enumerate() {
            y_[start + row] -= value;
        }
        first += SHIFT;
    }
    // the last frames: s[i + shift:] from KK[-m:, -m:] and K[:m, :m]^T y_[i + shift:], m = T - i - shift
    let m = n as isize - start as isize - SHIFT as isize;
    if m > 0 {
        let m = m as usize;
        let offset = start + SHIFT;
        let ky = correlate(&y_, offset, m);
        let solved = nnls(&kk, w, w - m, &ky, &s[offset..], &mask[offset..]);
        s[offset..].copy_from_slice(&solved);
    } else if m < 0 && w as isize + m > 0 {
        return Err(Error::ShapesNotAligned);
    }
    let mut c = vec![0.0; n];
    for t in 0..n {
        if s[t] > TOL {
            for k in 0..w.min(n - t) {
                c[t + k] += s[t] * h[k];
            }
        }
    }
    Ok((c, s))
}

/// _nnls(KK, Ky, s, mask, tol): Lawson and Hanson's active set NNLS over the masked positions of a window of length
/// positions, KK[offset + a, offset + b] its Gram matrix in kk (rows of stride values), warm started from s: P the
/// positions with s > 0, then at most one iteration per masked position, each adding the position of the largest
/// gradient l to P and solving mu = inv(KK[P][:, P]) Ky[P], moving s toward mu while mu has negative values. 0 at the
/// unmasked positions
fn nnls(kk: &[f64], stride: usize, offset: usize, ky: &[f64], s: &[f64], mask: &[bool]) -> Vec<f64> {
    let positions: Vec<usize> = (0..mask.len()).filter(|&j| mask[j]).collect();
    let m = positions.len();
    let gram = |a: usize, b: usize| kk[(offset + positions[a]) * stride + offset + positions[b]];
    let kym: Vec<f64> = positions.iter().map(|&j| ky[j]).collect();
    let mut sm: Vec<f64> = positions.iter().map(|&j| s[j]).collect();
    let mut active: Vec<bool> = sm.iter().map(|&value| value > 0.0).collect();
    let gradient = |sm: &[f64], active: &[bool]| -> Vec<f64> {
        (0..m)
            .map(|a| kym[a] - (0..m).filter(|&b| active[b]).map(|b| gram(a, b) * sm[b]).sum::<f64>())
            .collect()
    };
    let solve = |active: &[bool]| -> (Vec<usize>, Vec<f64>) {
        let members: Vec<usize> = (0..m).filter(|&a| active[a]).collect();
        let k = members.len();
        let matrix: Vec<f64> = (0..k * k).map(|e| gram(members[e / k], members[e % k])).collect();
        let inverse = invert(&matrix, k).unwrap_or_else(|| {
            let shifted: Vec<f64> = (0..k * k)
                .map(|e| matrix[e] + if e / k == e % k { TOL } else { 0.0 })
                .collect();
            invert(&shifted, k).unwrap_or_else(|| vec![f64::NAN; k * k])
        });
        let mu = (0..k)
            .map(|row| (0..k).map(|col| inverse[row * k + col] * kym[members[col]]).sum())
            .collect();
        (members, mu)
    };

    let mut l = gradient(&sm, &active);
    for _ in 0..m {
        let mut largest = 0;
        for a in 1..m {
            if l[a] > l[largest] {
                largest = a;
            }
        }
        active[largest] = true;
        let (mut members, mut mu) = solve(&active);
        while !mu.is_empty() && mu.iter().cloned().fold(f64::INFINITY, f64::min) < 0.0 {
            let mut step = f64::INFINITY;
            for (j, &a) in members.iter().enumerate() {
                if mu[j] < 0.0 {
                    step = step.min(sm[a] / (sm[a] - mu[j]));
                }
            }
            for (j, &a) in members.iter().enumerate() {
                sm[a] += step * (mu[j] - sm[a]);
            }
            for a in 0..m {
                if sm[a] <= TOL {
                    active[a] = false;
                }
            }
            (members, mu) = solve(&active);
        }
        for (j, &a) in members.iter().enumerate() {
            sm[a] = mu[j];
        }
        l = gradient(&sm, &active);
        if l.iter().cloned().fold(f64::NEG_INFINITY, f64::max) < TOL {
            break;
        }
    }
    let mut out = vec![0.0; mask.len()];
    for (a, &j) in positions.iter().enumerate() {
        out[j] = sm[a];
    }
    out
}

/// the inverse of a k x k matrix (rows) by Gauss-Jordan elimination with partial pivoting, the first largest pivot of
/// each column as LAPACK takes it; None for a pivot of exactly 0, where numpy's inv raises LinAlgError
fn invert(matrix: &[f64], k: usize) -> Option<Vec<f64>> {
    let mut a = matrix.to_vec();
    let mut inverse: Vec<f64> = (0..k * k).map(|e| if e / k == e % k { 1.0 } else { 0.0 }).collect();
    for col in 0..k {
        let mut pivot = col;
        for row in col + 1..k {
            if a[row * k + col].abs() > a[pivot * k + col].abs() {
                pivot = row;
            }
        }
        if a[pivot * k + col] == 0.0 {
            return None;
        }
        if pivot != col {
            for j in 0..k {
                a.swap(col * k + j, pivot * k + j);
                inverse.swap(col * k + j, pivot * k + j);
            }
        }
        let scale = 1.0 / a[col * k + col];
        for j in 0..k {
            a[col * k + j] *= scale;
            inverse[col * k + j] *= scale;
        }
        for row in 0..k {
            if row != col {
                let factor = a[row * k + col];
                if factor != 0.0 {
                    for j in 0..k {
                        a[row * k + j] -= factor * a[col * k + j];
                        inverse[row * k + j] -= factor * inverse[col * k + j];
                    }
                }
            }
        }
    }
    Some(inverse)
}
