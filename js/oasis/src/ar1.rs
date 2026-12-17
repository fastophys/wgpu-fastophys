//! oasis's AR(1) OASIS in float64, as constrained_onnlsAR2 calls it: constrained_oasisAR1 with optimize_b, b_nonneg,
//! optimize_g 0, decimate 1, max_iter 5 and penalty 1, and oasisAR1 with a given lam and s_min 0. A pool of l frames
//! from the frame t has c = max(v, 0) / w g^k at the frame t + k.

use crate::numpy::{dot, mean, percentile, sum};

#[derive(Clone, Copy)]
struct Pool {
    v: f64,
    w: f64,
    t: usize,
    l: usize,
}

/// merges the top pool of pools into the pool below it while c would rise less from it than the decay predicts, as
/// the loops of oasis1strun and oasis; s_min is added to the prediction, as oasisAR1 does
fn merge_top(pools: &mut Vec<Pool>, lg: f64, s_min: f64) {
    while pools.len() > 1 {
        let i = pools.len() - 1;
        let (below, top) = (pools[i - 1], pools[i]);
        if !(below.v / below.w * (lg * below.l as f64).exp() + s_min > top.v / top.w) {
            break;
        }
        let merged = &mut pools[i - 1];
        merged.v += top.v * (lg * below.l as f64).exp();
        merged.w += top.w * (lg * 2.0 * below.l as f64).exp();
        merged.l += top.l;
        pools.pop();
    }
}

/// c of the pools, max(v, 0) / w at the first frame of a pool, times g at each frame after it
fn fill(pools: &[Pool], g: f64, c: &mut [f64]) {
    for pool in pools {
        let mut value = pool.v.max(0.0) / pool.w;
        for k in 0..pool.l {
            c[pool.t + k] = value;
            value *= g;
        }
    }
}

/// oasis1strun: the pools of y, frame by frame
fn first_run(y: &[f64], g: f64) -> Vec<Pool> {
    let lg = g.ln();
    let mut pools = Vec::new();
    for (t, &value) in y.iter().enumerate() {
        pools.push(Pool { v: value, w: 1.0, t, l: 1 });
        merge_top(&mut pools, lg, 0.0);
    }
    pools
}

/// oasis: the pools merged again after a change of their v
fn merge_again(old: &[Pool], g: f64) -> Vec<Pool> {
    let lg = g.ln();
    let mut pools = Vec::with_capacity(old.len());
    for &pool in old {
        pools.push(pool);
        merge_top(&mut pools, lg, 0.0);
    }
    pools
}

/// s[t] = c[t] - g c[t - 1], s[0] = 0
fn get_spikes(c: &[f64], g: f64) -> Vec<f64> {
    let mut s = c.to_vec();
    s[0] = 0.0;
    for t in 1..c.len() {
        s[t] -= g * c[t - 1];
    }
    s
}

/// the last pool v -= change of lam g^l, and its c again with h, for the sum of s instead of the sum of c
fn update_last_pool(pools: &mut [Pool], lg: f64, change: f64, h: &[f64], c: &mut [f64]) {
    let last = pools.len() - 1;
    let pool = &mut pools[last];
    pool.v -= change * (lg * pool.l as f64).exp();
    let value = pool.v.max(0.0) / pool.w;
    for k in 0..pool.l {
        c[pool.t + k] = value * h[k];
    }
}

/// constrained_oasisAR1(y, g, sn, optimize_b=True, b_nonneg=True): c, s, b and lam. b starts at the 15th percentile
/// of y; then at most 5 updates of b and lam bring |y - b - c|^2 to sn^2 n_frames
pub fn constrained_oasis_ar1(y: &[f64], g: f64, sn: f64) -> (Vec<f64>, Vec<f64>, f64, f64) {
    let n_frames = y.len();
    let lg = g.ln();
    let thresh = sn * sn * n_frames as f64;
    let h: Vec<f64> = (0..n_frames).map(|k| (lg * k as f64).exp()).collect();
    let mut lam = 0.0;
    let mut b = percentile(y, 15.0).max(0.0);
    let shifted: Vec<f64> = y.iter().map(|value| value - b).collect();
    let mut pools = first_run(&shifted, g);
    let mut c = vec![0.0; n_frames];
    fill(&pools, g, &mut c);
    let residual: Vec<f64> = y.iter().zip(&c).map(|(value, c)| value - c).collect();
    let db = mean(&residual).max(0.0) - b;
    b += db;
    lam -= db / (1.0 - g);
    update_last_pool(&mut pools, lg, lam, &h, &mut c);
    let mut res: Vec<f64> = y.iter().zip(&c).map(|(value, c)| value - b - c).collect();
    let mut rss = dot(&res, &res);
    let mut tmp = vec![0.0; n_frames];
    let mut count = 0;
    while (rss - thresh).abs() > thresh * 1e-4 && sum(&c) > 1e-9 && count < 5 {
        count += 1;
        let last = pools.len() - 1;
        for (i, pool) in pools.iter().enumerate() {
            let mut value = if i == last {
                1.0 / pool.w
            } else {
                (1.0 - (lg * pool.l as f64).exp()) / pool.w
            };
            for j in 0..pool.l {
                tmp[pool.t + j] = value;
                value *= g;
            }
        }
        let terms: Vec<f64> = pools
            .iter()
            .map(|pool| (1.0 - (lg * pool.l as f64).exp()).powi(2) / pool.w)
            .collect();
        let shift = 1.0 / n_frames as f64 / (1.0 - g) * sum(&terms);
        for value in tmp.iter_mut() {
            *value -= shift;
        }
        let aa = dot(&tmp, &tmp);
        let bb = dot(&res, &tmp);
        let cc = rss - thresh;
        let mut dphi = if bb * bb - aa * cc > 0.0 {
            (-bb + (bb * bb - aa * cc).sqrt()) / aa
        } else {
            -bb / aa
        };
        dphi = dphi.max(-b / (1.0 - g));
        b += dphi * (1.0 - g);
        for pool in pools.iter_mut() {
            pool.v -= dphi * (1.0 - (lg * pool.l as f64).exp());
        }
        pools = merge_again(&pools, g);
        fill(&pools, g, &mut c);
        let residual: Vec<f64> = y.iter().zip(&c).map(|(value, c)| value - c).collect();
        let db = mean(&residual).max(0.0) - b;
        b += db;
        let dlam = -db / (1.0 - g);
        lam += dlam;
        update_last_pool(&mut pools, lg, dlam, &h, &mut c);
        res = y.iter().zip(&c).map(|(value, c)| value - c - b).collect();
        rss = dot(&res, &res);
    }
    let s = get_spikes(&c, g);
    (c, s, b, lam)
}

/// oasisAR1(y, g, lam=lam): c and s of the pools of y - lam (1 - g), y - lam at the last frame, with s_min 0
pub fn oasis_ar1(y: &[f64], g: f64, lam: f64) -> (Vec<f64>, Vec<f64>) {
    let n_frames = y.len();
    let lg = g.ln();
    let mut pools = vec![Pool { v: y[0] - lam * (1.0 - g), w: 1.0, t: 0, l: 1 }];
    for t in 1..n_frames {
        let v = y[t] - lam * if t == n_frames - 1 { 1.0 } else { 1.0 - g };
        pools.push(Pool { v, w: 1.0, t, l: 1 });
        merge_top(&mut pools, lg, 0.0);
    }
    // oasis clips v / w below 0 in the first pool and below s_min in the others: below 0 in all with s_min 0
    let mut c = vec![0.0; n_frames];
    for pool in &pools {
        let mut value = pool.v / pool.w;
        if value < 0.0 {
            value = 0.0;
        }
        for k in 0..pool.l {
            c[pool.t + k] = value;
            value *= g;
        }
    }
    let s = get_spikes(&c, g);
    (c, s)
}
