// SPDX-License-Identifier: GPL-3.0-only
// Part of the deconvolution, a port of oasis 0.3.2 by Johannes Friedrich, under the GPL-3.0: see NOTICE.
//
// oasis's estimate_time_constant for p = 1 with the arguments of its deconvolve (lags 10 + p, fudge factor 0.98), the
// coefficient g of the AR(1) process of each trace of a group of signals, for the deconvolution of the browser version
// (Deconvolver of js/src/demix/deconvolution.js). The autocovariance xc[lag] = the sum over the frames t of
// (y[t] - mean)(y[t + lag] - mean) / n_frames, t + lag < n_frames, for lag = 0..11. Then g is the least squares
// solution of (xc[i] - sn^2 [i = 0]) g = xc[i + 1] for i = 0..10. A g above 1 becomes 0.95 and a g below 0 becomes
// 0.15, each plus a normal deviate of standard deviation 0.01 of the signal (deviates), as oasis adds one without a
// seed. Then g is multiplied by 0.98.
//
// frame_sums: sums[signal * n_blocks + block] = the sum of y over a block of block_frames frames of a signal of the
// group. One workgroup per block of each signal: x the block, y the signal in the group.
//
// lag_sums: products[(signal * n_blocks + block) * n_lags + lag] = the sum over the frames t of a block of
// (y[t] - mean)(y[t + lag] - mean). Each workgroup sums the sums of the blocks for the mean, in the same order. One
// workgroup per block of each signal, as frame_sums.
//
// decay_estimate: decay[first_signal + signal] = g of each signal of the group. One invocation per signal.

// the traces of all signals, [n_signals, n_frames_padded]
@group(0) @binding(0)
var<storage, read> traces: array<f32>;
// the sum of each block of each signal of the group, [n_signals of the group, n_blocks]
@group(0) @binding(1)
var<storage, read_write> sums: array<f32>;
// the lagged products of each block of each signal of the group, [n_signals of the group, n_blocks, n_lags]
@group(0) @binding(2)
var<storage, read_write> products: array<f32>;
// sn of each signal, [n_signals] (trace_noise.wgsl)
@group(0) @binding(3)
var<storage, read> noise: array<f32>;
// g of each signal, [n_signals]
@group(0) @binding(4)
var<storage, read_write> decay: array<f32>;
// a uniform, since it changes with the group: its first signal in x and its signals in y
@group(0) @binding(5)
var<uniform> group: vec4<u32>;
// a normal deviate of standard deviation 0.01 for each signal of the group, for its g if it is out of range
@group(0) @binding(6)
var<storage, read> deviates: array<f32>;

override n_frames: u32;
override n_frames_padded: u32;
// the blocks of block_frames frames of a trace
override n_blocks: u32;

const wg_size: u32 = 256u;
const block_frames: u32 = 4u * wg_size;
// the lags 0 to 10 + p
const n_lags: u32 = 12u;
// the frames of a block and the n_lags - 1 after it, rounded up to a multiple of 8, 32 bytes
const staged_frames: u32 = 1040u;

// the frames of the block and those after it less the mean, 0 past the last frame
var<workgroup> centered: array<f32, staged_frames>;

@compute @workgroup_size(wg_size)
fn frame_sums(@builtin(workgroup_id) wid: vec3u, @builtin(local_invocation_index) lid: u32) {
    let row = (group.x + wid.y) * n_frames_padded;
    var sum = 0.0;
    for (var j = 0u; j < block_frames / wg_size; j++) {
        let t = wid.x * block_frames + j * wg_size + lid;
        sum += select(0.0, traces[row + min(t, n_frames - 1u)], t < n_frames);
    }
    let total = workgroup_sum(sum, lid);
    if (lid == 0u) {
        sums[wid.y * n_blocks + wid.x] = total;
    }
}

@compute @workgroup_size(wg_size)
fn lag_sums(@builtin(workgroup_id) wid: vec3u, @builtin(local_invocation_index) lid: u32) {
    var sum = 0.0;
    for (var block = lid; block < n_blocks; block += wg_size) {
        sum += sums[wid.y * n_blocks + block];
    }
    let mean = workgroup_sum(sum, lid) / f32(n_frames);

    let row = (group.x + wid.y) * n_frames_padded;
    for (var i = lid; i < block_frames + n_lags - 1u; i += wg_size) {
        let t = wid.x * block_frames + i;
        centered[i] = select(0.0, traces[row + min(t, n_frames - 1u)] - mean, t < n_frames);
    }
    workgroupBarrier();

    for (var lag = 0u; lag < n_lags; lag++) {
        var lag_sum = 0.0;
        for (var j = 0u; j < block_frames / wg_size; j++) {
            let i = j * wg_size + lid;
            lag_sum += centered[i] * centered[i + lag];
        }
        let total = workgroup_sum(lag_sum, lid);
        if (lid == 0u) {
            products[(wid.y * n_blocks + wid.x) * n_lags + lag] = total;
        }
    }
}

@compute @workgroup_size(64)
fn decay_estimate(@builtin(global_invocation_id) gid: vec3u) {
    let signal = gid.x;
    if (signal >= group.y) {
        return;
    }
    let sn = noise[group.x + signal];
    // the sums over i of a[i] xc[i + 1] and of a[i]^2, a[i] = xc[i] - sn^2 [i = 0]
    var numerator = 0.0;
    var denominator = 0.0;
    var a = 0.0;
    for (var lag = 0u; lag < n_lags; lag++) {
        var sum = 0.0;
        for (var block = 0u; block < n_blocks; block++) {
            sum += products[(signal * n_blocks + block) * n_lags + lag];
        }
        let xc = sum / f32(n_frames);
        if (lag > 0u) {
            numerator += a * xc;
        }
        a = select(xc, xc - sn * sn, lag == 0u);
        if (lag < n_lags - 1u) {
            denominator += a * a;
        }
    }
    var g = numerator / denominator;
    if (g > 1.0) {
        g = 0.95 + deviates[signal];
    } else if (g < 0.0) {
        g = 0.15 + deviates[signal];
    }
    decay[group.x + signal] = 0.98 * g;
}
