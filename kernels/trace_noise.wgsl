// SPDX-License-Identifier: GPL-3.0-only
// Part of the deconvolution, a port of oasis 0.3.2 by Johannes Friedrich, under the GPL-3.0: see NOTICE.
//
// oasis's GetSn, the noise sn of each trace of a group of signals, for the deconvolution of the browser version
// (Deconvolver of js/src/demix/deconvolution.js): the square root of half the mean of the power spectral density of
// scipy's welch with its defaults over the frequencies above 0.25 and below 0.5 of the frame rate. welch takes segments
// of segment_length frames, each segment_step frames after the one before, subtracts the mean of each, multiplies it by
// a periodic Hann window, and averages the power at each frequency over the segments, divided by the sum of the squares
// of the window and doubled on one side. So sn^2 = the sum over the segments and the bins k of the band of |X_k|^2,
// times power_scale = 1 / (n_bins n_segments sum of the squares of the window).
//
// noise_segments: power[signal * n_segments + segment] = the sum over the bins of the band of |X_k|^2 of a segment of
// the trace of a signal of the group, by a direct DFT. One workgroup per segment of each signal: x the segment, y the
// signal in the group.
//
// noise_totals: noise[first_signal + signal] = sn of each signal of the group. One workgroup per signal.

// the traces of all signals, [n_signals, n_frames_padded]
@group(0) @binding(0)
var<storage, read> traces: array<f32>;
// the periodic Hann window of segment_length values, then cos and sin of 2 pi j / segment_length for each j
@group(0) @binding(1)
var<storage, read> tables: array<f32>;
// the power of each segment of each signal of the group, [n_signals of the group, n_segments]
@group(0) @binding(2)
var<storage, read_write> power: array<f32>;
// sn of each signal, [n_signals]
@group(0) @binding(3)
var<storage, read_write> noise: array<f32>;
// a uniform, since it changes with the group: its first signal in x
@group(0) @binding(4)
var<uniform> group: vec4<u32>;

override n_frames_padded: u32;
// welch's segments: min(256, n_frames) frames, the frames from one to the next, and their number
override segment_length: u32;
override segment_step: u32;
override n_segments: u32;
// the bins of the band, from first_bin on, and power_scale
override first_bin: u32;
override n_bins: u32;
override power_scale: f32;

const wg_size: u32 = 256u;

// the segment less its mean times the window, and cos and sin of 2 pi j / segment_length for each j
var<workgroup> segment: array<f32, wg_size>;
var<workgroup> twiddles: array<vec2<f32>, wg_size>;

@compute @workgroup_size(wg_size)
fn noise_segments(@builtin(workgroup_id) wid: vec3u, @builtin(local_invocation_index) lid: u32) {
    let first_frame = (group.x + wid.y) * n_frames_padded + wid.x * segment_step;
    let inside = lid < segment_length;
    let j = min(lid, segment_length - 1u);
    let x = select(0.0, traces[first_frame + j], inside);
    let mean = workgroup_sum(x, lid) / f32(segment_length);
    segment[lid] = select(0.0, (x - mean) * tables[j], inside);
    twiddles[lid] = vec2<f32>(tables[segment_length + 2u * j], tables[segment_length + 2u * j + 1u]);
    workgroupBarrier();

    // the bin first_bin + lid: the angles of its frames are 2 pi (bin n mod segment_length) / segment_length
    var bin_power = 0.0;
    if (lid < n_bins) {
        let bin = first_bin + lid;
        var re = 0.0;
        var im = 0.0;
        var angle = 0u;
        for (var n = 0u; n < segment_length; n++) {
            let twiddle = twiddles[angle];
            re += segment[n] * twiddle.x;
            im += segment[n] * twiddle.y;
            angle += bin;
            if (angle >= segment_length) {
                angle -= segment_length;
            }
        }
        bin_power = re * re + im * im;
    }
    let total = workgroup_sum(bin_power, lid);
    if (lid == 0u) {
        power[wid.y * n_segments + wid.x] = total;
    }
}

@compute @workgroup_size(wg_size)
fn noise_totals(@builtin(workgroup_id) wid: vec3u, @builtin(local_invocation_index) lid: u32) {
    var sum = 0.0;
    for (var s = lid; s < n_segments; s += wg_size) {
        sum += power[wid.x * n_segments + s];
    }
    let total = workgroup_sum(sum, lid);
    if (lid == 0u) {
        noise[group.x + wid.x] = sqrt(total * power_scale);
    }
}
