// x[t] -= coefficients . basis[t] for the frames t < n_frames of each trace in rows [n_traces, n_frames_padded]: the
// spline trend of masknmf's MaximinSplineDetrend, basis @ coeffs, with the same sums in the same order as
// subtract_trend.wgsl. SplineDetrender uses it for traces in rows with subtract_trend_traces_per_invocation 4 of the
// kernel config (_kernel_config.py).
//
// In subtract_trend.wgsl each invocation computes one value and reads the vec4s of the basis of its frame, so every
// trace reads the basis again. Here workgroup w computes 64 frames of 16 traces, and invocation lid computes frame
// lid % 64 of the 4 traces from 4 (lid / 64), reading each vec4 of the basis of its frame once for the 4. The
// workgroups are indexed as dispatch_grid's 2D grids, the blocks of 64 frames fastest: n_trace_blocks x n_frame_blocks
// workgroups (see SplineDetrender.encode).

@group(0) @binding(0)
var<storage, read_write> traces: array<f32>;
// [traces of the call, 4 n_vec4]
@group(0) @binding(1)
var<storage, read> coefficients: array<vec4<f32>>;
// [n_frames, 2] the values of the basis at each frame in its vec4 groups, as in subtract_trend.wgsl
@group(0) @binding(2)
var<storage, read> basis: array<vec4<f32>>;
// x: traces of the call, y: its first trace; a uniform since it changes with the calls
@group(0) @binding(3)
var<uniform> sizes: vec4<u32>;
// [n_frames] the vec4s of the basis that are not zero at each frame, [first, last), as in subtract_trend.wgsl
@group(0) @binding(4)
var<storage, read> frame_groups: array<vec2<u32>>;

override n_frames: u32;
override n_frames_padded: u32;
override n_vec4: u32;

const wg_size: u32 = 256u;
// frames and traces of a workgroup
const block_frames: u32 = 64u;
const block_traces: u32 = 4u * wg_size / block_frames;

// subtracts trend from frame t of trace, if trace is a trace of the call
fn subtract(trace: u32, t: u32, trend: f32) {
    if (trace < sizes.x) {
        traces[(sizes.y + trace) * n_frames_padded + t] -= trend;
    }
}

@compute @workgroup_size(wg_size)
fn subtract_trend_rows(
    @builtin(workgroup_id) wid: vec3u,
    @builtin(num_workgroups) nwg: vec3u,
    @builtin(local_invocation_index) lid: u32,
) {
    let w = wid.y * nwg.x + wid.x;
    let n_frame_blocks = (n_frames + block_frames - 1u) / block_frames;
    let t = (w % n_frame_blocks) * block_frames + lid % block_frames;
    let trace0 = (w / n_frame_blocks) * block_traces + 4u * (lid / block_frames);
    if (trace0 >= sizes.x || t >= n_frames) {
        return;
    }
    // the coefficients of the traces beyond the call are those of trace0, their trends are not subtracted
    let c0 = trace0 * n_vec4;
    let c1 = select(c0, c0 + n_vec4, trace0 + 1u < sizes.x);
    let c2 = select(c0, c0 + 2u * n_vec4, trace0 + 2u < sizes.x);
    let c3 = select(c0, c0 + 3u * n_vec4, trace0 + 3u < sizes.x);
    // the sums over the vec4s of frame_groups: the sums over all vec4s, see trend of subtract_trend.wgsl
    let groups = frame_groups[t];
    var trend0 = 0.0;
    var trend1 = 0.0;
    var trend2 = 0.0;
    var trend3 = 0.0;
    for (var k = groups.x; k < groups.y; k++) {
        let b = basis[2u * t + k - groups.x];
        trend0 += dot(coefficients[c0 + k], b);
        trend1 += dot(coefficients[c1 + k], b);
        trend2 += dot(coefficients[c2 + k], b);
        trend3 += dot(coefficients[c3 + k], b);
    }
    subtract(trace0, t, trend0);
    subtract(trace0 + 1u, t, trend1);
    subtract(trace0 + 2u, t, trend2);
    subtract(trace0 + 3u, t, trend3);
}
