// The partial sums of the right-hand sides of the spline coefficients of SplineDetrender for traces in rows, as
// block_products of spline_coefficients.wgsl computes them, with one invocation per trace and block of 64 frames
// instead of one per function of the block, and their sums. The sum of each function is over the frames of the block
// in frame order from +0, as in block_products, into partials [n_traces of the call, n_blocks, n_slots]:
//
//     block_products:     the sums of B[t, i] y[t] of each envelope y
//     residual_products:  the sums of B[t, i] (y[t] - trend[t]) with trend = B c of the coefficients c of the first
//                         solve, trend[t] summed over the vec4 groups of frame t as subtract_trend_rows.wgsl sums it:
//                         the step of iterative refinement without writing y - B c into the envelope
//     function_sums:      the sums of the partial sums of each function in block order, as block_sums of
//                         spline_coefficients.wgsl adds them, into rows
//
// One workgroup per block of 64 frames of 64 envelopes: the block of each envelope goes to workgroup memory with
// coalesced vec4 loads, rows of 65 floats so that the invocations read different banks, then each invocation sums the
// block of its envelope. The slots of a block are the functions from 4 g0 on, g0 = frame_groups[64 b].x, at most 8 of
// them: the vec4 groups g0 and g0 + 1. Frame t of the block adds its basis values of the group g0, basis[2 t] if its
// first group is g0, and of the group g0 + 1, basis[2 t] or basis[2 t + 1].

// [n_traces of the call, n_frames_padded / 4]
@group(0) @binding(0)
var<storage, read> envelope: array<vec4<f32>>;
// [n_frames, 2] the values of the basis at each frame in its vec4 groups frame_groups[t].x and the next one, as in
// subtract_trend.wgsl
@group(0) @binding(1)
var<storage, read> basis: array<vec4<f32>>;
// [n_frames] the vec4 groups of the functions that can be nonzero at each frame, [first, last), as in
// subtract_trend.wgsl
@group(0) @binding(2)
var<storage, read> frame_groups: array<vec2<u32>>;
// [n_traces of the call, n_vec4] the coefficients of the first solve, read by residual_products
@group(0) @binding(3)
var<storage, read> coefficients: array<vec4<f32>>;
// x: traces of the call; a uniform since it changes with the calls
@group(0) @binding(4)
var<uniform> sizes: vec4<u32>;
// [n_traces of the call, rank4] the sums of function_sums
@group(0) @binding(5)
var<storage, read_write> rows: array<f32>;
// [n_traces of the call, n_blocks, n_slots]
@group(0) @binding(6)
var<storage, read_write> partials: array<f32>;
// [rank, max_blocks] the offsets in the partial sums of a trace of the slots of each function in the blocks of its
// support, b n_slots + k for slot k of block b, in block order, no_block after the last, for function_sums
@group(0) @binding(7)
var<storage, read> block_offsets: array<u32>;

override n_frames: u32;
override n_frames_padded: u32;
// the functions of a block at most, from the first of its vec4 group on, at most 8
override n_slots: u32;
override n_vec4: u32;
override n_blocks: u32 = (n_frames + 63u) / 64u;
// the functions of the basis, and in rows rounded up to 4, for function_sums
override rank: u32;
override rank4: u32;
// the blocks of the support of a function at most
override max_blocks: u32;

const no_block: u32 = 0xffffffffu;

const wg_size: u32 = 64u;
// the floats of a row of the tile, one more than the frames of a block
const stride: u32 = 65u;

var<workgroup> tile: array<f32, 64u * stride>;

// the partial sums of block b of the envelopes of the workgroup from trace0 on, of y or of y - B c with residual
fn block_sums(trace0: u32, b: u32, lid: u32, residual: bool) {
    let n4 = n_frames_padded / 4u;
    let first4 = 16u * b;
    for (var e = lid; e < 64u * 16u; e += wg_size) {
        let row = e / 16u;
        let q = e % 16u;
        var values = vec4<f32>(0.0);
        if (trace0 + row < sizes.x && first4 + q < n4) {
            values = envelope[(trace0 + row) * n4 + first4 + q];
        }
        let at = row * stride + 4u * q;
        tile[at] = values.x;
        tile[at + 1u] = values.y;
        tile[at + 2u] = values.z;
        tile[at + 3u] = values.w;
    }
    workgroupBarrier();

    let trace = trace0 + lid;
    if (trace >= sizes.x) {
        return;
    }
    let t0 = 64u * b;
    let g0 = frame_groups[t0].x;
    // the coefficients of the two vec4 groups of the block, for residual
    var c_low = vec4<f32>(0.0);
    var c_high = vec4<f32>(0.0);
    if (residual) {
        c_low = coefficients[trace * n_vec4 + g0];
        if (g0 + 1u < n_vec4) {
            c_high = coefficients[trace * n_vec4 + g0 + 1u];
        }
    }
    var low = vec4<f32>(0.0);
    var high = vec4<f32>(0.0);
    for (var t = t0; t < min(t0 + 64u, n_frames); t++) {
        let groups = frame_groups[t];
        let b0 = basis[2u * t];
        let b1 = basis[2u * t + 1u];
        var y = tile[lid * stride + t - t0];
        if (residual) {
            // the sums of subtract_trend_rows.wgsl over the groups of the frame, g0 or g0 + 1 first
            var trend = 0.0;
            trend += dot(select(c_high, c_low, groups.x == g0), b0);
            if (groups.y > groups.x + 1u) {
                trend += dot(c_high, b1);
            }
            y -= trend;
        }
        let x = vec4<f32>(y);
        if (groups.x == g0) {
            low = fma(b0, x, low);
            if (groups.y > g0 + 1u) {
                high = fma(b1, x, high);
            }
        } else if (groups.x == g0 + 1u) {
            high = fma(b0, x, high);
        }
    }
    let start = (trace * n_blocks + b) * n_slots;
    for (var k = 0u; k < n_slots; k++) {
        partials[start + k] = select(high[k % 4u], low[k % 4u], k < 4u);
    }
}

// workgroup x indexes the groups of 64 traces, workgroup y the blocks
@compute @workgroup_size(wg_size)
fn block_products(@builtin(workgroup_id) wid: vec3u, @builtin(local_invocation_index) lid: u32) {
    block_sums(wid.x * wg_size, wid.y, lid, false);
}

@compute @workgroup_size(wg_size)
fn residual_products(@builtin(workgroup_id) wid: vec3u, @builtin(local_invocation_index) lid: u32) {
    block_sums(wid.x * wg_size, wid.y, lid, true);
}

// the partial sums of the trace of a workgroup of function_sums, in a multiple of 8 floats: WebKit zeroes workgroup
// memory far more slowly for sizes that are not multiples of 32 bytes (js/CLAUDE.md)
var<workgroup> trace_partials: array<f32, (n_blocks * n_slots + 7u) / 8u * 8u>;

// r[i] of each trace and function, the sum of the partial sums of the blocks of the support of function i in block
// order, as block_sums of spline_coefficients.wgsl adds them, from the offsets of block_offsets. One workgroup per
// trace, indexed as dispatch_grid's 2D grids: the partial sums of the trace go to workgroup memory with contiguous
// reads, then each invocation adds those of its function; one invocation per function read the partial sums of
// several functions of a trace at once, a cache line each, five times as slow on the Radeon 780M
@compute @workgroup_size(64)
fn function_sums(
    @builtin(workgroup_id) wid: vec3u,
    @builtin(num_workgroups) nwg: vec3u,
    @builtin(local_invocation_index) lid: u32,
) {
    let trace = wid.y * nwg.x + wid.x;
    if (trace >= sizes.x) {
        return;
    }
    let start = trace * n_blocks * n_slots;
    for (var e = lid; e < n_blocks * n_slots; e += 64u) {
        trace_partials[e] = partials[start + e];
    }
    workgroupBarrier();
    for (var i = lid; i < rank4; i += 64u) {
        var sum = 0.0;
        if (i < rank) {
            for (var j = 0u; j < max_blocks; j++) {
                let offset = block_offsets[i * max_blocks + j];
                if (offset != no_block) {
                    sum += trace_partials[offset];
                }
            }
        }
        rows[trace * rank4 + i] = sum;
    }
}
