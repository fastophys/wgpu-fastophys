// The right-hand sides of the spline coefficients c = (B^T B)^-1 B^T y of masknmf's MaximinSplineDetrend in
// SplineDetrender (_detrend.py), for each envelope y of a call, in two passes:
//
//     block_products:  for each block of 64 frames, the sums of B[t, i] y[t] over its frames t, in frame order from +0,
//                      for the functions i of the block, into partials [n_traces of the call, n_blocks, n_slots]
//     block_sums:      r[i], the sum of the partial sums of the blocks of the support of function i, in block order,
//                      into rows [n_traces of the call, rank4], 0 in the columns rank:rank4
//
// band_solve_traces of spline_solve.wgsl then solves B^T B c = r in place. For one step of iterative refinement,
// subtract_trend.wgsl replaces each envelope with y - B c, the two passes give r = B^T (y - B c), and
// band_solve_corrections solves B^T B d = r and adds d to c. Without the refinement, sanity_check_detrend.py measured
// up to 4 times the error of masknmf's float32 product with the solve matrix for traces shorter than the windows, with
// it at most 0.8 times. One sum over a whole support, hundreds of frames, had 3 times masknmf's error.
//
// A B-spline basis of degree 3 has 4 functions first(t):first(t) + 4 that can be nonzero at frame t (de Boor's
// algorithm), first(t) increasing with t, so the support of function i, the frames t with first(t) <= i <=
// first(t) + 3, is about 4 knot intervals long. The basis is read from its values at each frame, in the vec4 groups
// of frame_groups (see subtract_trend.wgsl). The slots of block b are the functions from 4 frame_groups[64 b].x on,
// n_slots of them: one invocation per slot, envelope and block, the slots fastest, then the envelopes. So the
// invocations of a block read the same frames, and the envelopes of a call read each block of the basis at about the
// same time. With one invocation per function and envelope, whose supports start a knot interval apart, the loads of a
// wave were 32 cache lines at each step: 17 times longer on the RTX A1000.

// [n_traces of the call, n_frames_padded]
@group(0) @binding(0)
var<storage, read> envelope: array<f32>;
// [n_frames, 2] the values of the basis at each frame in the vec4 groups frame_groups[t].x and the next one, as in
// subtract_trend.wgsl
@group(0) @binding(1)
var<storage, read> basis: array<vec4<f32>>;
// [n_frames] the vec4 groups of the functions first(t):first(t) + 4 of each frame, [first, last), as in
// subtract_trend.wgsl
@group(0) @binding(2)
var<storage, read> frame_groups: array<vec2<u32>>;
// [rank] the support of each function: its first frame and the frame after its last
@group(0) @binding(3)
var<storage, read> supports: array<vec2<u32>>;
// x: traces of the call; a uniform since it changes with the calls
@group(0) @binding(4)
var<uniform> sizes: vec4<u32>;
// [n_traces of the call, rank4] the sums of block_sums
@group(0) @binding(5)
var<storage, read_write> rows: array<f32>;
// [n_traces of the call, n_blocks, n_slots]
@group(0) @binding(6)
var<storage, read_write> partials: array<f32>;

override rank: u32;
override rank4: u32;
override n_frames: u32;
override n_frames_padded: u32;
// the functions of a block at most, from the first of its vec4 group on
override n_slots: u32;
override n_blocks: u32 = (n_frames + 63u) / 64u;

const wg_size: u32 = 256u;

// invocations indexed as dispatch_grid's 2D grids
@compute @workgroup_size(wg_size)
fn block_products(@builtin(global_invocation_id) gid: vec3u, @builtin(num_workgroups) nwg: vec3u) {
    let index = gid.y * nwg.x * wg_size + gid.x;
    let k = index % n_slots;
    let trace = (index / n_slots) % sizes.x;
    let b = index / (n_slots * sizes.x);
    if (b >= n_blocks) {
        return;
    }
    let t0 = 64u * b;
    let i = 4u * frame_groups[t0].x + k;
    var block = 0.0;
    if (i < rank) {
        let row = trace * n_frames_padded;
        let g = i / 4u;
        for (var t = t0; t < min(t0 + 64u, n_frames); t++) {
            let groups = frame_groups[t];
            if (g >= groups.x && g < groups.y) {
                block = fma(basis[2u * t + g - groups.x][i % 4u], envelope[row + t], block);
            }
        }
    }
    partials[(trace * n_blocks + b) * n_slots + k] = block;
}

// one invocation per row and column of rows, the columns fastest, indexed as dispatch_grid's 2D grids
@compute @workgroup_size(wg_size)
fn block_sums(@builtin(global_invocation_id) gid: vec3u, @builtin(num_workgroups) nwg: vec3u) {
    let index = gid.y * nwg.x * wg_size + gid.x;
    let trace = index / rank4;
    let i = index % rank4;
    if (trace >= sizes.x) {
        return;
    }
    var sum = 0.0;
    if (i < rank) {
        let support = supports[i];
        for (var b = support.x / 64u; b <= (support.y - 1u) / 64u; b++) {
            // the slot of function i in block b, beyond n_slots (or below 0, wrapped) if it is not one of its functions
            let k = i - 4u * frame_groups[64u * b].x;
            if (k < n_slots) {
                sum += partials[(trace * n_blocks + b) * n_slots + k];
            }
        }
    }
    rows[index] = sum;
}
