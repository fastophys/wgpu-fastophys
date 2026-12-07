// The solve matrix (B^T B)^-1 B^T of masknmf's MaximinSplineDetrend (solve_matrix), [rank4, n_frames_padded]
// row-major, in float32 as masknmf computes it, from the band of B^T B: a B-spline basis of degree 3 has at most 4
// functions that are not zero at a frame, so B^T B has 3 subdiagonals. band_cholesky factors B^T B = L L^T, L of the
// same band, and band_solve solves L L^T x = column t of B^T for each frame t.
//
// band_cholesky: one invocation, the rows of L in order. band_solve: one invocation per frame, the forward substitution
// L y = b from the first vec4 of the basis that is not zero at the frame (frame_groups), the values before it are 0,
// then the back substitution L^T x = y, each with the last 3 values in registers. The forward values y go into solve,
// the back substitution replaces them with x. The sums subtract the terms of the columns of L in increasing order.

// [rank] row i of B^T B in its band: (B^T B)[i][i], [i][i - 1], [i][i - 2], [i][i - 3], 0 beyond the matrix
@group(0) @binding(0)
var<storage, read> gram_band: array<vec4<f32>>;
// [rank] row i of L in its band, in the order of gram_band
@group(0) @binding(1)
var<storage, read_write> factor: array<vec4<f32>>;
// [n_vec4, n_frames] the vec4s of the basis, those of a vec4 index for consecutive frames next to each other, as in
// subtract_trend.wgsl
@group(0) @binding(2)
var<storage, read> basis: array<vec4<f32>>;
// [n_frames] the vec4s of the basis that are not zero at each frame, [first, last), as in subtract_trend.wgsl
@group(0) @binding(3)
var<storage, read> frame_groups: array<vec2<u32>>;
// [rank4, n_frames_padded] the solve matrix; the rows rank:rank4 and the columns n_frames:n_frames_padded are not
// written
@group(0) @binding(4)
var<storage, read_write> solve: array<f32>;

override rank: u32;
override n_frames: u32;
override n_frames_padded: u32;

const wg_size: u32 = 256u;

// L[i][j] = (B^T B[i][j] - sum over k < j of L[i][k] L[j][k]) / L[j][j], L[i][i] = sqrt(B^T B[i][i] - sum over k < i of
// L[i][k]^2), k from i - 3 on
@compute @workgroup_size(1)
fn band_cholesky() {
    for (var i = 0u; i < rank; i++) {
        let a = gram_band[i];
        // x: L[i][i], y: L[i][i - 1], z: L[i][i - 2], w: L[i][i - 3]
        var l = vec4<f32>();
        if (i >= 3u) {
            l.w = a.w / factor[i - 3u].x;
        }
        if (i >= 2u) {
            var s = a.z;
            if (i >= 3u) {
                s -= l.w * factor[i - 2u].y;
            }
            l.z = s / factor[i - 2u].x;
        }
        if (i >= 1u) {
            var s = a.y;
            if (i >= 3u) {
                s -= l.w * factor[i - 1u].z;
            }
            if (i >= 2u) {
                s -= l.z * factor[i - 1u].y;
            }
            l.y = s / factor[i - 1u].x;
        }
        var s = a.x;
        s -= l.w * l.w;
        s -= l.z * l.z;
        s -= l.y * l.y;
        l.x = sqrt(s);
        factor[i] = l;
    }
}

// the basis function i at frame t
fn basis_value(i: u32, t: u32) -> f32 {
    return basis[(i / 4u) * n_frames + t][i % 4u];
}

// invocations indexed as dispatch_grid's 2D grids, one per frame
@compute @workgroup_size(wg_size)
fn band_solve(@builtin(global_invocation_id) gid: vec3u, @builtin(num_workgroups) nwg: vec3u) {
    let t = gid.y * nwg.x * wg_size + gid.x;
    if (t >= n_frames) {
        return;
    }
    let first = 4u * frame_groups[t].x;
    // y[i - 1], y[i - 2], y[i - 3]
    var y1 = 0.0;
    var y2 = 0.0;
    var y3 = 0.0;
    for (var i = first; i < rank; i++) {
        let l = factor[i];
        var s = basis_value(i, t);
        s -= l.w * y3;
        s -= l.z * y2;
        s -= l.y * y1;
        let y = s / l.x;
        solve[i * n_frames_padded + t] = y;
        y3 = y2;
        y2 = y1;
        y1 = y;
    }
    // x[i + 1], x[i + 2], x[i + 3]
    var x1 = 0.0;
    var x2 = 0.0;
    var x3 = 0.0;
    for (var j = 0u; j < rank; j++) {
        let i = rank - 1u - j;
        var s = 0.0;
        if (i >= first) {
            s = solve[i * n_frames_padded + t];
        }
        if (i + 1u < rank) {
            s -= factor[i + 1u].y * x1;
        }
        if (i + 2u < rank) {
            s -= factor[i + 2u].z * x2;
        }
        if (i + 3u < rank) {
            s -= factor[i + 3u].w * x3;
        }
        let x = s / factor[i].x;
        solve[i * n_frames_padded + t] = x;
        x3 = x2;
        x2 = x1;
        x1 = x;
    }
}
