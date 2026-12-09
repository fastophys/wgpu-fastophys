// The spline coefficients c = (B^T B)^-1 B^T y of masknmf's MaximinSplineDetrend in SplineDetrender (_detrend.py),
// from the band of B^T B: a B-spline basis of degree 3 has at most 4 functions that are not zero at a frame, so B^T B
// has 3 subdiagonals. band_cholesky factors B^T B = L L^T in float32, L of the same band. band_solve_traces solves
// L L^T c = r for each row r of rows, the right-hand sides of spline_coefficients.wgsl (block_sums), in place.
// band_solve_corrections does the same for the right-hand sides B^T (y - B c) and adds each solution to its row of
// coefficients: one step of iterative refinement.
//
// band_cholesky: one invocation, the rows of L in order. band_solve_traces and band_solve_corrections: one invocation
// per row, the forward substitution L z = r, then the back substitution L^T c = z, each with the last 3 values in
// registers. The sums subtract the terms of the columns of L in increasing order.

// [rank] row i of B^T B in its band: (B^T B)[i][i], [i][i - 1], [i][i - 2], [i][i - 3], 0 beyond the matrix
@group(0) @binding(0)
var<storage, read> gram_band: array<vec4<f32>>;
// [rank] row i of L in its band, in the order of gram_band
@group(0) @binding(1)
var<storage, read_write> factor: array<vec4<f32>>;
// [n_traces of the call, rank4] r, replaced by the solution; the columns rank:rank4 are not changed
@group(0) @binding(2)
var<storage, read_write> rows: array<f32>;
// x: traces of the call; a uniform since it changes with the calls
@group(0) @binding(3)
var<uniform> sizes: vec4<u32>;
// [n_traces of the call, rank4] the coefficients that band_solve_corrections corrects
@group(0) @binding(4)
var<storage, read_write> coefficients: array<f32>;

override rank: u32;
override rank4: u32 = rank;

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

// solves L L^T c = r for the row of rows from index row, in place
fn solve_row(row: u32) {
    // z[i - 1], z[i - 2], z[i - 3]
    var z1 = 0.0;
    var z2 = 0.0;
    var z3 = 0.0;
    for (var i = 0u; i < rank; i++) {
        let l = factor[i];
        var s = rows[row + i];
        s -= l.w * z3;
        s -= l.z * z2;
        s -= l.y * z1;
        let z = s / l.x;
        rows[row + i] = z;
        z3 = z2;
        z2 = z1;
        z1 = z;
    }
    // c[i + 1], c[i + 2], c[i + 3]
    var c1 = 0.0;
    var c2 = 0.0;
    var c3 = 0.0;
    for (var j = 0u; j < rank; j++) {
        let i = rank - 1u - j;
        var s = rows[row + i];
        if (i + 1u < rank) {
            s -= factor[i + 1u].y * c1;
        }
        if (i + 2u < rank) {
            s -= factor[i + 2u].z * c2;
        }
        if (i + 3u < rank) {
            s -= factor[i + 3u].w * c3;
        }
        let c = s / factor[i].x;
        rows[row + i] = c;
        c3 = c2;
        c2 = c1;
        c1 = c;
    }
}

// invocations indexed as dispatch_grid's 2D grids, one per row of rows
@compute @workgroup_size(wg_size)
fn band_solve_traces(@builtin(global_invocation_id) gid: vec3u, @builtin(num_workgroups) nwg: vec3u) {
    let trace = gid.y * nwg.x * wg_size + gid.x;
    if (trace >= sizes.x) {
        return;
    }
    solve_row(trace * rank4);
}

// invocations indexed as dispatch_grid's 2D grids, one per row of rows
@compute @workgroup_size(wg_size)
fn band_solve_corrections(@builtin(global_invocation_id) gid: vec3u, @builtin(num_workgroups) nwg: vec3u) {
    let trace = gid.y * nwg.x * wg_size + gid.x;
    if (trace >= sizes.x) {
        return;
    }
    let row = trace * rank4;
    solve_row(row);
    for (var i = 0u; i < rank; i++) {
        coefficients[row + i] += rows[row + i];
    }
}
