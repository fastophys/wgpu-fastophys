// out [n_rows, 4 n4] = a @ b^T for the spline coefficients of SplineDetrender (_detrend.py), a the envelopes
// [n_rows, lda] and b its solve matrix [4 n4, K], with the arithmetic of its GEMM (gemm_nt.wgsl with accumulate_splits,
// splits of k_per_split columns): for each split, the FMA chain of each value over the columns of the split in order
// from zero, and the splits added in order, so the coefficients are bitwise equal to the GEMM's. The kernel configs
// select it with spline_coefficients.two_passes (configs/rtx3080.yaml).
//
// The GEMM dispatches the splits one after another, in workgroups of 128 x 128 values of which 4 n4 columns are used.
// Here spline_partials computes the partial values of all splits in one dispatch, one invocation per split, row and
// vec4 of out, and spline_sum adds the partial values of each vec4 of out in split order, one invocation each. b is
// read transposed, [K, n4] vec4s, so that the 4 values of a vec4 of out are one vec4 of b.

// [n_rows, lda / 4]
@group(0) @binding(0)
var<storage, read> a: array<vec4<f32>>;
// b transposed, [K, n4]
@group(0) @binding(1)
var<storage, read> b_t: array<vec4<f32>>;
// [n_splits, n_rows, n4]
@group(0) @binding(2)
var<storage, read_write> partial: array<vec4<f32>>;
// [n_rows, n4]
@group(0) @binding(3)
var<storage, read_write> out: array<vec4<f32>>;
// x: n_rows, the rows of the call; a uniform since it changes with the calls
@group(0) @binding(4)
var<uniform> sizes: vec4<u32>;

// the columns summed and the row stride of a in floats, multiples of 4
override K: u32;
override lda: u32;
override n4: u32;
// a multiple of 4
override k_per_split: u32;
override n_splits: u32;

const wg_size: u32 = 256u;

// invocations indexed as dispatch_grid's 2D grids
@compute @workgroup_size(wg_size)
fn spline_partials(@builtin(global_invocation_id) gid: vec3u, @builtin(num_workgroups) nwg: vec3u) {
    let index = gid.y * nwg.x * wg_size + gid.x;
    let n_values = sizes.x * n4;
    let split = index / n_values;
    if (split >= n_splits) {
        return;
    }
    let row = (index % n_values) / n4;
    let g = index % n4;
    let k0 = split * k_per_split;
    let k1 = min(K, k0 + k_per_split);
    var p = vec4<f32>(0.0);
    for (var k = k0; k < k1; k += 4u) {
        let x = a[(row * lda + k) / 4u];
        p = fma(vec4<f32>(x.x), b_t[k * n4 + g], p);
        p = fma(vec4<f32>(x.y), b_t[(k + 1u) * n4 + g], p);
        p = fma(vec4<f32>(x.z), b_t[(k + 2u) * n4 + g], p);
        p = fma(vec4<f32>(x.w), b_t[(k + 3u) * n4 + g], p);
    }
    partial[index] = p;
}

@compute @workgroup_size(wg_size)
fn spline_sum(@builtin(global_invocation_id) gid: vec3u, @builtin(num_workgroups) nwg: vec3u) {
    let index = gid.y * nwg.x * wg_size + gid.x;
    let n_values = sizes.x * n4;
    if (index >= n_values) {
        return;
    }
    var total = partial[index];
    for (var s = 1u; s < n_splits; s++) {
        total = total + partial[s * n_values + index];
    }
    out[index] = total;
}
