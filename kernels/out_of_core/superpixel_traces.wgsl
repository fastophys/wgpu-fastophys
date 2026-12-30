// masknmf's superpixel traces of a first initialization (spatial_temporal_ini_uv) for a chunk of frames of an
// out-of-core compression, see OutOfCoreDemixer in _demixer.py. Each peak k of the local correlation image is a signal
// of value 1 at its pixel p_k with a trace of 0, updated by one temporal HALS update: the signals are at distinct
// pixels, so they do not overlap, and the update of each is c[k, t] = max(U[p_k] V[:, t] - b[k], 0), b[k] the
// baseline U mean(V) at p_k (superpixel_traces). Then the sums of the chunk for the spatial HALS update: for each
// nonzero U[p_k, j] of the row of a peak, sum over the frames t of c[k, t] V[j, t] (superpixel_products).
//
// The rows of U of the peaks in CSR: peak_ptr [n_peaks + 1], peak_columns and peak_values. V [rank, n4] and c
// [n_peaks, n4] in vec4s of frames.

@group(0) @binding(0)
var<storage, read> peak_ptr: array<u32>;
@group(0) @binding(1)
var<storage, read> peak_columns: array<u32>;
@group(0) @binding(2)
var<storage, read> peak_values: array<f32>;
// [n_peaks], b at the pixels of the peaks
@group(0) @binding(3)
var<storage, read> baseline: array<f32>;
// [rank, n4], 0 beyond the frames of the chunk
@group(0) @binding(4)
var<storage, read> v: array<vec4<f32>>;
// [n_peaks, n4], written by superpixel_traces, 0 beyond the frames of the chunk
@group(0) @binding(5)
var<storage, read_write> c: array<vec4<f32>>;
// [n_peaks, n4], c for superpixel_products
@group(0) @binding(6)
var<storage, read> c_in: array<vec4<f32>>;
// [nnz], the peak of each nonzero of the rows of U
@group(0) @binding(7)
var<storage, read> entry_peaks: array<u32>;
// [nnz], sum over the frames of c[k, t] V[j, t] for each nonzero U[p_k, j]
@group(0) @binding(8)
var<storage, read_write> products: array<f32>;
// x: the frames of the chunk
@group(0) @binding(9)
var<uniform> chunk: vec4<u32>;

override n4: u32;
override n_peaks: u32;
override nnz: u32;

const wg_size: u32 = 64u;

// one invocation per peak and vec4 of frames, as dispatch_grid's 2D grids
@compute @workgroup_size(wg_size)
fn superpixel_traces(@builtin(global_invocation_id) gid: vec3<u32>, @builtin(num_workgroups) nwg: vec3<u32>) {
    let i = gid.y * nwg.x * wg_size + gid.x;
    if (i >= n_peaks * n4) {
        return;
    }
    let k = i / n4;
    let q = i % n4;
    var y = vec4<f32>();
    for (var e = peak_ptr[k]; e < peak_ptr[k + 1u]; e++) {
        y += peak_values[e] * v[peak_columns[e] * n4 + q];
    }
    let frames = 4u * q + vec4<u32>(0u, 1u, 2u, 3u);
    c[i] = select(vec4<f32>(), max(y - baseline[k], vec4<f32>()), frames < vec4<u32>(chunk.x));
}

// one invocation per nonzero of the rows of U of the peaks, as dispatch_grid's 2D grids
@compute @workgroup_size(wg_size)
fn superpixel_products(@builtin(global_invocation_id) gid: vec3<u32>, @builtin(num_workgroups) nwg: vec3<u32>) {
    let e = gid.y * nwg.x * wg_size + gid.x;
    if (e >= nnz) {
        return;
    }
    let trace = entry_peaks[e] * n4;
    let row = peak_columns[e] * n4;
    var sum = 0.0;
    for (var q = 0u; q < n4; q++) {
        sum += dot(c_in[trace + q], v[row + q]);
    }
    products[e] = sum;
}
