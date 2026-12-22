// The last steps of masknmf's decompositions of the blocks of the out-of-core compression from their Gram matrices (see
// GramDecomposition in _gram_decomposition.py), around gram_pca.wgsl and gram_svd.wgsl. With Q the Q of the last power
// iteration, B = Q^T X and the temporal basis tb = A B + offsets 1^T of gram_pca.wgsl (values_tb: the n_rows_out rows
// of A [n_rows_out, n_rows_in] and the offsets in the column n_rows_in):
//
//     spatial_basis:  S = Z tb^T = inverse_std (r A^T), r = C (scale Q) of gram_product.wgsl, the unweighted spatial
//                     basis of gram_svd.wgsl: Z = inverse_std (Y - mean 1^T) and C the Gram matrix of the values less
//                     their means over the frames, so that Z X^T Q = inverse_std (r + d (scaled_d^T Q)^T / n_frames)
//                     and the terms of d cancel those of the offsets
//     temporal_rows:  the temporal components V = values_svd tb = E Z - c 1^T of gram_svd.wgsl's coefficients
//                     values_svd: E = (values_svd A Q^T) weights [n_rows_out, n_rows] and c = -values_svd offsets
//
// One workgroup per 256 rows (pixels) and block, workgroup_id (chunk, block), an invocation per row.

// [n_blocks, n_rows, n_columns4] vec4s: r for spatial_basis, Q for temporal_rows
@group(0) @binding(0)
var<storage, read> x: array<vec4<f32>>;
// [n_blocks, n_rows_out, n_rows_in + 1]
@group(0) @binding(1)
var<storage, read> values_tb: array<f32>;
// [n_blocks, n_rows]: inverse_std for spatial_basis, the weights for temporal_rows
@group(0) @binding(2)
var<storage, read> row_scale: array<f32>;
// spatial_basis: S [n_blocks, n_rows, n_rows_out]
@group(0) @binding(3)
var<storage, read_write> s: array<f32>;
// temporal_rows: values_svd [n_blocks, n_rows_out, n_rows_out]
@group(0) @binding(4)
var<storage, read> values_svd: array<f32>;
// temporal_rows: E [n_blocks, n_rows_out, n_rows] and c [n_blocks, n_rows_out]
@group(0) @binding(5)
var<storage, read_write> e: array<f32>;
@group(0) @binding(6)
var<storage, read_write> c: array<f32>;

// the rows of a block, a multiple of 64
override n_rows: u32;
// the rows of B of a block, 4 n_columns4
override n_rows_in: u32;
override n_columns4: u32;
// the rows of tb of a block, at most 24
override n_rows_out: u32;

const wg_size: u32 = 256u;
const max_columns4: u32 = 8u;
const max_rows_out: u32 = 24u;

// A, then values_svd A, 0 from column n_sketch on
var<workgroup> coefficients: array<array<vec4<f32>, max_columns4>, max_rows_out>;

// the sum over the columns k of row p of the block of x from row first times coefficients[j][k], in vec4s: the columns
// of x from n_sketch on are 0, and so are those of coefficients
fn row_product(first: u32, p: u32, j: u32) -> f32 {
    var sum = vec4<f32>();
    for (var k4 = 0u; k4 < n_columns4; k4++) {
        sum = fma(x[(first + p) * n_columns4 + k4], coefficients[j][k4], sum);
    }
    return (sum.x + sum.y) + (sum.z + sum.w);
}

@compute @workgroup_size(wg_size)
fn spatial_basis(
    @builtin(workgroup_id) wid: vec3u,
    @builtin(local_invocation_index) lid: u32,
) {
    let block = wid.y;
    let p = wid.x * wg_size + lid;
    let row_values = n_rows_in + 1u;
    for (var k = lid; k < n_rows_out * n_columns4; k += wg_size) {
        let j = k / n_columns4;
        let first_value = (block * n_rows_out + j) * row_values + 4u * (k % n_columns4);
        coefficients[j][k % n_columns4] = vec4<f32>(
            values_tb[first_value],
            values_tb[first_value + 1u],
            values_tb[first_value + 2u],
            values_tb[first_value + 3u],
        );
    }
    workgroupBarrier();
    if (p >= n_rows) {
        return;
    }
    let first = block * n_rows;
    let inverse_std = row_scale[first + p];
    for (var j = 0u; j < n_rows_out; j++) {
        s[(first + p) * n_rows_out + j] = inverse_std * row_product(first, p, j);
    }
}

@compute @workgroup_size(wg_size)
fn temporal_rows(
    @builtin(workgroup_id) wid: vec3u,
    @builtin(local_invocation_index) lid: u32,
) {
    let block = wid.y;
    let p = wid.x * wg_size + lid;
    let row_values = n_rows_in + 1u;
    let svd_first = block * n_rows_out * n_rows_out;
    // values_svd A, and the offsets c = -values_svd offsets by the first workgroup of the block
    for (var k = lid; k < n_rows_out * n_columns4; k += wg_size) {
        let j = k / n_columns4;
        let l = 4u * (k % n_columns4);
        var sum = vec4<f32>();
        for (var m = 0u; m < n_rows_out; m++) {
            let first_value = (block * n_rows_out + m) * row_values + l;
            let a = vec4<f32>(
                values_tb[first_value],
                values_tb[first_value + 1u],
                values_tb[first_value + 2u],
                values_tb[first_value + 3u],
            );
            sum = fma(vec4<f32>(values_svd[svd_first + j * n_rows_out + m]), a, sum);
        }
        coefficients[j][k % n_columns4] = sum;
    }
    if (wid.x == 0u && lid < n_rows_out) {
        var sum = 0.0;
        for (var m = 0u; m < n_rows_out; m++) {
            sum = fma(values_svd[svd_first + lid * n_rows_out + m],
                values_tb[(block * n_rows_out + m) * row_values + n_rows_in], sum);
        }
        c[block * n_rows_out + lid] = -sum;
    }
    workgroupBarrier();
    if (p >= n_rows) {
        return;
    }
    let first = block * n_rows;
    let weight = row_scale[first + p];
    for (var j = 0u; j < n_rows_out; j++) {
        e[(block * n_rows_out + j) * n_rows + p] = weight * row_product(first, p, j);
    }
}
