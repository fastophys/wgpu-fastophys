// Q of the reduced QR of the sketch of each block of a batch, Z_b [n_pixels, n_columns] (block_products.wgsl's
// block_sketch out), by classical Gram-Schmidt run twice per column: column j of Q is z_j minus its projections on the
// columns of Q before it, then once more minus the projections of what is left, normalized, so that Q is orthonormal to
// float32 precision; 0 for a column that is 0 after the projections. masknmf's QR (Householder) gives the same Q up to
// the signs of its columns.
//
// One workgroup per block, each invocation holds the rows lid + wg_size i of the block in registers. The products of
// a column with the columns before it are summed over the workgroup at once, a vector per invocation.

// [n_blocks, n_pixels, 4 n_columns4]
@group(0) @binding(0)
var<storage, read> z: array<f32>;
// Q, the same layout, the columns from n_columns on 0
@group(0) @binding(1)
var<storage, read_write> q: array<f32>;

override n_pixels: u32;
override n_columns: u32;
// vec4s per row of z and q
override n_columns4: u32;

const wg_size: u32 = 256u;
// rows per invocation, n_pixels <= wg_size max_rows
const max_rows: u32 = 4u;
const max_columns: u32 = 32u;

var<private> rows: array<array<f32, max_columns>, max_rows>;
var<workgroup> partials: array<array<f32, max_columns>, wg_size>;

// partials[0][:n] = the sums of partials[:][:n] over the invocations
fn sum_partials(lid: u32, n: u32) {
    workgroupBarrier();
    for (var stride = wg_size / 2u; stride > 0u; stride /= 2u) {
        if (lid < stride) {
            for (var c = 0u; c < n; c++) {
                partials[lid][c] += partials[lid + stride][c];
            }
        }
        workgroupBarrier();
    }
}

// workgroups x and y index the blocks as dispatch_grid's 2D grids
@compute @workgroup_size(wg_size)
fn block_qr(
    @builtin(workgroup_id) wid: vec3u,
    @builtin(num_workgroups) nwg: vec3u,
    @builtin(local_invocation_index) lid: u32,
) {
    let block = wid.y * nwg.x + wid.x;
    let stride = 4u * n_columns4;
    let first = block * n_pixels * stride;
    for (var i = 0u; i < max_rows; i++) {
        let p = lid + wg_size * i;
        for (var c = 0u; c < n_columns; c++) {
            rows[i][c] = select(0.0, z[first + min(p, n_pixels - 1u) * stride + c], p < n_pixels);
        }
    }

    for (var j = 0u; j < n_columns; j++) {
        for (var iteration = 0u; iteration < 2u; iteration++) {
            // the products of z_j with the columns c < j of Q, then z_j minus its projections on them
            for (var c = 0u; c < j; c++) {
                var s = 0.0;
                for (var i = 0u; i < max_rows; i++) {
                    s += rows[i][c] * rows[i][j];
                }
                partials[lid][c] = s;
            }
            sum_partials(lid, j);
            for (var i = 0u; i < max_rows; i++) {
                var s = 0.0;
                for (var c = 0u; c < j; c++) {
                    s += partials[0][c] * rows[i][c];
                }
                rows[i][j] -= s;
            }
            // the sums are read before the next ones are written
            workgroupBarrier();
        }
        var s = 0.0;
        for (var i = 0u; i < max_rows; i++) {
            s += rows[i][j] * rows[i][j];
        }
        partials[lid][0] = s;
        sum_partials(lid, 1u);
        let norm = sqrt(partials[0][0]);
        workgroupBarrier();
        let scale = select(0.0, 1.0 / norm, norm > 0.0);
        for (var i = 0u; i < max_rows; i++) {
            rows[i][j] *= scale;
        }
    }

    for (var i = 0u; i < max_rows; i++) {
        let p = lid + wg_size * i;
        if (p < n_pixels) {
            for (var c = 0u; c < stride; c++) {
                q[first + p * stride + c] = select(0.0, rows[i][min(c, max_columns - 1u)], c < n_columns);
            }
        }
    }
}
