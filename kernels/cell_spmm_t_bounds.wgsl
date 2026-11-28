// partial[c, j] = sum over the pixels p of the cell of U[p, col(c)] * scale[p] * x[j, p], for each tile column c
//
// The transpose of the spatial matrix U (stored as one dense tile per cell, see compress/_buffers.py) times pixel data
// x, [n_j, n_pixels] (a column per row), the pixels scaled by scale. The tile columns of a column of U lie in several
// cells, their partial sums are added by col_reduce.
//
// A batched GEMM over the cells: one workgroup per cell and block of 64 columns j, in passes over 80 tile columns of
// the cell. Invocation (lid % 16, lid / 16) computes the tile columns lid / 16 + 16 m (m < tm) for the columns j
// lid % 16 + 16 n (n < tn). The pixels of the cell are staged in chunks of 16 through workgroup memory, read by
// consecutive invocations: x for the block's columns j, each padded by one vec4 so that the vec4s of 16 consecutive
// columns j lie in different banks, and the tile columns times scale. Each sum adds the dot products of 4 pixels of
// the tile column times scale and of x, in the order of the pixels.
//
// The browser version's copy of cell_spmm_t.wgsl for its cells of 16 x 16 pixels, whose last row and column extend
// past the field of view (computeCellTiles in js/src/compress/compression.js): the sums are those of cell_spmm_t.wgsl.
// x and scale are read one value at a time into the vec4s of 4 pixels, 0 outside the field of view. Workgroups y and z
// index the columns and the rows of cells.

@group(0) @binding(0)
var<storage, read> cell_col_ptr: array<u32>;
@group(0) @binding(1)
var<storage, read> tiles: array<vec4<f32>>;
// [n_j, n_pixels]
@group(0) @binding(2)
var<storage, read> x: array<f32>;
// [height * width]
@group(0) @binding(3)
var<storage, read> scale: array<f32>;
// [n_tile_cols, n_j]
@group(0) @binding(4)
var<storage, read_write> partial: array<f32>;

override cell_size: u32;
// number of cells along the fov width
override n_cells_x: u32;
// the field of view, and the length of a row of x, at least height * width
override height: u32;
override width: u32;
override n_pixels: u32;
// rows of x and columns of partial, a multiple of 8
override n_j: u32;

const wg_size: u32 = 256u;
// tile columns and columns j of an invocation, of 16 x 16 invocations
const tm: u32 = 5u;
const tn: u32 = 4u;
const block_cols: u32 = 16u * tm;
const block_j: u32 = 16u * tn;
// vec4s of pixels of a staged chunk, and the stride of a staged column j
const kc4: u32 = 4u;
const x_stride4: u32 = kc4 + 1u;

var<workgroup> staged_x: array<vec4<f32>, block_j * x_stride4>;
var<workgroup> staged_tiles: array<vec4<f32>, block_cols * kc4>;

// the values of the row of x from base at the pixels row, col:col + 4, 0 outside the field of view
fn load4_x(base: u32, row: u32, col: u32) -> vec4<f32> {
    var value = vec4<f32>(0.0);
    if (row < height) {
        for (var i = 0u; i < 4u && col + i < width; i++) {
            value[i] = x[base + row * width + col + i];
        }
    }
    return value;
}

// the values of scale at the pixels row, col:col + 4, 0 outside the field of view
fn load4_scale(row: u32, col: u32) -> vec4<f32> {
    var value = vec4<f32>(0.0);
    if (row < height) {
        for (var i = 0u; i < 4u && col + i < width; i++) {
            value[i] = scale[row * width + col + i];
        }
    }
    return value;
}

@compute @workgroup_size(wg_size)
fn cell_spmm_t_bounds(@builtin(workgroup_id) wid: vec3u, @builtin(local_invocation_index) lid: u32) {
    let n_cell_pixels4 = cell_size * cell_size / 4u;
    let cell = wid.z * n_cells_x + wid.y;
    let col_start = cell_col_ptr[cell];
    let n_cols = cell_col_ptr[cell + 1u] - col_start;
    // the cell's first pixel, rows of the cell are cell_size / 4 vec4s
    let cell_row = wid.z * cell_size;
    let cell_col = wid.y * cell_size;
    let row4 = cell_size / 4u;
    let j0 = block_j * wid.x;
    let jg = lid % 16u;
    let cg = lid / 16u;

    for (var cp = 0u; cp < n_cols; cp += block_cols) {
        // with an initializer: declared without one, the sums were not zeroed again in the next pass
        var sums = array<f32, tm * tn>();
        for (var k0 = 0u; k0 < n_cell_pixels4; k0 += kc4) {
            for (var i = lid; i < block_j * kc4; i += wg_size) {
                let jj = i / kc4;
                let q = k0 + i % kc4;
                var value = vec4<f32>(0.0);
                if (j0 + jj < n_j) {
                    value = load4_x((j0 + jj) * n_pixels, cell_row + q / row4, cell_col + 4u * (q % row4));
                }
                staged_x[jj * x_stride4 + i % kc4] = value;
            }
            for (var i = lid; i < block_cols * kc4; i += wg_size) {
                let col = i / kc4;
                let q = k0 + i % kc4;
                var value = vec4<f32>(0.0);
                if (cp + col < n_cols) {
                    let scale4 = load4_scale(cell_row + q / row4, cell_col + 4u * (q % row4));
                    value = tiles[(col_start + cp + col) * n_cell_pixels4 + q] * scale4;
                }
                staged_tiles[i] = value;
            }
            workgroupBarrier();
            for (var k = 0u; k < kc4; k++) {
                var t: array<vec4<f32>, tm>;
                for (var m = 0u; m < tm; m++) {
                    t[m] = staged_tiles[(cg + 16u * m) * kc4 + k];
                }
                for (var n = 0u; n < tn; n++) {
                    let xv = staged_x[(jg + 16u * n) * x_stride4 + k];
                    for (var m = 0u; m < tm; m++) {
                        sums[m * tn + n] += dot(t[m], xv);
                    }
                }
            }
            workgroupBarrier();
        }
        for (var m = 0u; m < tm; m++) {
            let col = cp + cg + 16u * m;
            for (var n = 0u; n < tn; n++) {
                let j = j0 + jg + 16u * n;
                if (col < n_cols && j < n_j) {
                    partial[(col_start + col) * n_j + j] = sums[m * tn + n];
                }
            }
        }
    }
}
