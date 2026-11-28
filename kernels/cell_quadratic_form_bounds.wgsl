// For each pixel p of cell c, with u_p the row of U for p (the cell's tile, see compute_cell_tiles in
// compress/_buffers.py), M_c the cell's matrix from cell_gram.wgsl and s a vector over the columns of U:
//
//     x_p = u_p^T M_c u_p    and    y_p = u_p^T s
//
// The epilogue gives the outputs:
//
//     0: masknmf's standard correlation image mean and normalizer, M_c the Gram matrix of the rows of V and s their
//        sums: out0 = sqrt(max(x_p - n_sum m_p^2 + noise_term, 0)), out1 = m_p = y_p / n_sum
//     1: masknmf's std of U V per pixel of the robust noise term (_sketch_robust_variance_term), with the same M_c
//        and s: out0 = sqrt(max(x_p / n_sum - (y_p / n_sum)^2, 0))
//     2: out0 = sqrt(x_p), the norm of the pixel's row of U V' for M_c the Gram matrix of the rows of V'
//
// out0 and out1 are images, pixels in row-major order. One workgroup per cell, each invocation computes 4 horizontally
// adjacent pixels (the tiles are vec4s of 4 pixels). The cell's entries of s and M_c, in panels of 4 panel4 columns,
// are staged through workgroup memory, which grows with the number of columns of the largest cell rather than its
// square. Each pass over the columns of the tile accumulates the products with a whole panel.
//
// The browser version's copy of cell_quadratic_form.wgsl for its cells of 16 x 16 pixels, whose last row and column
// extend past the field of view (computeCellTiles in js/src/compress/compression.js): the sums are those of
// cell_quadratic_form.wgsl, the pixels outside the field of view are skipped and the images are written one value at a
// time. Workgroups x and y index the columns and the rows of cells.

@group(0) @binding(0)
var<storage, read> cell_col_ptr: array<u32>;
@group(0) @binding(1)
var<storage, read> cell_cols: array<u32>;
@group(0) @binding(2)
var<storage, read> tiles: array<vec4<f32>>;
@group(0) @binding(3)
var<storage, read> gram_ptr: array<u32>;
@group(0) @binding(4)
var<storage, read> gram: array<vec4<f32>>;
// [rank]
@group(0) @binding(5)
var<storage, read> sums: array<f32>;
// [height * width]
@group(0) @binding(6)
var<storage, read_write> out0: array<f32>;
@group(0) @binding(7)
var<storage, read_write> out1: array<f32>;
// x: the noise term T s^2 of epilogue 0
@group(0) @binding(8)
var<uniform> noise_term: vec4<f32>;

override cell_size: u32;
// number of cells along the fov width
override n_cells_x: u32;
// the field of view
override height: u32;
override width: u32;
override max_cell_cols: u32;
override epilogue: u32;
// number of frames of the sums
override n_sum: f32;

// vec4 columns of M_c per panel
const panel4: u32 = 4u;

// a panel of M_c, entry k * panel4 + j holds row k at the vec4 column lb0 + j
var<workgroup> m_panel: array<vec4<f32>, max_cell_cols * panel4>;
var<workgroup> s_tile: array<f32, max_cell_cols>;

// z_i for the 4 columns of one vec4 column of M_c
struct Columns {
    c0: vec4<f32>,
    c1: vec4<f32>,
    c2: vec4<f32>,
    c3: vec4<f32>,
}

fn columns_fma(z: Columns, u: vec4<f32>, m: vec4<f32>) -> Columns {
    return Columns(
        fma(u, vec4<f32>(m.x), z.c0),
        fma(u, vec4<f32>(m.y), z.c1),
        fma(u, vec4<f32>(m.z), z.c2),
        fma(u, vec4<f32>(m.w), z.c3),
    );
}

// x + sum_i z_i u_(l + i) over the columns l + i < n_cols
fn add_columns(x: vec4<f32>, z: Columns, l: u32, n_cols: u32, t: u32, n_invocations: u32) -> vec4<f32> {
    var sum = x;
    if (l < n_cols) {
        sum = fma(z.c0, tiles[t + l * n_invocations], sum);
    }
    if (l + 1u < n_cols) {
        sum = fma(z.c1, tiles[t + (l + 1u) * n_invocations], sum);
    }
    if (l + 2u < n_cols) {
        sum = fma(z.c2, tiles[t + (l + 2u) * n_invocations], sum);
    }
    if (l + 3u < n_cols) {
        sum = fma(z.c3, tiles[t + (l + 3u) * n_invocations], sum);
    }
    return sum;
}

@compute @workgroup_size(cell_size * cell_size / 4u)
fn cell_quadratic_form_bounds(@builtin(workgroup_id) wid: vec3u, @builtin(local_invocation_index) lid: u32) {
    let n_invocations = cell_size * cell_size / 4u;
    let cell = wid.y * n_cells_x + wid.x;
    let col_start = cell_col_ptr[cell];
    let n_cols = cell_col_ptr[cell + 1u] - col_start;
    // rows of M_c are nb vec4s, as in cell_gram.wgsl
    let nb = (n_cols + 3u) / 4u;
    let base = gram_ptr[cell] / 4u;

    for (var k = lid; k < n_cols; k += n_invocations) {
        s_tile[k] = sums[cell_cols[col_start + k]];
    }
    workgroupBarrier();

    // tile column k of this invocation's 4 pixels is tiles[t + k * n_invocations]
    let t = col_start * n_invocations + lid;
    var y = vec4<f32>();
    for (var k = 0u; k < n_cols; k++) {
        y = fma(tiles[t + k * n_invocations], vec4<f32>(s_tile[k]), y);
    }
    var x = vec4<f32>();
    for (var lb0 = 0u; lb0 < nb; lb0 += panel4) {
        // the previous panel has been read
        workgroupBarrier();
        for (var i = lid; i < n_cols * panel4; i += n_invocations) {
            let lb = lb0 + i % panel4;
            m_panel[i] = select(vec4<f32>(), gram[base + (i / panel4) * nb + min(lb, nb - 1u)], lb < nb);
        }
        workgroupBarrier();

        // z_j.i = sum_k u_k M_c[k, 4 (lb0 + j) + i], the vec4 columns beyond nb are 0 and not added
        var z0 = Columns();
        var z1 = Columns();
        var z2 = Columns();
        var z3 = Columns();
        for (var k = 0u; k < n_cols; k++) {
            let u = tiles[t + k * n_invocations];
            let row = k * panel4;
            z0 = columns_fma(z0, u, m_panel[row]);
            z1 = columns_fma(z1, u, m_panel[row + 1u]);
            z2 = columns_fma(z2, u, m_panel[row + 2u]);
            z3 = columns_fma(z3, u, m_panel[row + 3u]);
        }
        x = add_columns(x, z0, 4u * lb0, n_cols, t, n_invocations);
        x = add_columns(x, z1, 4u * lb0 + 4u, n_cols, t, n_invocations);
        x = add_columns(x, z2, 4u * lb0 + 8u, n_cols, t, n_invocations);
        x = add_columns(x, z3, 4u * lb0 + 12u, n_cols, t, n_invocations);
    }

    // first of the 4 pixels of this invocation, and how many of them are in the field of view
    let row = wid.y * cell_size + (4u * lid) / cell_size;
    let col = wid.x * cell_size + (4u * lid) % cell_size;
    let p0 = row * width + col;
    let n_inside = select(min(4u, max(width, col) - col), 0u, row >= height);

    var value0 = vec4<f32>();
    var value1 = vec4<f32>();
    if (epilogue == 0u) {
        let mean = y / n_sum;
        let norm = x - n_sum * (mean * mean) + noise_term.x;
        value0 = sqrt(max(norm, vec4<f32>()));
        value1 = mean;
    } else if (epilogue == 1u) {
        let mean = y / n_sum;
        value0 = sqrt(max(x / n_sum - mean * mean, vec4<f32>()));
    } else {
        value0 = sqrt(x);
    }
    for (var i = 0u; i < n_inside; i++) {
        out0[p0 + i] = value0[i];
        if (epilogue == 0u) {
            out1[p0 + i] = value1[i];
        }
    }
}
