// Q of the reduced QR decompositions of matrices of at most 1024 rows and 32 columns, one matrix per workgroup, by
// Householder reflections as LAPACK's sgeqr2 (with slarfg) and sorg2r, the QR of masknmf's torch.linalg.qr:
//
// - Step j reflects column j onto beta_j e_j with H_j = I - tau_j v_j v_j^T, v_j 0 above row j and 1 at row j. With
//   alpha the value of the column at row j and sigma the sum of its squares below row j, beta_j = -sign(alpha)
//   sqrt(alpha^2 + sigma), tau_j = (beta_j - alpha) / beta_j and v_j below row j the column divided by alpha - beta_j.
//   A column whose values below row j are 0 is not reflected: tau_j = 0.
// - Q = H_0 H_1 ... H_(n_columns - 1) times the first n_columns columns of the identity, from the last reflection to
//   the first.
//
// Each invocation holds the rows lid + wg_size i of the matrix in registers, 4 columns per vec4. The products of a
// column with all columns are summed over the workgroup at once (sum_products).
//
//     block_qr:      the Q of the sketch of each block of a batch, Z_b [n_pixels, n_columns] (block_products.wgsl's
//                    block_sketch out). With weighted, the Q of W_b Z_b, W_b the diagonal matrix of the weights of the
//                    block's pixels, written as W_b Q: masknmf's sketch of the weighted block W_b Y_b, whose products
//                    with Y_b then give those of W_b Y_b (see _decompose_blocks in _compressor.py)
//     tsqr_leaves, tsqr_nodes, tsqr_apply_nodes, tsqr_apply_leaves:
//                    the Q of B_b^T [n_frames, n_columns] of each block (block_products.wgsl's block_projection out),
//                    by a tree of QR decompositions (TSQR): the frames in n_leaves leaves of at most 1024 frames, leaf
//                    i the frames from floor(i n_frames / n_leaves) on. tsqr_leaves replaces each leaf by its Q and
//                    stores its R. tsqr_nodes, once per level of the tree up to its root, stacks the R of the fan_in
//                    children of each parent, replaces them by the Q of the stack, a block of n_columns rows per child,
//                    and stores the R of the stack as the parent's. tsqr_apply_nodes then multiplies the block of each
//                    child by the block of its parent, from the level below the root down, and tsqr_apply_leaves each
//                    leaf by its block: B_b^T = diag(Q of the leaves) (Q of the nodes) R of the root.

// block_qr: [n_blocks, n_pixels, n_columns4] vec4s
@group(0) @binding(0)
var<storage, read> z: array<vec4<f32>>;
// block_qr: the Q of z, the same layout, the columns from n_columns on 0
@group(0) @binding(1)
var<storage, read_write> q: array<vec4<f32>>;
// the TSQR: B_b^T of each block, its column c the row 4 n_columns4 b + c, [.., n_frames_padded]; replaced by its Q
@group(0) @binding(2)
var<storage, read_write> bt: array<f32>;
// the TSQR: the levels of the tree one after the other, level i [n_blocks, entries of level i, n_columns,
// n_columns4] vec4s, the R of each leaf or node, then the block of its parent's Q
@group(0) @binding(3)
var<storage, read_write> r: array<vec4<f32>>;
// block_qr with weighted: the weight of each pixel of each block, [n_blocks, n_pixels]
@group(0) @binding(4)
var<storage, read> weights: array<f32>;

override n_columns: u32;
// vec4s of the columns, at most 8
override n_columns4: u32;
// block_qr: the rows of a block, and whether they are weighted
override n_pixels: u32 = 1u;
override weighted: bool = false;
// tsqr_leaves, tsqr_apply_leaves
override n_frames: u32 = 1u;
override n_frames_padded: u32 = 4u;
override n_leaves: u32 = 1u;
// tsqr_nodes, tsqr_apply_nodes: the entries of the level of the children and of the level of the parents per block,
// the vec4 of the first value of each level in r, and the children per parent
override n_children: u32 = 1u;
override n_parents: u32 = 1u;
override children_offset: u32 = 0u;
override parents_offset: u32 = 0u;
override fan_in: u32 = 1u;
// the TSQR: the blocks, for the workgroups of the 2D grids beyond the blocks
override n_blocks: u32 = 1u;

const wg_size: u32 = 256u;
const half_wg_size: u32 = 128u;
const max_columns: u32 = 32u;
// the invocations that sum a value in sum_products, wg_size / max_columns
const n_groups: u32 = 8u;

// 32 values of a row, 4 per vec4, those from n_columns4 on not used
struct Row {
    c0: vec4<f32>,
    c1: vec4<f32>,
    c2: vec4<f32>,
    c3: vec4<f32>,
    c4: vec4<f32>,
    c5: vec4<f32>,
    c6: vec4<f32>,
    c7: vec4<f32>,
}

// the rows lid, lid + wg_size, lid + 2 wg_size and lid + 3 wg_size of the matrix, 0 beyond it. Only constant indices
// into them, so that they stay in registers.
var<private> r0: Row;
var<private> r1: Row;
var<private> r2: Row;
var<private> r3: Row;

// the products of the invocations of each half of the workgroup, one vec4 more per invocation so that the invocations
// that sum a value over invocations read from different banks
var<workgroup> partials: array<array<vec4<f32>, 9>, half_wg_size>;
// the sums of a value over the invocations g + n_groups i of a half
var<workgroup> group_sums: array<array<f32, max_columns>, n_groups>;
// the sums of sum_products and the row j of step j of the factorization, of the even and the odd reductions: a step
// reads them after its last barrier, the next but one writes them again. The sums are scalars, one per invocation that
// writes them: a write to a component of a vector may write all of the vector (WGSL 8.5.1.3), and Apple GPUs do so for
// a dynamic component index, so that invocations that wrote the components of a vec4 of sums lost writes
var<workgroup> sums: array<array<f32, max_columns>, 2>;
var<workgroup> pivot_row: array<array<vec4<f32>, 8>, 2>;
var<workgroup> taus: array<f32, max_columns>;

// a x + y
fn row_fma(a: f32, x: Row, y: Row) -> Row {
    let a4 = vec4<f32>(a);
    var out = y;
    out.c0 = fma(a4, x.c0, y.c0);
    if (n_columns4 > 1u) {
        out.c1 = fma(a4, x.c1, y.c1);
    }
    if (n_columns4 > 2u) {
        out.c2 = fma(a4, x.c2, y.c2);
    }
    if (n_columns4 > 3u) {
        out.c3 = fma(a4, x.c3, y.c3);
    }
    if (n_columns4 > 4u) {
        out.c4 = fma(a4, x.c4, y.c4);
    }
    if (n_columns4 > 5u) {
        out.c5 = fma(a4, x.c5, y.c5);
    }
    if (n_columns4 > 6u) {
        out.c6 = fma(a4, x.c6, y.c6);
    }
    if (n_columns4 > 7u) {
        out.c7 = fma(a4, x.c7, y.c7);
    }
    return out;
}

// the values 4 m:4 m + 4 of x that are from column first on and before n_columns, 0 for the others
fn masked4(x: vec4<f32>, m: u32, first: u32) -> vec4<f32> {
    let c = vec4<u32>(4u * m) + vec4<u32>(0u, 1u, 2u, 3u);
    return select(vec4<f32>(), x, (c >= vec4<u32>(first)) & (c < vec4<u32>(n_columns)));
}

// x with the values before column first and from n_columns on 0
fn row_mask(x: Row, first: u32) -> Row {
    var out = x;
    out.c0 = masked4(x.c0, 0u, first);
    if (n_columns4 > 1u) {
        out.c1 = masked4(x.c1, 1u, first);
    }
    if (n_columns4 > 2u) {
        out.c2 = masked4(x.c2, 2u, first);
    }
    if (n_columns4 > 3u) {
        out.c3 = masked4(x.c3, 3u, first);
    }
    if (n_columns4 > 4u) {
        out.c4 = masked4(x.c4, 4u, first);
    }
    if (n_columns4 > 5u) {
        out.c5 = masked4(x.c5, 5u, first);
    }
    if (n_columns4 > 6u) {
        out.c6 = masked4(x.c6, 6u, first);
    }
    if (n_columns4 > 7u) {
        out.c7 = masked4(x.c7, 7u, first);
    }
    return out;
}

// the value of column j of x; j is the same for the whole workgroup
fn get_column(x: Row, j: u32) -> f32 {
    switch (j / 4u) {
        case 0u: {
            return x.c0[j % 4u];
        }
        case 1u: {
            return x.c1[j % 4u];
        }
        case 2u: {
            return x.c2[j % 4u];
        }
        case 3u: {
            return x.c3[j % 4u];
        }
        case 4u: {
            return x.c4[j % 4u];
        }
        case 5u: {
            return x.c5[j % 4u];
        }
        case 6u: {
            return x.c6[j % 4u];
        }
        default: {
            return x.c7[j % 4u];
        }
    }
}

// x with value in column j; j is the same for the whole workgroup
fn set_column(x: Row, j: u32, value: f32) -> Row {
    var out = x;
    switch (j / 4u) {
        case 0u: {
            out.c0[j % 4u] = value;
        }
        case 1u: {
            out.c1[j % 4u] = value;
        }
        case 2u: {
            out.c2[j % 4u] = value;
        }
        case 3u: {
            out.c3[j % 4u] = value;
        }
        case 4u: {
            out.c4[j % 4u] = value;
        }
        case 5u: {
            out.c5[j % 4u] = value;
        }
        case 6u: {
            out.c6[j % 4u] = value;
        }
        default: {
            out.c7[j % 4u] = value;
        }
    }
    return out;
}

// the column x of the rows of this invocation (x[i] the value of row i) times each of their columns
fn products(x: vec4<f32>) -> Row {
    return row_fma(x.w, r3, row_fma(x.z, r2, row_fma(x.y, r1, row_fma(x.x, r0, Row()))));
}

fn store_partials(i: u32, x: Row) {
    partials[i][0] = x.c0;
    if (n_columns4 > 1u) {
        partials[i][1] = x.c1;
    }
    if (n_columns4 > 2u) {
        partials[i][2] = x.c2;
    }
    if (n_columns4 > 3u) {
        partials[i][3] = x.c3;
    }
    if (n_columns4 > 4u) {
        partials[i][4] = x.c4;
    }
    if (n_columns4 > 5u) {
        partials[i][5] = x.c5;
    }
    if (n_columns4 > 6u) {
        partials[i][6] = x.c6;
    }
    if (n_columns4 > 7u) {
        partials[i][7] = x.c7;
    }
}

fn add_partials(i: u32, x: Row) {
    partials[i][0] += x.c0;
    if (n_columns4 > 1u) {
        partials[i][1] += x.c1;
    }
    if (n_columns4 > 2u) {
        partials[i][2] += x.c2;
    }
    if (n_columns4 > 3u) {
        partials[i][3] += x.c3;
    }
    if (n_columns4 > 4u) {
        partials[i][4] += x.c4;
    }
    if (n_columns4 > 5u) {
        partials[i][5] += x.c5;
    }
    if (n_columns4 > 6u) {
        partials[i][6] += x.c6;
    }
    if (n_columns4 > 7u) {
        partials[i][7] += x.c7;
    }
}

// the sum of value c of partials over the invocations g + n_groups i
fn sum_group(g: u32, c: u32) -> f32 {
    let m = c / 4u;
    let k = c % 4u;
    let s0 = (partials[g][m][k] + partials[g + 8u][m][k]) + (partials[g + 16u][m][k] + partials[g + 24u][m][k]);
    let s1 = (partials[g + 32u][m][k] + partials[g + 40u][m][k]) + (partials[g + 48u][m][k] + partials[g + 56u][m][k]);
    let s2 = (partials[g + 64u][m][k] + partials[g + 72u][m][k]) + (partials[g + 80u][m][k] + partials[g + 88u][m][k]);
    let s3 = (partials[g + 96u][m][k] + partials[g + 104u][m][k])
        + (partials[g + 112u][m][k] + partials[g + 120u][m][k]);
    return (s0 + s1) + (s2 + s3);
}

// sums[parity] = the sums over the workgroup of products(x)
fn sum_products(lid: u32, x: vec4<f32>, parity: u32) {
    if (lid >= half_wg_size) {
        store_partials(lid - half_wg_size, products(x));
    }
    workgroupBarrier();
    if (lid < half_wg_size) {
        add_partials(lid, products(x));
    }
    workgroupBarrier();
    let c = lid % max_columns;
    let g = lid / max_columns;
    if (c < n_columns) {
        group_sums[g][c] = sum_group(g, c);
    }
    workgroupBarrier();
    if (lid < n_columns) {
        let s = ((group_sums[0][lid] + group_sums[1][lid]) + (group_sums[2][lid] + group_sums[3][lid]))
            + ((group_sums[4][lid] + group_sums[5][lid]) + (group_sums[6][lid] + group_sums[7][lid]));
        sums[parity][lid] = s;
    }
    workgroupBarrier();
}

// the vec4 of sums c4:c4 + 4
fn load_sums4(parity: u32, c4: u32) -> vec4<f32> {
    let c = 4u * c4;
    return vec4<f32>(sums[parity][c], sums[parity][c + 1u], sums[parity][c + 2u], sums[parity][c + 3u]);
}

fn load_sums(parity: u32) -> Row {
    var x = Row();
    x.c0 = load_sums4(parity, 0u);
    if (n_columns4 > 1u) {
        x.c1 = load_sums4(parity, 1u);
    }
    if (n_columns4 > 2u) {
        x.c2 = load_sums4(parity, 2u);
    }
    if (n_columns4 > 3u) {
        x.c3 = load_sums4(parity, 3u);
    }
    if (n_columns4 > 4u) {
        x.c4 = load_sums4(parity, 4u);
    }
    if (n_columns4 > 5u) {
        x.c5 = load_sums4(parity, 5u);
    }
    if (n_columns4 > 6u) {
        x.c6 = load_sums4(parity, 6u);
    }
    if (n_columns4 > 7u) {
        x.c7 = load_sums4(parity, 7u);
    }
    return x;
}

fn store_pivot(parity: u32, x: Row) {
    pivot_row[parity][0] = x.c0;
    if (n_columns4 > 1u) {
        pivot_row[parity][1] = x.c1;
    }
    if (n_columns4 > 2u) {
        pivot_row[parity][2] = x.c2;
    }
    if (n_columns4 > 3u) {
        pivot_row[parity][3] = x.c3;
    }
    if (n_columns4 > 4u) {
        pivot_row[parity][4] = x.c4;
    }
    if (n_columns4 > 5u) {
        pivot_row[parity][5] = x.c5;
    }
    if (n_columns4 > 6u) {
        pivot_row[parity][6] = x.c6;
    }
    if (n_columns4 > 7u) {
        pivot_row[parity][7] = x.c7;
    }
}

fn load_pivot(parity: u32) -> Row {
    var x = Row();
    x.c0 = pivot_row[parity][0];
    if (n_columns4 > 1u) {
        x.c1 = pivot_row[parity][1];
    }
    if (n_columns4 > 2u) {
        x.c2 = pivot_row[parity][2];
    }
    if (n_columns4 > 3u) {
        x.c3 = pivot_row[parity][3];
    }
    if (n_columns4 > 4u) {
        x.c4 = pivot_row[parity][4];
    }
    if (n_columns4 > 5u) {
        x.c5 = pivot_row[parity][5];
    }
    if (n_columns4 > 6u) {
        x.c6 = pivot_row[parity][6];
    }
    if (n_columns4 > 7u) {
        x.c7 = pivot_row[parity][7];
    }
    return x;
}

// the factorization: R in the rows 0:n_columns from the diagonal on, v_j below it, tau_j in taus
fn factorize(lid: u32) {
    for (var j = 0u; j < n_columns; j++) {
        let parity = j % 2u;
        // column j of the rows of this invocation below row j: row j is row 0 of invocation j, rows 1 to 3 are below
        var x = vec4<f32>(get_column(r0, j), get_column(r1, j), get_column(r2, j), get_column(r3, j));
        if (lid <= j) {
            x.x = 0.0;
        }
        if (lid == j) {
            store_pivot(parity, r0);
        }
        sum_products(lid, x, parity);

        let pivot = load_pivot(parity);
        let s = load_sums(parity);
        let alpha = get_column(pivot, j);
        let sigma = get_column(s, j);
        var tau = 0.0;
        var beta = alpha;
        var scale = 0.0;
        if (sigma > 0.0) {
            let norm = sqrt(fma(alpha, alpha, sigma));
            beta = select(-norm, norm, alpha < 0.0);
            tau = (beta - alpha) / beta;
            scale = 1.0 / (alpha - beta);
        }
        // v_j of the rows of this invocation
        var v = scale * x;
        if (lid == j) {
            v.x = 1.0;
        }
        // H_j a_c = a_c - tau v_j (v_j^T a_c) for the columns c after j, v_j^T a_c = a_c[j] + scale (the products of
        // a_c below row j)
        let t = row_mask(row_fma(tau, row_fma(scale, s, pivot), Row()), j + 1u);
        r0 = row_fma(-v.x, t, r0);
        r1 = row_fma(-v.y, t, r1);
        r2 = row_fma(-v.z, t, r2);
        r3 = row_fma(-v.w, t, r3);
        if (lid > j) {
            r0 = set_column(r0, j, v.x);
        } else if (lid == j) {
            r0 = set_column(r0, j, beta);
        }
        r1 = set_column(r1, j, v.y);
        r2 = set_column(r2, j, v.z);
        r3 = set_column(r3, j, v.w);
        if (lid == 0u) {
            taus[j] = tau;
        }
    }
    // the taus of the last steps are read after it
    workgroupBarrier();
}

// Q from the factorization
fn form_q(lid: u32) {
    for (var k = 0u; k < n_columns; k++) {
        let j = n_columns - 1u - k;
        let tau = taus[j];
        // v_j of the rows of this invocation: 0 above row j, 1 at row j
        var v = vec4<f32>(get_column(r0, j), get_column(r1, j), get_column(r2, j), get_column(r3, j));
        if (lid < j) {
            v.x = 0.0;
        } else if (lid == j) {
            v.x = 1.0;
        }
        // H_j applied to the columns of Q after j
        if (k > 0u) {
            let parity = k % 2u;
            sum_products(lid, v, parity);
            let t = row_mask(row_fma(tau, load_sums(parity), Row()), j + 1u);
            r0 = row_fma(-v.x, t, r0);
            r1 = row_fma(-v.y, t, r1);
            r2 = row_fma(-v.z, t, r2);
            r3 = row_fma(-v.w, t, r3);
        }
        // column j of Q, H_j e_j
        r0 = set_column(r0, j, select(0.0, 1.0, lid == j) - tau * v.x);
        r1 = set_column(r1, j, -tau * v.y);
        r2 = set_column(r2, j, -tau * v.z);
        r3 = set_column(r3, j, -tau * v.w);
    }
}

// the row of r from vec4 i
fn load_r(i: u32) -> Row {
    var x = Row();
    x.c0 = r[i];
    if (n_columns4 > 1u) {
        x.c1 = r[i + 1u];
    }
    if (n_columns4 > 2u) {
        x.c2 = r[i + 2u];
    }
    if (n_columns4 > 3u) {
        x.c3 = r[i + 3u];
    }
    if (n_columns4 > 4u) {
        x.c4 = r[i + 4u];
    }
    if (n_columns4 > 5u) {
        x.c5 = r[i + 5u];
    }
    if (n_columns4 > 6u) {
        x.c6 = r[i + 6u];
    }
    if (n_columns4 > 7u) {
        x.c7 = r[i + 7u];
    }
    return x;
}

fn store_r(i: u32, x: Row) {
    r[i] = x.c0;
    if (n_columns4 > 1u) {
        r[i + 1u] = x.c1;
    }
    if (n_columns4 > 2u) {
        r[i + 2u] = x.c2;
    }
    if (n_columns4 > 3u) {
        r[i + 3u] = x.c3;
    }
    if (n_columns4 > 4u) {
        r[i + 4u] = x.c4;
    }
    if (n_columns4 > 5u) {
        r[i + 5u] = x.c5;
    }
    if (n_columns4 > 6u) {
        r[i + 6u] = x.c6;
    }
    if (n_columns4 > 7u) {
        r[i + 7u] = x.c7;
    }
}

// the R of the factorization into the n_columns rows of r from vec4 first
fn store_factor_r(lid: u32, first: u32) {
    if (lid < n_columns) {
        store_r(first + lid * n_columns4, row_mask(r0, lid));
    }
}

// y + a.x (row c of the block of r from vec4 first) + ... + a.w (row c + 3), the rows below n_columns
fn add_block_rows(y: Row, a: vec4<f32>, first: u32, c: u32) -> Row {
    var out = row_fma(a.x, load_r(first + c * n_columns4), y);
    if (c + 1u < n_columns) {
        out = row_fma(a.y, load_r(first + (c + 1u) * n_columns4), out);
    }
    if (c + 2u < n_columns) {
        out = row_fma(a.z, load_r(first + (c + 2u) * n_columns4), out);
    }
    if (c + 3u < n_columns) {
        out = row_fma(a.w, load_r(first + (c + 3u) * n_columns4), out);
    }
    return out;
}

// x times the block of n_columns rows of r from vec4 first
fn times_block(x: Row, first: u32) -> Row {
    var y = add_block_rows(Row(), x.c0, first, 0u);
    if (n_columns4 > 1u) {
        y = add_block_rows(y, x.c1, first, 4u);
    }
    if (n_columns4 > 2u) {
        y = add_block_rows(y, x.c2, first, 8u);
    }
    if (n_columns4 > 3u) {
        y = add_block_rows(y, x.c3, first, 12u);
    }
    if (n_columns4 > 4u) {
        y = add_block_rows(y, x.c4, first, 16u);
    }
    if (n_columns4 > 5u) {
        y = add_block_rows(y, x.c5, first, 20u);
    }
    if (n_columns4 > 6u) {
        y = add_block_rows(y, x.c6, first, 24u);
    }
    if (n_columns4 > 7u) {
        y = add_block_rows(y, x.c7, first, 28u);
    }
    return y;
}

// row p of the block of z from row first, with weighted times the weight of its pixel, 0 beyond n_pixels and from
// column n_columns on
fn load_z(first: u32, p: u32) -> Row {
    var x = Row();
    if (p < n_pixels) {
        let i = (first + p) * n_columns4;
        x.c0 = z[i];
        if (n_columns4 > 1u) {
            x.c1 = z[i + 1u];
        }
        if (n_columns4 > 2u) {
            x.c2 = z[i + 2u];
        }
        if (n_columns4 > 3u) {
            x.c3 = z[i + 3u];
        }
        if (n_columns4 > 4u) {
            x.c4 = z[i + 4u];
        }
        if (n_columns4 > 5u) {
            x.c5 = z[i + 5u];
        }
        if (n_columns4 > 6u) {
            x.c6 = z[i + 6u];
        }
        if (n_columns4 > 7u) {
            x.c7 = z[i + 7u];
        }
        if (weighted) {
            x = row_fma(weights[first + p], x, Row());
        }
    }
    return row_mask(x, 0u);
}

// row p of the block of q from row first, with weighted times the weight of its pixel
fn store_q(first: u32, p: u32, row: Row) {
    if (p < n_pixels) {
        var x = row;
        if (weighted) {
            x = row_fma(weights[first + p], row, Row());
        }
        let i = (first + p) * n_columns4;
        q[i] = x.c0;
        if (n_columns4 > 1u) {
            q[i + 1u] = x.c1;
        }
        if (n_columns4 > 2u) {
            q[i + 2u] = x.c2;
        }
        if (n_columns4 > 3u) {
            q[i + 3u] = x.c3;
        }
        if (n_columns4 > 4u) {
            q[i + 4u] = x.c4;
        }
        if (n_columns4 > 5u) {
            q[i + 5u] = x.c5;
        }
        if (n_columns4 > 6u) {
            q[i + 6u] = x.c6;
        }
        if (n_columns4 > 7u) {
            q[i + 7u] = x.c7;
        }
    }
}

// workgroups x and y index the blocks as dispatch_grid's 2D grids
@compute @workgroup_size(wg_size)
fn block_qr(
    @builtin(workgroup_id) wid: vec3u,
    @builtin(num_workgroups) nwg: vec3u,
    @builtin(local_invocation_index) lid: u32,
) {
    let first = (wid.y * nwg.x + wid.x) * n_pixels;
    r0 = load_z(first, lid);
    r1 = load_z(first, lid + wg_size);
    r2 = load_z(first, lid + 2u * wg_size);
    r3 = load_z(first, lid + 3u * wg_size);
    factorize(lid);
    form_q(lid);
    store_q(first, lid, r0);
    store_q(first, lid + wg_size, r1);
    store_q(first, lid + 2u * wg_size, r2);
    store_q(first, lid + 3u * wg_size, r3);
}

// the first frame of leaf i: floor(i n_frames / n_leaves) without overflow
fn leaf_first_frame(i: u32) -> u32 {
    return i * (n_frames / n_leaves) + i * (n_frames % n_leaves) / n_leaves;
}

// the values of the columns c:c + 4 of the row of bt at i, 0 if not valid and from n_columns on
fn load_bt4(i: u32, c: u32, valid: bool) -> vec4<f32> {
    let last = n_columns - 1u;
    return vec4<f32>(
        select(0.0, bt[i + min(c, last) * n_frames_padded], valid && c < n_columns),
        select(0.0, bt[i + min(c + 1u, last) * n_frames_padded], valid && c + 1u < n_columns),
        select(0.0, bt[i + min(c + 2u, last) * n_frames_padded], valid && c + 2u < n_columns),
        select(0.0, bt[i + min(c + 3u, last) * n_frames_padded], valid && c + 3u < n_columns),
    );
}

// row p of the leaf of bt from first, of n_rows rows, 0 beyond them
fn load_bt(first: u32, p: u32, n_rows: u32) -> Row {
    let valid = p < n_rows;
    let i = first + min(p, n_rows - 1u);
    var x = Row();
    x.c0 = load_bt4(i, 0u, valid);
    if (n_columns4 > 1u) {
        x.c1 = load_bt4(i, 4u, valid);
    }
    if (n_columns4 > 2u) {
        x.c2 = load_bt4(i, 8u, valid);
    }
    if (n_columns4 > 3u) {
        x.c3 = load_bt4(i, 12u, valid);
    }
    if (n_columns4 > 4u) {
        x.c4 = load_bt4(i, 16u, valid);
    }
    if (n_columns4 > 5u) {
        x.c5 = load_bt4(i, 20u, valid);
    }
    if (n_columns4 > 6u) {
        x.c6 = load_bt4(i, 24u, valid);
    }
    if (n_columns4 > 7u) {
        x.c7 = load_bt4(i, 28u, valid);
    }
    return x;
}

fn store_bt4(i: u32, c: u32, x: vec4<f32>) {
    bt[i + c * n_frames_padded] = x.x;
    if (c + 1u < n_columns) {
        bt[i + (c + 1u) * n_frames_padded] = x.y;
    }
    if (c + 2u < n_columns) {
        bt[i + (c + 2u) * n_frames_padded] = x.z;
    }
    if (c + 3u < n_columns) {
        bt[i + (c + 3u) * n_frames_padded] = x.w;
    }
}

// row p of the leaf of bt from first, if it is one of its n_rows rows
fn store_bt(first: u32, p: u32, n_rows: u32, x: Row) {
    if (p < n_rows) {
        let i = first + p;
        store_bt4(i, 0u, x.c0);
        if (n_columns4 > 1u) {
            store_bt4(i, 4u, x.c1);
        }
        if (n_columns4 > 2u) {
            store_bt4(i, 8u, x.c2);
        }
        if (n_columns4 > 3u) {
            store_bt4(i, 12u, x.c3);
        }
        if (n_columns4 > 4u) {
            store_bt4(i, 16u, x.c4);
        }
        if (n_columns4 > 5u) {
            store_bt4(i, 20u, x.c5);
        }
        if (n_columns4 > 6u) {
            store_bt4(i, 24u, x.c6);
        }
        if (n_columns4 > 7u) {
            store_bt4(i, 28u, x.c7);
        }
    }
}

// one workgroup per leaf of each block, workgroups x and y index them as dispatch_grid's 2D grids
@compute @workgroup_size(wg_size)
fn tsqr_leaves(
    @builtin(workgroup_id) wid: vec3u,
    @builtin(num_workgroups) nwg: vec3u,
    @builtin(local_invocation_index) lid: u32,
) {
    let index = wid.y * nwg.x + wid.x;
    if (index >= n_blocks * n_leaves) {
        return;
    }
    let block = index / n_leaves;
    let leaf = index % n_leaves;
    let first_frame = leaf_first_frame(leaf);
    let n_rows = leaf_first_frame(leaf + 1u) - first_frame;
    let first = 4u * n_columns4 * block * n_frames_padded + first_frame;
    r0 = load_bt(first, lid, n_rows);
    r1 = load_bt(first, lid + wg_size, n_rows);
    r2 = load_bt(first, lid + 2u * wg_size, n_rows);
    r3 = load_bt(first, lid + 3u * wg_size, n_rows);
    factorize(lid);
    store_factor_r(lid, index * n_columns * n_columns4);
    form_q(lid);
    store_bt(first, lid, n_rows, r0);
    store_bt(first, lid + wg_size, n_rows, r1);
    store_bt(first, lid + 2u * wg_size, n_rows, r2);
    store_bt(first, lid + 3u * wg_size, n_rows, r3);
}

// row p of the stack of n_rows rows of r from vec4 first, 0 beyond them
fn load_stack(first: u32, p: u32, n_rows: u32) -> Row {
    if (p < n_rows) {
        return load_r(first + p * n_columns4);
    }
    return Row();
}

fn store_stack(first: u32, p: u32, n_rows: u32, x: Row) {
    if (p < n_rows) {
        store_r(first + p * n_columns4, x);
    }
}

// one workgroup per parent of each block, workgroups x and y index them as dispatch_grid's 2D grids
@compute @workgroup_size(wg_size)
fn tsqr_nodes(
    @builtin(workgroup_id) wid: vec3u,
    @builtin(num_workgroups) nwg: vec3u,
    @builtin(local_invocation_index) lid: u32,
) {
    let index = wid.y * nwg.x + wid.x;
    if (index >= n_blocks * n_parents) {
        return;
    }
    let block = index / n_parents;
    let first_child = index % n_parents * fan_in;
    let n_rows = (min(first_child + fan_in, n_children) - first_child) * n_columns;
    let first = children_offset + (block * n_children + first_child) * n_columns * n_columns4;
    r0 = load_stack(first, lid, n_rows);
    r1 = load_stack(first, lid + wg_size, n_rows);
    r2 = load_stack(first, lid + 2u * wg_size, n_rows);
    r3 = load_stack(first, lid + 3u * wg_size, n_rows);
    factorize(lid);
    store_factor_r(lid, parents_offset + index * n_columns * n_columns4);
    form_q(lid);
    store_stack(first, lid, n_rows, r0);
    store_stack(first, lid + wg_size, n_rows, r1);
    store_stack(first, lid + 2u * wg_size, n_rows, r2);
    store_stack(first, lid + 3u * wg_size, n_rows, r3);
}

// one invocation per row of the block of each child of each block, x and y as dispatch_grid's 2D grids of workgroups
@compute @workgroup_size(wg_size)
fn tsqr_apply_nodes(
    @builtin(workgroup_id) wid: vec3u,
    @builtin(num_workgroups) nwg: vec3u,
    @builtin(local_invocation_index) lid: u32,
) {
    let row = (wid.y * nwg.x + wid.x) * wg_size + lid;
    let entry = row / n_columns;
    if (entry >= n_blocks * n_children) {
        return;
    }
    let block = entry / n_children;
    let parent = entry % n_children / fan_in;
    let i = children_offset + row * n_columns4;
    store_r(i, times_block(load_r(i), parents_offset + (block * n_parents + parent) * n_columns * n_columns4));
}

// one workgroup per leaf of each block, workgroups x and y index them as dispatch_grid's 2D grids
@compute @workgroup_size(wg_size)
fn tsqr_apply_leaves(
    @builtin(workgroup_id) wid: vec3u,
    @builtin(num_workgroups) nwg: vec3u,
    @builtin(local_invocation_index) lid: u32,
) {
    let index = wid.y * nwg.x + wid.x;
    if (index >= n_blocks * n_leaves) {
        return;
    }
    let block = index / n_leaves;
    let leaf = index % n_leaves;
    let first_frame = leaf_first_frame(leaf);
    let n_rows = leaf_first_frame(leaf + 1u) - first_frame;
    let first = 4u * n_columns4 * block * n_frames_padded + first_frame;
    let block_first = index * n_columns * n_columns4;
    for (var i = 0u; i < 4u; i++) {
        let p = lid + wg_size * i;
        store_bt(first, p, n_rows, times_block(load_bt(first, p, n_rows), block_first));
    }
}
