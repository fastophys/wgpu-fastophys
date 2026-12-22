// The QR decompositions of masknmf's randomized SVD of the blocks of the out-of-core compression, from their Gram
// matrices, and the small matrices of its last steps (see GramDecomposition in _gram_decomposition.py). The
// Householder QR of block_qr.wgsl (LAPACK's sgeqr2 and sorg2r, the QR of masknmf's torch.linalg.qr): one matrix of at
// most 1024 rows and 32 columns per workgroup, each invocation with the rows lid + wg_size i in registers, 4 columns
// per vec4.
//
// The weighted normalized values of block b are X = A (Y - mean 1^T), A the diagonal of the scales (the pixel weight
// over the noise std), with d = Y 1 - n_frames mean, the sum of the values less the mean, and C the Gram matrix of the
// values less their means over the frames (FirstRead.finalize_grams). Then X X^T = A (C + d d^T / n_frames) A, so that
// X X^T Q = scale (C (scale Q)) + scaled_d (scaled_d^T Q)^T / n_frames, scaled_d = A d, 0 for a movie, whose mean is
// that of its frames.
//
//     sketch_qr:    the Q of the start sketch X Omega of each block, x
//     product_qr:   the Q of X X^T Q_old, with x the product C (scale Q_old) of gram_product.wgsl and dots the
//                   products scaled_d^T Q_old
//     projections:  from the Q of the last power iteration and x = C (scale Q): B B^T = Q^T X X^T Q, B = Q^T X, and
//                   the sums of the rows of B over the frames, B 1 = Q^T scaled_d, the inputs of gram_pca.wgsl
//
// sketch_qr and product_qr write the products scaled_d^T Q of the new Q to dots.

// [n_blocks, n_rows, n_columns4] vec4s: the start sketch, or the product of gram_product.wgsl
@group(0) @binding(0)
var<storage, read> x: array<vec4<f32>>;
// [n_blocks, n_rows, n_columns4] vec4s, the Q of each block, the columns from n_columns on 0
@group(0) @binding(1)
var<storage, read_write> q: array<vec4<f32>>;
// [n_blocks, n_rows] each
@group(0) @binding(2)
var<storage, read> scale: array<f32>;
@group(0) @binding(3)
var<storage, read> scaled_d: array<f32>;
// [n_blocks, max_columns], scaled_d^T Q
@group(0) @binding(4)
var<storage, read_write> dots: array<f32>;
// projections: [n_blocks, n_columns4 4, n_columns4 4] and [n_blocks, n_columns4 4]
@group(0) @binding(5)
var<storage, read_write> gram_b: array<f32>;
@group(0) @binding(6)
var<storage, read_write> sums_b: array<f32>;

// the rows of a block, at most 1024
override n_rows: u32;
override n_columns: u32;
// vec4s of the columns, at most 8
override n_columns4: u32;
override n_frames: u32;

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
// projections: B B^T, column j by step j
var<workgroup> products_b: array<array<f32, max_columns>, max_columns>;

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

// row p of the block of buffer x (from_q false) or q (from_q true) from row first, 0 beyond n_rows and from column
// n_columns on
fn load_row(first: u32, p: u32, from_q: bool) -> Row {
    var out = Row();
    if (p < n_rows) {
        let i = (first + p) * n_columns4;
        if (from_q) {
            out.c0 = q[i];
            if (n_columns4 > 1u) {
                out.c1 = q[i + 1u];
            }
            if (n_columns4 > 2u) {
                out.c2 = q[i + 2u];
            }
            if (n_columns4 > 3u) {
                out.c3 = q[i + 3u];
            }
            if (n_columns4 > 4u) {
                out.c4 = q[i + 4u];
            }
            if (n_columns4 > 5u) {
                out.c5 = q[i + 5u];
            }
            if (n_columns4 > 6u) {
                out.c6 = q[i + 6u];
            }
            if (n_columns4 > 7u) {
                out.c7 = q[i + 7u];
            }
        } else {
            out.c0 = x[i];
            if (n_columns4 > 1u) {
                out.c1 = x[i + 1u];
            }
            if (n_columns4 > 2u) {
                out.c2 = x[i + 2u];
            }
            if (n_columns4 > 3u) {
                out.c3 = x[i + 3u];
            }
            if (n_columns4 > 4u) {
                out.c4 = x[i + 4u];
            }
            if (n_columns4 > 5u) {
                out.c5 = x[i + 5u];
            }
            if (n_columns4 > 6u) {
                out.c6 = x[i + 6u];
            }
            if (n_columns4 > 7u) {
                out.c7 = x[i + 7u];
            }
        }
    }
    return row_mask(out, 0u);
}

// row p of the block of q from row first
fn store_q(first: u32, p: u32, x: Row) {
    if (p < n_rows) {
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

// the value of the vector values (scale or scaled_d) of the block for the 4 rows of this invocation, 0 beyond n_rows
fn row_values(first: u32, lid: u32, of_scale: bool) -> vec4<f32> {
    var out = vec4<f32>();
    for (var i = 0u; i < 4u; i++) {
        let p = lid + wg_size * i;
        if (p < n_rows) {
            out[i] = select(scaled_d[first + p], scale[first + p], of_scale);
        }
    }
    return out;
}

// the products scaled_d^T Q of the factorized and formed Q in the registers into dots, read by product_qr and
// projections
fn store_dots(block: u32, first: u32, lid: u32) {
    sum_products(lid, row_values(first, lid, false), 0u);
    if (lid < max_columns) {
        dots[block * max_columns + lid] = select(0.0, sums[0][min(lid, n_columns - 1u)], lid < n_columns);
    }
}

// workgroups x and y index the blocks as dispatch_grid's 2D grids
@compute @workgroup_size(wg_size)
fn sketch_qr(
    @builtin(workgroup_id) wid: vec3u,
    @builtin(num_workgroups) nwg: vec3u,
    @builtin(local_invocation_index) lid: u32,
) {
    let block = wid.y * nwg.x + wid.x;
    let first = block * n_rows;
    r0 = load_row(first, lid, false);
    r1 = load_row(first, lid + wg_size, false);
    r2 = load_row(first, lid + 2u * wg_size, false);
    r3 = load_row(first, lid + 3u * wg_size, false);
    factorize(lid);
    form_q(lid);
    store_q(first, lid, r0);
    store_q(first, lid + wg_size, r1);
    store_q(first, lid + 2u * wg_size, r2);
    store_q(first, lid + 3u * wg_size, r3);
    store_dots(block, first, lid);
}

// row p of X X^T Q_old: scale times row p of x, plus scaled_d (dots of Q_old) / n_frames
fn load_product_row(first: u32, p: u32, old_dots: Row) -> Row {
    if (p >= n_rows) {
        return Row();
    }
    return row_fma(scale[first + p], load_row(first, p, false), row_fma(scaled_d[first + p], old_dots, Row()));
}

// the dots of the block divided by n_frames
fn load_dots(block: u32) -> Row {
    var out = Row();
    let i = block * max_columns;
    let n = f32(n_frames);
    out.c0 = vec4<f32>(dots[i], dots[i + 1u], dots[i + 2u], dots[i + 3u]) / n;
    out.c1 = vec4<f32>(dots[i + 4u], dots[i + 5u], dots[i + 6u], dots[i + 7u]) / n;
    out.c2 = vec4<f32>(dots[i + 8u], dots[i + 9u], dots[i + 10u], dots[i + 11u]) / n;
    out.c3 = vec4<f32>(dots[i + 12u], dots[i + 13u], dots[i + 14u], dots[i + 15u]) / n;
    out.c4 = vec4<f32>(dots[i + 16u], dots[i + 17u], dots[i + 18u], dots[i + 19u]) / n;
    out.c5 = vec4<f32>(dots[i + 20u], dots[i + 21u], dots[i + 22u], dots[i + 23u]) / n;
    out.c6 = vec4<f32>(dots[i + 24u], dots[i + 25u], dots[i + 26u], dots[i + 27u]) / n;
    out.c7 = vec4<f32>(dots[i + 28u], dots[i + 29u], dots[i + 30u], dots[i + 31u]) / n;
    return out;
}

@compute @workgroup_size(wg_size)
fn product_qr(
    @builtin(workgroup_id) wid: vec3u,
    @builtin(num_workgroups) nwg: vec3u,
    @builtin(local_invocation_index) lid: u32,
) {
    let block = wid.y * nwg.x + wid.x;
    let first = block * n_rows;
    let old_dots = load_dots(block);
    r0 = row_mask(load_product_row(first, lid, old_dots), 0u);
    r1 = row_mask(load_product_row(first, lid + wg_size, old_dots), 0u);
    r2 = row_mask(load_product_row(first, lid + 2u * wg_size, old_dots), 0u);
    r3 = row_mask(load_product_row(first, lid + 3u * wg_size, old_dots), 0u);
    // every invocation has read the old dots before store_dots writes the new ones
    workgroupBarrier();
    factorize(lid);
    form_q(lid);
    store_q(first, lid, r0);
    store_q(first, lid + wg_size, r1);
    store_q(first, lid + 2u * wg_size, r2);
    store_q(first, lid + 3u * wg_size, r3);
    store_dots(block, first, lid);
}

@compute @workgroup_size(wg_size)
fn projections(
    @builtin(workgroup_id) wid: vec3u,
    @builtin(num_workgroups) nwg: vec3u,
    @builtin(local_invocation_index) lid: u32,
) {
    let block = wid.y * nwg.x + wid.x;
    let first = block * n_rows;
    let n_out = 4u * n_columns4;
    let c = load_dots(block);
    // Q in the registers, then column j of B B^T = Q^T X X^T q_j from column j of X X^T Q
    r0 = load_row(first, lid, true);
    r1 = load_row(first, lid + wg_size, true);
    r2 = load_row(first, lid + 2u * wg_size, true);
    r3 = load_row(first, lid + 3u * wg_size, true);
    for (var j = 0u; j < n_columns; j++) {
        let parity = j % 2u;
        let dot_j = get_column(c, j);
        var column = vec4<f32>();
        for (var i = 0u; i < 4u; i++) {
            let p = lid + wg_size * i;
            if (p < n_rows) {
                let value = x[(first + p) * n_columns4 + j / 4u][j % 4u];
                column[i] = fma(scale[first + p], value, scaled_d[first + p] * dot_j);
            }
        }
        sum_products(lid, column, parity);
        if (lid < n_columns) {
            products_b[lid][j] = sums[parity][lid];
        }
    }
    workgroupBarrier();
    // B B^T made symmetric, 0 beyond n_columns, and B 1 = Q^T scaled_d = dots
    for (var e = lid; e < n_out * n_out; e += wg_size) {
        let i = e / n_out;
        let j = e % n_out;
        var value = 0.0;
        if (i < n_columns && j < n_columns) {
            value = 0.5 * (products_b[i][j] + products_b[j][i]);
        }
        gram_b[block * n_out * n_out + e] = value;
    }
    if (lid < n_out) {
        sums_b[block * n_out + lid] = select(0.0, dots[block * max_columns + lid], lid < n_columns);
    }
}
