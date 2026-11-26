// Q of the reduced QR of one matrix Y [n_cols, n_rows], given as its transpose x = Y^T [n_rows, 4 stride4] whose row j
// is column j of Y: the rows of x orthonormalized in place by block classical Gram-Schmidt run twice (BCGS2, Barlow and
// Smoktunowicz), one dispatch per panel of panel_rows rows, the panels in order. The panel minus its projections on the
// rows of Q before it is orthonormalized within the panel by Cholesky QR run twice, then the same again. A row that is
// 0 after the projections is 0 in Q. The rows of the panel from n_used on are left as they are, n_used =
// min(n_rows, n_cols) as numpy's reduced QR. numpy's QR (Householder) gives the same Q up to the signs of its rows.
//
// A dispatch only reads the rows of Q before its panel and holds the panel in workgroup memory: on the 780M (RADV) an
// invocation can read a stale copy of storage that another invocation of its workgroup wrote before a storageBarrier.
// The columns of x from n_cols on are 0.

@group(0) @binding(0)
var<storage, read_write> x: array<vec4<f32>>;
// x: the first row of the panel, y: n_used, the rows orthonormalized, min(n_rows, n_cols); a uniform, so that a matrix
// with another number of rows does not compile the pipeline again
@group(0) @binding(1)
var<uniform> panel: vec4<u32>;

// columns of x, the rows of Y, in vec4s
override n_cols4: u32;
// vec4s per row of x
override stride4: u32;

const wg_size: u32 = 256u;
const panel_rows: u32 = 8u;
// the pairs (c, d) of rows of the panel with c <= d
const n_pairs: u32 = panel_rows * (panel_rows + 1u) / 2u;
// rows of Q per invocation in the products, n_used <= wg_size max_q_rows
const max_q_rows: u32 = 4u;
// the products need n_used panel_rows <= 4 n_cols4 panel_rows entries, the Gram matrix n_cols4 n_pairs, the larger
const products_per_vec4: u32 = max(4u * panel_rows, n_pairs);
// groups of invocations of the projections, each over every projection_groups-th row of the panel
const projection_groups: u32 = 3u;
const rows_per_group: u32 = (panel_rows + projection_groups - 1u) / projection_groups;

// the panel, row-major
var<workgroup> w: array<vec4<f32>, panel_rows * n_cols4>;
// the products of the rows of Q before the panel with the panel [n_used, panel_rows], then the partial sums of the
// Gram matrix of the panel [n_cols4, n_pairs]
var<workgroup> products: array<f32, n_cols4 * products_per_vec4>;
// the Gram matrix of the panel, then the inverse of its Cholesky factor, lower triangular
var<workgroup> gram: array<array<f32, panel_rows>, panel_rows>;
var<workgroup> inverse: array<array<f32, panel_rows>, panel_rows>;

// the index of the pair (c, d), c <= d
fn pair_index(c: u32, d: u32) -> u32 {
    return c * panel_rows - c * (c + 1u) / 2u + d;
}

// the panel minus its projections on the rows 0:first of Q
fn project(lid: u32, first: u32) {
    // the products, an invocation per row of Q
    for (var n = 0u; n < max_q_rows; n++) {
        let i = lid + wg_size * n;
        if (i < first) {
            var s = array<vec4<f32>, panel_rows>();
            for (var t4 = 0u; t4 < n_cols4; t4++) {
                let q = x[i * stride4 + t4];
                for (var c = 0u; c < panel_rows; c++) {
                    s[c] += q * w[c * n_cols4 + t4];
                }
            }
            for (var c = 0u; c < panel_rows; c++) {
                products[i * panel_rows + c] = (s[c].x + s[c].y) + (s[c].z + s[c].w);
            }
        }
    }
    workgroupBarrier();
    // the projections, an invocation per vec4 of the columns and group of rows of the panel
    for (var k = lid; k < n_cols4 * projection_groups; k += wg_size) {
        let t4 = k % n_cols4;
        let group = k / n_cols4;
        var s = array<vec4<f32>, rows_per_group>();
        for (var i = 0u; i < first; i++) {
            let q = x[i * stride4 + t4];
            for (var r = 0u; r < rows_per_group; r++) {
                let c = group + projection_groups * r;
                if (c < panel_rows) {
                    s[r] += products[i * panel_rows + c] * q;
                }
            }
        }
        for (var r = 0u; r < rows_per_group; r++) {
            let c = group + projection_groups * r;
            if (c < panel_rows) {
                w[c * n_cols4 + t4] -= s[r];
            }
        }
    }
    workgroupBarrier();
}

// the panel orthonormalized by Cholesky QR: L^-1 w for the Cholesky factor L of w w^T, a row whose pivot is not above
// 0 set to 0
fn cholesky_qr(lid: u32) {
    for (var t4 = lid; t4 < n_cols4; t4 += wg_size) {
        for (var c = 0u; c < panel_rows; c++) {
            for (var d = c; d < panel_rows; d++) {
                products[t4 * n_pairs + pair_index(c, d)] = dot(w[c * n_cols4 + t4], w[d * n_cols4 + t4]);
            }
        }
    }
    workgroupBarrier();
    if (lid < n_pairs) {
        var s = 0.0;
        for (var t4 = 0u; t4 < n_cols4; t4++) {
            s += products[t4 * n_pairs + lid];
        }
        // the pair of index lid
        var c = 0u;
        while (pair_index(c, panel_rows - 1u) < lid) {
            c++;
        }
        let d = lid - pair_index(c, c) + c;
        gram[c][d] = s;
        gram[d][c] = s;
    }
    workgroupBarrier();
    if (lid == 0u) {
        // the Cholesky factor in the lower triangle of gram, then its inverse
        var keep: array<bool, panel_rows>;
        for (var c = 0u; c < panel_rows; c++) {
            var pivot = gram[c][c];
            for (var k = 0u; k < c; k++) {
                pivot -= gram[c][k] * gram[c][k];
            }
            keep[c] = pivot > 1e-30;
            let l = select(1.0, sqrt(pivot), keep[c]);
            gram[c][c] = l;
            for (var d = c + 1u; d < panel_rows; d++) {
                var s = gram[d][c];
                for (var k = 0u; k < c; k++) {
                    s -= gram[d][k] * gram[c][k];
                }
                gram[d][c] = select(0.0, s / l, keep[c]);
            }
        }
        for (var c = 0u; c < panel_rows; c++) {
            for (var d = 0u; d < panel_rows; d++) {
                inverse[c][d] = 0.0;
            }
        }
        for (var c = 0u; c < panel_rows; c++) {
            if (!keep[c]) {
                continue;
            }
            inverse[c][c] = 1.0 / gram[c][c];
            for (var d = 0u; d < c; d++) {
                var s = 0.0;
                for (var k = d; k < c; k++) {
                    s += gram[c][k] * inverse[k][d];
                }
                inverse[c][d] = -s / gram[c][c];
            }
        }
    }
    workgroupBarrier();
    for (var t4 = lid; t4 < n_cols4; t4 += wg_size) {
        var v = array<vec4<f32>, panel_rows>();
        for (var c = 0u; c < panel_rows; c++) {
            v[c] = w[c * n_cols4 + t4];
        }
        for (var c = 0u; c < panel_rows; c++) {
            var s = vec4<f32>();
            for (var d = 0u; d <= c; d++) {
                s += inverse[c][d] * v[d];
            }
            w[c * n_cols4 + t4] = s;
        }
    }
    workgroupBarrier();
}

@compute @workgroup_size(wg_size)
fn qr(@builtin(local_invocation_index) lid: u32) {
    let first = panel.x;
    let n_used = panel.y;
    for (var k = lid; k < panel_rows * n_cols4; k += wg_size) {
        let row = first + k / n_cols4;
        w[k] = select(vec4<f32>(), x[min(row, n_used - 1u) * stride4 + k % n_cols4], row < n_used);
    }
    workgroupBarrier();
    for (var iteration = 0u; iteration < 2u; iteration++) {
        project(lid, first);
        cholesky_qr(lid);
        cholesky_qr(lid);
    }
    for (var k = lid; k < panel_rows * n_cols4; k += wg_size) {
        let row = first + k / n_cols4;
        if (row < n_used) {
            x[row * stride4 + k % n_cols4] = w[k];
        }
    }
}
