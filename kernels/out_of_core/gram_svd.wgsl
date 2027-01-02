// The out-of-core compression's copy of block_svd.wgsl, whose code it repeats: masknmf's orthonormal basis of the
// spatial basis S of each block of a batch and its final projection onto the temporal basis tb, from the SVD
// S = U Sigma V^T of the block's k1 columns of S (gram_tail.wgsl's spatial_basis, k1 the rows of tb from
// gram_pca.wgsl). masknmf takes Uo, the columns of U of nonzero singular values, then the SVD of Uo^T S, which is
// Sigma V^T restricted to those singular values: its left singular vectors are the identity. So the spatial components
// are Uo, written to spatial in descending order of the singular values, 0 beyond them, and the temporal components are
// Sigma V^T tb, written as the values of rows_combination.wgsl for a CSR of n_rows rows per block, each with the n_rows
// rows of the block in tb; their number to n_components, 0 for a block that masknmf leaves empty.
//
// With weighted, masknmf takes Uo from the SVD of W S, W the diagonal matrix of the weights of the block's pixels, and
// the final projection Uo^T S tb of the unweighted S. With the SVD M = U_M Sigma_M V_M^T of M = Uo^T S [r, k1], r the
// columns of Uo, the spatial components are Uo U_M and the temporal components Sigma_M V_M^T tb. The kernel takes the
// SVD of M^T = V_M Sigma_M U_M^T: its r columns give r singular values, as masknmf's SVD of the r rows of Uo^T S tb,
// where the k1 columns of M would also give k1 - r values of rounding errors. Its rotated columns are V_M Sigma_M and
// its rotations U_M.
//
// One-sided Jacobi (Hestenes) in float32: pairs of columns of S are rotated until every pair is orthogonal to float32
// precision, |a_i . a_j| <= eps |a_i| |a_j|, the singular values are the norms of the columns and V the product of the
// rotations. The pairs of a step are disjoint (the circle method), so a step rotates all of them at once. One workgroup
// per block, each invocation holds the rows lid + wg_size i of the block's S in registers; the products of the columns
// of pair_batch pairs of a step are summed over the workgroup at once, a vector per invocation. With fewer pairs per
// batch than the step has, as on a device with less workgroup memory, a batch rotates its pairs before the next one is
// summed, which leaves the columns of the next batch as they are: the results are the same.

// [n_blocks, n_pixels, n_rows]
@group(0) @binding(0)
var<storage, read> s: array<f32>;
// k1 of each block, [n_blocks]
@group(0) @binding(1)
var<storage, read> rows_tb: array<u32>;
// [n_blocks, n_pixels, n_rows]
@group(0) @binding(2)
var<storage, read_write> spatial: array<f32>;
// [n_blocks, n_rows, n_rows]
@group(0) @binding(3)
var<storage, read_write> values: array<f32>;
// [n_blocks]
@group(0) @binding(4)
var<storage, read_write> n_components: array<u32>;
// with weighted, the weight of each pixel of each block, [n_blocks, n_pixels]
@group(0) @binding(5)
var<storage, read> weights: array<f32>;

override n_pixels: u32;
// columns of S and spatial, rows of each block in tb, a multiple of 4
override n_rows: u32;
// whether Uo is the basis of W S
override weighted: bool = false;

const wg_size: u32 = 256u;
// rows per invocation, n_pixels <= wg_size max_rows
const max_rows: u32 = 4u;
const max_columns: u32 = 24u;
const max_pairs: u32 = max_columns / 2u;
const max_sweeps: u32 = 30u;
const eps: f32 = 1.1920929e-7;
// the pairs whose products are summed at once, at most max_pairs
override pair_batch: u32 = max_pairs;

var<private> rows: array<array<f32, max_columns>, max_rows>;
// per pair of a batch its alpha = a_i . a_i, beta = a_j . a_j and gamma = a_i . a_j, then the norms of the columns,
// the values of each invocation
var<workgroup> partials: array<array<f32, wg_size>, 3u * pair_batch>;
var<workgroup> v: array<array<f32, max_columns>, max_columns>;
var<workgroup> sigma: array<f32, max_columns>;
// the columns in descending order of their singular values
var<workgroup> order: array<u32, max_columns>;
var<workgroup> k1: u32;
var<workgroup> n_nonzero: u32;
var<workgroup> rotated: u32;

// partials[:n][0] = the sums of partials[:n][:] over the invocations
fn sum_partials(lid: u32, n: u32) {
    workgroupBarrier();
    for (var stride = wg_size / 2u; stride > 0u; stride /= 2u) {
        if (lid < stride) {
            for (var c = 0u; c < n; c++) {
                partials[c][lid] += partials[c][lid + stride];
            }
        }
        workgroupBarrier();
    }
}

// the columns (i, j), i < j, of pair m of step r of the circle method for n columns, n even
fn get_pair(r: u32, m: u32, n: u32) -> vec2<u32> {
    if (m == 0u) {
        return vec2<u32>(r, n - 1u);
    }
    let i = (r + m) % (n - 1u);
    let j = (r + n - 1u - m) % (n - 1u);
    return vec2<u32>(min(i, j), max(i, j));
}

// The SVD of the first k columns of the rows of the invocations, k the same for all of them: the columns rotated until
// they are orthogonal, v the product of the rotations, sigma the norms of the columns, order the columns in descending
// order of them. Returns the number of norms that are not 0.
fn jacobi_svd(lid: u32, k: u32) -> u32 {
    for (var e = lid; e < max_columns * max_columns; e += wg_size) {
        v[e / max_columns][e % max_columns] = select(0.0, 1.0, e / max_columns == e % max_columns);
    }

    // k rounded up to an even number of columns, the column k of zeros in no rotation
    let n = k + k % 2u;
    for (var sweep = 0u; sweep < max_sweeps; sweep++) {
        // every invocation has read rotated of the previous sweep
        workgroupBarrier();
        if (lid == 0u) {
            rotated = 0u;
        }
        for (var r = 0u; r + 1u < n; r++) {
            // the pairs m of the step in batches first:end
            for (var first = 0u; first < n / 2u; first += pair_batch) {
                let end = min(first + pair_batch, n / 2u);
                for (var m = first; m < end; m++) {
                    let pair = get_pair(r, m, n);
                    var alpha = 0.0;
                    var beta = 0.0;
                    var gamma = 0.0;
                    for (var i = 0u; i < max_rows; i++) {
                        let x = rows[i][pair.x];
                        let y = rows[i][pair.y];
                        alpha += x * x;
                        beta += y * y;
                        gamma += x * y;
                    }
                    partials[3u * (m - first)][lid] = alpha;
                    partials[3u * (m - first) + 1u][lid] = beta;
                    partials[3u * (m - first) + 2u][lid] = gamma;
                }
                sum_partials(lid, 3u * (end - first));
                for (var m = first; m < end; m++) {
                    let pair = get_pair(r, m, n);
                    let alpha = partials[3u * (m - first)][0];
                    let beta = partials[3u * (m - first) + 1u][0];
                    let gamma = partials[3u * (m - first) + 2u][0];
                    // the rotation that makes columns i and j orthogonal, G&VL's sym.schur2 of their Gram matrix
                    var c = 1.0;
                    var sn = 0.0;
                    if (pair.y < k && abs(gamma) > eps * sqrt(alpha * beta)) {
                        let zeta = (beta - alpha) / (2.0 * gamma);
                        let t = select(-1.0, 1.0, zeta >= 0.0) / (abs(zeta) + sqrt(1.0 + zeta * zeta));
                        c = 1.0 / sqrt(1.0 + t * t);
                        sn = t * c;
                        if (lid == 0u) {
                            rotated = 1u;
                        }
                    }
                    for (var i = 0u; i < max_rows; i++) {
                        let x = rows[i][pair.x];
                        let y = rows[i][pair.y];
                        rows[i][pair.x] = c * x - sn * y;
                        rows[i][pair.y] = sn * x + c * y;
                    }
                    if (lid < k) {
                        let x = v[lid][pair.x];
                        let y = v[lid][pair.y];
                        v[lid][pair.x] = c * x - sn * y;
                        v[lid][pair.y] = sn * x + c * y;
                    }
                }
                // the sums are read before the next batch or step writes its own
                workgroupBarrier();
            }
        }
        if (workgroupUniformLoad(&rotated) == 0u) {
            break;
        }
    }

    // the singular values, the norms of the columns, in batches of the columns first:end, then in descending order,
    // and how many are not 0
    for (var first = 0u; first < max_columns; first += 3u * pair_batch) {
        let end = min(first + 3u * pair_batch, max_columns);
        for (var c = first; c < min(end, k); c++) {
            var sum = 0.0;
            for (var i = 0u; i < max_rows; i++) {
                sum += rows[i][c] * rows[i][c];
            }
            partials[c - first][lid] = sum;
        }
        sum_partials(lid, min(end, k) - min(first, k));
        if (lid == 0u) {
            for (var c = first; c < end; c++) {
                sigma[c] = select(0.0, sqrt(partials[c - first][0]), c < k);
            }
        }
        // the sums are read before the next batch writes its own
        workgroupBarrier();
    }
    if (lid == 0u) {
        for (var c = 0u; c < max_columns; c++) {
            order[c] = c;
        }
        for (var c = 0u; c < k; c++) {
            var largest = c;
            for (var l = c + 1u; l < k; l++) {
                if (sigma[order[l]] > sigma[order[largest]]) {
                    largest = l;
                }
            }
            let swapped = order[c];
            order[c] = order[largest];
            order[largest] = swapped;
        }
        n_nonzero = 0u;
        for (var c = 0u; c < k; c++) {
            if (sigma[order[c]] != 0.0) {
                n_nonzero += 1u;
            }
        }
    }
    workgroupBarrier();
    return workgroupUniformLoad(&n_nonzero);
}

// With weighted, after jacobi_svd of W S and Uo in spatial: M^T = S^T Uo [k, r], then its SVD, which gives the spatial
// components Uo U_M in spatial and the coefficients Sigma_M V_M^T of the temporal components in values. Returns their
// number.
fn project_weighted(lid: u32, block: u32, first: u32, k: u32, r: u32) -> u32 {
    // M^T into v, its value (l, j) the sum over the pixels p of S[p, l] Uo[p, j], in batches of the values start:end
    let n_values = k * r;
    for (var start = 0u; start < n_values; start += 3u * pair_batch) {
        let end = min(start + 3u * pair_batch, n_values);
        for (var e = start; e < end; e++) {
            let l = e / r;
            let c = order[e % r];
            var sum = 0.0;
            for (var i = 0u; i < max_rows; i++) {
                let p = lid + wg_size * i;
                let y = s[first + min(p, n_pixels - 1u) * n_rows + l];
                sum += select(0.0, y * (rows[i][c] / sigma[c]), p < n_pixels);
            }
            partials[e - start][lid] = sum;
        }
        sum_partials(lid, end - start);
        if (lid == 0u) {
            for (var e = start; e < end; e++) {
                v[e / r][e % r] = partials[e - start][0];
            }
        }
        // the sums are read before the next batch writes its own
        workgroupBarrier();
    }
    // row l of M^T to invocation l, read before jacobi_svd sets v
    for (var i = 0u; i < max_rows; i++) {
        for (var c = 0u; c < max_columns; c++) {
            rows[i][c] = select(0.0, v[min(lid, max_columns - 1u)][c], i == 0u && lid < k && c < r);
        }
    }
    workgroupBarrier();
    let nnz = jacobi_svd(lid, r);

    // row j of Sigma_M V_M^T, the rotated column order[j] of M^T
    if (lid < n_rows) {
        for (var j = 0u; j < n_rows; j++) {
            let c = order[min(j, max_columns - 1u)];
            values[block * n_rows * n_rows + j * n_rows + lid] = select(0.0, rows[0][c], j < nnz && lid < k);
        }
    }
    // Uo U_M, Uo read back into the rows, U_M in v
    for (var i = 0u; i < max_rows; i++) {
        let p = lid + wg_size * i;
        if (p < n_pixels) {
            for (var j = 0u; j < r; j++) {
                rows[i][j] = spatial[first + p * n_rows + j];
            }
            for (var j = 0u; j < n_rows; j++) {
                let c = order[min(j, max_columns - 1u)];
                var sum = 0.0;
                for (var l = 0u; l < r; l++) {
                    sum += rows[i][l] * v[l][c];
                }
                spatial[first + p * n_rows + j] = select(0.0, sum, j < nnz);
            }
        }
    }
    return nnz;
}

// workgroups x and y index the blocks as dispatch_grid's 2D grids
@compute @workgroup_size(wg_size)
fn gram_svd(
    @builtin(workgroup_id) wid: vec3u,
    @builtin(num_workgroups) nwg: vec3u,
    @builtin(local_invocation_index) lid: u32,
) {
    let block = wid.y * nwg.x + wid.x;
    if (lid == 0u) {
        k1 = rows_tb[block];
    }
    let k = workgroupUniformLoad(&k1);
    let first = block * n_pixels * n_rows;
    for (var i = 0u; i < max_rows; i++) {
        let p = lid + wg_size * i;
        var w = 1.0;
        if (weighted) {
            w = weights[block * n_pixels + min(p, n_pixels - 1u)];
        }
        for (var c = 0u; c < max_columns; c++) {
            let index = first + min(p, n_pixels - 1u) * n_rows + min(c, n_rows - 1u);
            rows[i][c] = select(0.0, w * s[index], p < n_pixels && c < k);
        }
    }
    let nnz = jacobi_svd(lid, k);

    // Uo, the columns of nonzero singular values in descending order
    for (var i = 0u; i < max_rows; i++) {
        let p = lid + wg_size * i;
        if (p < n_pixels) {
            for (var j = 0u; j < n_rows; j++) {
                let c = order[min(j, max_columns - 1u)];
                spatial[first + p * n_rows + j] = select(0.0, rows[i][c] / sigma[c], j < nnz);
            }
        }
    }
    var n_kept = nnz;
    if (weighted && nnz > 0u) {
        n_kept = project_weighted(lid, block, first, k, nnz);
    } else {
        for (var e = lid; e < n_rows * n_rows; e += wg_size) {
            let j = e / n_rows;
            let l = e % n_rows;
            let c = order[min(j, max_columns - 1u)];
            let value = sigma[c] * v[min(l, max_columns - 1u)][c];
            values[block * n_rows * n_rows + e] = select(0.0, value, j < nnz && l < k);
        }
    }
    if (lid == 0u) {
        n_components[block] = n_kept;
    }
}
