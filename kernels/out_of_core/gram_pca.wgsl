// The out-of-core compression's copy of block_pca.wgsl, whose code it repeats: masknmf's SVD of B and PCA of its
// temporal projection for each block of a batch, from the Gram matrix G = B B^T of the block's n_sketch rows of B and
// the sums of these rows (gram_qr.wgsl's projections). The left singular vectors and the singular values of B are the
// eigenvectors and the square roots of the eigenvalues of G, descending, u_r the first rank of them; a block whose rank
// singular values are all 0 is empty. The temporal projection P = u_r^T B has the mean mean_p = u_r^T mean_b and the
// centered Gram matrix C = u_r^T G u_r - n_frames mean_p mean_p^T. masknmf drops the rows of P of std 0, those whose
// diagonal entry of C is not above 0 (empty without others), then its PCA with explained_var_cutoff 1.0 keeps the
// eigenvectors v_p of C, descending, until the float32 cumulative sum of the squared singular values reaches their sum
// (numpy's pairwise float32 sum): k1 of them. The temporal basis tb = A B - (A mean_b) 1^T, A = (v_p[:, :k1] / s_p)^T
// u_r[:, kept]^T, is written as the values of rows_combination.wgsl for a CSR of n_rows_out rows per block, each with
// the n_rows_in rows of the block in B and then the row of ones, and k1 to rows_tb, 0 for an empty block.
//
// The eigendecompositions are cyclic Jacobi sweeps in float32, a rotation of rows and columns p and q when
// |a_pq| > eps sqrt(|a_pp a_qq|), until a sweep rotates none. One workgroup per block, invocation k of a rotation updates
// row and column k.

// [n_blocks, n_rows_in, n_rows_in]
@group(0) @binding(0)
var<storage, read> gram: array<f32>;
// [n_blocks, n_rows_in]
@group(0) @binding(1)
var<storage, read> sums: array<f32>;
// [n_blocks, n_rows_out, n_rows_in + 1]
@group(0) @binding(2)
var<storage, read_write> values: array<f32>;
// [n_blocks]
@group(0) @binding(3)
var<storage, read_write> rows_tb: array<u32>;

override n_sketch: u32;
// rows of each block in B, the row stride of G
override n_rows_in: u32;
override rank: u32;
// rows of each block in tb
override n_rows_out: u32;
override n_frames: u32;

const wg_size: u32 = 32u;
const max_n: u32 = 32u;
const max_sweeps: u32 = 30u;
const eps: f32 = 1.1920929e-7;

// the matrix of the Jacobi sweeps, its eigenvectors
var<workgroup> a: array<array<f32, max_n>, max_n>;
var<workgroup> v: array<array<f32, max_n>, max_n>;
// u_r, then (u_r^T G u_r)
var<workgroup> ur: array<array<f32, max_n>, max_n>;
var<workgroup> w: array<array<f32, max_n>, max_n>;
var<workgroup> mean_b: array<f32, max_n>;
var<workgroup> mean_p: array<f32, max_n>;
// eigenvalues in descending order, the rows of P kept, the scales 1 / s_p
var<workgroup> order: array<u32, max_n>;
var<workgroup> kept: array<u32, max_n>;
var<workgroup> scale: array<f32, max_n>;
var<workgroup> offsets: array<f32, max_n>;
var<workgroup> rotated: u32;
// rows of P kept, k1, whether the block is empty
var<workgroup> n_kept: u32;
var<workgroup> k1: u32;
var<workgroup> empty: u32;

// the eigenvalues (diagonal of a) and eigenvectors (columns of v) of the symmetric n x n matrix a, then order the
// eigenvalues in descending order
fn jacobi(lid: u32, n: u32) {
    for (var k = lid; k < max_n * max_n; k += wg_size) {
        v[k / max_n][k % max_n] = select(0.0, 1.0, k / max_n == k % max_n);
    }
    for (var sweep = 0u; sweep < max_sweeps; sweep++) {
        // every invocation has read rotated of the previous sweep
        workgroupBarrier();
        if (lid == 0u) {
            rotated = 0u;
        }
        for (var p = 0u; p + 1u < n; p++) {
            for (var q = p + 1u; q < n; q++) {
                workgroupBarrier();
                let app = a[p][p];
                let aqq = a[q][q];
                let apq = a[p][q];
                workgroupBarrier();
                // G&VL's sym.schur2, the rotation that zeroes a_pq
                var c = 1.0;
                var s = 0.0;
                if (abs(apq) > eps * sqrt(abs(app * aqq))) {
                    let tau = (aqq - app) / (2.0 * apq);
                    let t = select(-1.0, 1.0, tau >= 0.0) / (abs(tau) + sqrt(1.0 + tau * tau));
                    c = 1.0 / sqrt(1.0 + t * t);
                    s = t * c;
                    if (lid == 0u) {
                        rotated = 1u;
                    }
                }
                if (lid < n) {
                    let akp = a[lid][p];
                    let akq = a[lid][q];
                    a[lid][p] = c * akp - s * akq;
                    a[lid][q] = s * akp + c * akq;
                }
                workgroupBarrier();
                if (lid < n) {
                    let apk = a[p][lid];
                    let aqk = a[q][lid];
                    a[p][lid] = c * apk - s * aqk;
                    a[q][lid] = s * apk + c * aqk;
                    let vkp = v[lid][p];
                    let vkq = v[lid][q];
                    v[lid][p] = c * vkp - s * vkq;
                    v[lid][q] = s * vkp + c * vkq;
                }
            }
        }
        if (workgroupUniformLoad(&rotated) == 0u) {
            break;
        }
    }
    workgroupBarrier();
    if (lid == 0u) {
        for (var r = 0u; r < n; r++) {
            order[r] = r;
        }
        for (var r = 0u; r < n; r++) {
            var largest = r;
            for (var k = r + 1u; k < n; k++) {
                if (a[order[k]][order[k]] > a[order[largest]][order[largest]]) {
                    largest = k;
                }
            }
            let swapped = order[r];
            order[r] = order[largest];
            order[largest] = swapped;
        }
    }
    workgroupBarrier();
}

// numpy's float32 sum of the first n of terms, n <= 128: sequential below 8 terms, 8 accumulators above
fn pairwise_sum(terms: ptr<function, array<f32, max_n>>, n: u32) -> f32 {
    if (n < 8u) {
        var total = 0.0;
        for (var i = 0u; i < n; i++) {
            total += (*terms)[i];
        }
        return total;
    }
    var r: array<f32, 8>;
    for (var j = 0u; j < 8u; j++) {
        r[j] = (*terms)[j];
    }
    var i = 8u;
    for (; i < n - n % 8u; i += 8u) {
        for (var j = 0u; j < 8u; j++) {
            r[j] += (*terms)[i + j];
        }
    }
    var total = ((r[0] + r[1]) + (r[2] + r[3])) + ((r[4] + r[5]) + (r[6] + r[7]));
    for (; i < n; i++) {
        total += (*terms)[i];
    }
    return total;
}

// workgroups x and y index the blocks as dispatch_grid's 2D grids
@compute @workgroup_size(wg_size)
fn gram_pca(
    @builtin(workgroup_id) wid: vec3u,
    @builtin(num_workgroups) nwg: vec3u,
    @builtin(local_invocation_index) lid: u32,
) {
    let block = wid.y * nwg.x + wid.x;
    let g = block * n_rows_in * n_rows_in;
    for (var k = lid; k < n_sketch * n_sketch; k += wg_size) {
        a[k / n_sketch][k % n_sketch] = gram[g + (k / n_sketch) * n_rows_in + k % n_sketch];
    }
    if (lid < n_sketch) {
        mean_b[lid] = sums[block * n_rows_in + lid] / f32(n_frames);
    }
    workgroupBarrier();
    jacobi(lid, n_sketch);

    // u_r, and whether its singular values are all 0
    if (lid < n_sketch) {
        for (var r = 0u; r < rank; r++) {
            ur[lid][r] = v[lid][order[r]];
        }
    }
    if (lid == 0u) {
        empty = 1u;
        for (var r = 0u; r < rank; r++) {
            if (sqrt(max(a[order[r]][order[r]], 0.0)) != 0.0) {
                empty = 0u;
            }
        }
    }
    workgroupBarrier();

    // mean_p, G u_r, then C, and the rows of P whose diagonal entry of C is above 0
    if (lid < rank) {
        var s = 0.0;
        for (var c = 0u; c < n_sketch; c++) {
            s += ur[c][lid] * mean_b[c];
        }
        mean_p[lid] = s;
    }
    if (lid < n_sketch) {
        for (var r = 0u; r < rank; r++) {
            var s = 0.0;
            for (var l = 0u; l < n_sketch; l++) {
                s += gram[g + lid * n_rows_in + l] * ur[l][r];
            }
            w[lid][r] = s;
        }
    }
    workgroupBarrier();
    if (lid < rank) {
        for (var r = 0u; r < rank; r++) {
            var s = 0.0;
            for (var k = 0u; k < n_sketch; k++) {
                s += ur[k][lid] * w[k][r];
            }
            v[lid][r] = s - f32(n_frames) * mean_p[lid] * mean_p[r];
        }
    }
    workgroupBarrier();
    if (lid == 0u) {
        n_kept = 0u;
        for (var r = 0u; r < rank; r++) {
            if (v[r][r] > 0.0) {
                kept[n_kept] = r;
                n_kept += 1u;
            }
        }
        if (n_kept == 0u) {
            empty = 1u;
        }
    }
    workgroupBarrier();
    let n = workgroupUniformLoad(&n_kept);
    if (lid < n) {
        for (var r = 0u; r < n; r++) {
            a[lid][r] = v[kept[lid]][kept[r]];
        }
    }
    workgroupBarrier();
    jacobi(lid, n);

    // masknmf's float32 cutoff: the first k1 squared singular values whose float32 cumulative sum c reaches their sum t,
    // c / t >= 1 rounded to float32, which is t - c <= t 2^-25, exact for c >= t / 2
    if (lid == 0u) {
        var squares: array<f32, max_n>;
        for (var r = 0u; r < n; r++) {
            let s = sqrt(max(a[order[r]][order[r]], 0.0));
            squares[r] = s * s;
        }
        let total = pairwise_sum(&squares, n);
        k1 = n;
        var cumulative = 0.0;
        for (var r = 0u; r < n; r++) {
            cumulative = select(cumulative + squares[r], squares[0], r == 0u);
            if (total > 0.0 && cumulative >= 0.5 * total && total - cumulative <= total * 2.9802322e-8) {
                k1 = r + 1u;
                break;
            }
        }
        for (var r = 0u; r < k1; r++) {
            let s = sqrt(max(a[order[r]][order[r]], 0.0));
            scale[r] = select(0.0, 1.0 / s, s > 0.0);
        }
        if (empty != 0u) {
            k1 = 0u;
        }
    }
    workgroupBarrier();

    // A [k1, n_sketch], column c by invocation c, then the offsets -(A mean_b)
    let rows = workgroupUniformLoad(&k1);
    if (lid < n_sketch) {
        for (var j = 0u; j < rows; j++) {
            var s = 0.0;
            for (var l = 0u; l < n; l++) {
                s += v[l][order[j]] * ur[lid][kept[l]];
            }
            w[j][lid] = s * scale[j];
        }
    }
    workgroupBarrier();
    if (lid < rows) {
        var s = 0.0;
        for (var c = 0u; c < n_sketch; c++) {
            s += w[lid][c] * mean_b[c];
        }
        offsets[lid] = -s;
    }
    workgroupBarrier();

    let row_values = n_rows_in + 1u;
    let first = block * n_rows_out * row_values;
    for (var k = lid; k < n_rows_out * row_values; k += wg_size) {
        let j = k / row_values;
        let l = k % row_values;
        var value = 0.0;
        if (j < rows && l < n_sketch) {
            value = w[j][l];
        } else if (j < rows && l == n_rows_in) {
            value = offsets[j];
        }
        values[first + k] = value;
    }
    if (lid == 0u) {
        rows_tb[block] = rows;
    }
}
