// The eigenvalues, descending, and the eigenvectors of a symmetric matrix A [n, n] by two-sided block Jacobi, for one
// matrix at a time. A, symmetrized and padded with 0 to n_pad = n_blocks block_size (n_blocks even), and V = I are
// rotated until A is diagonal: A = V^T A_in V, the eigenvalues on its diagonal and the eigenvectors in the columns of V,
// held as the rows of vt = V^T. A sweep pairs the blocks in n_blocks - 1 rounds, n_blocks / 2 disjoint pairs per round
// (round-robin). Per round, jacobi_local rotates the 64 x 64 submatrix of each pair in workgroup memory by
// local_sweeps cyclic Jacobi sweeps, with the same round-robin over its rows, and writes the product R of its
// rotations; jacobi_update then sets A[X, Y] = R_X^T A[X, Y] R_Y for every two pairs X, Y and vt[X, :] =
// R_X^T vt[X, :]. A rotation of rows and columns p and q when |a_pq| > eps sqrt(|a_pp a_qq|) (as block_pca.wgsl) and
// |a_pq| > eps d_max, d_max the largest diagonal entry of A, below which a_pq is within the float32 rounding of A_in; a
// sweep without one ends the iteration: the dispatches of the sweeps after it do nothing. jacobi_sort writes the
// eigenvalues in descending order and the eigenvectors as rows.
//
// The matrices in workgroup memory are skewed, entry (i, j) at 64 i + (i + j) % 64, so that the invocations that read
// a row or a column read different banks. The loads of a step are written out one by one into vec4s, with the stores
// after them: the compiler then issues the loads together, and keeps loops over a private array in scratch memory. A
// dispatch does not read storage that another invocation writes in it: on the 780M (RADV) an invocation can read a
// stale copy of storage that another invocation of its workgroup wrote before a storageBarrier.

// [n, input_stride]
@group(0) @binding(0)
var<storage, read> input: array<f32>;
// [n_pad, n_pad]
@group(0) @binding(1)
var<storage, read_write> a: array<f32>;
// [n_pad, n_pad]
@group(0) @binding(2)
var<storage, read_write> vt: array<f32>;
// R of each pair of a round [n_blocks / 2, 64, 64]
@group(0) @binding(3)
var<storage, read_write> rotations: array<f32>;
// the bits of d_max, then whether each sweep rotated [1 + max_sweeps], 0 at the start
@group(0) @binding(4)
var<storage, read_write> state: array<atomic<u32>>;
// [n]
@group(0) @binding(5)
var<storage, read_write> values: array<f32>;
// [n, vectors_stride]
@group(0) @binding(6)
var<storage, read_write> vectors: array<f32>;
// the sweep and the round of a dispatch, and the sizes: uniforms, so that a matrix of another size does not compile the
// pipelines again
struct Step {
    sweep: u32,
    round: u32,
    n: u32,
    n_blocks: u32,
    input_stride: u32,
    vectors_stride: u32,
}
@group(0) @binding(7)
var<uniform> step: Step;

override local_sweeps: u32 = 1u;

const wg_size: u32 = 256u;
const block_size: u32 = 32u;
// the submatrix of a pair
const b2: u32 = 64u;
const eps: f32 = 1.1920929e-7;
// entries of the sort, a power of 2, n_pad <= max_sort
const max_sort: u32 = 512u;

// the submatrix of a pair and its R in jacobi_local, a block of A or vt and the R that multiplies it in jacobi_update,
// skewed; the eigenvalues and their rows (as the bits of floats) in jacobi_sort
var<workgroup> s: array<f32, b2 * b2>;
var<workgroup> r: array<f32, b2 * b2>;

fn n_pad() -> u32 {
    return step.n_blocks * block_size;
}

// the index of entry (i, j) of a skewed 64 x 64 matrix
fn skewed(i: u32, j: u32) -> u32 {
    return i * b2 + ((i + j) & (b2 - 1u));
}

// slot i of round t of the round-robin of n_players, t < n_players - 1: player 0 stays, the others turn
fn round_robin(i: u32, t: u32, n_players: u32) -> u32 {
    // (i - 1 + t) % (n_players - 1), without a division
    let v = i - 1u + t;
    return select(1u + select(v, v - (n_players - 1u), v >= n_players - 1u), 0u, i == 0u);
}

// the blocks of pair w in round t: x for the rows 0:block_size of its submatrix, y for the others
fn pair_blocks(w: u32, t: u32) -> vec2<u32> {
    return vec2<u32>(round_robin(w, t, step.n_blocks), round_robin(step.n_blocks - 1u - w, t, step.n_blocks));
}

// the row of A of index l of the submatrix of a pair of blocks
fn pair_row(blocks: vec2<u32>, l: u32) -> u32 {
    return select(blocks.y * block_size + l - block_size, blocks.x * block_size + l, l < block_size);
}

// whether the sweep before this one rotated, and d_max, read by every invocation (barriers). Both with
// workgroupUniformLoad, so that the result is uniform and a barrier after a test of it is in uniform control flow, as
// Chrome's WGSL compiler requires
fn read_state(lid: u32) -> vec2<f32> {
    if (lid == 0u) {
        s[0] = select(f32(atomicLoad(&state[step.sweep])), 1.0, step.sweep == 0u);
        s[1] = bitcast<f32>(atomicLoad(&state[0]));
    }
    let previous_rotated = workgroupUniformLoad(&s[0]);
    let d_max = workgroupUniformLoad(&s[1]);
    // every invocation has read s[1] before s is written
    workgroupBarrier();
    return vec2<f32>(previous_rotated, d_max);
}

// entries (i, k), (i, k + 8), (i, k + 16), (i, k + 24) of s, and of r; the same down a column
fn s_row(i: u32, k: u32) -> vec4<f32> {
    return vec4<f32>(s[skewed(i, k)], s[skewed(i, k + 8u)], s[skewed(i, k + 16u)], s[skewed(i, k + 24u)]);
}

fn s_col(k: u32, j: u32) -> vec4<f32> {
    return vec4<f32>(s[skewed(k, j)], s[skewed(k + 8u, j)], s[skewed(k + 16u, j)], s[skewed(k + 24u, j)]);
}

fn r_col(k: u32, j: u32) -> vec4<f32> {
    return vec4<f32>(r[skewed(k, j)], r[skewed(k + 8u, j)], r[skewed(k + 16u, j)], r[skewed(k + 24u, j)]);
}

fn set_s_row(i: u32, k: u32, x: vec4<f32>) {
    s[skewed(i, k)] = x.x;
    s[skewed(i, k + 8u)] = x.y;
    s[skewed(i, k + 16u)] = x.z;
    s[skewed(i, k + 24u)] = x.w;
}

fn set_s_col(k: u32, j: u32, x: vec4<f32>) {
    s[skewed(k, j)] = x.x;
    s[skewed(k + 8u, j)] = x.y;
    s[skewed(k + 16u, j)] = x.z;
    s[skewed(k + 24u, j)] = x.w;
}

fn set_r_col(k: u32, j: u32, x: vec4<f32>) {
    r[skewed(k, j)] = x.x;
    r[skewed(k + 8u, j)] = x.y;
    r[skewed(k + 16u, j)] = x.z;
    r[skewed(k + 24u, j)] = x.w;
}

// A, symmetrized and padded, vt = I and d_max
@compute @workgroup_size(wg_size)
fn jacobi_init(
    @builtin(workgroup_id) wid: vec3u,
    @builtin(num_workgroups) nwg: vec3u,
    @builtin(local_invocation_index) lid: u32,
) {
    let k = (wid.y * nwg.x + wid.x) * wg_size + lid;
    let m = n_pad();
    if (k >= m * m) {
        return;
    }
    let row = k / m;
    let col = k % m;
    var x = 0.0;
    if (row < step.n && col < step.n) {
        x = 0.5 * (input[row * step.input_stride + col] + input[col * step.input_stride + row]);
    }
    a[k] = x;
    vt[k] = select(0.0, 1.0, row == col);
    // the bits of nonnegative floats increase with them
    if (row == col) {
        atomicMax(&state[0], bitcast<u32>(max(x, 0.0)));
    }
}

// one workgroup per pair: R of its submatrix. 8 invocations per rotation, invocation lane of them over the entries
// lane + 8 e of the rows and columns of the rotation
@compute @workgroup_size(wg_size)
fn jacobi_local(@builtin(workgroup_id) wid: vec3u, @builtin(local_invocation_index) lid: u32) {
    let state_read = read_state(lid);
    if (state_read.x == 0.0) {
        return;
    }
    let smallest = eps * state_read.y;
    let w = wid.x;
    let m = n_pad();
    let blocks = pair_blocks(w, step.round);
    for (var k = lid; k < b2 * b2; k += wg_size) {
        let i = k / b2;
        let j = k % b2;
        s[skewed(i, j)] = a[pair_row(blocks, i) * m + pair_row(blocks, j)];
        r[skewed(i, j)] = select(0.0, 1.0, i == j);
    }
    workgroupBarrier();
    let pair = lid / 8u;
    let lane = lid % 8u;
    var any_rotation = false;
    for (var sweep = 0u; sweep < local_sweeps; sweep++) {
        for (var t = 0u; t + 1u < b2; t++) {
            let p = round_robin(pair, t, b2);
            let q = round_robin(b2 - 1u - pair, t, b2);
            let app = s[skewed(p, p)];
            let aqq = s[skewed(q, q)];
            let apq = s[skewed(p, q)];
            // G&VL's sym.schur2, the rotation that zeroes a_pq
            var c = 1.0;
            var sn = 0.0;
            if (abs(apq) > max(eps * sqrt(abs(app * aqq)), smallest)) {
                let tau = (aqq - app) / (2.0 * apq);
                let tn = select(-1.0, 1.0, tau >= 0.0) / (abs(tau) + sqrt(1.0 + tau * tau));
                c = 1.0 / sqrt(1.0 + tn * tn);
                sn = tn * c;
                any_rotation = true;
            }
            // every invocation has read the entries of its rotation
            workgroupBarrier();
            // rows p and q
            let p0 = s_row(p, lane);
            let p1 = s_row(p, lane + 32u);
            let q0 = s_row(q, lane);
            let q1 = s_row(q, lane + 32u);
            set_s_row(p, lane, c * p0 - sn * q0);
            set_s_row(p, lane + 32u, c * p1 - sn * q1);
            set_s_row(q, lane, sn * p0 + c * q0);
            set_s_row(q, lane + 32u, sn * p1 + c * q1);
            workgroupBarrier();
            // columns p and q of the submatrix and of R
            let sp0 = s_col(lane, p);
            let sp1 = s_col(lane + 32u, p);
            let sq0 = s_col(lane, q);
            let sq1 = s_col(lane + 32u, q);
            let rp0 = r_col(lane, p);
            let rp1 = r_col(lane + 32u, p);
            let rq0 = r_col(lane, q);
            let rq1 = r_col(lane + 32u, q);
            set_s_col(lane, p, c * sp0 - sn * sq0);
            set_s_col(lane + 32u, p, c * sp1 - sn * sq1);
            set_s_col(lane, q, sn * sp0 + c * sq0);
            set_s_col(lane + 32u, q, sn * sp1 + c * sq1);
            set_r_col(lane, p, c * rp0 - sn * rq0);
            set_r_col(lane + 32u, p, c * rp1 - sn * rq1);
            set_r_col(lane, q, sn * rp0 + c * rq0);
            set_r_col(lane + 32u, q, sn * rp1 + c * rq1);
            workgroupBarrier();
        }
    }
    for (var k = lid; k < b2 * b2; k += wg_size) {
        rotations[w * b2 * b2 + k] = r[skewed(k / b2, k % b2)];
    }
    // whether the workgroup rotated, through s[0], which is no longer used
    if (lid == 0u) {
        s[0] = 0.0;
    }
    workgroupBarrier();
    if (any_rotation) {
        s[0] = 1.0;
    }
    workgroupBarrier();
    if (lid == 0u && s[0] != 0.0) {
        atomicMax(&state[1u + step.sweep], 1u);
    }
}

// the 4 x 4 entries of a 64 x 64 product held by an invocation of the 16 x 16: rows row + 16 i, columns col + 16 j;
// out[j][i] += u[i] v[j] over k for u = rows of x at column k, v = row k of y at the columns
fn s_rows_at(row: u32, k: u32) -> vec4<f32> {
    return vec4<f32>(s[skewed(row, k)], s[skewed(row + 16u, k)], s[skewed(row + 32u, k)], s[skewed(row + 48u, k)]);
}

fn s_cols_at(k: u32, col: u32) -> vec4<f32> {
    return vec4<f32>(s[skewed(k, col)], s[skewed(k, col + 16u)], s[skewed(k, col + 32u)], s[skewed(k, col + 48u)]);
}

fn r_cols_at(k: u32, col: u32) -> vec4<f32> {
    return vec4<f32>(r[skewed(k, col)], r[skewed(k, col + 16u)], r[skewed(k, col + 32u)], r[skewed(k, col + 48u)]);
}

// one workgroup per block: A[X, Y] = R_X^T A[X, Y] R_Y for the (n_blocks / 2)^2 blocks of two pairs, then
// vt[X, cols] = R_X^T vt[X, cols] for the n_blocks / 2 tiles of 64 columns of each pair
@compute @workgroup_size(wg_size)
fn jacobi_update(@builtin(workgroup_id) wid: vec3u, @builtin(local_invocation_index) lid: u32) {
    if (read_state(lid).x == 0.0) {
        return;
    }
    let m = n_pad();
    let n_pairs = step.n_blocks / 2u;
    let is_a = wid.x < n_pairs * n_pairs;
    let index = select(wid.x - n_pairs * n_pairs, wid.x, is_a);
    let x = index / n_pairs;
    let y = index % n_pairs;
    let x_blocks = pair_blocks(x, step.round);
    let y_blocks = pair_blocks(y, step.round);
    // the block: of A, rows of pair x and columns of pair y; of vt, rows of pair x and the columns of tile y
    for (var k = lid; k < b2 * b2; k += wg_size) {
        let i = k / b2;
        let j = k % b2;
        if (is_a) {
            s[skewed(i, j)] = a[pair_row(x_blocks, i) * m + pair_row(y_blocks, j)];
            r[skewed(i, j)] = rotations[y * b2 * b2 + k];
        } else {
            s[skewed(i, j)] = vt[pair_row(x_blocks, i) * m + y * b2 + j];
            r[skewed(i, j)] = rotations[x * b2 * b2 + k];
        }
    }
    workgroupBarrier();
    let row = lid / 16u;
    let col = lid % 16u;
    var t = mat4x4<f32>();
    if (is_a) {
        // T = A[X, Y] R_Y, then into s
        for (var k = 0u; k < b2; k += 2u) {
            let u0 = s_rows_at(row, k);
            let v0 = r_cols_at(k, col);
            let u1 = s_rows_at(row, k + 1u);
            let v1 = r_cols_at(k + 1u, col);
            t += mat4x4<f32>(u0 * v0.x, u0 * v0.y, u0 * v0.z, u0 * v0.w);
            t += mat4x4<f32>(u1 * v1.x, u1 * v1.y, u1 * v1.z, u1 * v1.w);
        }
        workgroupBarrier();
        for (var j = 0u; j < 4u; j++) {
            for (var i = 0u; i < 4u; i++) {
                s[skewed(row + 16u * i, col + 16u * j)] = t[j][i];
            }
        }
        t = mat4x4<f32>();
        for (var k = lid; k < b2 * b2; k += wg_size) {
            r[skewed(k / b2, k % b2)] = rotations[x * b2 * b2 + k];
        }
        workgroupBarrier();
    }
    // R_X^T times the block in s: u = column of R_X at the rows of the tile, that is r(k, rows)
    for (var k = 0u; k < b2; k += 2u) {
        let u0 = r_cols_at(k, row);
        let v0 = s_cols_at(k, col);
        let u1 = r_cols_at(k + 1u, row);
        let v1 = s_cols_at(k + 1u, col);
        t += mat4x4<f32>(u0 * v0.x, u0 * v0.y, u0 * v0.z, u0 * v0.w);
        t += mat4x4<f32>(u1 * v1.x, u1 * v1.y, u1 * v1.z, u1 * v1.w);
    }
    for (var i = 0u; i < 4u; i++) {
        let out_row = pair_row(x_blocks, row + 16u * i);
        for (var j = 0u; j < 4u; j++) {
            if (is_a) {
                a[out_row * m + pair_row(y_blocks, col + 16u * j)] = t[j][i];
            } else {
                vt[out_row * m + y * b2 + col + 16u * j] = t[j][i];
            }
        }
    }
}

// one workgroup: the eigenvalues in descending order and the eigenvectors as rows; the keys of the sort in s, their
// rows as the bits of the floats of r
@compute @workgroup_size(wg_size)
fn jacobi_sort(@builtin(local_invocation_index) lid: u32) {
    let m = n_pad();
    for (var k = lid; k < max_sort; k += wg_size) {
        s[k] = select(-3.4e38, a[min(k, m - 1u) * m + min(k, m - 1u)], k < step.n);
        r[k] = bitcast<f32>(k);
    }
    workgroupBarrier();
    // bitonic sort, descending
    for (var size = 2u; size <= max_sort; size *= 2u) {
        for (var stride = size / 2u; stride > 0u; stride /= 2u) {
            for (var k = lid; k < max_sort; k += wg_size) {
                let partner = k ^ stride;
                if (partner > k) {
                    let descending = (k & size) == 0u;
                    let swap = select(s[k] > s[partner], s[k] < s[partner], descending);
                    if (swap) {
                        let key = s[k];
                        s[k] = s[partner];
                        s[partner] = key;
                        let row = r[k];
                        r[k] = r[partner];
                        r[partner] = row;
                    }
                }
            }
            workgroupBarrier();
        }
    }
    let n = step.n;
    for (var k = lid; k < n; k += wg_size) {
        values[k] = s[k];
    }
    for (var k = lid; k < n * n; k += wg_size) {
        let i = k / n;
        let j = k % n;
        vectors[i * step.vectors_stride + j] = vt[bitcast<u32>(r[i]) * m + j];
    }
}
