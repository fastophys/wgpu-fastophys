// out = A B^T as in gemm_nt_workgroup.wgsl, with a register tile: each workgroup computes a BM x BN tile of out from
// chunks of BK columns of A and B staged in workgroup memory, and each invocation computes a 4 x 4 tile of it in
// registers, acc_i holding the 4 columns of its row i. For each column of a chunk the invocation reads 4 values of A
// and 4 of B from workgroup memory and adds their outer product: 16 FMAs for 8 reads, where gemm_nt_workgroup.wgsl
// does 1 FMA for 2 reads.

@group(0) @binding(0)
var<storage, read> a: array<f32>;
@group(0) @binding(1)
var<storage, read> b: array<f32>;
@group(0) @binding(2)
var<storage, read_write> out: array<f32>;

override M: u32;
override N: u32;
override K: u32;

const BM: u32 = 64u;
const BN: u32 = 64u;
const BK: u32 = 16u;
// 16 x 16 invocations, each 4 x 4 values of out
const wg_size: u32 = 256u;

// the loop that loads a chunk of A also loads the chunk of B
//const_assert BM == BN;

// [k][m] and [k][n]: the 4 rows of an invocation are consecutive, and so are its 4 columns
var<workgroup> a_tile: array<array<f32, BM>, BK>;
var<workgroup> b_tile: array<array<f32, BN>, BK>;

// the columns n:n + 4 of row m of out that are inside it
fn store_row(m: u32, n: u32, x: vec4<f32>) {
    if (m >= M) {
        return;
    }
    for (var j = 0u; j < 4u; j++) {
        if (n + j < N) {
            out[m * N + n + j] = x[j];
        }
    }
}

@compute @workgroup_size(16, 16)
fn gemm_nt_workgroup_register(
    @builtin(workgroup_id) wid: vec3u,
    @builtin(local_invocation_id) lid: vec3u,
    @builtin(local_invocation_index) li: u32,
) {
    let m0 = wid.y * BM;
    let n0 = wid.x * BN;
    // the first row and column of the invocation's 4 x 4 tile in the tile of the workgroup
    let r = 4u * lid.y;
    let c = 4u * lid.x;
    var acc0 = vec4<f32>();
    var acc1 = vec4<f32>();
    var acc2 = vec4<f32>();
    var acc3 = vec4<f32>();
    for (var k0 = 0u; k0 < K; k0 += BK) {
        // the BM x BK values of A and of B of the chunk, 4 of each per invocation, consecutive invocations reading
        // consecutive columns of a row; 0 outside the matrices, read from inside them
        for (var i = 0u; i < BM * BK / wg_size; i++) {
            let e = i * wg_size + li;
            let row = e / BK;
            let kk = e % BK;
            let k = k0 + kk;
            let a_value = a[min(m0 + row, M - 1u) * K + min(k, K - 1u)];
            let b_value = b[min(n0 + row, N - 1u) * K + min(k, K - 1u)];
            a_tile[kk][row] = select(0.0, a_value, m0 + row < M && k < K);
            b_tile[kk][row] = select(0.0, b_value, n0 + row < N && k < K);
        }
        workgroupBarrier();

        for (var kk = 0u; kk < BK; kk++) {
            let a4 = vec4<f32>(a_tile[kk][r], a_tile[kk][r + 1u], a_tile[kk][r + 2u], a_tile[kk][r + 3u]);
            let b4 = vec4<f32>(b_tile[kk][c], b_tile[kk][c + 1u], b_tile[kk][c + 2u], b_tile[kk][c + 3u]);
            acc0 = fma(vec4<f32>(a4.x), b4, acc0);
            acc1 = fma(vec4<f32>(a4.y), b4, acc1);
            acc2 = fma(vec4<f32>(a4.z), b4, acc2);
            acc3 = fma(vec4<f32>(a4.w), b4, acc3);
        }
        workgroupBarrier();
    }

    store_row(m0 + r, n0 + c, acc0);
    store_row(m0 + r + 1u, n0 + c, acc1);
    store_row(m0 + r + 2u, n0 + c, acc2);
    store_row(m0 + r + 3u, n0 + c, acc3);
}
