// out = A B^T as in gemm_nt_naive.wgsl, each workgroup computing a tile x tile tile of out, one element per invocation,
// from chunks of tile columns of A and B staged in workgroup memory. Each invocation loads one value of the chunk of A
// and one of the chunk of B, consecutive invocations reading consecutive columns, and after a barrier every invocation
// reads the values of its row of A and its column of B from workgroup memory: each value read from the storage buffers
// is used by tile invocations. b_tile is stored transposed, so that the invocations of a row read consecutive values.

@group(0) @binding(0)
var<storage, read> a: array<f32>;
@group(0) @binding(1)
var<storage, read> b: array<f32>;
@group(0) @binding(2)
var<storage, read_write> out: array<f32>;

override M: u32;
override N: u32;
override K: u32;

const tile: u32 = 16u;

// [m][k] and [k][n]
var<workgroup> a_tile: array<array<f32, tile>, tile>;
var<workgroup> b_tile: array<array<f32, tile>, tile>;

@compute @workgroup_size(tile, tile)
fn gemm_nt_workgroup(@builtin(workgroup_id) wid: vec3u, @builtin(local_invocation_id) lid: vec3u) {
    let m0 = wid.y * tile;
    let n0 = wid.x * tile;
    var sum = 0.0;
    for (var k0 = 0u; k0 < K; k0 += tile) {
        // column k of row m0 + lid.y of A and of row n0 + lid.y of B, 0 outside the matrices, read from inside them
        let k = k0 + lid.x;
        let a_row = m0 + lid.y;
        let b_row = n0 + lid.y;
        let a_value = a[min(a_row, M - 1u) * K + min(k, K - 1u)];
        let b_value = b[min(b_row, N - 1u) * K + min(k, K - 1u)];
        a_tile[lid.y][lid.x] = select(0.0, a_value, a_row < M && k < K);
        b_tile[lid.x][lid.y] = select(0.0, b_value, b_row < N && k < K);
        workgroupBarrier();

        for (var kk = 0u; kk < tile; kk++) {
            sum = fma(a_tile[lid.y][kk], b_tile[kk][lid.x], sum);
        }
        workgroupBarrier();
    }

    let m = m0 + lid.y;
    let n = n0 + lid.x;
    if (m < M && n < N) {
        out[m * N + n] = sum;
    }
}
