// out = A B^T, A [M, K] and B [N, K] row-major as in gemm_nt.wgsl, one invocation per element of out: the dot product
// of a row of A and a row of B, every operand read from the storage buffers. Nothing that an invocation reads is
// shared with the other invocations of its workgroup, except through the caches.

@group(0) @binding(0)
var<storage, read> a: array<f32>;
@group(0) @binding(1)
var<storage, read> b: array<f32>;
@group(0) @binding(2)
var<storage, read_write> out: array<f32>;

override M: u32;
override N: u32;
override K: u32;

@compute @workgroup_size(16, 16)
fn gemm_nt_naive(@builtin(global_invocation_id) gid: vec3u) {
    let m = gid.y;
    let n = gid.x;
    if (m >= M || n >= N) {
        return;
    }
    var sum = 0.0;
    for (var k = 0u; k < K; k++) {
        sum = fma(a[m * K + k], b[n * K + k], sum);
    }
    out[m * N + n] = sum;
}
