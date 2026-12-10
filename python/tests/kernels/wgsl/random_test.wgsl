// The kernel of the tests of random.wgsl, which is prepended to it: standard_normal(seed, i) for the indices i of out,
// one value per invocation.

@group(0) @binding(0)
var<storage, read_write> out: array<f32>;

override n: u32;
override seed: u32;

@compute @workgroup_size(256)
fn standard_normals(@builtin(global_invocation_id) gid: vec3u) {
    if (gid.x < n) {
        out[gid.x] = standard_normal(seed, gid.x);
    }
}
