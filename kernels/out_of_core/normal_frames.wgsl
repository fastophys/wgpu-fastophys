// The frames chunk.y:chunk.y + chunk.z of the random matrix of normal.wgsl [n_rows, n_frames_padded] of the ring model
// in VRAM, out [n_rows, n_cols]: out[i, t] is the value of index i n_frames_padded + chunk.y + t of the counter-based
// generator of random.wgsl with the seed chunk.x for i < n_used and t < chunk.z, 0 elsewhere. The index has 32 bits,
// as in normal.wgsl.

@group(0) @binding(0)
var<storage, read_write> out: array<f32>;
// x: the seed, y: the index of the first frame in the movie, z: the frames of the call
@group(0) @binding(1)
var<uniform> chunk: vec4<u32>;

override n_rows: u32;
override n_cols: u32;
override n_used: u32;
// the frames of the movie rounded up to 4, of the indices of the random values
override n_frames_padded: u32;

const wg_size: u32 = 256u;

@compute @workgroup_size(wg_size)
fn normal_frames(@builtin(global_invocation_id) gid: vec3u, @builtin(num_workgroups) nwg: vec3u) {
    let index = gid.y * nwg.x * wg_size + gid.x;
    if (index >= n_rows * n_cols) {
        return;
    }
    let i = index / n_cols;
    let t = index % n_cols;
    var value = 0.0;
    if (i < n_used && t < chunk.z) {
        value = standard_normal(chunk.x, i * n_frames_padded + chunk.y + t);
    }
    out[index] = value;
}
