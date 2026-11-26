// out[i, t] standard normal for i < n_used and t < n_cols_used, 0 elsewhere, out is [n_rows, n_cols]
//
// Value index = (first_row + i) n_cols + t of the counter-based generator of random.wgsl, so the result does not depend
// on the dispatch, and the rows of a larger matrix can be drawn in parts.

@group(0) @binding(0)
var<storage, read_write> out: array<f32>;

override n_rows: u32;
override n_cols: u32;
override n_used: u32;
override n_cols_used: u32;
override first_row: u32 = 0u;

@group(0) @binding(1)
var<uniform> seed: u32;

const wg_size: u32 = 256u;

@compute @workgroup_size(wg_size)
fn normal(@builtin(global_invocation_id) gid: vec3u, @builtin(num_workgroups) nwg: vec3u) {
    let index = gid.y * nwg.x * wg_size + gid.x;
    if (index >= n_rows * n_cols) {
        return;
    }
    let i = index / n_cols;
    let t = index % n_cols;
    var value = 0.0;
    if (i < n_used && t < n_cols_used) {
        value = standard_normal(seed, first_row * n_cols + index);
    }
    out[index] = value;
}
