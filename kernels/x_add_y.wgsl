// x[i] += y[i] for i < n, clipped at 0 if nonneg, one invocation per entry, indexed as dispatch_grid's 2D grids.

@group(0) @binding(0)
var<storage, read_write> x: array<f32>;
@group(0) @binding(1)
var<storage, read> y: array<f32>;
// x: n, a uniform since it changes with the signals
@group(0) @binding(2)
var<uniform> sizes: vec4<u32>;

override nonneg: bool;

const wg_size: u32 = 256u;

@compute @workgroup_size(wg_size)
fn x_add_y(@builtin(global_invocation_id) gid: vec3u, @builtin(num_workgroups) nwg: vec3u) {
    let i = gid.y * nwg.x * wg_size + gid.x;
    if (i >= sizes.x) {
        return;
    }
    var value = x[i] + y[i];
    if (nonneg) {
        value = max(value, 0.0);
    }
    x[i] = value;
}
