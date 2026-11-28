// The per-pixel weights of masknmf's lowrank_ring_update from x and its ring model wx (ring_wgsl in _background.py):
// weights[p] = sum_j wx[j, p] x[j, p] / sum_j wx[j, p]^2, 0 where the denominator is 0. x and wx are [n_j, n_pixels],
// one invocation per pixel, indexed as dispatch_grid's 2D grids.

@group(0) @binding(0)
var<storage, read> x: array<f32>;
@group(0) @binding(1)
var<storage, read> wx: array<f32>;
@group(0) @binding(2)
var<storage, read_write> weights: array<f32>;

override n_pixels: u32;
override n_j: u32;

const wg_size: u32 = 256u;

@compute @workgroup_size(wg_size)
fn ring_weights(@builtin(global_invocation_id) gid: vec3u, @builtin(num_workgroups) nwg: vec3u) {
    let p = gid.y * nwg.x * wg_size + gid.x;
    if (p >= n_pixels) {
        return;
    }
    var num = 0.0;
    var den = 0.0;
    for (var j = 0u; j < n_j; j++) {
        let s = wx[j * n_pixels + p];
        num = fma(s, x[j * n_pixels + p], num);
        den = fma(s, s, den);
    }
    weights[p] = select(0.0, num / den, den != 0.0);
}
