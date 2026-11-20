// x[t] -= coefficients . basis[t] for the frames t < n_frames of each trace: the spline trend of masknmf's
// MaximinSplineDetrend, basis @ coeffs, subtracted from the traces as maximin.wgsl reads them, in rows
// [n_traces, n_frames_padded] or with tiled in the compressor's tiles (see TILE_WIDTH in _motion_correction.py), whole
// rows of the tiled movie per call. One invocation per value of the traces of the call, in the order of the values in
// memory.

@group(0) @binding(0)
var<storage, read_write> traces: array<f32>;
// [traces of the call, 4 n_vec4]
@group(0) @binding(1)
var<storage, read> coefficients: array<vec4<f32>>;
// [n_vec4, n_frames] the vec4s of the basis, those of a vec4 index for consecutive frames next to each other: the
// invocations of consecutive frames load consecutive vec4s
@group(0) @binding(2)
var<storage, read> basis: array<vec4<f32>>;
// x: traces of the call, y: its first trace; a uniform since it changes with the calls
@group(0) @binding(3)
var<uniform> sizes: vec4<u32>;

override n_frames: u32;
override n_frames_padded: u32;
override n_vec4: u32;
override tiled: bool;
// pixels of a row of the tiled movie and its tiles
override width: u32 = 1u;
override n_tiles: u32 = 1u;

const wg_size: u32 = 256u;
const tile_width: u32 = 16u;

// invocations indexed as dispatch_grid's 2D grids
@compute @workgroup_size(wg_size)
fn subtract_trend(@builtin(global_invocation_id) gid: vec3u, @builtin(num_workgroups) nwg: vec3u) {
    let e = gid.y * nwg.x * wg_size + gid.x;
    var trace: u32;
    var t: u32;
    var address: u32;
    if (tiled) {
        let tile = e / (tile_width * n_frames);
        let col = (tile % n_tiles) * tile_width + e % tile_width;
        if (col >= width) {
            return;
        }
        trace = (tile / n_tiles) * width + col;
        t = (e / tile_width) % n_frames;
        address = (sizes.y / width) * n_tiles * n_frames * tile_width + e;
    } else {
        trace = e / n_frames_padded;
        t = e % n_frames_padded;
        address = sizes.y * n_frames_padded + e;
    }
    if (trace >= sizes.x || t >= n_frames) {
        return;
    }

    var trend = 0.0;
    for (var k = 0u; k < n_vec4; k++) {
        trend += dot(coefficients[trace * n_vec4 + k], basis[k * n_frames + t]);
    }
    traces[address] -= trend;
}
