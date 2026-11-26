// masknmf's interpolate_to_border of the corrected frames of a chunk (register_frames_rigid, not with
// interpolate_to_border false: register_frames_pwrigid), and their mean over the frames (compute_template: np.mean of
// the corrected frames, a sum in float32 in the order of the frames divided by the number of frames). The frames of the
// chunk come in parts, float32 in tiles (apply_rigid_shifts.wgsl or apply_pwrigid_shifts.wgsl with float_output):
// sums[p] holds the sum of pixel p over the parts so far, and after the last part means[part.w + p] = sums[p] /
// n_chunk. One invocation per pixel.
//
// interpolate_to_border with the shift (s0, s1) of a frame: row y is replaced if s0 > 0 and y <= s0, or if s0 < 0 and
// y >= s0 + height, by row fix(s0 + sign(s0)) (negative: from the end) of the corrected frame; then column x likewise
// with s1 and width. A replaced row takes the row of the corrected frame with its columns as they were before the
// columns were replaced.

// the corrected frames of the part in tiles: pixel (y, x) of frame t at ((y n_tiles + x / 16) tile_frames + t) 16 +
// x % 16
@group(0) @binding(0)
var<storage, read> tiles: array<f32>;
// the shifts of the frames of the chunk
@group(0) @binding(1)
var<storage, read> shifts: array<vec2<f32>>;
@group(0) @binding(2)
var<storage, read_write> sums: array<f32>;
@group(0) @binding(3)
var<storage, read_write> means: array<f32>;
// x: frames of the part, y: the first of them in the chunk, z: 1 for the last part, w: the first value in means
@group(0) @binding(4)
var<uniform> part: vec4<u32>;

override height: u32;
override width: u32;
// frames of the chunk
override n_chunk: u32;
// frames of the layout of the tiles, at least those of a part
override tile_frames: u32;
override interpolate_to_border: bool = true;
override wg_size: u32;
override n_tiles: u32 = (width + tile_width - 1u) / tile_width;

const tile_width: u32 = 16u;

fn tile_value(t: u32, y: u32, x: u32) -> f32 {
    return tiles[((y * n_tiles + x / tile_width) * tile_frames + t) * tile_width + x % tile_width];
}

// the row or column that replaces the border rows or columns of a shift s, fix(s + sign(s)), from the end if negative
fn border_source(s: f32, n: u32) -> u32 {
    let index = i32(trunc(s + sign(s)));
    return u32(select(index, index + i32(n), index < 0));
}

// whether the shift s replaces row or column i of an axis of length n
fn is_border(s: f32, i: u32, n: u32) -> bool {
    return (s >= f32(i) && s > 0.0) || (s + f32(n) <= f32(i) && s < 0.0);
}

// one invocation per pixel, index (wid.y nwg.x + wid.x) wg_size + lid
@compute @workgroup_size(wg_size)
fn chunk_mean(
    @builtin(workgroup_id) wid: vec3u,
    @builtin(num_workgroups) nwg: vec3u,
    @builtin(local_invocation_index) lid: u32,
) {
    let p = (wid.y * nwg.x + wid.x) * wg_size + lid;
    if (p >= height * width) {
        return;
    }
    let y = p / width;
    let x = p % width;
    var total = 0.0;
    if (part.y > 0u) {
        total = sums[p];
    }
    for (var t = 0u; t < part.x; t++) {
        var value = tile_value(t, y, x);
        if (interpolate_to_border) {
            let s = shifts[part.y + t];
            if (is_border(s.x, y, height)) {
                value = tile_value(t, border_source(s.x, height), x);
            } else if (is_border(s.y, x, width)) {
                value = tile_value(t, y, border_source(s.y, width));
            }
        }
        total += value;
    }
    if (part.z == 1u) {
        means[part.w + p] = total / f32(n_chunk);
    } else {
        sums[p] = total;
    }
}
