// The sum and the largest value over the frames of each pixel of integer frames, for the mean and the max projections
// of the raw movie and of the motion corrected movie in the run of the motion correction (MotionCorrectionProjections
// of js/src/motion_correct/motion_correction.js). The frames come in parts, integers of bits bits, signed unless
// unsigned_values: 16-bit integers two per u32 (the one of the even index in the low 16 bits), or 8-bit integers four
// per u32 (the first 8 bits are the value of the index that is a multiple of 4, the next 8 bits the value after it, and
// so on). Value (y, x) of frame t is at index (t height + y) row_stride + x: the raw frames as getRawBytes packs them
// (row_stride width), or the corrected rows of MotionCorrection, int16 values minus offset (row_stride 2 words_per_row
// of apply_rigid_shifts.wgsl), to which offset is added back.
//
// sums[p] and maxima[p] hold the values of the parts so far; the first part of the movie writes them. The sum of a part
// is a float32 sum in the order of its frames, added to sums[p]. One invocation per pixel.
//
// The browser version only.

@group(0) @binding(0)
var<storage, read> values: array<u32>;
@group(0) @binding(1)
var<storage, read_write> sums: array<f32>;
@group(0) @binding(2)
var<storage, read_write> maxima: array<f32>;
// x: frames of the part, y: its first frame in values, z: 1 for the first part of the movie
@group(0) @binding(3)
var<uniform> part: vec4<u32>;

override height: u32;
override width: u32;
// the values of a row in values
override row_stride: u32;
// 16 or 8
override bits: u32 = 16u;
override unsigned_values: bool;
// added to the values: 32768 for the corrected rows of a uint16 movie
override offset: f32 = 0.0;
override wg_size: u32 = 256u;

// value (y, x) of frame t of values
fn frame_value(t: u32, y: u32, x: u32) -> f32 {
    let index = (t * height + y) * row_stride + x;
    if (bits == 8u) {
        let byte = (values[index / 4u] >> ((index % 4u) * 8u)) & 0xffu;
        if (unsigned_values) {
            return f32(byte) + offset;
        }
        return f32(i32(byte << 24u) >> 24u) + offset;
    }
    let word = values[index / 2u];
    let half = select(word & 0xffffu, word >> 16u, (index & 1u) == 1u);
    if (unsigned_values) {
        return f32(half) + offset;
    }
    return f32(i32(half << 16u) >> 16u) + offset;
}

// one invocation per pixel, index (wid.y nwg.x + wid.x) wg_size + lid
@compute @workgroup_size(wg_size)
fn frame_projections(
    @builtin(workgroup_id) wid: vec3u,
    @builtin(num_workgroups) nwg: vec3u,
    @builtin(local_invocation_index) lid: u32,
) {
    let p = (wid.y * nwg.x + wid.x) * wg_size + lid;
    if (p >= height * width || part.x == 0u) {
        return;
    }
    let y = p / width;
    let x = p % width;
    var total = 0.0;
    var largest = frame_value(part.y, y, x);
    for (var t = 0u; t < part.x; t++) {
        let value = frame_value(part.y + t, y, x);
        total += value;
        largest = max(largest, value);
    }
    if (part.z == 1u) {
        sums[p] = total;
        maxima[p] = largest;
    } else {
        sums[p] += total;
        maxima[p] = max(maxima[p], largest);
    }
}
