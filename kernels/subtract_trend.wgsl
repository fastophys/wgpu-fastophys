// x[t] -= coefficients . basis[t] for the frames t < n_frames of each trace: the spline trend of masknmf's
// MaximinSplineDetrend, basis @ coeffs, subtracted from the traces as maximin.wgsl reads them, in rows
// [n_traces, n_frames_padded] or with tiled in the compressor's tiles (see TILE_WIDTH in core/_tiles.py), whole
// rows of the tiled movie per call. The traces are float32 values, or with int16_values (tiled only) int16 values two
// per u32 (the one of the even index in the low 16 bits) to which offset is added: the detrended values replace them,
// rounded to int16, with no offset. One invocation per value of the traces of the call, in the order of the values in
// memory, or with int16_values per two values, the two of a u32.

@group(0) @binding(0)
var<storage, read_write> traces: array<u32>;
// [traces of the call, 4 n_vec4]
@group(0) @binding(1)
var<storage, read> coefficients: array<vec4<f32>>;
// [n_frames, 2] the values of the basis at each frame in its vec4 groups: the group frame_groups[t].x and the next one,
// 0 beyond the functions of the frame, consecutive frames next to each other
@group(0) @binding(2)
var<storage, read> basis: array<vec4<f32>>;
// x: traces of the call, y: its first trace; a uniform since it changes with the calls
@group(0) @binding(3)
var<uniform> sizes: vec4<u32>;
// [n_frames] the vec4 groups of the functions that can be nonzero at each frame, [first, last): a B-spline basis of
// degree 3 has 4 functions first(t):first(t) + 4 at frame t (de Boor's algorithm), so 1 or 2 vec4s
@group(0) @binding(4)
var<storage, read> frame_groups: array<vec2<u32>>;

override n_frames: u32;
override n_frames_padded: u32;
override n_vec4: u32;
override tiled: bool;
// pixels of a row of the tiled movie and its tiles
override width: u32 = 1u;
override n_tiles: u32 = 1u;
override int16_values: bool = false;
// added to the int16 values that the call reads
override offset: f32 = 0.0;

const wg_size: u32 = 256u;
const tile_width: u32 = 16u;

// value e of the traces of the call: its trace, its frame and its index in traces, or trace sizes.x beyond the
// traces of the call, their frames or the columns of the tiles
struct Value {
    trace: u32,
    t: u32,
    address: u32,
}

fn get_value(e: u32) -> Value {
    if (tiled) {
        let tile = e / (tile_width * n_frames);
        let col = (tile % n_tiles) * tile_width + e % tile_width;
        let t = (e / tile_width) % n_frames;
        let address = (sizes.y / width) * n_tiles * n_frames * tile_width + e;
        if (col >= width) {
            return Value(sizes.x, t, address);
        }
        return Value((tile / n_tiles) * width + col, t, address);
    }
    let t = e % n_frames_padded;
    if (t >= n_frames) {
        return Value(sizes.x, t, sizes.y * n_frames_padded + e);
    }
    return Value(e / n_frames_padded, t, sizes.y * n_frames_padded + e);
}

// coefficients . basis[t] of a trace, as the sum over all vec4s in order: the sum over the vec4s of frame_groups, since
// the other vec4s of the basis are zero and add +0 or -0 to the sum (finite coefficients). The sum starts at +0, so it
// is never -0, and adding a zero leaves +0 and every other value as it is
fn trend(trace: u32, t: u32) -> f32 {
    let groups = frame_groups[t];
    var sum = 0.0;
    for (var k = groups.x; k < groups.y; k++) {
        sum += dot(coefficients[trace * n_vec4 + k], basis[2u * t + k - groups.x]);
    }
    return sum;
}

// the value rounded to int16, in the low 16 bits
fn int16_bits(value: f32) -> u32 {
    return u32(i32(clamp(round(value), -32768.0, 32767.0))) & 0xffffu;
}

// invocations indexed as dispatch_grid's 2D grids
@compute @workgroup_size(wg_size)
fn subtract_trend(@builtin(global_invocation_id) gid: vec3u, @builtin(num_workgroups) nwg: vec3u) {
    let e = gid.y * nwg.x * wg_size + gid.x;
    if (int16_values) {
        // the two values of a u32, of one frame and adjacent columns of a tile; a column beyond the tiles stays 0
        let low = get_value(2u * e);
        let high = get_value(2u * e + 1u);
        if (low.trace >= sizes.x && high.trace >= sizes.x) {
            return;
        }
        let word = traces[low.address / 2u];
        var bits = 0u;
        if (low.trace < sizes.x) {
            bits = int16_bits(f32(i32(word << 16u) >> 16u) + offset - trend(low.trace, low.t));
        }
        if (high.trace < sizes.x) {
            bits |= int16_bits(f32(i32(word) >> 16u) + offset - trend(high.trace, high.t)) << 16u;
        }
        traces[low.address / 2u] = bits;
        return;
    }
    let value = get_value(e);
    if (value.trace >= sizes.x) {
        return;
    }
    traces[value.address] = bitcast<u32>(bitcast<f32>(traces[value.address]) - trend(value.trace, value.t));
}
