// The traces of a region of the field of view for the compression tab of the browser version (RegionTraces of
// js/src/compress/region_traces.js), one invocation per frame, indexed as dispatch_grid's 2D grids.
//
// region_means: means[first_frame + f] = the mean over the pixels of the region of frame f of a chunk of motion
// corrected rows, in the values of the movie. The rows hold the values rounded to int16 minus offset, two per u32: the
// first 16 bits are the value of the even column, the second 16 bits the value of the odd column (int16_rows of
// apply_pwrigid_shifts.wgsl).
//
// weighted_rows: region_trace[first_value + t] = region_base[t] + the constant of the dispatch + the sum over the terms
// j of the dispatch of weights[j] matrix[components[j], t], matrix V or the traces of the signals, rows of
// n_frames_padded values.

// the rows of the band of the frames of a chunk, [frames, rows of the band, ceil(width / 2)]
@group(0) @binding(0)
var<storage, read> rows: array<u32>;
// for each pixel of the region, two times its u32 in a frame of rows, plus 1 in an odd column
@group(0) @binding(1)
var<storage, read> pixel_words: array<u32>;
// the mean of each frame of the movie, [n_frames]
@group(0) @binding(2)
var<storage, read_write> means: array<f32>;
// uniforms, since they change with every chunk and region: the frames of the chunk, its first frame in means, the
// pixels of the region, and the u32 of a frame of rows
struct Chunk {
    n_frames: u32,
    first_frame: u32,
    n_pixels: u32,
    words_per_frame: u32,
}
@group(0) @binding(3)
var<uniform> chunk: Chunk;

// the rows: V [rank, n_frames_padded], or the traces of the signals [n_signals, n_frames_padded]
@group(0) @binding(4)
var<storage, read> matrix: array<f32>;
// the row of V and the weight of each term
@group(0) @binding(5)
var<storage, read> components: array<u32>;
@group(0) @binding(6)
var<storage, read> weights: array<f32>;
// the mean and the trend of the region in each frame, and its trace, [n_frames_padded] each
@group(0) @binding(7)
var<storage, read> region_base: array<f32>;
@group(0) @binding(8)
var<storage, read_write> region_trace: array<f32>;
// a row per dispatch, since it changes with every trace: the terms of the dispatch in x, from the term z on, the first
// value of its trace in region_trace in y, and the bits of its constant, an f32, in w
@group(0) @binding(9)
var<uniform> terms: vec4<u32>;

// region_means: the offset subtracted from the values before their rounding (32768 for a uint16 movie)
override offset: f32;
// weighted_rows: the frames, and the frames of a row of V
override n_frames: u32;
override n_frames_padded: u32;

const wg_size: u32 = 64u;
// the values of at most block_pixels pixels add up in an i32 without an overflow
const block_pixels: u32 = 32768u;

@compute @workgroup_size(wg_size)
fn region_means(@builtin(global_invocation_id) gid: vec3u, @builtin(num_workgroups) nwg: vec3u) {
    let frame = gid.y * nwg.x * wg_size + gid.x;
    if (frame >= chunk.n_frames) {
        return;
    }
    let first_word = frame * chunk.words_per_frame;
    // the values with offset added back, of 0 to 65535 for a uint16 movie: their sums in a block fit in an i32, and
    // the sums of the blocks hold no rounding below 2^24
    var total = 0.0;
    for (var block = 0u; block < chunk.n_pixels; block += block_pixels) {
        var sum = 0i;
        for (var i = block; i < min(block + block_pixels, chunk.n_pixels); i++) {
            let entry = pixel_words[i];
            let word = rows[first_word + (entry >> 1u)];
            let bits = select(word & 0xffffu, word >> 16u, (entry & 1u) == 1u);
            sum += (i32(bits << 16u) >> 16u) + i32(offset);
        }
        total += f32(sum);
    }
    means[chunk.first_frame + frame] = total / f32(chunk.n_pixels);
}

@compute @workgroup_size(wg_size)
fn weighted_rows(@builtin(global_invocation_id) gid: vec3u, @builtin(num_workgroups) nwg: vec3u) {
    let t = gid.y * nwg.x * wg_size + gid.x;
    if (t >= n_frames) {
        return;
    }
    var value = 0.0;
    for (var j = terms.z; j < terms.z + terms.x; j++) {
        value += weights[j] * matrix[components[j] * n_frames_padded + t];
    }
    region_trace[terms.y + t] = region_base[t] + bitcast<f32>(terms.w) + value;
}
