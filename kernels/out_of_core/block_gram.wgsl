// The Gram matrices of the blocks of the out-of-core compression, summed over the chunks of a read of the movie: for
// each block b and pixels i, j of b, gram[b][i, j] += sum over the frames t of a chunk of frames[t, i] frames[t, j].
// The frames are less the offset, the template of the motion correction, so that the products are small. They are in
// a ring buffer of ring_frames slots, frame t of the movie at slot t % ring_frames, in bands of rows (FrameBands in
// _bands.py): a dispatch takes the blocks whose first rows are in band A, which reach at most into the next band B
// (see ring_value4). With chunk.z = 1 the products are subtracted instead, for the trend (see TrendSums in _trend.py).
//
// The pixels of a block are numbered row by row, and padded with zeros to a multiple of 64. A block has n_tiles tiles
// of 64 pixels, and its Gram matrix the n_tiles (n_tiles + 1) / 2 tile pairs (ti, tj) with ti <= tj, stored as
// [n_blocks, n_pairs, 64, 64], pair tj (tj + 1) / 2 + ti. One workgroup per tile pair and block, workgroup_id (pair,
// block). Each invocation accumulates a 4 x 4 register tile: rows 4 u:4 u + 4 of tile ti and columns 4 v:4 v + 4 of
// tile tj, u = local_invocation_index / 16 and v = local_invocation_index % 16. The frames go through workgroup memory
// 16 at a time, and the products of each 16 frames are summed first, then added to the sums of the call.
//
// The sums of the call are added to gram in float32. FirstRead adds gram to float64 sums on the host and clears it
// after a few calls, so that the rounding of these additions stays at that of float64 sums of the calls.

// [ring_frames, rows of the band, width] each: the rows band.x:band.y of the slots of the ring buffer (band A), and the
// rows band.y:band.z (band B)
@group(0) @binding(0)
var<storage, read> frames_a: array<f32>;
@group(0) @binding(6)
var<storage, read> frames_b: array<f32>;
// the first row and the first column of each block
@group(0) @binding(2)
var<storage, read> block_origins: array<vec2<u32>>;
// [n_blocks, n_pairs, 64, 64]
@group(0) @binding(3)
var<storage, read_write> gram: array<vec4<f32>>;
// x: the first frame of the chunk in the movie, y: the frames of the chunk, z: 1 to subtract the products
@group(0) @binding(5)
var<uniform> chunk: vec4<u32>;
// x: the first row of band A, y: its end row and the first row of band B, z: the end row of band B, w: the first
// block of the dispatch
@group(0) @binding(7)
var<uniform> band: vec4<u32>;

override width: u32;
override ring_frames: u32;
override block_height: u32;
// a multiple of 4
override block_width: u32;
override n_tiles: u32 = (block_height * block_width + 63u) / 64u;
override n_pairs: u32 = n_tiles * (n_tiles + 1u) / 2u;

const tile: u32 = 64u;
const frames_per_step: u32 = 16u;

// the frames of a step, 16 vec4s of pixels per frame, for the rows (tile ti) and the columns (tile tj)
var<workgroup> row_pixels: array<vec4<f32>, 256>;
var<workgroup> column_pixels: array<vec4<f32>, 256>;

// the values of the columns column:column + 4 of row of the frame in slot of the ring buffer, from band A or band B
fn ring_value4(slot: u32, row: u32, column: u32) -> vec4<f32> {
    if (row < band.y) {
        let i = (slot * (band.y - band.x) + row - band.x) * width + column;
        return vec4<f32>(frames_a[i], frames_a[i + 1u], frames_a[i + 2u], frames_a[i + 3u]);
    }
    let i = (slot * (band.z - band.y) + row - band.y) * width + column;
    return vec4<f32>(frames_b[i], frames_b[i + 1u], frames_b[i + 2u], frames_b[i + 3u]);
}

// the 4 pixels pixel:pixel + 4 of the block at origin in frame t of the chunk, 0 beyond the frames and the pixels
fn load_pixels(t: u32, origin: vec2<u32>, pixel: u32) -> vec4<f32> {
    if (t >= chunk.y || pixel >= block_height * block_width) {
        return vec4<f32>();
    }
    let row = origin.x + pixel / block_width;
    let column = origin.y + pixel % block_width;
    return ring_value4((chunk.x + t) % ring_frames, row, column);
}

// the tiles (ti, tj) of pair = tj (tj + 1) / 2 + ti, ti <= tj
fn get_tile_pair(pair: u32) -> vec2<u32> {
    var tj = u32((sqrt(8.0 * f32(pair) + 1.0) - 1.0) * 0.5);
    if ((tj + 1u) * (tj + 2u) / 2u <= pair) {
        tj += 1u;
    }
    if (tj * (tj + 1u) / 2u > pair) {
        tj -= 1u;
    }
    return vec2<u32>(pair - tj * (tj + 1u) / 2u, tj);
}

@compute @workgroup_size(256)
fn block_gram(@builtin(workgroup_id) wid: vec3<u32>, @builtin(local_invocation_index) lid: u32) {
    let pair = wid.x;
    let block = band.w + wid.y;
    let tiles = get_tile_pair(pair);
    let ti = tiles.x;
    let tj = tiles.y;
    let origin = block_origins[block];
    let u = lid / 16u;
    let v = lid % 16u;
    // the frame and the 4 pixels that this invocation loads in each step
    let load_frame = lid / 16u;
    let load_slot = lid % 16u;

    let sign = select(1.0, -1.0, chunk.z == 1u);
    var sum0 = vec4<f32>();
    var sum1 = vec4<f32>();
    var sum2 = vec4<f32>();
    var sum3 = vec4<f32>();
    for (var first = 0u; first < chunk.y; first += frames_per_step) {
        row_pixels[lid] = load_pixels(first + load_frame, origin, ti * tile + 4u * load_slot);
        column_pixels[lid] = sign * load_pixels(first + load_frame, origin, tj * tile + 4u * load_slot);
        workgroupBarrier();
        var step0 = vec4<f32>();
        var step1 = vec4<f32>();
        var step2 = vec4<f32>();
        var step3 = vec4<f32>();
        for (var k = 0u; k < frames_per_step; k++) {
            let a = row_pixels[k * 16u + u];
            let b = column_pixels[k * 16u + v];
            step0 = fma(vec4<f32>(a.x), b, step0);
            step1 = fma(vec4<f32>(a.y), b, step1);
            step2 = fma(vec4<f32>(a.z), b, step2);
            step3 = fma(vec4<f32>(a.w), b, step3);
        }
        sum0 += step0;
        sum1 += step1;
        sum2 += step2;
        sum3 += step3;
        workgroupBarrier();
    }

    let base = (block * n_pairs + pair) * tile * tile / 4u;
    let index0 = base + (4u * u) * (tile / 4u) + v;
    let index1 = index0 + tile / 4u;
    let index2 = index1 + tile / 4u;
    let index3 = index2 + tile / 4u;
    gram[index0] += sum0;
    gram[index1] += sum1;
    gram[index2] += sum2;
    gram[index3] += sum3;
}
