// The start sketch of the randomized SVD of the blocks of the out-of-core compression, summed over the chunks of a
// read of the movie: for each block b, pixel i of b and column k, sketch[b][i, k] += sum over the frames t of a chunk
// of frames[t, i] omega_b[t, k], and omega_sums[b][k] += sum over the frames t of omega_b[t, k]. The frames are less
// the offset, the template of the motion correction.
//
// omega_b is the random matrix of the compressor in VRAM. block_omega.wgsl writes its values of the frames of the call
// into omega_values, once for each block, so that the tiles of a block do not compute them each.
//
// One workgroup per tile of 64 pixels and block, workgroup_id (tile, block). Invocation (pixel, group), pixel =
// local_invocation_index % 64 and group = local_invocation_index / 64, sums the columns 7 group:7 group + 7 of its
// pixel. The frames, the values of the pixels of the tile and of omega_b, go through workgroup memory 16 at a time. The
// sums of the chunk are added with Kahan's compensation. The new sums go through workgroup memory, so that the compiler
// cannot simplify the compensation (new - old) - added to 0: the NVIDIA compiler reassociates float arithmetic.

// [ring_frames, rows of the band, width] each: the frames in a ring buffer, frame t of the movie at slot
// t % ring_frames, in bands of rows (FrameBands in _bands.py): the rows band.x:band.y (band A) and band.y:band.z (band
// B). A dispatch takes the blocks whose first rows are in band A, which reach at most into band B.
@group(0) @binding(0)
var<storage, read> frames_a: array<f32>;
@group(0) @binding(7)
var<storage, read> frames_b: array<f32>;
// the first row and the first column of each block
@group(0) @binding(2)
var<storage, read> block_origins: array<vec2<u32>>;
// [n_blocks, n_tiles * 64, n_columns]
@group(0) @binding(3)
var<storage, read_write> sketch: array<f32>;
// [n_blocks, n_tiles * 64, n_columns]
@group(0) @binding(4)
var<storage, read_write> sketch_compensation: array<f32>;
// [n_blocks, n_columns] of sums, then [n_blocks, n_columns] of their compensation
@group(0) @binding(5)
var<storage, read_write> omega_sums: array<f32>;
// [n_blocks, n_frames, n_columns], omega_b[t, k] for the frames t of the chunk (block_omega.wgsl)
@group(0) @binding(10)
var<storage, read> omega_values: array<f32>;
// x: the index of the first frame of the chunk in the movie
@group(0) @binding(6)
var<uniform> chunk: vec4<u32>;
// x: the first row of band A, y: its end row and the first row of band B, z: the end row of band B, w: the first
// block of the dispatch
@group(0) @binding(8)
var<uniform> band: vec4<u32>;

override width: u32;
// the frames of the chunk
override n_frames: u32;
override ring_frames: u32;
// the columns of the sketch, at most 28: 28 for the 25 columns of masknmf
override n_columns: u32;
override block_height: u32;
override block_width: u32;
override n_blocks: u32;
override n_tiles: u32 = (block_height * block_width + 63u) / 64u;

const tile: u32 = 64u;
const frames_per_step: u32 = 16u;
// the columns of an invocation: 4 groups of 7 for 28 columns
const columns_per_group: u32 = 7u;

var<workgroup> pixels: array<f32, 1024>;
// the random values of the 16 frames of a step, at most 28 columns
var<workgroup> omega: array<f32, 448>;
var<workgroup> new_sums: array<f32, 2048>;

// the value of column of row of the frame in slot of the ring buffer, from band A or band B
fn ring_value(slot: u32, row: u32, column: u32) -> f32 {
    if (row < band.y) {
        return frames_a[(slot * (band.y - band.x) + row - band.x) * width + column];
    }
    return frames_b[(slot * (band.z - band.y) + row - band.y) * width + column];
}

@compute @workgroup_size(256)
fn block_sketch(@builtin(workgroup_id) wid: vec3<u32>, @builtin(local_invocation_index) lid: u32) {
    let tile_index = wid.x;
    let block = band.w + wid.y;
    let origin = block_origins[block];
    let pixel = lid % tile;
    let group = lid / tile;
    let block_pixel = tile_index * tile + pixel;
    // the sums of the random values, once per block: by the invocations of pixel 0 of tile 0
    let sums_owner = tile_index == 0u && pixel == 0u;
    // the first of the 7 columns of this invocation; the columns from n_columns on get products of other values of
    // omega, which are not kept
    let k0 = group * columns_per_group;

    var sums: array<f32, 7>;
    var omega_totals: array<f32, 7>;
    for (var first = 0u; first < n_frames; first += frames_per_step) {
        // the values of the 64 pixels in the 16 frames, 4 per invocation
        for (var load = lid; load < frames_per_step * tile; load += 256u) {
            let t = first + load / tile;
            let p = tile_index * tile + load % tile;
            var value = 0.0;
            if (t < n_frames && p < block_height * block_width) {
                value = ring_value((chunk.x + t) % ring_frames, origin.x + p / block_width, origin.y + p % block_width);
            }
            pixels[load] = value;
        }
        // the random values of the 16 frames
        for (var load = lid; load < frames_per_step * n_columns; load += 256u) {
            let t = first + load / n_columns;
            let k = load % n_columns;
            var value = 0.0;
            if (t < n_frames) {
                value = omega_values[(block * n_frames + t) * n_columns + k];
            }
            omega[load] = value;
        }
        workgroupBarrier();
        // the products of the 16 frames, frame by frame, with the value of the pixel read once per frame, in 7
        // accumulators of their own so that they stay in registers; the frames of each column in their order
        var s0 = 0.0;
        var s1 = 0.0;
        var s2 = 0.0;
        var s3 = 0.0;
        var s4 = 0.0;
        var s5 = 0.0;
        var s6 = 0.0;
        for (var f = 0u; f < frames_per_step; f++) {
            let value = pixels[f * tile + pixel];
            let row = f * n_columns + k0;
            s0 = fma(value, omega[row], s0);
            s1 = fma(value, omega[row + 1u], s1);
            s2 = fma(value, omega[row + 2u], s2);
            s3 = fma(value, omega[row + 3u], s3);
            s4 = fma(value, omega[row + 4u], s4);
            s5 = fma(value, omega[row + 5u], s5);
            s6 = fma(value, omega[row + 6u], s6);
        }
        sums[0] += s0;
        sums[1] += s1;
        sums[2] += s2;
        sums[3] += s3;
        sums[4] += s4;
        sums[5] += s5;
        sums[6] += s6;
        if (sums_owner) {
            for (var c = 0u; c < columns_per_group; c++) {
                let k = k0 + c;
                if (k < n_columns) {
                    var omega_step = 0.0;
                    for (var f = 0u; f < frames_per_step; f++) {
                        omega_step += omega[f * n_columns + k];
                    }
                    omega_totals[c] += omega_step;
                }
            }
        }
        workgroupBarrier();
    }

    // Kahan's addition of the sums of the chunk, the new sums through workgroup memory
    let base = (block * n_tiles * tile + block_pixel) * n_columns;
    var olds: array<f32, 7>;
    var addeds: array<f32, 7>;
    for (var c = 0u; c < columns_per_group; c++) {
        let k = group * columns_per_group + c;
        if (k < n_columns) {
            olds[c] = sketch[base + k];
            addeds[c] = sums[c] - sketch_compensation[base + k];
            new_sums[lid * 8u + c] = olds[c] + addeds[c];
        }
    }
    workgroupBarrier();
    for (var c = 0u; c < columns_per_group; c++) {
        let k = group * columns_per_group + c;
        if (k < n_columns) {
            let updated = new_sums[lid * 8u + c];
            sketch_compensation[base + k] = (updated - olds[c]) - addeds[c];
            sketch[base + k] = updated;
        }
    }

    // the sums of the random values, by their owners
    workgroupBarrier();
    for (var c = 0u; c < columns_per_group; c++) {
        let k = group * columns_per_group + c;
        if (sums_owner && k < n_columns) {
            let index = block * n_columns + k;
            olds[c] = omega_sums[index];
            addeds[c] = omega_totals[c] - omega_sums[n_blocks * n_columns + index];
            new_sums[lid * 8u + c] = olds[c] + addeds[c];
        }
    }
    workgroupBarrier();
    for (var c = 0u; c < columns_per_group; c++) {
        let k = group * columns_per_group + c;
        if (sums_owner && k < n_columns) {
            let index = block * n_columns + k;
            let updated = new_sums[lid * 8u + c];
            omega_sums[n_blocks * n_columns + index] = (updated - olds[c]) - addeds[c];
            omega_sums[index] = updated;
        }
    }
}
