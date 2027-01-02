// The temporal components of the blocks of the out-of-core compression for a chunk of frames, in the second read of
// the movie: v[f, row_ptr[b] + r] = sum over the pixels i of block b of e_b[r, i] z[f, i], with the normalized frames
// z[f, i] = (frames[f, i] - mean[i] - trend[f, i]) inverse_std[i], the frames less the offset. With trend, trend[f, i]
// is the sum over j < 4 of trend_basis[f][j] coefficients[trend_rows[f] + j, i], masknmf's trend of the values less
// offset: the basis has 4 nonzero functions at each frame, and coefficients holds those of the chunk. Without trend,
// trend[f, i] is 0. The rows e_b of all blocks are stored one after the other, n_tiles * 64 values each, block b from
// row row_ptr[b] to row_ptr[b + 1]. The output is [n_frames, n_rows], a frame per row, so that the chunks of a movie
// follow each other in a file.
//
// One workgroup per 64 frames and block, workgroup_id (frame group, block). Invocation (frame, group), frame =
// local_invocation_index % 64 and group = local_invocation_index / 64, sums rows group, group + 4, ... of its frame.
// The normalized frames and the rows e_b go through workgroup memory 64 pixels at a time. The frames are in bands of
// rows (FrameBands in _bands.py): a dispatch takes the blocks whose first rows are in band A, which reach at most into
// the next band B.

// [slots, rows of the band, width] each, the frames of the chunk less the offset in the slots 0:n_frames: the rows
// band.x:band.y (band A), and the rows band.y:band.z (band B)
@group(0) @binding(0)
var<storage, read> frames_a: array<f32>;
@group(0) @binding(1)
var<storage, read> frames_b: array<f32>;
// [height, width] each
@group(0) @binding(2)
var<storage, read> mean: array<f32>;
@group(0) @binding(3)
var<storage, read> inverse_std: array<f32>;
// the first row and the first column of each block
@group(0) @binding(4)
var<storage, read> block_origins: array<vec2<u32>>;
// [n_blocks + 1]
@group(0) @binding(5)
var<storage, read> row_ptr: array<u32>;
// [n_rows, n_tiles * 64]
@group(0) @binding(6)
var<storage, read> rows: array<f32>;
// [n_frames, n_rows]
@group(0) @binding(7)
var<storage, read_write> v: array<f32>;
// [n_frames], the values of the 4 nonzero functions of the basis of the trend at each frame of the chunk
@group(0) @binding(8)
var<storage, read> trend_basis: array<vec4<f32>>;
// [n_frames], the row of coefficients of the first of these functions
@group(0) @binding(9)
var<storage, read> trend_rows: array<u32>;
// [functions of the chunk, height, width]
@group(0) @binding(10)
var<storage, read> coefficients: array<f32>;
// x: the first row of band A, y: its end row and the first row of band B, z: the end row of band B, w: the first
// block of the dispatch
@group(0) @binding(11)
var<uniform> band: vec4<u32>;

override height: u32;
override width: u32;
// the frames of the chunk
override n_frames: u32;
override n_rows: u32;
override block_height: u32;
override block_width: u32;
override n_tiles: u32 = (block_height * block_width + 63u) / 64u;
override trend: bool = false;

const tile: u32 = 64u;
// the rows of a block, at most 28: 7 per invocation
const max_rows_per_invocation: u32 = 7u;

// [pixel, frame] of the normalized frames of the tile
var<workgroup> z_tile: array<f32, 4096>;
// [row, pixel] of the rows of the tile, at most 28 rows
var<workgroup> rows_tile: array<f32, 1792>;

// the value of column of row of frame t of the chunk, from band A or band B
fn frame_value(t: u32, row: u32, column: u32) -> f32 {
    if (row < band.y) {
        return frames_a[(t * (band.y - band.x) + row - band.x) * width + column];
    }
    return frames_b[(t * (band.z - band.y) + row - band.y) * width + column];
}

@compute @workgroup_size(256)
fn block_projection(@builtin(workgroup_id) wid: vec3<u32>, @builtin(local_invocation_index) lid: u32) {
    let block = band.w + wid.y;
    let first_frame = wid.x * tile;
    let origin = block_origins[block];
    let first_row = row_ptr[block];
    let n_block_rows = row_ptr[block + 1u] - first_row;
    let frame = lid % tile;
    let group = lid / tile;

    var sums: array<f32, 7>;
    for (var tile_index = 0u; tile_index < n_tiles; tile_index++) {
        // the normalized values of the 64 pixels in the 64 frames, 16 per invocation
        for (var load = lid; load < tile * tile; load += 256u) {
            let p = tile_index * tile + load / tile;
            let t = first_frame + load % tile;
            var value = 0.0;
            if (t < n_frames && p < block_height * block_width) {
                let pixel_row = origin.x + p / block_width;
                let pixel_column = origin.y + p % block_width;
                let index = pixel_row * width + pixel_column;
                value = frame_value(t, pixel_row, pixel_column) - mean[index];
                if (trend) {
                    let row = trend_rows[t] * height * width + index;
                    let c = vec4<f32>(
                        coefficients[row],
                        coefficients[row + height * width],
                        coefficients[row + 2u * height * width],
                        coefficients[row + 3u * height * width],
                    );
                    value -= dot(trend_basis[t], c);
                }
                value *= inverse_std[index];
            }
            z_tile[load] = value;
        }
        // the rows of the block for the 64 pixels
        for (var load = lid; load < n_block_rows * tile; load += 256u) {
            let r = load / tile;
            rows_tile[load] = rows[(first_row + r) * n_tiles * tile + tile_index * tile + load % tile];
        }
        workgroupBarrier();
        // the products of the 64 pixels, pixel by pixel, with the value of the frame read once per pixel, in 7
        // accumulators of their own so that they stay in registers; the pixels of each row in their order. The rows
        // from n_block_rows on get products of other values of rows_tile, which are not kept
        var s0 = 0.0;
        var s1 = 0.0;
        var s2 = 0.0;
        var s3 = 0.0;
        var s4 = 0.0;
        var s5 = 0.0;
        var s6 = 0.0;
        for (var p = 0u; p < tile; p++) {
            let z = z_tile[p * tile + frame];
            s0 = fma(rows_tile[group * tile + p], z, s0);
            s1 = fma(rows_tile[(group + 4u) * tile + p], z, s1);
            s2 = fma(rows_tile[(group + 8u) * tile + p], z, s2);
            s3 = fma(rows_tile[(group + 12u) * tile + p], z, s3);
            s4 = fma(rows_tile[(group + 16u) * tile + p], z, s4);
            s5 = fma(rows_tile[(group + 20u) * tile + p], z, s5);
            s6 = fma(rows_tile[(group + 24u) * tile + p], z, s6);
        }
        sums[0] += s0;
        sums[1] += s1;
        sums[2] += s2;
        sums[3] += s3;
        sums[4] += s4;
        sums[5] += s5;
        sums[6] += s6;
        workgroupBarrier();
    }
    let t = first_frame + frame;
    if (t < n_frames) {
        for (var j = 0u; j < max_rows_per_invocation; j++) {
            let r = group + 4u * j;
            if (r < n_block_rows) {
                v[t * n_rows + first_row + r] = sums[j];
            }
        }
    }
}
