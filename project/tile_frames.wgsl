// The columns first_column:first_column + width of a chunk [n_chunk_frames, n_rows, source_width] of float32 values
// into the rows first_row: of movie in tiles: the rows of each frame in tiles of tile_width pixels, the frames of each
// tile of a row contiguous, pixel (r, c) of frame t at ((r n_tiles + c / tile_width) n_frames + t) tile_width +
// c % tile_width. The columns beyond the chunk are 0. One invocation per value, adjacent invocations write adjacent
// pixels of a tile.

@group(0) @binding(0)
var<storage, read> frames: array<f32>;
@group(0) @binding(1)
var<storage, read_write> movie: array<f32>;
// x: frames of the chunk, y: its first frame in movie
@group(0) @binding(2)
var<uniform> chunk: vec4<u32>;

// pixels of a row of movie, of a row of the chunk, and the column of the chunk of movie's first column
override width: u32;
override source_width: u32 = width;
override first_column: u32 = 0u;
override n_rows: u32;
// frames of movie
override n_frames: u32;
// the row of movie of the chunk's first row
override first_row: u32 = 0u;

override n_tiles: u32 = (width + tile_width - 1u) / tile_width;

const wg_size: u32 = 256u;
const tile_width: u32 = 16u;

// invocations indexed as dispatch_grid's 2D grids
@compute @workgroup_size(wg_size)
fn tile_frames(@builtin(global_invocation_id) gid: vec3u, @builtin(num_workgroups) nwg: vec3u) {
    let i = gid.y * nwg.x * wg_size + gid.x;
    if (i >= chunk.x * n_rows * width) {
        return;
    }
    let frame = i / (n_rows * width);
    let row = i / width % n_rows;
    let col = i % width;
    let source_col = first_column + col;
    var value = 0.0;
    if (source_col < source_width) {
        value = frames[(frame * n_rows + row) * source_width + source_col];
    }
    let t = chunk.y + frame;
    movie[(((first_row + row) * n_tiles + col / tile_width) * n_frames + t) * tile_width + col % tile_width] = value;
}
