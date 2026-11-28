// The columns first_column:first_column + width of the rows source_first_row:source_first_row + n_rows of a chunk
// [n_chunk_frames, source_rows, source_width] into the rows first_row: of movie in tiles: the rows of each frame in
// tiles of tile_width pixels, the frames of each tile of a row contiguous, pixel (r, c) of frame t at
// ((r n_tiles + c / tile_width) n_frames + t) tile_width + c % tile_width. The columns beyond the chunk are 0. The
// chunk holds float32 values, or with int16_rows int16 values two per u32 (the one of the even column in the low 16
// bits), each row from a new u32, as apply_rigid_shifts.wgsl and apply_pwrigid_shifts.wgsl write them. With
// int16_values, movie holds the values rounded to int16 minus offset, two per u32 (the one of the even column in the
// low 16 bits), the values of int16_rows as they are; else the float32 values. One invocation per u32 of movie,
// adjacent invocations write adjacent words of a tile.

@group(0) @binding(0)
var<storage, read> frames: array<u32>;
@group(0) @binding(1)
var<storage, read_write> movie: array<u32>;
// x: frames of the chunk, y: its first frame in movie
@group(0) @binding(2)
var<uniform> chunk: vec4<u32>;

// pixels of a row of movie, of a row of the chunk, and the column of the chunk of movie's first column
override width: u32;
override source_width: u32 = width;
override first_column: u32 = 0u;
override n_rows: u32;
// the rows of a frame of the chunk, and the first of them that goes into movie
override source_rows: u32 = n_rows;
override source_first_row: u32 = 0u;
// frames of movie
override n_frames: u32;
// the row of movie of the chunk's first row
override first_row: u32 = 0u;
override int16_values: bool = false;
// the chunk in int16 values, with int16_values only
override int16_rows: bool = false;
// subtracted from the values before they are rounded to int16, 32768 for uint16 movies
override offset: f32 = 0.0;

override n_tiles: u32 = (width + tile_width - 1u) / tile_width;
override values_per_word: u32 = select(1u, 2u, int16_values);
override words_per_row: u32 = (width + values_per_word - 1u) / values_per_word;
// the u32 of a row of the chunk with int16_rows
override source_words_per_row: u32 = (source_width + 1u) / 2u;

const wg_size: u32 = 256u;
const tile_width: u32 = 16u;

// column col of movie in row row of frame frame of the chunk, 0 beyond the chunk
fn chunk_value(frame: u32, row: u32, col: u32) -> f32 {
    let source_col = first_column + col;
    if (col >= width || source_col >= source_width) {
        return 0.0;
    }
    return bitcast<f32>(frames[(frame * source_rows + source_first_row + row) * source_width + source_col]);
}

// the value rounded to int16 minus offset, in the low 16 bits
fn int16_bits(value: f32) -> u32 {
    return u32(i32(clamp(round(value) - offset, -32768.0, 32767.0))) & 0xffffu;
}

// the int16 value of column col of movie in row row of frame frame of the chunk, in the low 16 bits: the value of
// int16_rows, or int16_bits of chunk_value
fn chunk_bits(frame: u32, row: u32, col: u32) -> u32 {
    let source_col = first_column + col;
    if (!int16_rows || col >= width || source_col >= source_width) {
        return int16_bits(chunk_value(frame, row, col));
    }
    let word = frames[(frame * source_rows + source_first_row + row) * source_words_per_row + source_col / 2u];
    return select(word & 0xffffu, word >> 16u, (source_col & 1u) == 1u);
}

// invocations indexed as dispatch_grid's 2D grids
@compute @workgroup_size(wg_size)
fn tile_frames(@builtin(global_invocation_id) gid: vec3u, @builtin(num_workgroups) nwg: vec3u) {
    let i = gid.y * nwg.x * wg_size + gid.x;
    if (i >= chunk.x * n_rows * words_per_row) {
        return;
    }
    let frame = i / (n_rows * words_per_row);
    let row = i / words_per_row % n_rows;
    let col = i % words_per_row * values_per_word;
    let t = chunk.y + frame;
    // with int16 values, columns col and col + 1 are in the same tile, col is even
    let index = (((first_row + row) * n_tiles + col / tile_width) * n_frames + t) * tile_width + col % tile_width;
    if (int16_values) {
        movie[index / 2u] = chunk_bits(frame, row, col) | (chunk_bits(frame, row, col + 1u) << 16u);
    } else {
        movie[index] = bitcast<u32>(chunk_value(frame, row, col));
    }
}
