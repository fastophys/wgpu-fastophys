// V of a chunk of frames from the rows of the file of V of the out-of-core compression, as OutOfCoreCompression.read_v
// selects and offsets them, transposed into the columns frames.y to frames.y + frames.z of v: v[r, frames.y + t] =
// rows[t, columns[r]] - offsets[r] for t < frames.x, 0 for the other t < frames.z. rows is [frames.x, n_file_columns],
// v is [rank, n_cols], both row-major.
//
// Through a 32 x 32 tile of workgroup memory, with one float of padding per row, by 32 x 8 invocations of 4 values
// each: the 32 invocations of a row of the workgroup read 32 adjacent columns of a row of the file when the selected
// columns are adjacent, and write 32 adjacent frames of a row of v.

@group(0) @binding(0)
var<storage, read> rows: array<f32>;
@group(0) @binding(1)
var<storage, read> columns: array<u32>;
@group(0) @binding(2)
var<storage, read> offsets: array<f32>;
@group(0) @binding(3)
var<storage, read_write> v: array<f32>;
// x: the frames of the chunk, y: the first column of v that they go to, z: the columns of v that are written
@group(0) @binding(4)
var<uniform> frames: vec4<u32>;

override rank: u32;
override n_file_columns: u32;
// the columns of v
override n_cols: u32;

const tile_size: u32 = 32u;
// the rows of invocations of a workgroup, each invocation moves tile_size / tile_rows values
const tile_rows: u32 = 8u;

var<workgroup> tile: array<array<f32, 33>, 32>;

// workgroup x indexes the tiles of 32 rows of v, workgroup y the tiles of 32 frames
@compute @workgroup_size(32, 8)
fn v_columns(@builtin(workgroup_id) wid: vec3u, @builtin(local_invocation_id) lid: vec3u) {
    let r = wid.x * tile_size + lid.x;
    for (var i = 0u; i < tile_size; i += tile_rows) {
        let t = wid.y * tile_size + lid.y + i;
        var value = 0.0;
        if (t < frames.x && r < rank) {
            value = rows[t * n_file_columns + columns[r]] - offsets[r];
        }
        tile[lid.y + i][lid.x] = value;
    }
    workgroupBarrier();

    let v_col = wid.y * tile_size + lid.x;
    for (var i = 0u; i < tile_size; i += tile_rows) {
        let v_row = wid.x * tile_size + lid.y + i;
        if (v_row < rank && v_col < frames.z) {
            v[v_row * n_cols + frames.y + v_col] = tile[lid.x][lid.y + i];
        }
    }
}
