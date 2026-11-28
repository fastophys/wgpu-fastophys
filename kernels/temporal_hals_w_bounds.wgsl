// w_i = a_i^T U for the columns of U of each block that overlaps the support of signal i, the a^T U term of
// masknmf's temporal_update_hals, written to the weights of the work items of temporal_hals_partials.
//
// One workgroup (one wave) per (signal, block) pair, an invocation per column of the block. The entries of a_i are
// sorted by pixel, so its pixels in the block are among its entries from (row, col) to (row_end - 1, col_end): the
// wave finds those by binary search and each invocation sums over the ones in the block's columns in pixel order,
// four entries per step so that their tile values are loaded together. The start of the block's columns in the
// columns of each cell of the block is found once per cell.
//
// The browser version's copy of temporal_hals_w.wgsl for its cells of 16 x 16 pixels, whose last row and column extend
// past the field of view (computeCellTiles in js/src/compress/compression.js): the cells of a block are those that it
// touches, since a block need not start at a cell. The sums are those of temporal_hals_w.wgsl.

// a, signal-major
@group(0) @binding(0)
var<storage, read> a_ptr: array<u32>;
@group(0) @binding(1)
var<storage, read> a_pixels: array<u32>;
@group(0) @binding(2)
var<storage, read> a_values: array<f32>;

// U as cell tiles
@group(0) @binding(3)
var<storage, read> cell_col_ptr: array<u32>;
@group(0) @binding(4)
var<storage, read> cell_cols: array<u32>;
@group(0) @binding(5)
var<storage, read> tiles: array<f32>;
@group(0) @binding(6)
var<storage, read> block_col_ptr: array<u32>;
// (row, col, row_end, col_end) of each block
@group(0) @binding(7)
var<storage, read> block_rects: array<u32>;

// (signal, block) pairs
@group(0) @binding(8)
var<storage, read> pair_signals: array<u32>;
@group(0) @binding(9)
var<storage, read> pair_blocks: array<u32>;
// start of each pair's weights in w, the weight of column r of the pair's block is at w_offsets + 16 r
@group(0) @binding(10)
var<storage, read> w_offsets: array<u32>;
@group(0) @binding(11)
var<storage, read_write> w: array<f32>;
// number of pairs, a uniform so that a change of the signals does not recreate the pipeline
@group(0) @binding(12)
var<uniform> n_pairs: u32;

override cell_size: u32;
override fov_width: u32;
// max number of cells that a block touches
override max_block_cells: u32;

const wg_size: u32 = 64u;
const no_index: u32 = 0xffffffffu;

// start of the block's columns in the columns of each cell that the block touches, cells in row-major order
var<workgroup> cell_starts: array<u32, max_block_cells>;

// what tile_index needs of the pair's block: first row, first and end column, cells per row, columns of U
struct BlockLayout {
    row: u32,
    col: u32,
    col_end: u32,
    cells_x: u32,
    n_cols: u32,
}

// position of column k in the (sorted) columns of a cell
fn find_cell_col(cell: u32, k: u32) -> u32 {
    var lo = cell_col_ptr[cell];
    var hi = cell_col_ptr[cell + 1u];
    while (lo < hi) {
        let mid = (lo + hi) / 2u;
        if (cell_cols[mid] < k) {
            lo = mid + 1u;
        } else {
            hi = mid;
        }
    }
    return lo;
}

// first of the entries first:last whose pixel is at least pixel
fn find_entry(first: u32, last: u32, pixel: u32) -> u32 {
    var lo = first;
    var hi = last;
    while (lo < hi) {
        let mid = (lo + hi) / 2u;
        if (a_pixels[mid] < pixel) {
            lo = mid + 1u;
        } else {
            hi = mid;
        }
    }
    return lo;
}

// index in tiles of column lid of the block at the pixel of entry e, no_index if the pixel is not in the block's
// columns or the block has no column lid
fn tile_index(block_layout: BlockLayout, e: u32, lid: u32) -> u32 {
    let p = a_pixels[e];
    let row = p / fov_width;
    let col = p % fov_width;
    if (col < block_layout.col || col >= block_layout.col_end || lid >= block_layout.n_cols) {
        return no_index;
    }
    let c = (row / cell_size - block_layout.row / cell_size) * block_layout.cells_x
        + col / cell_size - block_layout.col / cell_size;
    return (cell_starts[c] + lid) * (cell_size * cell_size) + (row % cell_size) * cell_size + col % cell_size;
}

@compute @workgroup_size(wg_size)
fn temporal_hals_w_bounds(
    @builtin(workgroup_id) wid: vec3u,
    @builtin(num_workgroups) nwg: vec3u,
    @builtin(local_invocation_index) lid: u32,
) {
    let pair = wid.y * nwg.x + wid.x;
    if (pair >= n_pairs) {
        return;
    }
    let i = pair_signals[pair];
    let block = pair_blocks[pair];
    let row0 = block_rects[4u * block];
    let col0 = block_rects[4u * block + 1u];
    let row1 = block_rects[4u * block + 2u];
    let col1 = block_rects[4u * block + 3u];
    let col_start = block_col_ptr[block];
    // the cells that the block touches
    let cells_x = (col1 - 1u) / cell_size - col0 / cell_size + 1u;
    let cells_y = (row1 - 1u) / cell_size - row0 / cell_size + 1u;
    let n_cells_x = (fov_width + cell_size - 1u) / cell_size;

    for (var c = lid; c < cells_x * cells_y; c += wg_size) {
        let cell = (row0 / cell_size + c / cells_x) * n_cells_x + col0 / cell_size + c % cells_x;
        cell_starts[c] = find_cell_col(cell, col_start);
    }
    workgroupBarrier();

    let start = find_entry(a_ptr[i], a_ptr[i + 1u], row0 * fov_width + col0);
    let end = find_entry(start, a_ptr[i + 1u], (row1 - 1u) * fov_width + col1);

    // entries outside the block's columns and invocations without a column read tiles[0] and add nothing
    let block_layout = BlockLayout(row0, col0, col1, cells_x, block_col_ptr[block + 1u] - col_start);
    var sum = 0.0;
    var e = start;
    for (; e + 4u <= end; e += 4u) {
        let i0 = tile_index(block_layout, e, lid);
        let i1 = tile_index(block_layout, e + 1u, lid);
        let i2 = tile_index(block_layout, e + 2u, lid);
        let i3 = tile_index(block_layout, e + 3u, lid);
        let t0 = tiles[select(i0, 0u, i0 == no_index)];
        let t1 = tiles[select(i1, 0u, i1 == no_index)];
        let t2 = tiles[select(i2, 0u, i2 == no_index)];
        let t3 = tiles[select(i3, 0u, i3 == no_index)];
        sum = select(sum, fma(a_values[e], t0, sum), i0 != no_index);
        sum = select(sum, fma(a_values[e + 1u], t1, sum), i1 != no_index);
        sum = select(sum, fma(a_values[e + 2u], t2, sum), i2 != no_index);
        sum = select(sum, fma(a_values[e + 3u], t3, sum), i3 != no_index);
    }
    for (; e < end; e++) {
        let index = tile_index(block_layout, e, lid);
        if (index != no_index) {
            sum = fma(a_values[e], tiles[index], sum);
        }
    }

    if (lid < block_layout.n_cols) {
        w[w_offsets[pair] + 16u * lid] = sum;
    }
}
