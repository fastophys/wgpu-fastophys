// Spatial HALS update of the signals in one group (masknmf spatial_update_hals):
//
//   a[p, i] = max(0, a[p, i] + (U diff_i)[p] - sum_j a[p, j] ctc[j, i] - b[p] sum(c_i) / ||c_i||^2)
//
// for each pixel p in the support of signal i, where ctc[j, i] = c_j . c_i / ||c_i||^2.
// Two entry points, so that each kernel binds at most 16 storage buffers, the limit of Chrome: spatial_hals_u_diff
// computes (U diff_i)[p] of all entries of a in one dispatch before the groups, since it does not depend on a, and
// spatial_hals then updates the signals of one group.
// The signals of one group are updated in parallel, one workgroup per work item of up to 64 entries of one signal
// (see compute_spatial_items), so that the entries of a large signal are spread over many workgroups. Groups are
// dispatched in order. No two signals of a group overlap in a (see compute_hals_schedule), so the entries of the other
// signals at a pixel are not written during the group: like masknmf, every signal of a group is updated from the
// values of a before the group. Each a[p, i] is written only by the invocation that reads it, so there are no races.
//
// The browser version's copy of spatial_hals.wgsl for its cells of 16 x 16 pixels, whose last row and column extend
// past the field of view (computeCellTiles in js/src/compress/compression.js), with the entry points
// spatial_hals_bounds_u_diff and spatial_hals_bounds: a cell has the columns of all blocks that touch it, and
// spatial_hals_bounds_u_diff skips those of a block that does not overlap the signal, which are 0 at its pixels. The
// sums are those of spatial_hals.wgsl.

struct Group {
    // first work item and number of work items: of a group for spatial_hals, all of them for spatial_hals_u_diff
    start: u32,
    count: u32,
}

@group(0) @binding(0)
var<uniform> group: Group;
// (signal, first entry) of each work item, its entries are first:min(first + wg_size, a_ptr[signal + 1])
@group(0) @binding(1)
var<storage, read> items: array<vec2<u32>>;

// a, signal-major: signal i has entries a_ptr[i]:a_ptr[i + 1]
@group(0) @binding(2)
var<storage, read> a_ptr: array<u32>;
@group(0) @binding(3)
var<storage, read> a_pixels: array<u32>;
@group(0) @binding(4)
var<storage, read_write> a_values: array<f32>;
// a, pixel-major: entries of pixel p are pixel_entries[pixel_ptr[p]:pixel_ptr[p + 1]]
@group(0) @binding(5)
var<storage, read> pixel_ptr: array<u32>;
@group(0) @binding(6)
var<storage, read> pixel_entries: array<u32>;
@group(0) @binding(7)
var<storage, read> pixel_signals: array<u32>;

// U as cell tiles
@group(0) @binding(8)
var<storage, read> cell_col_ptr: array<u32>;
@group(0) @binding(9)
var<storage, read> cell_cols: array<u32>;
@group(0) @binding(10)
var<storage, read> tiles: array<f32>;
@group(0) @binding(11)
var<storage, read> col_block: array<u32>;
@group(0) @binding(12)
var<storage, read> block_col_ptr: array<u32>;

// (signal, block) pairs of signal i are pair_ptr[i]:pair_ptr[i + 1], sorted by block
@group(0) @binding(13)
var<storage, read> pair_ptr: array<u32>;
@group(0) @binding(14)
var<storage, read> pair_blocks: array<u32>;
@group(0) @binding(15)
var<storage, read> pair_value_offsets: array<u32>;
@group(0) @binding(16)
var<storage, read> diff: array<f32>;

@group(0) @binding(17)
var<storage, read> neighbor_ptr: array<u32>;
@group(0) @binding(18)
var<storage, read> neighbors: array<u32>;
@group(0) @binding(19)
var<storage, read> gram: array<f32>;
@group(0) @binding(20)
var<storage, read> c_sum: array<f32>;
@group(0) @binding(21)
var<storage, read> c_sq: array<f32>;
// static baseline
@group(0) @binding(22)
var<storage, read> b: array<f32>;
// (U diff_i)[p] of each entry of a, signal-major, written by spatial_hals_bounds_u_diff
@group(0) @binding(23)
var<storage, read_write> u_diff: array<f32>;

override cell_size: u32;
override fov_width: u32;
override max_signal_pairs: u32;
override max_neighbors: u32;

const wg_size: u32 = 64u;

var<workgroup> signal_blocks: array<u32, max_signal_pairs>;
var<workgroup> signal_block_offsets: array<u32, max_signal_pairs>;
var<workgroup> neighbor_ids: array<u32, max_neighbors>;
// ctc[j, i] for each neighbor j
var<workgroup> neighbor_ctc: array<f32, max_neighbors>;

// slot of a block among the n_pairs blocks of the signal in signal_blocks, which are sorted
fn find_slot(block: u32, n_pairs: u32) -> u32 {
    var lo = 0u;
    var hi = n_pairs;
    while (lo < hi) {
        let mid = (lo + hi) / 2u;
        if (signal_blocks[mid] < block) {
            lo = mid + 1u;
        } else {
            hi = mid;
        }
    }
    return lo;
}

// (U diff_i)[p] of each entry of the work items group.start:group.start + group.count
@compute @workgroup_size(wg_size)
fn spatial_hals_bounds_u_diff(
    @builtin(workgroup_id) wid: vec3u,
    @builtin(num_workgroups) nwg: vec3u,
    @builtin(local_invocation_index) lid: u32,
) {
    let item_index = wid.y * nwg.x + wid.x;
    if (item_index >= group.count) {
        return;
    }
    let item = items[group.start + item_index];
    let i = item.x;

    let pair_start = pair_ptr[i];
    let n_pairs = pair_ptr[i + 1u] - pair_start;
    for (var s = lid; s < n_pairs; s += wg_size) {
        signal_blocks[s] = pair_blocks[pair_start + s];
        signal_block_offsets[s] = pair_value_offsets[pair_start + s];
    }
    workgroupBarrier();

    let e = item.y + lid;
    if (e >= a_ptr[i + 1u]) {
        return;
    }

    let n_cells_x = (fov_width + cell_size - 1u) / cell_size;
    let n_cell_pixels = cell_size * cell_size;

    let p = a_pixels[e];
    let row = p / fov_width;
    let col = p % fov_width;
    let cell = (row / cell_size) * n_cells_x + col / cell_size;
    let cell_pixel = (row % cell_size) * cell_size + col % cell_size;

    // the columns of U at p are the columns of p's cell: all columns of each block that touches the cell, consecutive
    // in the cell's columns (see CompressionBuffers) and in the block's values of diff. A block that does not overlap
    // the signal is not among its pairs, and is 0 at p
    var term1 = 0.0;
    var tc = cell_col_ptr[cell];
    let tc_end = cell_col_ptr[cell + 1u];
    while (tc < tc_end) {
        let block = col_block[cell_cols[tc]];
        let n_cols = block_col_ptr[block + 1u] - block_col_ptr[block];
        let slot = find_slot(block, n_pairs);
        if (slot < n_pairs && signal_blocks[slot] == block) {
            let values = signal_block_offsets[slot];
            for (var r = 0u; r < n_cols; r++) {
                term1 = fma(tiles[(tc + r) * n_cell_pixels + cell_pixel], diff[values + r], term1);
            }
        }
        tc += n_cols;
    }
    u_diff[e] = term1;
}

@compute @workgroup_size(wg_size)
fn spatial_hals_bounds(
    @builtin(workgroup_id) wid: vec3u,
    @builtin(num_workgroups) nwg: vec3u,
    @builtin(local_invocation_index) lid: u32,
) {
    let item_index = wid.y * nwg.x + wid.x;
    if (item_index >= group.count) {
        return;
    }
    let item = items[group.start + item_index];
    let i = item.x;

    let c_sq_i = c_sq[i];
    let nb_start = neighbor_ptr[i];
    let n_neighbors = neighbor_ptr[i + 1u] - nb_start;
    for (var e = lid; e < n_neighbors; e += wg_size) {
        neighbor_ids[e] = neighbors[nb_start + e];
        neighbor_ctc[e] = gram[nb_start + e] / c_sq_i;
    }
    workgroupBarrier();

    let e = item.y + lid;
    if (e >= a_ptr[i + 1u]) {
        return;
    }

    let b_scale = c_sum[i] / c_sq_i;
    let p = a_pixels[e];

    // sum_j a[p, j] ctc[j, i], ctc[i, i] = 1
    var term2 = 0.0;
    for (var q = pixel_ptr[p]; q < pixel_ptr[p + 1u]; q++) {
        let j = pixel_signals[q];
        var weight = 1.0;
        if (j != i) {
            for (var n = 0u; n < n_neighbors; n++) {
                if (neighbor_ids[n] == j) {
                    weight = neighbor_ctc[n];
                    break;
                }
            }
        }
        term2 = fma(a_values[pixel_entries[q]], weight, term2);
    }

    a_values[e] = max(0.0, a_values[e] + u_diff[e] - term2 - b[p] * b_scale);
}
