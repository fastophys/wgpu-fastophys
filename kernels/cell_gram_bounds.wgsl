// Per cell of U (see compute_cell_tiles in compress/_buffers.py), a small matrix from the rows of p and q for the
// cell's n_cols columns of U, summed over the columns k < n_k of the rows:
//
//     out_c = alpha * P_c Q_c^T, or out_c += alpha * P_c Q_c^T with accumulate
//
// With symmetric, q is p: only the 4 x 4 blocks on and above the diagonal are computed and each is also written
// transposed. out_c is n_pad x n_pad row-major at gram_ptr[c], n_pad = n_cols rounded up to a multiple of 4, its rows
// and columns beyond n_cols are written as 0.
//
// One 4 x 4 block of out_c per invocation and wg_size blocks per workgroup, as MAGMA's vbatched SYRK computes one
// output tile per thread block and skips those below the diagonal: workgroup (c, s) computes blocks
// s wg_size:(s + 1) wg_size of cell c and ends at once if the cell has fewer. When a workgroup has fewer blocks than
// invocations, groups of invocations split the columns of each chunk and their partial blocks are summed at the end.
// Chunks of kc columns are staged through workgroup memory k-major, so that one vec4 read gives 4 rows at one column,
// and the next chunk is loaded into registers while the current one is multiplied. The sums are blocked: over the
// columns of a chunk, over 16 chunks, and in total.
//
// The browser version's copy of cell_gram.wgsl for its cells of 16 x 16 pixels, whose last row and column extend past
// the field of view (computeCellTiles in js/src/compress/compression.js): a cell at the edge of the field of view can
// have the columns of more blocks than a cell inside it, so the columns of a chunk, kc, are an override that the
// browser version fits to the workgroup memory of the device and to the 2 blocks of a Chunk (kc max_cell_cols <=
// 6144 gives at most 1.5 wg_size blocks), 32 if they hold it, as in cell_gram.wgsl, with the same sums. Workgroups x
// and y index the columns and the rows of cells, workgroup z the blocks of a cell.
//
// Each vec4 of the staged chunk is written whole by one invocation, from a block of 4 rows and 4 columns that it loads
// (store_block): a write to a component of a vector may write all of the vector (WGSL 8.5.1.3). Apple GPUs do so for
// a dynamic component index, so that invocations that wrote the 4 rows of a vec4 one component each lost writes.

@group(0) @binding(0)
var<storage, read> cell_col_ptr: array<u32>;
@group(0) @binding(1)
var<storage, read> cell_cols: array<u32>;
// start of each cell's matrix in out, in floats, a multiple of 4
@group(0) @binding(2)
var<storage, read> gram_ptr: array<u32>;
// [rank, k_stride4]
@group(0) @binding(3)
var<storage, read> p: array<vec4<f32>>;
@group(0) @binding(4)
var<storage, read> q: array<vec4<f32>>;
@group(0) @binding(5)
var<storage, read_write> out: array<vec4<f32>>;

override max_cell_cols: u32;
// columns summed, a multiple of 4
override n_k: u32;
// row stride of p and q in vec4s
override k_stride4: u32;
override symmetric: bool;
override accumulate: bool;
override alpha: f32 = 1.0;
// number of cells along the fov width
override n_cells_x: u32;

const wg_size: u32 = 256u;
// columns per chunk, a multiple of 4
override kc: u32 = 32u;
override kc4: u32 = kc / 4u;

// vec4s of 4 rows of the largest cell
override nb_max: u32 = (max_cell_cols + 3u) / 4u;
// blocks of a chunk that an invocation loads, see Chunk
override n_chunk_blocks: u32 = (nb_max * kc4 + wg_size - 1u) / wg_size;

// the chunk of P_c at 0, of Q_c at kc * nb_max, entry k * nb_max + b holds rows 4b:4b + 4 at column k; at the end the
// partial blocks of the invocations
var<workgroup> lds: array<vec4<f32>, max(2u * kc * nb_max, 4u * wg_size)>;

// a 4 x 4 block, row i in ri
struct Block {
    r0: vec4<f32>,
    r1: vec4<f32>,
    r2: vec4<f32>,
    r3: vec4<f32>,
}

// The blocks of one chunk that an invocation loads: block f holds rows 4 (f / kc4):4 (f / kc4) + 4 at columns
// 4 (f % kc4):4 (f % kc4) + 4 of the chunk, row i in ri. Blocks lid and lid + wg_size cover the rows of the largest
// cell (kc max_cell_cols <= 6144, checked on the host, gives at most 2 x wg_size blocks), the blocks beyond them are 0.
struct Chunk {
    b0: Block,
    b1: Block,
}

fn block_fma(x: Block, a: vec4<f32>, b: vec4<f32>) -> Block {
    return Block(
        fma(vec4<f32>(a.x), b, x.r0),
        fma(vec4<f32>(a.y), b, x.r1),
        fma(vec4<f32>(a.z), b, x.r2),
        fma(vec4<f32>(a.w), b, x.r3),
    );
}

fn block_add(x: Block, y: Block) -> Block {
    return Block(x.r0 + y.r0, x.r1 + y.r1, x.r2 + y.r2, x.r3 + y.r3);
}

// the vec4 at columns 4 k4:4 k4 + 4 of row `row` of the cell; loads are unconditional, with the row and column
// clamped; the values beyond them are zeroed when stored
fn load_row(from_q: bool, row: u32, col_start: u32, n_cols: u32, k4: u32) -> vec4<f32> {
    let index = cell_cols[col_start + min(row, max(n_cols, 1u) - 1u)] * k_stride4 + min(k4, n_k / 4u - 1u);
    if (from_q) {
        return q[index];
    }
    return p[index];
}

// block lid + j wg_size of the chunk from column 4 k4, 0 for j >= n_chunk_blocks; adjacent invocations read adjacent
// vec4s of each row
fn load_block(from_q: bool, lid: u32, j: u32, col_start: u32, n_cols: u32, k4: u32) -> Block {
    if (j >= n_chunk_blocks) {
        return Block();
    }
    let f = lid + j * wg_size;
    let row = 4u * (f / kc4);
    let k = k4 + f % kc4;
    return Block(
        load_row(from_q, row, col_start, n_cols, k),
        load_row(from_q, row + 1u, col_start, n_cols, k),
        load_row(from_q, row + 2u, col_start, n_cols, k),
        load_row(from_q, row + 3u, col_start, n_cols, k),
    );
}

fn load_chunk(from_q: bool, lid: u32, col_start: u32, n_cols: u32, k4: u32) -> Chunk {
    return Chunk(
        load_block(from_q, lid, 0u, col_start, n_cols, k4),
        load_block(from_q, lid, 1u, col_start, n_cols, k4),
    );
}

// block lid + j wg_size transposed, as 4 whole vec4s of the k-major chunk at offset, one per column, rows n_cols:4 nb
// and columns from 4 k_valid4 on as 0
fn store_block(offset: u32, lid: u32, j: u32, x: Block, n_cols: u32, nb: u32, k_valid4: u32) {
    let f = lid + j * wg_size;
    let b = f / kc4;
    let kv = f % kc4;
    if (j < n_chunk_blocks && b < nb) {
        let row = 4u * b;
        let valid = kv < k_valid4;
        let r0 = select(vec4<f32>(), x.r0, valid && row < n_cols);
        let r1 = select(vec4<f32>(), x.r1, valid && row + 1u < n_cols);
        let r2 = select(vec4<f32>(), x.r2, valid && row + 2u < n_cols);
        let r3 = select(vec4<f32>(), x.r3, valid && row + 3u < n_cols);
        let base = offset + 4u * kv * nb_max + b;
        lds[base] = vec4<f32>(r0.x, r1.x, r2.x, r3.x);
        lds[base + nb_max] = vec4<f32>(r0.y, r1.y, r2.y, r3.y);
        lds[base + 2u * nb_max] = vec4<f32>(r0.z, r1.z, r2.z, r3.z);
        lds[base + 3u * nb_max] = vec4<f32>(r0.w, r1.w, r2.w, r3.w);
    }
}

fn store_chunk(offset: u32, c: Chunk, lid: u32, n_cols: u32, nb: u32, k_valid4: u32) {
    store_block(offset, lid, 0u, c.b0, n_cols, nb, k_valid4);
    store_block(offset, lid, 1u, c.b1, n_cols, nb, k_valid4);
}

fn write_row(index: u32, x: vec4<f32>) {
    if (accumulate) {
        out[index] = fma(vec4<f32>(alpha), x, out[index]);
    } else {
        out[index] = alpha * x;
    }
}

@compute @workgroup_size(wg_size)
fn cell_gram_bounds(@builtin(workgroup_id) wid: vec3u, @builtin(local_invocation_index) lid: u32) {
    let cell = wid.y * n_cells_x + wid.x;
    let col_start = cell_col_ptr[cell];
    let n_cols = cell_col_ptr[cell + 1u] - col_start;
    // vec4s of rows of P_c, the rows of out_c are nb vec4s
    let nb = (n_cols + 3u) / 4u;
    let n_blocks = select(nb * nb, nb * (nb + 1u) / 2u, symmetric);
    let first_block = wid.z * wg_size;
    if (first_block >= n_blocks) {
        return;
    }
    let set_blocks = min(n_blocks - first_block, wg_size);
    let n_groups = clamp(wg_size / set_blocks, 1u, kc);
    let group = lid / set_blocks;

    // block (bi, bj) of this invocation, row-major over the blocks on and above the diagonal when symmetric
    var bi = 0u;
    var bj = first_block + lid % set_blocks;
    if (symmetric) {
        while (bj >= nb - bi) {
            bj -= nb - bi;
            bi++;
        }
        bj += bi;
    } else {
        bi = bj / nb;
        bj = bj % nb;
    }
    let q_offset = select(kc * nb_max, 0u, symmetric);

    let n_k4 = n_k / 4u;
    let n_chunks = (n_k4 + kc4 - 1u) / kc4;
    var staged_p = load_chunk(false, lid, col_start, n_cols, 0u);
    var staged_q = Chunk();
    if (!symmetric) {
        staged_q = load_chunk(true, lid, col_start, n_cols, 0u);
    }

    var total = Block();
    var mid = Block();
    for (var chunk = 0u; chunk < n_chunks; chunk++) {
        let k4 = chunk * kc4;
        let k_valid4 = min(kc4, n_k4 - k4);
        store_chunk(0u, staged_p, lid, n_cols, nb, k_valid4);
        if (!symmetric) {
            store_chunk(q_offset, staged_q, lid, n_cols, nb, k_valid4);
        }
        workgroupBarrier();

        // the next chunk, the last one again after it
        let next4 = min(k4 + kc4, (n_chunks - 1u) * kc4);
        staged_p = load_chunk(false, lid, col_start, n_cols, next4);
        if (!symmetric) {
            staged_q = load_chunk(true, lid, col_start, n_cols, next4);
        }

        var sum = Block();
        if (group < n_groups) {
            for (var k = group; k < kc; k += n_groups) {
                sum = block_fma(sum, lds[k * nb_max + bi], lds[q_offset + k * nb_max + bj]);
            }
        }
        mid = block_add(mid, sum);
        if (chunk % 16u == 15u) {
            total = block_add(total, mid);
            mid = Block();
        }
        workgroupBarrier();
    }
    total = block_add(total, mid);

    // sum the partial blocks of the groups
    lds[4u * lid] = total.r0;
    lds[4u * lid + 1u] = total.r1;
    lds[4u * lid + 2u] = total.r2;
    lds[4u * lid + 3u] = total.r3;
    workgroupBarrier();
    if (lid >= set_blocks) {
        return;
    }
    var x = total;
    for (var g = 1u; g < n_groups; g++) {
        let o = 4u * (g * set_blocks + lid);
        x = block_add(x, Block(lds[o], lds[o + 1u], lds[o + 2u], lds[o + 3u]));
    }

    let base = gram_ptr[cell] / 4u;
    write_row(base + 4u * bi * nb + bj, x.r0);
    write_row(base + (4u * bi + 1u) * nb + bj, x.r1);
    write_row(base + (4u * bi + 2u) * nb + bj, x.r2);
    write_row(base + (4u * bi + 3u) * nb + bj, x.r3);
    if (symmetric && bi != bj) {
        write_row(base + 4u * bj * nb + bi, vec4<f32>(x.r0.x, x.r1.x, x.r2.x, x.r3.x));
        write_row(base + (4u * bj + 1u) * nb + bi, vec4<f32>(x.r0.y, x.r1.y, x.r2.y, x.r3.y));
        write_row(base + (4u * bj + 2u) * nb + bi, vec4<f32>(x.r0.z, x.r1.z, x.r2.z, x.r3.z));
        write_row(base + (4u * bj + 3u) * nb + bi, vec4<f32>(x.r0.w, x.r1.w, x.r2.w, x.r3.w));
    }
}
