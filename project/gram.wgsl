// out = X @ X^T, the Gram matrix of the rows of X, X is [n_rows, n_cols] row-major
//
// The products of gemm_nt.wgsl with A = B = X from about half the FMAs. The columns are split as GEMM splits K, one
// workgroup per split, and gemm_nt_reduce sums the partial products in split order. Each invocation computes one
// 8 x 8 register tile (ti, tj) of the upper triangle, ti <= tj: rows 8 ti:8 ti + 8 and columns 8 tj:8 tj + 8 of the
// partial product, each entry the FMA chain of gemm_nt over the columns of the split in order. Tiles ti < tj are
// also written transposed: the chain of entry (j, i) is that of entry (i, j) with the factors of each product
// swapped, which gives the same values. So the result is bitwise equal to gemm_nt's.
//
// Chunks of 32 columns of all rows are staged through workgroup memory and the next chunk is loaded into registers
// while the current one is used, as in gemm_nt.wgsl. Invocations beyond the tiles compute tile (0, 0) and do not
// write it: with the FMAs behind a branch, the loads of the next chunk were moved after the FMAs (RADV).

@group(0) @binding(0)
var<storage, read> x: array<vec4<f32>>;
// [n_splits, n_rows, n_rows] partial products, or the result when there is one split
@group(0) @binding(1)
var<storage, read_write> out: array<vec4<f32>>;

// multiple of 8
override n_rows: u32;
// multiple of 4
override n_cols: u32;
// GEMM's k_per_split, a multiple of chunk
override cols_per_split: u32;

const chunk: u32 = 32u;
// register tiles along each side
override n_tiles: u32 = n_rows / 8u;
// one invocation per tile of the upper triangle, and at least n_rows so that each invocation loads at most 2 of the
// n_rows / 4 * chunk / 4 blocks of 4 x 4 of a chunk
override wg_size: u32 = (max(n_tiles * (n_tiles + 1u) / 2u, n_rows) + 63u) / 64u * 64u;
override n_blocks: u32 = n_rows / 4u * (chunk / 4u);
override n_staged: u32 = (n_blocks + wg_size - 1u) / wg_size;

// the chunk, transposed: slots of 4 rows, rows 8 t:8 t + 4 in slot t and 8 t + 4:8 t + 8 in slot n_tiles + t, so
// that adjacent invocations, adjacent tj, read adjacent slots. chunk + 1 vec4s per slot, one of padding against bank
// conflicts. Two dimensional so that naga clamps the slot and the column separately, see chunk_fma
var<workgroup> x_tile: array<array<vec4<f32>, chunk + 1u>, 2u * n_tiles>;

// the 4 rows of a block of 4 x 4
struct Rows {
    r0: vec4<f32>,
    r1: vec4<f32>,
    r2: vec4<f32>,
    r3: vec4<f32>,
}

// 8 x 8 register tile, a_rj is row r (rows 4:8 are the second group of 4 rows) and col group j, as in gemm_nt.wgsl
struct RegisterTile {
    a00: vec4<f32>,
    a01: vec4<f32>,
    a10: vec4<f32>,
    a11: vec4<f32>,
    a20: vec4<f32>,
    a21: vec4<f32>,
    a30: vec4<f32>,
    a31: vec4<f32>,
    a40: vec4<f32>,
    a41: vec4<f32>,
    a50: vec4<f32>,
    a51: vec4<f32>,
    a60: vec4<f32>,
    a61: vec4<f32>,
    a70: vec4<f32>,
    a71: vec4<f32>,
}

// first row of slot s
fn slot_row(s: u32) -> u32 {
    return 8u * (s % n_tiles) + 4u * (s / n_tiles);
}

// block f of the chunk from column k: the vec4 at column k + 4 * (f % 8) of the 4 rows of slot f / 8, so that
// adjacent invocations read adjacent vec4s of a row. Blocks beyond the chunk read the last one and columns beyond the
// split the last vec4 of the split, zeroed when stored
fn load_block(f: u32, k: u32, k_end: u32) -> Rows {
    let g = min(f, n_blocks - 1u);
    let row = slot_row(g / (chunk / 4u));
    let col4 = min(k + 4u * (g % (chunk / 4u)), k_end - 4u) / 4u;
    let n4 = n_cols / 4u;
    return Rows(
        x[row * n4 + col4],
        x[(row + 1u) * n4 + col4],
        x[(row + 2u) * n4 + col4],
        x[(row + 3u) * n4 + col4],
    );
}

// stores block f transposed, as 4 vec4s of the slot, zero beyond the split
fn store_block(rows: Rows, f: u32, k: u32, k_end: u32) {
    if (f >= n_blocks) {
        return;
    }
    let s = f / (chunk / 4u);
    let c = 4u * (f % (chunk / 4u));
    let zero = vec4<f32>(0.0);
    let valid = k + c < k_end;
    x_tile[s][c] = select(zero, vec4<f32>(rows.r0.x, rows.r1.x, rows.r2.x, rows.r3.x), valid);
    x_tile[s][c + 1u] = select(zero, vec4<f32>(rows.r0.y, rows.r1.y, rows.r2.y, rows.r3.y), valid);
    x_tile[s][c + 2u] = select(zero, vec4<f32>(rows.r0.z, rows.r1.z, rows.r2.z, rows.r3.z), valid);
    x_tile[s][c + 3u] = select(zero, vec4<f32>(rows.r0.w, rows.r1.w, rows.r2.w, rows.r3.w), valid);
}

// the tile plus the outer product of a0, a1 (rows 0:4 and 4:8) and b0, b1 (col groups 0 and 1)
fn tile_fma(t: RegisterTile, a0: vec4<f32>, a1: vec4<f32>, b0: vec4<f32>, b1: vec4<f32>) -> RegisterTile {
    return RegisterTile(
        fma(vec4<f32>(a0.x), b0, t.a00),
        fma(vec4<f32>(a0.x), b1, t.a01),
        fma(vec4<f32>(a0.y), b0, t.a10),
        fma(vec4<f32>(a0.y), b1, t.a11),
        fma(vec4<f32>(a0.z), b0, t.a20),
        fma(vec4<f32>(a0.z), b1, t.a21),
        fma(vec4<f32>(a0.w), b0, t.a30),
        fma(vec4<f32>(a0.w), b1, t.a31),
        fma(vec4<f32>(a1.x), b0, t.a40),
        fma(vec4<f32>(a1.x), b1, t.a41),
        fma(vec4<f32>(a1.y), b0, t.a50),
        fma(vec4<f32>(a1.y), b1, t.a51),
        fma(vec4<f32>(a1.z), b0, t.a60),
        fma(vec4<f32>(a1.z), b1, t.a61),
        fma(vec4<f32>(a1.w), b0, t.a70),
        fma(vec4<f32>(a1.w), b1, t.a71),
    );
}

// the tile plus the products of column c of the chunk in workgroup memory
fn step_fma(t: RegisterTile, c: u32, ti: u32, tj: u32) -> RegisterTile {
    return tile_fma(t, x_tile[ti][c], x_tile[n_tiles + ti][c], x_tile[tj][c], x_tile[n_tiles + tj][c]);
}

// columns c0:c0 + 8
fn steps_fma(t: RegisterTile, c0: u32, ti: u32, tj: u32) -> RegisterTile {
    var y = step_fma(t, c0, ti, tj);
    y = step_fma(y, c0 + 1u, ti, tj);
    y = step_fma(y, c0 + 2u, ti, tj);
    y = step_fma(y, c0 + 3u, ti, tj);
    y = step_fma(y, c0 + 4u, ti, tj);
    y = step_fma(y, c0 + 5u, ti, tj);
    y = step_fma(y, c0 + 6u, ti, tj);
    return step_fma(y, c0 + 7u, ti, tj);
}

// the tile plus the products of the chunk in workgroup memory, the steps written out so that the column is a
// constant in each, see gemm_nt.wgsl
fn chunk_fma(t: RegisterTile, ti: u32, tj: u32) -> RegisterTile {
    var y = steps_fma(t, 0u, ti, tj);
    y = steps_fma(y, 8u, ti, tj);
    y = steps_fma(y, 16u, ti, tj);
    return steps_fma(y, 24u, ti, tj);
}

// the transposed tile: row r is column r
fn transpose_tile(t: RegisterTile) -> RegisterTile {
    return RegisterTile(
        vec4<f32>(t.a00.x, t.a10.x, t.a20.x, t.a30.x),
        vec4<f32>(t.a40.x, t.a50.x, t.a60.x, t.a70.x),
        vec4<f32>(t.a00.y, t.a10.y, t.a20.y, t.a30.y),
        vec4<f32>(t.a40.y, t.a50.y, t.a60.y, t.a70.y),
        vec4<f32>(t.a00.z, t.a10.z, t.a20.z, t.a30.z),
        vec4<f32>(t.a40.z, t.a50.z, t.a60.z, t.a70.z),
        vec4<f32>(t.a00.w, t.a10.w, t.a20.w, t.a30.w),
        vec4<f32>(t.a40.w, t.a50.w, t.a60.w, t.a70.w),
        vec4<f32>(t.a01.x, t.a11.x, t.a21.x, t.a31.x),
        vec4<f32>(t.a41.x, t.a51.x, t.a61.x, t.a71.x),
        vec4<f32>(t.a01.y, t.a11.y, t.a21.y, t.a31.y),
        vec4<f32>(t.a41.y, t.a51.y, t.a61.y, t.a71.y),
        vec4<f32>(t.a01.z, t.a11.z, t.a21.z, t.a31.z),
        vec4<f32>(t.a41.z, t.a51.z, t.a61.z, t.a71.z),
        vec4<f32>(t.a01.w, t.a11.w, t.a21.w, t.a31.w),
        vec4<f32>(t.a41.w, t.a51.w, t.a61.w, t.a71.w),
    );
}

// writes cols col:col + 8 of row `row` of the partial product of the split
fn write_row(split: u32, row: u32, col: u32, v0: vec4<f32>, v1: vec4<f32>) {
    let i = ((split * n_rows + row) * n_rows + col) / 4u;
    out[i] = v0;
    out[i + 1u] = v1;
}

// writes the tile at rows row0:row0 + 8 and cols col0:col0 + 8
fn write_tile(t: RegisterTile, split: u32, row0: u32, col0: u32) {
    write_row(split, row0, col0, t.a00, t.a01);
    write_row(split, row0 + 1u, col0, t.a10, t.a11);
    write_row(split, row0 + 2u, col0, t.a20, t.a21);
    write_row(split, row0 + 3u, col0, t.a30, t.a31);
    write_row(split, row0 + 4u, col0, t.a40, t.a41);
    write_row(split, row0 + 5u, col0, t.a50, t.a51);
    write_row(split, row0 + 6u, col0, t.a60, t.a61);
    write_row(split, row0 + 7u, col0, t.a70, t.a71);
}

@compute @workgroup_size(wg_size)
fn gram(@builtin(workgroup_id) wid: vec3u, @builtin(local_invocation_index) lid: u32) {
    let split = wid.x;
    let k_start = split * cols_per_split;
    let k_end = min(n_cols, k_start + cols_per_split);

    // the tile (ti, tj) of this invocation, tj fastest, tile (0, 0) beyond the tiles
    var ti = 0u;
    var rest = lid;
    while (ti < n_tiles && rest >= n_tiles - ti) {
        rest -= n_tiles - ti;
        ti++;
    }
    let computes = ti < n_tiles;
    ti = select(0u, ti, computes);
    let tj = select(0u, ti + rest, computes);

    var acc = RegisterTile();
    var staged0 = load_block(lid, k_start, k_end);
    var staged1 = Rows();
    if (n_staged > 1u) {
        staged1 = load_block(lid + wg_size, k_start, k_end);
    }

    for (var k = k_start; k < k_end; k += chunk) {
        store_block(staged0, lid, k, k_end);
        if (n_staged > 1u) {
            store_block(staged1, lid + wg_size, k, k_end);
        }
        workgroupBarrier();

        // prefetch the next chunk while this one is used, after the last chunk this reads its last vec4s again
        staged0 = load_block(lid, k + chunk, k_end);
        if (n_staged > 1u) {
            staged1 = load_block(lid + wg_size, k + chunk, k_end);
        }

        acc = chunk_fma(acc, ti, tj);
        workgroupBarrier();
    }

    if (!computes) {
        return;
    }
    write_tile(acc, split, 8u * ti, 8u * tj);
    if (ti < tj) {
        write_tile(transpose_tile(acc), split, 8u * tj, 8u * ti);
    }
}
