// The products of the Gram matrices of the blocks of the out-of-core compression, FirstRead.finalize_grams's, with
// matrices of n_columns4 vec4 columns: out_b = G_b (scale_b m_b), scale_b the scales of the rows of m_b, the pixels of
// block b. G_b is stored as the tile pairs (ti, tj), ti <= tj, of block_gram.wgsl, and its tile (tj, ti) is the
// transpose of the pair (ti, tj). m and out are [n_blocks, n_tiles 64, n_columns4] vec4s.
//
// One workgroup per tile of 64 rows and block, workgroup_id (ti, block): out(ti) = sum over tj of G(ti, tj) scale
// m(tj). Invocation (row, part), row = local_invocation_index % 64 and part = local_invocation_index / 64, computes
// the vec4s part and part + 4 of its row. The tiles of G and of m go through workgroup memory, the rows of the G tile
// padded to 65 values so that the invocations of a wave read different banks. The products of each tile are summed
// first, then added to the sums of the row.

// [n_blocks, n_pairs, 64, 64]
@group(0) @binding(0)
var<storage, read> gram: array<f32>;
// [n_blocks, n_tiles 64, n_columns4]
@group(0) @binding(1)
var<storage, read> m: array<vec4<f32>>;
// [n_blocks, n_tiles 64]
@group(0) @binding(2)
var<storage, read> scale: array<f32>;
// [n_blocks, n_tiles 64, n_columns4]
@group(0) @binding(3)
var<storage, read_write> out: array<vec4<f32>>;

override n_tiles: u32;
override n_pairs: u32 = n_tiles * (n_tiles + 1u) / 2u;
// at most 8
override n_columns4: u32;

const tile: u32 = 64u;
const padded: u32 = 65u;
const max_columns4: u32 = 8u;

var<workgroup> g_tile: array<f32, 4160>;
var<workgroup> m_tile: array<vec4<f32>, 512>;

@compute @workgroup_size(256)
fn gram_product(@builtin(workgroup_id) wid: vec3<u32>, @builtin(local_invocation_index) lid: u32) {
    let ti = wid.x;
    let block = wid.y;
    let row = lid % tile;
    let part = lid / tile;
    let n_rows = n_tiles * tile;
    let first_row = block * n_rows;
    var sum0 = vec4<f32>();
    var sum1 = vec4<f32>();
    for (var tj = 0u; tj < n_tiles; tj++) {
        // the tile (ti, tj) of G: the pair (min, max), transposed if ti > tj
        let low = min(ti, tj);
        let high = max(ti, tj);
        let base = ((block * n_pairs) + high * (high + 1u) / 2u + low) * tile * tile;
        for (var e = lid; e < tile * tile; e += 256u) {
            let r = e / tile;
            let c = e % tile;
            let value = gram[base + e];
            if (ti <= tj) {
                g_tile[r * padded + c] = value;
            } else {
                g_tile[c * padded + r] = value;
            }
        }
        for (var e = lid; e < tile * n_columns4; e += 256u) {
            let r = e / n_columns4;
            let c4 = e % n_columns4;
            let p = first_row + tj * tile + r;
            m_tile[r * max_columns4 + c4] = scale[p] * m[p * n_columns4 + c4];
        }
        workgroupBarrier();
        var step0 = vec4<f32>();
        var step1 = vec4<f32>();
        for (var k = 0u; k < tile; k++) {
            let g = vec4<f32>(g_tile[row * padded + k]);
            step0 = fma(g, m_tile[k * max_columns4 + part], step0);
            step1 = fma(g, m_tile[k * max_columns4 + part + 4u], step1);
        }
        sum0 += step0;
        sum1 += step1;
        workgroupBarrier();
    }
    let index = (first_row + ti * tile + row) * n_columns4;
    if (part < n_columns4) {
        out[index + part] = sum0;
    }
    if (part + 4u < n_columns4) {
        out[index + part + 4u] = sum1;
    }
}
