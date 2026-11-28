// partial[row, t] = w_row . V[columns of the work item, t] for each (signal, superblock) pair, over all frames.
// Summed over the superblocks of each signal by temporal_hals this is (a_i^T U V)[t], the a^T U V term of
// masknmf's temporal_update_hals. A superblock is a square of blocks of U, so there are fewer partial rows to
// write and read than (signal, block) pairs.
//
// A work item is up to 32 of the signals of a superblock, and its columns are those of the blocks that its signals
// overlap, block after block (see compute_superblock_structures), so that it reads only the rows of V that it uses.
// One workgroup per (wg_size pairs of frames, work item): each invocation computes two frames of the item's 32
// partial rows in registers, so each value of V is read once. Adjacent invocations read adjacent frames of a row, and
// all invocations read the same weights. Workgroup x indexes the frames, so that the workgroups of a work item, which
// read the same rows of V, run one after another. The weights of a work item are one slab [column of the item,
// 16 signals] per 16 of its signals, zero where a signal does not overlap the column's block.

struct Item {
    // the partial rows of a work item are consecutive
    first_row: u32,
    n_rows: u32,
    // start of the work item's weights in w, in vec4s, the slab of its rows 16:32 is 4 n_cols vec4s later
    w_start: u32,
    // the blocks of the work item are item_blocks[block_start:block_end]
    block_start: u32,
    block_end: u32,
    n_cols: u32,
}

@group(0) @binding(0)
var<storage, read> items: array<Item>;
// V, [rank, n_frames_padded]
@group(0) @binding(1)
var<storage, read> temporal_compressed: array<vec2<f32>>;
@group(0) @binding(2)
var<storage, read> block_col_ptr: array<u32>;
@group(0) @binding(3)
var<storage, read> item_blocks: array<u32>;
// weights of the work items, 4 vec4s (16 signals) per column of a slab
@group(0) @binding(4)
var<storage, read> w: array<vec4<f32>>;
// [n_partial_rows, n_frames_padded]
@group(0) @binding(5)
var<storage, read_write> partial: array<vec2<f32>>;

override n_frames_padded: u32;

override wg_size: u32 = 256u;

@compute @workgroup_size(wg_size)
fn temporal_hals_partials(@builtin(workgroup_id) wid: vec3u, @builtin(local_invocation_index) lid: u32) {
    let n2 = n_frames_padded / 2u;
    let t2 = wid.x * wg_size + lid;
    if (t2 >= n2) {
        return;
    }
    let item = items[wid.y];

    var acc0 = vec2<f32>(0.0);
    var acc1 = vec2<f32>(0.0);
    var acc2 = vec2<f32>(0.0);
    var acc3 = vec2<f32>(0.0);
    var acc4 = vec2<f32>(0.0);
    var acc5 = vec2<f32>(0.0);
    var acc6 = vec2<f32>(0.0);
    var acc7 = vec2<f32>(0.0);
    var acc8 = vec2<f32>(0.0);
    var acc9 = vec2<f32>(0.0);
    var acc10 = vec2<f32>(0.0);
    var acc11 = vec2<f32>(0.0);
    var acc12 = vec2<f32>(0.0);
    var acc13 = vec2<f32>(0.0);
    var acc14 = vec2<f32>(0.0);
    var acc15 = vec2<f32>(0.0);
    var acc16 = vec2<f32>(0.0);
    var acc17 = vec2<f32>(0.0);
    var acc18 = vec2<f32>(0.0);
    var acc19 = vec2<f32>(0.0);
    var acc20 = vec2<f32>(0.0);
    var acc21 = vec2<f32>(0.0);
    var acc22 = vec2<f32>(0.0);
    var acc23 = vec2<f32>(0.0);
    var acc24 = vec2<f32>(0.0);
    var acc25 = vec2<f32>(0.0);
    var acc26 = vec2<f32>(0.0);
    var acc27 = vec2<f32>(0.0);
    var acc28 = vec2<f32>(0.0);
    var acc29 = vec2<f32>(0.0);
    var acc30 = vec2<f32>(0.0);
    var acc31 = vec2<f32>(0.0);

    var wi = item.w_start;
    let slab = 4u * item.n_cols;
    for (var b = item.block_start; b < item.block_end; b++) {
        let block = item_blocks[b];
        for (var k = block_col_ptr[block]; k < block_col_ptr[block + 1u]; k++) {
            let v = temporal_compressed[k * n2 + t2];
            let w0 = w[wi];
            let w1 = w[wi + 1u];
            let w2 = w[wi + 2u];
            let w3 = w[wi + 3u];
            acc0 = fma(vec2<f32>(w0.x), v, acc0);
            acc1 = fma(vec2<f32>(w0.y), v, acc1);
            acc2 = fma(vec2<f32>(w0.z), v, acc2);
            acc3 = fma(vec2<f32>(w0.w), v, acc3);
            acc4 = fma(vec2<f32>(w1.x), v, acc4);
            acc5 = fma(vec2<f32>(w1.y), v, acc5);
            acc6 = fma(vec2<f32>(w1.z), v, acc6);
            acc7 = fma(vec2<f32>(w1.w), v, acc7);
            acc8 = fma(vec2<f32>(w2.x), v, acc8);
            acc9 = fma(vec2<f32>(w2.y), v, acc9);
            acc10 = fma(vec2<f32>(w2.z), v, acc10);
            acc11 = fma(vec2<f32>(w2.w), v, acc11);
            acc12 = fma(vec2<f32>(w3.x), v, acc12);
            acc13 = fma(vec2<f32>(w3.y), v, acc13);
            acc14 = fma(vec2<f32>(w3.z), v, acc14);
            acc15 = fma(vec2<f32>(w3.w), v, acc15);
            if (item.n_rows > 16u) {
                let w4 = w[wi + slab];
                let w5 = w[wi + slab + 1u];
                let w6 = w[wi + slab + 2u];
                let w7 = w[wi + slab + 3u];
                acc16 = fma(vec2<f32>(w4.x), v, acc16);
                acc17 = fma(vec2<f32>(w4.y), v, acc17);
                acc18 = fma(vec2<f32>(w4.z), v, acc18);
                acc19 = fma(vec2<f32>(w4.w), v, acc19);
                acc20 = fma(vec2<f32>(w5.x), v, acc20);
                acc21 = fma(vec2<f32>(w5.y), v, acc21);
                acc22 = fma(vec2<f32>(w5.z), v, acc22);
                acc23 = fma(vec2<f32>(w5.w), v, acc23);
                acc24 = fma(vec2<f32>(w6.x), v, acc24);
                acc25 = fma(vec2<f32>(w6.y), v, acc25);
                acc26 = fma(vec2<f32>(w6.z), v, acc26);
                acc27 = fma(vec2<f32>(w6.w), v, acc27);
                acc28 = fma(vec2<f32>(w7.x), v, acc28);
                acc29 = fma(vec2<f32>(w7.y), v, acc29);
                acc30 = fma(vec2<f32>(w7.z), v, acc30);
                acc31 = fma(vec2<f32>(w7.w), v, acc31);
            }
            wi += 4u;
        }
    }

    let accs = array<vec2<f32>, 32>(
        acc0, acc1, acc2, acc3, acc4, acc5, acc6, acc7,
        acc8, acc9, acc10, acc11, acc12, acc13, acc14, acc15,
        acc16, acc17, acc18, acc19, acc20, acc21, acc22, acc23,
        acc24, acc25, acc26, acc27, acc28, acc29, acc30, acc31,
    );
    for (var s = 0u; s < 32u; s++) {
        if (s < item.n_rows) {
            partial[(item.first_row + s) * n2 + t2] = accs[s];
        }
    }
}
