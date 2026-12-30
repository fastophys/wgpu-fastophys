// v -= q0 q1 in place, v [rank, n4] and q1 [ring_rank_padded, n4] vec4s, q0 [rank, ring_rank_padded]: V - q0 q1 of
// the movie of a window of OutOfCoreDemixer.get_correlation_image, as subtract_ring.wgsl computes it into another
// buffer for LocalCorrelationImage, with the same sums in the same order, and the rows of an invocation in 8 named
// vec4s instead of an array indexed in loops: the NVIDIA driver kept the arrays in memory, not in registers.
//
// One invocation per vec4 of frames and block of 8 rows, so that each vec4 of q1 is read once for the block. The
// values of q0 are the same for the whole workgroup. Each value of v is read and written by one invocation.

@group(0) @binding(0)
var<storage, read_write> v: array<vec4<f32>>;
@group(0) @binding(1)
var<storage, read> q0: array<f32>;
@group(0) @binding(2)
var<storage, read> q1: array<vec4<f32>>;

override rank: u32;
override n4: u32;
override ring_rank_padded: u32;

const wg_size: u32 = 256u;

// value r of q0 of row first_row + i, the last row beyond the rank
fn q0_value(first_row: u32, i: u32, r: u32) -> vec4<f32> {
    return vec4<f32>(-q0[min(first_row + i, rank - 1u) * ring_rank_padded + r]);
}

// vec4 t4 of row first_row + i of v, the last row beyond the rank
fn v_value(first_row: u32, i: u32, t4: u32) -> vec4<f32> {
    return v[min(first_row + i, rank - 1u) * n4 + t4];
}

fn write_row(first_row: u32, i: u32, t4: u32, x: vec4<f32>) {
    if (first_row + i < rank) {
        v[(first_row + i) * n4 + t4] = x;
    }
}

// workgroup x indexes the chunks of wg_size vec4s of frames, workgroup y the blocks of 8 rows
@compute @workgroup_size(wg_size)
fn subtract_ring(@builtin(workgroup_id) wid: vec3u, @builtin(local_invocation_index) lid: u32) {
    let t4 = wid.x * wg_size + lid;
    let first_row = wid.y * 8u;
    if (t4 >= n4) {
        return;
    }
    var a0 = v_value(first_row, 0u, t4);
    var a1 = v_value(first_row, 1u, t4);
    var a2 = v_value(first_row, 2u, t4);
    var a3 = v_value(first_row, 3u, t4);
    var a4 = v_value(first_row, 4u, t4);
    var a5 = v_value(first_row, 5u, t4);
    var a6 = v_value(first_row, 6u, t4);
    var a7 = v_value(first_row, 7u, t4);
    for (var r = 0u; r < ring_rank_padded; r++) {
        let x = q1[r * n4 + t4];
        a0 = fma(q0_value(first_row, 0u, r), x, a0);
        a1 = fma(q0_value(first_row, 1u, r), x, a1);
        a2 = fma(q0_value(first_row, 2u, r), x, a2);
        a3 = fma(q0_value(first_row, 3u, r), x, a3);
        a4 = fma(q0_value(first_row, 4u, r), x, a4);
        a5 = fma(q0_value(first_row, 5u, r), x, a5);
        a6 = fma(q0_value(first_row, 6u, r), x, a6);
        a7 = fma(q0_value(first_row, 7u, r), x, a7);
    }
    write_row(first_row, 0u, t4, a0);
    write_row(first_row, 1u, t4, a1);
    write_row(first_row, 2u, t4, a2);
    write_row(first_row, 3u, t4, a3);
    write_row(first_row, 4u, t4, a4);
    write_row(first_row, 5u, t4, a5);
    write_row(first_row, 6u, t4, a6);
    write_row(first_row, 7u, t4, a7);
}
