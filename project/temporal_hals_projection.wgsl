// Quantities of masknmf's temporal_update_hals that only depend on a, one workgroup per signal i, with w_i = a_i^T U
// of temporal_hals_w:
//
//   ring_w_i = w_i q0, [ring_rank_padded]
//   atb_i = a_i . b
//   a_sq_i = a_i . a_i
//   ata[e] = a_i . a_j for each edge e = (i, j) of the overlap graph
//
// Two entry points, so that each kernel binds at most 16 storage buffers, the limit of Chrome: temporal_hals_ring_w
// computes ring_w, only when the signals have a ring term, and temporal_hals_projection the others.

// a, signal-major
@group(0) @binding(0)
var<storage, read> a_ptr: array<u32>;
@group(0) @binding(1)
var<storage, read> a_pixels: array<u32>;
@group(0) @binding(2)
var<storage, read> a_values: array<f32>;
// a, pixel-major
@group(0) @binding(3)
var<storage, read> pixel_ptr: array<u32>;
@group(0) @binding(4)
var<storage, read> pixel_entries: array<u32>;
@group(0) @binding(5)
var<storage, read> pixel_signals: array<u32>;

@group(0) @binding(6)
var<storage, read> block_col_ptr: array<u32>;
@group(0) @binding(7)
var<storage, read> pair_ptr: array<u32>;
@group(0) @binding(8)
var<storage, read> pair_blocks: array<u32>;
// start of each pair's weights in w, the weight of column r of the pair's block is at w_offsets + 16 r
@group(0) @binding(9)
var<storage, read> w_offsets: array<u32>;
@group(0) @binding(10)
var<storage, read> w: array<f32>;

// factorized ring term q0, [rank, ring_rank_padded]
@group(0) @binding(11)
var<storage, read> ring_left: array<f32>;
// [n_signals, ring_rank_padded]
@group(0) @binding(12)
var<storage, read_write> ring_w: array<f32>;

// static baseline
@group(0) @binding(13)
var<storage, read> b: array<f32>;
@group(0) @binding(14)
var<storage, read_write> atb: array<f32>;
@group(0) @binding(15)
var<storage, read_write> a_sq: array<f32>;

@group(0) @binding(16)
var<storage, read> neighbor_ptr: array<u32>;
@group(0) @binding(17)
var<storage, read> neighbors: array<u32>;
@group(0) @binding(18)
var<storage, read_write> ata: array<f32>;
// 0 if there is no ring term, a uniform so that a change of the ring rank does not recreate the pipeline
@group(0) @binding(19)
var<uniform> ring_rank_padded: u32;

const wg_size: u32 = 64u;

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

@compute @workgroup_size(wg_size)
fn temporal_hals_ring_w(
    @builtin(workgroup_id) wid: vec3u,
    @builtin(num_workgroups) nwg: vec3u,
    @builtin(local_invocation_index) lid: u32,
) {
    let i = wid.y * nwg.x + wid.x;
    if (i >= arrayLength(&atb)) {
        return;
    }

    let pair_start = pair_ptr[i];
    let pair_end = pair_ptr[i + 1u];

    // ring_w_i = w_i q0, over the columns of the signal's pairs in order. Two columns of the ring term per invocation
    // and four columns of U per step, so that the step's loads are in flight together
    for (var rho0 = 0u; rho0 < ring_rank_padded; rho0 += 2u * wg_size) {
        let rho_a = rho0 + lid;
        let rho_b = rho0 + wg_size + lid;
        // columns beyond the ring rank read the last column and are not written
        let qa = min(rho_a, ring_rank_padded - 1u);
        let qb = min(rho_b, ring_rank_padded - 1u);
        var sum_a = 0.0;
        var sum_b = 0.0;
        for (var s = pair_start; s < pair_end; s++) {
            let block = pair_blocks[s];
            let col_start = block_col_ptr[block];
            let n_cols = block_col_ptr[block + 1u] - col_start;
            let w_start = w_offsets[s];
            var r = 0u;
            for (; r + 4u <= n_cols; r += 4u) {
                let row = (col_start + r) * ring_rank_padded;
                let w0 = w[w_start + 16u * r];
                let w1 = w[w_start + 16u * (r + 1u)];
                let w2 = w[w_start + 16u * (r + 2u)];
                let w3 = w[w_start + 16u * (r + 3u)];
                let a0 = ring_left[row + qa];
                let a1 = ring_left[row + ring_rank_padded + qa];
                let a2 = ring_left[row + 2u * ring_rank_padded + qa];
                let a3 = ring_left[row + 3u * ring_rank_padded + qa];
                let b0 = ring_left[row + qb];
                let b1 = ring_left[row + ring_rank_padded + qb];
                let b2 = ring_left[row + 2u * ring_rank_padded + qb];
                let b3 = ring_left[row + 3u * ring_rank_padded + qb];
                sum_a = fma(w0, a0, sum_a);
                sum_a = fma(w1, a1, sum_a);
                sum_a = fma(w2, a2, sum_a);
                sum_a = fma(w3, a3, sum_a);
                sum_b = fma(w0, b0, sum_b);
                sum_b = fma(w1, b1, sum_b);
                sum_b = fma(w2, b2, sum_b);
                sum_b = fma(w3, b3, sum_b);
            }
            for (; r < n_cols; r++) {
                let row = (col_start + r) * ring_rank_padded;
                let wr = w[w_start + 16u * r];
                sum_a = fma(wr, ring_left[row + qa], sum_a);
                sum_b = fma(wr, ring_left[row + qb], sum_b);
            }
        }
        if (rho_a < ring_rank_padded) {
            ring_w[i * ring_rank_padded + rho_a] = sum_a;
        }
        if (rho_b < ring_rank_padded) {
            ring_w[i * ring_rank_padded + rho_b] = sum_b;
        }
    }
}

@compute @workgroup_size(wg_size)
fn temporal_hals_projection(
    @builtin(workgroup_id) wid: vec3u,
    @builtin(num_workgroups) nwg: vec3u,
    @builtin(local_invocation_index) lid: u32,
) {
    let i = wid.y * nwg.x + wid.x;
    if (i >= arrayLength(&atb)) {
        return;
    }

    let entry_start = a_ptr[i];
    let entry_end = a_ptr[i + 1u];

    // a_i . b and a_i . a_i
    var ab = 0.0;
    var aa = 0.0;
    for (var e = entry_start + lid; e < entry_end; e += wg_size) {
        let value = a_values[e];
        ab = fma(value, b[a_pixels[e]], ab);
        aa = fma(value, value, aa);
    }
    let total_ab = workgroup_sum(ab, lid);
    let total_aa = workgroup_sum(aa, lid);
    if (lid == 0u) {
        atb[i] = total_ab;
        a_sq[i] = total_aa;
    }

    // a_i . a_j for each neighbor j, over the pixels of a_i from the first to the last pixel of a_j
    for (var edge = neighbor_ptr[i] + lid; edge < neighbor_ptr[i + 1u]; edge += wg_size) {
        let j = neighbors[edge];
        let last_pixel = a_pixels[a_ptr[j + 1u] - 1u];
        var sum = 0.0;
        for (var e = find_entry(entry_start, entry_end, a_pixels[a_ptr[j]]); e < entry_end; e++) {
            let p = a_pixels[e];
            if (p > last_pixel) {
                break;
            }
            for (var q = pixel_ptr[p]; q < pixel_ptr[p + 1u]; q++) {
                if (pixel_signals[q] == j) {
                    sum = fma(a_values[e], a_values[pixel_entries[q]], sum);
                    break;
                }
            }
        }
        ata[edge] = sum;
    }
}
