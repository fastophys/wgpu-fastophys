// The random values of the start sketch of the blocks of the out-of-core compression for the frames chunk.y:chunk.y +
// n_frames of the movie, for block_sketch.wgsl: omega[b][t][k] = omega_b[chunk.y + t, k], the value of index
// (b n_columns + k) n_frames_padded + chunk.y + t of the counter-based generator of random.wgsl, as in normal.wgsl: the
// random matrix of the compressor in VRAM. The generator gives two normals from pair index p, those of the indices 2 p
// and 2 p + 1. n_frames_padded is a multiple of 4, so that the values of a pair are those of an even frame and of the
// next one. The index can need more than 32 bits for long movies, so it is computed in two words; while the first word
// is 0, the values are those of random.wgsl. One invocation per pair of frames of each row b n_columns + k.

// [n_blocks, n_frames, n_columns]
@group(0) @binding(0)
var<storage, read_write> omega: array<f32>;
// x: the seed, y: the index of the first frame in the movie
@group(0) @binding(1)
var<uniform> chunk: vec4<u32>;

// the frames of the call
override n_frames: u32;
// the frames of the movie rounded up to 4, of the indices of the random values
override n_frames_padded: u32;
override n_columns: u32;
override n_blocks: u32;

// the two words (high, low) of a b, for 32-bit a and b
fn multiply_64(a: u32, b: u32) -> vec2<u32> {
    let p0 = (a & 0xffffu) * (b & 0xffffu);
    let p1 = (a & 0xffffu) * (b >> 16u);
    let p2 = (a >> 16u) * (b & 0xffffu);
    let p3 = (a >> 16u) * (b >> 16u);
    let middle = p1 + p2;
    let middle_carry = select(0u, 1u, middle < p1);
    let low = p0 + (middle << 16u);
    let low_carry = select(0u, 1u, low < p0);
    let high = p3 + (middle >> 16u) + (middle_carry << 16u) + low_carry;
    return vec2<u32>(high, low);
}

// the normals of the pair index (high, low) of the generator of random.wgsl: standard_normal_pair for high = 0
fn standard_normal_pair_64(seed: u32, high: u32, low: u32) -> vec2<f32> {
    let mixed = select(pcg(low ^ pcg(high)), pcg(low), high == 0u);
    let h = pcg(seed ^ mixed);
    let radius = sqrt(-2.0 * log(unit_interval(h)));
    let angle = 6.283185307179586 * unit_interval(pcg(h));
    return radius * vec2<f32>(cos(angle), sin(angle));
}

// one invocation per pair of frames of a row, as dispatch_grid's 2D grids
@compute @workgroup_size(256)
fn block_omega(@builtin(global_invocation_id) gid: vec3<u32>, @builtin(num_workgroups) nwg: vec3<u32>) {
    // the pairs of a row: from the even frame at or before chunk.y on, to the last frame chunk.y + n_frames - 1
    let first_even = chunk.y & ~1u;
    let n_pairs = (chunk.y + n_frames - first_even + 1u) / 2u;
    let i = gid.y * nwg.x * 256u + gid.x;
    if (i >= n_blocks * n_columns * n_pairs) {
        return;
    }
    let row = i / n_pairs;
    let t = first_even + 2u * (i % n_pairs);
    // the index of frame t, even, and its pair index, the index shifted right by 1
    let product = multiply_64(row, n_frames_padded);
    let low = product.y + t;
    let high = product.x + select(0u, 1u, low < product.y);
    let pair = standard_normal_pair_64(chunk.x, high >> 1u, (low >> 1u) | (high << 31u));
    let base = (row / n_columns) * n_frames;
    let k = row % n_columns;
    if (t >= chunk.y) {
        omega[(base + t - chunk.y) * n_columns + k] = pair.x;
    }
    if (t + 1u < chunk.y + n_frames) {
        omega[(base + t + 1u - chunk.y) * n_columns + k] = pair.y;
    }
}
