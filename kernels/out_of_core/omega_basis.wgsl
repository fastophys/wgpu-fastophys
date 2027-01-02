// The products of the random matrices of the start sketches of the out-of-core compression with the spline basis of
// masknmf's trend, for the pieces of trend_products.wgsl: for each piece, block b and column k, products[piece, b, k]
// = sum over the frames t of the piece of omega_b[t, k] B[t, 0:4], B[t, j] the value of function first + j of the basis
// at frame t (the first vec4 of each frame of basis, see trend_products.wgsl) and omega_b[t, k] the random value of
// block_sketch.wgsl.
//
// One workgroup per piece and block, workgroup_id (piece, block). Invocation (column, lane), column =
// local_invocation_index % 32 and lane = local_invocation_index / 32, sums the frames lane, lane + 8, ... of the piece;
// the sums of the 8 lanes are then summed in a tree through workgroup memory.

// [frames of the table, 3]
@group(0) @binding(0)
var<storage, read> basis: array<vec4<f32>>;
// f0 and f1 of each piece of the call
@group(0) @binding(1)
var<storage, read> pieces: array<vec2<u32>>;
// [pieces of the call, n_blocks, n_columns]
@group(0) @binding(2)
var<storage, read_write> products: array<vec4<f32>>;
// x: the seed, y: the first frame of basis
@group(0) @binding(3)
var<uniform> chunk: vec4<u32>;

// the frames of the movie rounded up to 4, of the indices of the random values
override n_frames_padded: u32;
// at most 32
override n_columns: u32;
override n_blocks: u32;

const lanes: u32 = 8u;

var<workgroup> partial: array<vec4<f32>, 256>;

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

// the random value of row b n_columns + k and frame t of the movie, of index row n_frames_padded + t
fn omega_value(row: u32, t: u32) -> f32 {
    let product = multiply_64(row, n_frames_padded);
    let low = product.y + t;
    let high = product.x + select(0u, 1u, low < product.y);
    // the pair index is the index shifted right by 1
    let pair = standard_normal_pair_64(chunk.x, high >> 1u, (low >> 1u) | (high << 31u));
    return select(pair.x, pair.y, (low & 1u) == 1u);
}

@compute @workgroup_size(256)
fn omega_basis(@builtin(workgroup_id) wid: vec3<u32>, @builtin(local_invocation_index) lid: u32) {
    let piece = pieces[wid.x];
    let block = wid.y;
    let column = lid % 32u;
    let lane = lid / 32u;
    var sum = vec4<f32>();
    if (column < n_columns) {
        for (var t = piece.x + lane; t < piece.y; t += lanes) {
            let w = omega_value(block * n_columns + column, t);
            sum = fma(vec4<f32>(w), basis[3u * (t - chunk.y)], sum);
        }
    }
    partial[lid] = sum;
    workgroupBarrier();
    for (var step = lanes / 2u; step > 0u; step /= 2u) {
        if (lane < step) {
            partial[lid] += partial[lid + 32u * step];
        }
        workgroupBarrier();
    }
    if (lane == 0u && column < n_columns) {
        products[(wid.x * n_blocks + block) * n_columns + column] = partial[lid];
    }
}
