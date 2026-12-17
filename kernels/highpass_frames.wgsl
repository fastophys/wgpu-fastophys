// masknmf's highpassed reference frames of the one-photon motion correction (_highpass_relu of its pipelines): each
// raw frame convolved with masknmf's highpass kernel (compute_highpass_filter_kernel), whose nonzero taps are taps,
// with torch's reflect padding at the edges of the frame (row -1 is row 1, row height is row height - 2), then its
// values below 0 set to 0. The template and the shifts come from these frames, and the shifts apply to the raw frames.
//
// The input is the rows raw_first_row:raw_first_row + raw_rows of each raw frame, integers of raw_bits bits, unsigned
// if raw_unsigned: 16-bit integers two per u32 (the one of the even index in the low 16 bits), or 8-bit integers four
// per u32 (the first 8 bits are the value of the index that is a multiple of 4, the next 8 bits the value after it, and
// so on); they hold the rows within radius of the output rows. The output is the rows rows.y:rows.y + rows.z of each
// frame in float32, [rows.x frames, rows.z, width]. One workgroup per tile of 16 x 16 pixels of a frame: it loads the
// raw values of the tile and of the radius pixels around it into workgroup memory, then each invocation sums the taps
// of one pixel.

@group(0) @binding(0)
var<storage, read> raw: array<u32>;
// (row offset, column offset, weight, 0) of each nonzero tap, the offsets from -radius to radius
@group(0) @binding(1)
var<storage, read> taps: array<vec4<f32>>;
@group(0) @binding(2)
var<storage, read_write> out: array<f32>;
// x: the frames, y: the first output row, z: the output rows
@group(0) @binding(3)
var<uniform> rows: vec4<u32>;

override height: u32;
override width: u32;
override raw_first_row: u32 = 0u;
override raw_rows: u32 = height;
override raw_unsigned: bool;
// 16 or 8
override raw_bits: u32 = 16u;
// the half side of the kernel, and its nonzero taps
override radius: u32;
override n_taps: u32;

const tile: u32 = 16u;
// the side of the values of a workgroup, the tile and the radius pixels on each side of it
override side: u32 = tile + 2u * radius;

var<workgroup> values: array<f32, side * side>;

// torch's reflect padding of i on an axis of n pixels, clamped to the axis beyond one reflection (the pixels of a tile
// beyond the frame, which no output uses)
fn reflect(i: i32, n: u32) -> u32 {
    let last = i32(n) - 1;
    var j = abs(i);
    if (j > last) {
        j = 2 * last - j;
    }
    return u32(clamp(j, 0, last));
}

// pixel (y, x) of frame t, y a row of the frame within the rows of raw
fn raw_value(t: u32, y: u32, x: u32) -> f32 {
    let row = clamp(y, raw_first_row, raw_first_row + raw_rows - 1u);
    let index = (t * raw_rows + row - raw_first_row) * width + x;
    if (raw_bits == 8u) {
        let byte = (raw[index / 4u] >> ((index % 4u) * 8u)) & 0xffu;
        if (raw_unsigned) {
            return f32(byte);
        }
        return f32(i32(byte << 24u) >> 24u);
    }
    let word = raw[index / 2u];
    let half = select(word & 0xffffu, word >> 16u, (index & 1u) == 1u);
    if (raw_unsigned) {
        return f32(half);
    }
    return f32(i32(half << 16u) >> 16u);
}

// one workgroup per tile of 16 x 16 pixels: tile wid.x of the columns, wid.y of the output rows, frame wid.z
@compute @workgroup_size(16, 16)
fn highpass_frames(
    @builtin(workgroup_id) wid: vec3u,
    @builtin(local_invocation_id) local: vec3u,
    @builtin(local_invocation_index) lid: u32,
) {
    let t = wid.z;
    let first_row = rows.y + tile * wid.y;
    let first_column = tile * wid.x;
    // adjacent invocations load adjacent pixels of a row
    for (var e = lid; e < side * side; e += tile * tile) {
        let y = reflect(i32(first_row + e / side) - i32(radius), height);
        let x = reflect(i32(first_column + e % side) - i32(radius), width);
        values[e] = raw_value(t, y, x);
    }
    workgroupBarrier();
    let y = first_row + local.y;
    let x = first_column + local.x;
    if (y >= rows.y + rows.z || x >= width) {
        return;
    }
    var sum = 0.0;
    for (var k = 0u; k < n_taps; k++) {
        let tap = taps[k];
        let row = i32(local.y + radius) + i32(tap.x);
        let column = i32(local.x + radius) + i32(tap.y);
        sum += values[u32(row) * side + u32(column)] * tap.z;
    }
    out[(t * rows.z + y - rows.y) * width + x] = max(sum, 0.0);
}
