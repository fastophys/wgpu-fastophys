// The median of each pixel over n_frames frames: masknmf's first template, torch.quantile(frames, 0.5, dim=0) of the
// first frames of the movie (compute_template), or with numpy_median np.median of the means of the chunks. The values
// of a pixel are sorted by a bitonic sort in workgroup memory, padded to n_padded (a power of two) with the largest
// f32. The median is the middle value, or for an even count the two middle values a <= b give b - (b - a) 0.5, as
// torch.lerp, or (a + b) 0.5 with numpy_median, as numpy. pixels_per_workgroup pixels per workgroup.
//
// The input is raw frames, 16-bit integers (raw_bits 16) two per u32 or 8-bit integers (raw_bits 8) four per u32, from
// the low bits on, signed if raw_signed, or float32 frames (raw_bits 0), [n_frames, pixels.x], for example a band of
// rows of whole frames. The medians go to
// medians[pixels.y + p] for pixel p of the input.

@group(0) @binding(0)
var<storage, read> input: array<u32>;
@group(0) @binding(1)
var<storage, read_write> medians: array<f32>;
// x: the pixels of a frame of the input, y: the first of them in medians
@group(0) @binding(2)
var<uniform> pixels: vec4<u32>;

override n_frames: u32;
override n_padded: u32;
override raw_bits: u32;
override raw_signed: bool;
override numpy_median: bool;
override wg_size: u32;
override pixels_per_workgroup: u32 = 8u;

const largest: f32 = 3.4028234663852886e38;

// the values of each pixel of the workgroup, pixel j from j n_padded on
var<workgroup> values: array<f32, pixels_per_workgroup * n_padded>;

// pixel p of frame t of the input
fn pixel_value(t: u32, p: u32) -> f32 {
    let index = t * pixels.x + p;
    if (raw_bits == 0u) {
        return bitcast<f32>(input[index]);
    }
    if (raw_bits == 8u) {
        let byte = (input[index >> 2u] >> ((index & 3u) * 8u)) & 0xffu;
        return select(f32(byte), f32(i32(byte << 24u) >> 24u), raw_signed);
    }
    let half = (input[index >> 1u] >> ((index & 1u) * 16u)) & 0xffffu;
    return select(f32(half), f32(i32(half << 16u) >> 16u), raw_signed);
}

// one workgroup per pixels_per_workgroup pixels, index wid.y nwg.x + wid.x
@compute @workgroup_size(wg_size)
fn pixel_median(
    @builtin(workgroup_id) wid: vec3u,
    @builtin(num_workgroups) nwg: vec3u,
    @builtin(local_invocation_index) lid: u32,
) {
    let first_pixel = (wid.y * nwg.x + wid.x) * pixels_per_workgroup;
    // adjacent invocations load adjacent pixels of a frame
    for (var e = lid; e < pixels_per_workgroup * n_padded; e += wg_size) {
        let j = e % pixels_per_workgroup;
        let t = e / pixels_per_workgroup;
        var value = largest;
        if (t < n_frames && first_pixel + j < pixels.x) {
            value = pixel_value(t, first_pixel + j);
        }
        values[j * n_padded + t] = value;
    }
    workgroupBarrier();
    // the bitonic sort of the values of each pixel: blocks of k values in alternating order merged into sorted blocks
    for (var k = 2u; k <= n_padded; k *= 2u) {
        for (var distance = k / 2u; distance > 0u; distance /= 2u) {
            for (var e = lid; e < pixels_per_workgroup * n_padded; e += wg_size) {
                let i = e % n_padded;
                let partner = i ^ distance;
                if (partner > i) {
                    let first = e - i;
                    let x = values[first + i];
                    let y = values[first + partner];
                    // increasing order where i & k is 0, decreasing elsewhere
                    if ((x > y) == ((i & k) == 0u)) {
                        values[first + i] = y;
                        values[first + partner] = x;
                    }
                }
            }
            workgroupBarrier();
        }
    }
    if (lid < pixels_per_workgroup && first_pixel + lid < pixels.x) {
        let first = lid * n_padded;
        var median = values[first + n_frames / 2u];
        if (n_frames % 2u == 0u) {
            let a = values[first + n_frames / 2u - 1u];
            let b = median;
            median = select(b - (b - a) * 0.5, (a + b) * 0.5, numpy_median);
        }
        medians[pixels.y + first_pixel + lid] = median;
    }
}
