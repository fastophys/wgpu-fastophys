// The FFTs of the rows of windows of real frames, the first half of masknmf's fft2 of the windows (fft_columns.wgsl
// does the columns): two rows at a time as the real and imaginary parts of one complex row, separated into the FFTs of
// the two. A window has padded_height x padded_width pixels from its origin in windows, the lengths of the FFTs, and
// repeats the last row and column of the frame beyond them. A whole frame padded to the lengths of the FFTs is one
// window at (0, 0), the patches of piecewise rigid motion correction are n_windows windows in the frame. Writes the
// first n_half = padded_width / 2 + 1 values of each FFT, the others are their conjugates in reverse order:
// spectrum[((t n_windows + w) padded_height + y) n_half + k] for row y of window w of frame t, frame frames.x + t of
// the input.
//
// The input is raw frames, 16-bit integers (raw_bits 16) two per u32 or 8-bit integers (raw_bits 8) four per u32, from
// the low bits on, signed if raw_signed, or float32 frames (raw_bits 0), [frames, height, width]. One workgroup per two
// rows, window and frame, the FFT of fft.wgsl by all wg_size invocations.
//
// With masknmf's pixel weighting w of the motion correction (weights, [height, width]), the terms of its weighted
// objective: weighting 1 transforms the squares of the values (fft2 of the squared frames), 2 the values times the
// squared weights (fft2(w^2 template)), and 3 the squared weights alone (fft2(w^2)). Weighting 0 transforms the values.

@group(0) @binding(0)
var<storage, read> input: array<u32>;
// exp(-2 pi i m / padded_width)
@group(0) @binding(1)
var<storage, read> twiddles: array<vec2<f32>>;
@group(0) @binding(2)
var<storage, read_write> spectrum: array<vec2<f32>>;
// x: the first frame of the input
@group(0) @binding(3)
var<uniform> frames: vec4<u32>;
// the first row and column of each window
@group(0) @binding(4)
var<storage, read> windows: array<vec2<u32>>;
@group(0) @binding(5)
var<storage, read> weights: array<f32>;

override height: u32;
override width: u32;
// the lengths of the FFTs, at least height and width for a whole frame
override padded_height: u32 = height;
override padded_width: u32 = width;
override n_windows: u32 = 1u;
override raw_bits: u32;
override raw_signed: bool;
override weighting: u32 = 0u;
override wg_size: u32;
override max_length: u32 = padded_width;
override n_half: u32 = padded_width / 2u + 1u;

var<workgroup> line: array<vec2<f32>, 2u * max_length>;

// pixel (y, x) of frame t of the input, of its last row or column beyond them
fn pixel_value(t: u32, y: u32, x: u32) -> f32 {
    let index = (t * height + min(y, height - 1u)) * width + min(x, width - 1u);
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

// the value that the FFT transforms at pixel (y, x) of frame t, see weighting
fn transformed_value(t: u32, y: u32, x: u32) -> f32 {
    if (weighting == 0u) {
        return pixel_value(t, y, x);
    }
    if (weighting == 1u) {
        let value = pixel_value(t, y, x);
        return value * value;
    }
    let w = weights[min(y, height - 1u) * width + min(x, width - 1u)];
    if (weighting == 2u) {
        return w * w * pixel_value(t, y, x);
    }
    return w * w;
}

// one workgroup per two rows and spectrum s, window s % n_windows of frame s / n_windows
@compute @workgroup_size(wg_size)
fn real_fft_rows(@builtin(workgroup_id) wid: vec3u, @builtin(local_invocation_index) lid: u32) {
    let y = 2u * wid.x;
    let s = wid.y;
    let t = s / n_windows;
    let origin = windows[s % n_windows];
    let has_second = y + 1u < padded_height;
    // the two rows as the real and imaginary parts of one complex row, a missing second row zero
    for (var x = lid; x < padded_width; x += wg_size) {
        var second = 0.0;
        if (has_second) {
            second = transformed_value(frames.x + t, origin.x + y + 1u, origin.y + x);
        }
        line[x] = vec2<f32>(transformed_value(frames.x + t, origin.x + y, origin.y + x), second);
    }
    workgroupBarrier();
    let u = transform(padded_width, false, 0u, 0u, lid, wg_size);
    // the FFTs of the two rows from U[k] and U[n - k], (U[k] + conj(U[n - k])) / 2 and (U[k] - conj(U[n - k])) / 2i
    for (var k = lid; k < n_half; k += wg_size) {
        let a = line[u + k];
        let b = line[u + (padded_width - k) % padded_width];
        spectrum[(s * padded_height + y) * n_half + k] = vec2<f32>(a.x + b.x, a.y - b.y) * 0.5;
        if (has_second) {
            spectrum[(s * padded_height + y + 1u) * n_half + k] = vec2<f32>(a.y + b.y, b.x - a.x) * 0.5;
        }
    }
}
