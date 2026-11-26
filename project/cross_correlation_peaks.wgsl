// The maxima of masknmf's cross-correlations of frames with the template (estimate_rigid_shifts:
// real(ifft2(fft_l2_objective)), here without the factor 1 / (height width)), per row: the rows are the inverse FFTs of
// the rows of the inverse column FFTs of ifft_columns ([frames.x, height, n_half], the first half of each Hermitian
// row), two rows at a time as the real and imaginary parts of one inverse FFT of fft.wgsl. The values at 0 and at
// width / 2 are real in a Hermitian row: their imaginary parts, rounding errors, are dropped, as masknmf's real part
// drops them.
//
// height and width are the lengths of the FFTs, those of the padded frames of real_fft_rows.wgsl. A row r is a valid
// shift if r <= max_shift_rows or r >= height - 1 - max_shift_rows, a column c likewise with max_shift_cols.
// peaks[(frames.y + t) height + r] = (the maximum of row r as bits, the maximum of its valid columns as bits, the
// first valid column with it, 0) for frame t of the input, the maximum of the valid columns of an invalid row the
// lowest f32 and its column 0xffffffff.

@group(0) @binding(0)
var<storage, read> columns: array<vec2<f32>>;
// exp(-2 pi i m / width)
@group(0) @binding(1)
var<storage, read> twiddles: array<vec2<f32>>;
@group(0) @binding(2)
var<storage, read_write> peaks: array<vec4<u32>>;
// x: frames of the input, y: the first of their rows in peaks, in frames
@group(0) @binding(3)
var<uniform> frames: vec4<u32>;

override height: u32;
override width: u32;
override n_half: u32;
override max_shift_rows: u32;
override max_shift_cols: u32;
// invocations per workgroup, a power of two
override wg_size: u32;
override max_length: u32 = width;

const lowest: f32 = -3.4028234663852886e38;

// the line of the inverse FFT, see fft.wgsl, and after it the reduction of the maxima over the invocations: per
// invocation, of each of the two rows, the maximum and the maximum of the valid columns, then the first valid column
// with it as f32, width for none. The reduction reuses the line, so a side of 2048 fits 32 KiB.
var<workgroup> line: array<vec2<f32>, max(2u * max_length, 3u * wg_size)>;

fn is_valid_row(r: u32) -> bool {
    return r <= max_shift_rows || r + 1u + max_shift_rows >= height;
}

fn is_valid_column(c: u32) -> bool {
    return c <= max_shift_cols || c + 1u + max_shift_cols >= width;
}

// value l of the Hermitian row y of frame t, from its first half
fn hermitian_value(t: u32, y: u32, l: u32) -> vec2<f32> {
    if (l >= n_half) {
        let v = columns[(t * height + y) * n_half + width - l];
        return vec2<f32>(v.x, -v.y);
    }
    let v = columns[(t * height + y) * n_half + l];
    if (l == 0u || 2u * l == width) {
        return vec2<f32>(v.x, 0.0);
    }
    return v;
}

// one workgroup per two rows and frame of the input
@compute @workgroup_size(wg_size)
fn cross_correlation_peaks(@builtin(workgroup_id) wid: vec3u, @builtin(local_invocation_index) lid: u32) {
    let y = 2u * wid.x;
    let t = wid.y;
    let has_second = y + 1u < height;
    // Z = Y0 + i Y1, the inverse FFT of Z is y0 + i y1 for the real inverse FFTs y0 and y1 of the rows
    for (var l = lid; l < width; l += wg_size) {
        let v0 = hermitian_value(t, y, l);
        var v1 = vec2<f32>(0.0);
        if (has_second) {
            v1 = hermitian_value(t, y + 1u, l);
        }
        line[l] = vec2<f32>(v0.x - v1.y, v0.y + v1.x);
    }
    workgroupBarrier();
    let result = transform(width, true, 0u, 0u, lid, wg_size);
    // the maxima of the columns of this invocation, in increasing order so that a tie keeps the first column
    let valid0 = is_valid_row(y);
    let valid1 = has_second && is_valid_row(y + 1u);
    var maximum = vec4<f32>(lowest);
    var maximum_columns = vec2<u32>(0xffffffffu);
    for (var c = lid; c < width; c += wg_size) {
        let value = line[result + c];
        maximum.x = max(maximum.x, value.x);
        maximum.z = max(maximum.z, value.y);
        if (is_valid_column(c)) {
            if (valid0 && value.x > maximum.y) {
                maximum.y = value.x;
                maximum_columns.x = c;
            }
            if (valid1 && value.y > maximum.w) {
                maximum.w = value.y;
                maximum_columns.y = c;
            }
        }
    }
    // all invocations have read the inverse FFT before the line holds the maxima
    workgroupBarrier();
    line[3u * lid] = maximum.xy;
    line[3u * lid + 1u] = maximum.zw;
    line[3u * lid + 2u] = vec2<f32>(f32(min(maximum_columns.x, width)), f32(min(maximum_columns.y, width)));
    workgroupBarrier();
    // the reduction over the invocations: the larger value, of equal values the smaller column
    for (var stride = wg_size / 2u; stride > 0u; stride /= 2u) {
        if (lid < stride) {
            let a0 = line[3u * lid];
            let a1 = line[3u * lid + 1u];
            let ca = line[3u * lid + 2u];
            let b0 = line[3u * (lid + stride)];
            let b1 = line[3u * (lid + stride) + 1u];
            let cb = line[3u * (lid + stride) + 2u];
            var m0 = vec2<f32>(max(a0.x, b0.x), a0.y);
            var m1 = vec2<f32>(max(a1.x, b1.x), a1.y);
            var cm = ca;
            if (b0.y > a0.y || (b0.y == a0.y && cb.x < ca.x)) {
                m0.y = b0.y;
                cm.x = cb.x;
            }
            if (b1.y > a1.y || (b1.y == a1.y && cb.y < ca.y)) {
                m1.y = b1.y;
                cm.y = cb.y;
            }
            line[3u * lid] = m0;
            line[3u * lid + 1u] = m1;
            line[3u * lid + 2u] = cm;
        }
        workgroupBarrier();
    }
    if (lid == 0u) {
        let m0 = line[0];
        let m1 = line[1];
        let cm = line[2];
        let columns = vec2<u32>(
            select(u32(cm.x), 0xffffffffu, cm.x >= f32(width)),
            select(u32(cm.y), 0xffffffffu, cm.y >= f32(width)),
        );
        let first = (frames.y + t) * height + y;
        peaks[first] = vec4<u32>(bitcast<u32>(m0.x), bitcast<u32>(m0.y), columns.x, 0u);
        if (has_second) {
            peaks[first + 1u] = vec4<u32>(bitcast<u32>(m1.x), bitcast<u32>(m1.y), columns.y, 0u);
        }
    }
}
