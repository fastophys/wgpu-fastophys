// masknmf's integer shifts of the patches of _estimate_patchwise_rigid_shifts (piecewise rigid motion correction) for
// the frames of a batch, from the inverse column FFTs of the spectra of the patches (ifft_columns of fft_columns.wgsl):
//
//     patch_peaks:          the cross-correlations of the patches with the patches of the template, here without the
//                           factor 1 / (patch_height patch_width): the inverse FFTs of the rows of the inverse column
//                           FFTs, two rows at a time as the real and imaginary parts of one inverse FFT of fft.wgsl,
//                           see cross_correlation_peaks.wgsl. Into peaks, per patch: its maximum, the maximum in the
//                           window of its frame, and the first position of the latter in row-major order. One
//                           workgroup per patch.
//     patch_integer_shifts: masknmf's argmax of each patch with the positions outside the window set to -|amax|, amax
//                           the maximum of the cross-correlations of all patches of the batch. So the maximum in the
//                           window wins unless it is at most -|amax|: then the first position outside the window
//                           wins, or the first of the two on a tie. shifts[s] = (row, column) of patch s as f32. One
//                           workgroup.
//
// Patch s of the batch is patch s % n_patches of frame s / n_patches. The window of a frame with the rigid shift (s0,
// s1) is masknmf's _valid_pixel_identifier: the rows r with lower <= r <= upper or lower <= r + patch_height <= upper,
// for the float32 bounds lower = -s0 - max_deviation_rows + patch_height and upper = -s0 + max_deviation_rows +
// patch_height, and the columns likewise with s1.

// [patches, patch_height, n_half], the inverse column FFTs of the patches spectra.y:spectra.y + spectra.x of the batch
@group(0) @binding(0)
var<storage, read> columns: array<vec2<f32>>;
// exp(-2 pi i m / patch_width)
@group(0) @binding(1)
var<storage, read> twiddles: array<vec2<f32>>;
// the rigid shifts of the frames of the batch
@group(0) @binding(2)
var<storage, read> rigid_shifts: array<vec2<f32>>;
// per patch of the batch: its maximum as bits, the maximum in the window as bits, the position of the latter, 0
@group(0) @binding(3)
var<storage, read_write> peaks: array<vec4<u32>>;
@group(0) @binding(4)
var<storage, read_write> shifts: array<vec2<f32>>;
// patch_peaks: x the patches of the dispatch, y the first of them in the batch; patch_integer_shifts: x the patches of
// the batch
@group(0) @binding(5)
var<uniform> spectra: vec4<u32>;

override patch_height: u32;
override patch_width: u32;
override n_half: u32 = patch_width / 2u + 1u;
// the patches of a frame
override n_patches: u32;
override max_deviation_rows: u32;
override max_deviation_cols: u32;
// invocations per workgroup, a power of two
override wg_size: u32;
override max_length: u32 = patch_width;

const lowest: f32 = -3.4028234663852886e38;

// the line of the inverse FFT, see fft.wgsl, and after it the reduction over the invocations: per invocation its
// maximum and its maximum in the window, then the position of the latter as f32, patch_height patch_width for none
var<workgroup> line: array<vec2<f32>, max(2u * max_length, 2u * wg_size)>;
var<workgroup> partial: array<f32, wg_size>;

// masknmf's float32 bounds of the window of the rigid shift s with the deviation d, on an axis of n positions
fn window_bounds(s: f32, d: u32, n: u32) -> vec2<f32> {
    return vec2<f32>(-s - f32(d) + f32(n), -s + f32(d) + f32(n));
}

// whether position i of an axis of n positions is in the window with the bounds b
fn in_window(i: u32, b: vec2<f32>, n: u32) -> bool {
    let a = f32(i);
    let c = f32(i + n);
    return (a >= b.x && a <= b.y) || (c >= b.x && c <= b.y);
}

// the first position in row-major order outside the window with the bounds rows and columns, 0xffffffff for none
fn get_first_invalid(rows: vec2<f32>, columns: vec2<f32>) -> u32 {
    if (!in_window(0u, rows, patch_height)) {
        return 0u;
    }
    for (var c = 0u; c < patch_width; c++) {
        if (!in_window(c, columns, patch_width)) {
            return c;
        }
    }
    for (var r = 1u; r < patch_height; r++) {
        if (!in_window(r, rows, patch_height)) {
            return r * patch_width;
        }
    }
    return 0xffffffffu;
}

// value l of the Hermitian row y of patch s of the dispatch, from its first half
fn hermitian_value(s: u32, y: u32, l: u32) -> vec2<f32> {
    if (l >= n_half) {
        let v = columns[(s * patch_height + y) * n_half + patch_width - l];
        return vec2<f32>(v.x, -v.y);
    }
    let v = columns[(s * patch_height + y) * n_half + l];
    if (l == 0u || 2u * l == patch_width) {
        return vec2<f32>(v.x, 0.0);
    }
    return v;
}

// one workgroup per patch of the dispatch
@compute @workgroup_size(wg_size)
fn patch_peaks(@builtin(workgroup_id) wid: vec3u, @builtin(local_invocation_index) lid: u32) {
    let s = wid.x;
    let shift = rigid_shifts[(spectra.y + s) / n_patches];
    let rows = window_bounds(shift.x, max_deviation_rows, patch_height);
    let columns_window = window_bounds(shift.y, max_deviation_cols, patch_width);
    let none = patch_height * patch_width;
    // the maxima of the positions of this invocation; of equal maxima in the window the first position
    var maximum = lowest;
    var best = lowest;
    var best_index = none;
    for (var y = 0u; y < patch_height; y += 2u) {
        let has_second = y + 1u < patch_height;
        // Z = Y0 + i Y1, the inverse FFT of Z is y0 + i y1 for the real inverse FFTs y0 and y1 of the rows
        for (var l = lid; l < patch_width; l += wg_size) {
            let v0 = hermitian_value(s, y, l);
            var v1 = vec2<f32>(0.0);
            if (has_second) {
                v1 = hermitian_value(s, y + 1u, l);
            }
            line[l] = vec2<f32>(v0.x - v1.y, v0.y + v1.x);
        }
        workgroupBarrier();
        let result = transform(patch_width, true, 0u, 0u, lid, wg_size);
        let valid0 = in_window(y, rows, patch_height);
        let valid1 = has_second && in_window(y + 1u, rows, patch_height);
        for (var c = lid; c < patch_width; c += wg_size) {
            let value = line[result + c];
            maximum = max(maximum, value.x);
            if (has_second) {
                maximum = max(maximum, value.y);
            }
            if (in_window(c, columns_window, patch_width)) {
                let index0 = y * patch_width + c;
                if (valid0 && (value.x > best || (value.x == best && index0 < best_index))) {
                    best = value.x;
                    best_index = index0;
                }
                let index1 = index0 + patch_width;
                if (valid1 && (value.y > best || (value.y == best && index1 < best_index))) {
                    best = value.y;
                    best_index = index1;
                }
            }
        }
        // all invocations have read the inverse FFT before the line holds the next rows
        workgroupBarrier();
    }
    line[2u * lid] = vec2<f32>(maximum, best);
    line[2u * lid + 1u] = vec2<f32>(f32(best_index), 0.0);
    workgroupBarrier();
    // the reduction over the invocations: the larger maximum; the larger maximum in the window, of equal ones the
    // smaller position
    for (var stride = wg_size / 2u; stride > 0u; stride /= 2u) {
        if (lid < stride) {
            let a = line[2u * lid];
            let b = line[2u * (lid + stride)];
            let index_a = line[2u * lid + 1u].x;
            let index_b = line[2u * (lid + stride) + 1u].x;
            var m = vec2<f32>(max(a.x, b.x), a.y);
            var index = index_a;
            if (b.y > a.y || (b.y == a.y && index_b < index_a)) {
                m.y = b.y;
                index = index_b;
            }
            line[2u * lid] = m;
            line[2u * lid + 1u] = vec2<f32>(index, 0.0);
        }
        workgroupBarrier();
    }
    if (lid == 0u) {
        let m = line[0];
        peaks[spectra.y + s] = vec4<u32>(bitcast<u32>(m.x), bitcast<u32>(m.y), u32(line[1].x), 0u);
    }
}

// one workgroup
@compute @workgroup_size(wg_size)
fn patch_integer_shifts(@builtin(local_invocation_index) lid: u32) {
    let n = spectra.x;
    // amax
    var maximum = lowest;
    for (var e = lid; e < n; e += wg_size) {
        maximum = max(maximum, bitcast<f32>(peaks[e].x));
    }
    partial[lid] = maximum;
    workgroupBarrier();
    for (var stride = wg_size / 2u; stride > 0u; stride /= 2u) {
        if (lid < stride) {
            partial[lid] = max(partial[lid], partial[lid + stride]);
        }
        workgroupBarrier();
    }
    let invalid_value = -abs(partial[0]);
    for (var s = lid; s < n; s += wg_size) {
        let p = peaks[s];
        let best = bitcast<f32>(p.y);
        let shift = rigid_shifts[s / n_patches];
        let first_invalid = get_first_invalid(
            window_bounds(shift.x, max_deviation_rows, patch_height),
            window_bounds(shift.y, max_deviation_cols, patch_width),
        );
        var index = p.z;
        if (first_invalid != 0xffffffffu && best <= invalid_value) {
            index = select(first_invalid, min(p.z, first_invalid), best == invalid_value);
        }
        shifts[s] = vec2<f32>(f32(index / patch_width), f32(index % patch_width));
    }
}
