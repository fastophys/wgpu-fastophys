// masknmf's apply_rigid_shifts (RigidRegistrationArray) on masknmf's window of the rows first_row:first_row + n_rows of
// each frame (_window_bounds): n_window_rows x n_window_cols pixels from row window_first_row and column -col_offset of
// the frame on, the rows and columns beyond the frame copies of its edge rows and columns. masknmf's 2D FFT,
// multiplication by the phase ramp of the shift and inverse FFT, as FFTs along the columns of the window and then along
// its rows, since the ramp is a product of a row term and a column term:
//
//     shift_columns: per column of the frame, FFT, times the row ramp of the frame, inverse FFT; the rows first_row:
//                    first_row + n_rows of the frame are kept in window_rows [n_frames of the chunk, n_rows, width],
//                    complex. Two columns at a time: the FFT of the two real columns as the real and imaginary parts of
//                    one complex column, separated into the FFTs of the two. The columns of the window beyond the frame
//                    are copies of its edge columns, their results those of the edge columns.
//     shift_rows:    per row of window_rows, the same along the row with the column ramp; the real part at the columns
//                    of the frame in out: float32 in tiles, the rows of each frame in tiles of tile_width pixels, the
//                    frames of each tile of a row contiguous, pixel (r, c) of frame t at ((r n_tiles + c / tile_width)
//                    n_out_frames + t) tile_width + c % tile_width; or with int16_rows rounded to int16 minus offset,
//                    row by row, two per u32 (the one of the even column in the low 16 bits), each row from a new u32,
//                    pixel (r, c) of frame t in u32 (t n_rows + r) words_per_row + c / 2; r a row of window_rows. Two
//                    rows at a time: the real parts of their inverse FFTs as the real and imaginary parts of one
//                    inverse FFT, of the Hermitian parts of the products.
//
// These two hold two lines in workgroup memory (lines 2). Where the device does not hold them, the same computation
// runs with one line (lines 1) in four dispatches, the spectra between them in the buffer spectra, with the same
// results, as each transform has the same butterflies:
//
//     shift_columns_forward: the FFT of two columns, separated, times the row ramp, into spectra
//                            [n_frames of the chunk, width, n_window_rows]
//     shift_columns_inverse: the inverse FFT of one column of spectra into window_rows
//     shift_rows_forward:    the FFT of one row of window_rows into spectra [n_frames of the chunk, n_rows, n_window_cols]
//     shift_rows_inverse:    two rows of spectra times the column ramp, their inverse FFT into out
//
// The raw frames of a chunk are the rows raw_first_row:raw_first_row + raw_rows of each frame, integers of raw_bits
// bits, unsigned if raw_unsigned: 16-bit integers two per u32 (the one of the even index in the low 16 bits), or 8-bit
// integers four per u32 (the first 8 bits are the value of the index that is a multiple of 4, the next 8 bits the value
// after it, and so on); they hold the rows of the window in the frame. The ramps include the 1 / n of each pair of
// transforms. The FFTs are those of fft.wgsl, of one line by all wg_size invocations of a workgroup or of two lines by
// half of them each.

@group(0) @binding(0)
var<storage, read> raw: array<u32>;
// [n_frames, n_window_rows + n_window_cols], the row ramp then the column ramp of each frame
@group(0) @binding(1)
var<storage, read> ramps: array<vec2<f32>>;
// exp(-2 pi i m / n) for the length n of the transforms of the entry point
@group(0) @binding(2)
var<storage, read> twiddles: array<vec2<f32>>;
@group(0) @binding(3)
var<storage, read_write> window_rows: array<vec2<f32>>;
@group(0) @binding(4)
var<storage, read_write> out: array<u32>;
// x: frames of the chunk, y: its first frame in ramps, z: its first frame in out, w: its first frame in raw
@group(0) @binding(5)
var<uniform> chunk: vec4<u32>;
// the spectra between the dispatches with one line
@group(0) @binding(6)
var<storage, read_write> spectra: array<vec2<f32>>;

override height: u32;
override width: u32;
override n_window_rows: u32;
override n_window_cols: u32;
// the row of the frame at the first row of the window, negative above the frame
override window_first_row: i32;
// the column of the window at the first column of the frame
override col_offset: u32;
override first_row: u32;
override n_rows: u32;
// the rows of each frame in raw
override raw_first_row: u32 = 0u;
override raw_rows: u32 = height;
override raw_unsigned: bool;
// 16 or 8
override raw_bits: u32 = 16u;
// raw holds float32 frames instead of integers: the highpassed reference frames of highpass_frames.wgsl
override raw_float: bool = false;
// out row by row in int16 values, else in tiles of float32 values
override int16_rows: bool = false;
// subtracted from the values before they are rounded to int16, 32768 for uint16 movies
override offset: f32 = 0.0;
// frames of out
override n_out_frames: u32;
override max_length: u32 = max(n_window_rows, n_window_cols);
// the lines in workgroup memory: 2 for shift_columns and shift_rows, 1 for the others
override lines: u32 = 2u;
// invocations per workgroup, even
override wg_size: u32;
override n_tiles: u32 = (width + tile_width - 1u) / tile_width;
// the u32 of a row of out with int16_rows
override words_per_row: u32 = (width + 1u) / 2u;

const tile_width: u32 = 16u;

// the lines of a workgroup, 2 max_length values each, line k from 2 max_length k, a line in the half at offset 0
// or max_length of its values
var<workgroup> line: array<vec2<f32>, 2u * lines * max_length>;

// pixel (y, x) of frame t of the chunk, y a row of the frame in raw
fn raw_value(t: u32, y: u32, x: u32) -> f32 {
    let index = (t * raw_rows + y - raw_first_row) * width + x;
    if (raw_float) {
        return bitcast<f32>(raw[index]);
    }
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

// the row of the window at row r of window_rows, row first_row + r of the frame
fn window_row(r: u32) -> u32 {
    return u32(i32(first_row + r) - window_first_row);
}

// the two columns first_column and first_column + 1 of frame t of the chunk as the real and imaginary parts of one
// complex column in line 0, a column beyond the frame its last column, and its FFT; returns the offset of the FFT
fn transform_columns(first_column: u32, t: u32, lid: u32) -> u32 {
    for (var i = lid; i < n_window_rows; i += wg_size) {
        let y = u32(clamp(window_first_row + i32(i), 0, i32(height) - 1));
        let x1 = min(first_column + 1u, width - 1u);
        line[i] = vec2<f32>(raw_value(chunk.w + t, y, first_column), raw_value(chunk.w + t, y, x1));
    }
    workgroupBarrier();
    return transform(n_window_rows, false, 0u, 0u, lid, wg_size);
}

// FFT k of the first column (kk 0) or of the second column (kk 1) of the FFT U at u of transform_columns, from U[k]
// and U[n - k], (U[k] + conj(U[n - k])) / 2 and (U[k] - conj(U[n - k])) / 2i, times the row ramp of frame t
fn column_spectrum(u: u32, k: u32, kk: u32, t: u32) -> vec2<f32> {
    let n = n_window_rows;
    let a = line[u + k];
    let b = line[u + (n - k) % n];
    let r = ramps[(chunk.y + t) * (n_window_rows + n_window_cols) + k];
    if (kk == 0u) {
        return complex_mul(vec2<f32>(a.x + b.x, a.y - b.y) * 0.5, r);
    }
    return complex_mul(vec2<f32>(a.y + b.y, b.x - a.x) * 0.5, r);
}

// h0 + i h1 at j with h the Hermitian part of V = W times the column ramp of frame t, (V[j] + conj(V[n - j])) / 2, for
// the FFTs W0 and W1 of two rows at j and at n - j
fn hermitian_parts(w0_j: vec2<f32>, w0_m: vec2<f32>, w1_j: vec2<f32>, w1_m: vec2<f32>, j: u32, t: u32) -> vec2<f32> {
    let n = n_window_cols;
    let ramp = (chunk.y + t) * (n_window_rows + n_window_cols) + n_window_rows;
    let r_j = ramps[ramp + j];
    let r_m = ramps[ramp + (n - j) % n];
    let v0 = complex_mul(w0_j, r_j);
    let v0_m = complex_mul(w0_m, r_m);
    let v1 = complex_mul(w1_j, r_j);
    let v1_m = complex_mul(w1_m, r_m);
    let h0 = vec2<f32>(v0.x + v0_m.x, v0.y - v0_m.y) * 0.5;
    let h1 = vec2<f32>(v1.x + v1_m.x, v1.y - v1_m.y) * 0.5;
    return vec2<f32>(h0.x - h1.y, h0.y + h1.x);
}

// the value rounded to int16 minus offset, in the low 16 bits, as tile_frames.wgsl rounds it
fn int16_bits(value: f32) -> u32 {
    return u32(i32(clamp(round(value) - offset, -32768.0, 32767.0))) & 0xffffu;
}

// the rows first and first + 1 of window_rows of frame t of the chunk into out from the inverse FFT at result: the
// first row the real parts, the second the imaginary parts; a row beyond n_rows is not stored. With int16_rows, one
// invocation stores the two columns of a u32, 0 for a column beyond the frame.
fn store_rows(first: u32, t: u32, result: u32, lid: u32) {
    if (int16_rows) {
        for (var e = lid; e < 2u * words_per_row; e += wg_size) {
            let kk = e / words_per_row;
            let x = 2u * (e % words_per_row);
            let r = first + kk;
            if (r < n_rows) {
                let low = line[result + col_offset + x];
                var bits = int16_bits(select(low.x, low.y, kk == 1u));
                if (x + 1u < width) {
                    let high = line[result + col_offset + x + 1u];
                    bits |= int16_bits(select(high.x, high.y, kk == 1u)) << 16u;
                }
                out[((chunk.z + t) * n_rows + r) * words_per_row + x / 2u] = bits;
            }
        }
        return;
    }
    for (var e = lid; e < 2u * width; e += wg_size) {
        let kk = e / width;
        let x = e % width;
        let r = first + kk;
        if (r < n_rows) {
            let pixels = line[result + col_offset + x];
            let index = ((r * n_tiles + x / tile_width) * n_out_frames + chunk.z + t) * tile_width + x % tile_width;
            out[index] = bitcast<u32>(select(pixels.x, pixels.y, kk == 1u));
        }
    }
}

// one workgroup per two adjacent columns of the frame and frame of the chunk
@compute @workgroup_size(wg_size)
fn shift_columns(@builtin(workgroup_id) wid: vec3u, @builtin(local_invocation_index) lid: u32) {
    let first_column = 2u * wid.x;
    let t = wid.y;
    if (t >= chunk.x) {
        return;
    }
    let u = transform_columns(first_column, t, lid);
    // the FFTs of the two columns times the ramp, into the other half of each line
    let n = n_window_rows;
    let other = max_length - u;
    for (var k = lid; k < n; k += wg_size) {
        line[other + k] = column_spectrum(u, k, 0u, t);
        line[2u * max_length + other + k] = column_spectrum(u, k, 1u, t);
    }
    workgroupBarrier();
    let half = wg_size / 2u;
    let k = lid / half;
    let result = transform(n, true, other, 2u * max_length * k, lid % half, half);
    // adjacent invocations store the two columns of a row
    for (var e = lid; e < 2u * n_rows; e += wg_size) {
        let r = e / 2u;
        let kk = e % 2u;
        if (first_column + kk < width) {
            let value = line[2u * max_length * kk + result + window_row(r)];
            window_rows[(t * n_rows + r) * width + first_column + kk] = value;
        }
    }
}

// one workgroup per two rows of window_rows and frame of the chunk
@compute @workgroup_size(wg_size)
fn shift_rows(@builtin(workgroup_id) wid: vec3u, @builtin(local_invocation_index) lid: u32) {
    let first = 2u * wid.x;
    let t = wid.y;
    if (t >= chunk.x) {
        return;
    }
    // adjacent invocations load adjacent values of a row, the columns of the window beyond the frame those of its
    // edge columns; a row beyond n_rows reads the last row and is not stored
    for (var e = lid; e < 2u * n_window_cols; e += wg_size) {
        let kk = e / n_window_cols;
        let i = e % n_window_cols;
        let r = min(first + kk, n_rows - 1u);
        let x = u32(clamp(i32(i) - i32(col_offset), 0, i32(width) - 1));
        line[2u * max_length * kk + i] = window_rows[(t * n_rows + r) * width + x];
    }
    workgroupBarrier();
    let n = n_window_cols;
    let half = wg_size / 2u;
    let k = lid / half;
    let w = transform(n, false, 0u, 2u * max_length * k, lid % half, half);
    // h0 + i h1 of the two rows into the other half of line 0
    let other = max_length - w;
    for (var j = lid; j < n; j += wg_size) {
        let m = (n - j) % n;
        let w1 = 2u * max_length + w;
        line[other + j] = hermitian_parts(line[w + j], line[w + m], line[w1 + j], line[w1 + m], j, t);
    }
    workgroupBarrier();
    store_rows(first, t, transform(n, true, other, 0u, lid, wg_size), lid);
}

// one workgroup per two adjacent columns of the frame and frame of the chunk, one line
@compute @workgroup_size(wg_size)
fn shift_columns_forward(@builtin(workgroup_id) wid: vec3u, @builtin(local_invocation_index) lid: u32) {
    let first_column = 2u * wid.x;
    let t = wid.y;
    if (t >= chunk.x) {
        return;
    }
    let u = transform_columns(first_column, t, lid);
    let n = n_window_rows;
    for (var k = lid; k < n; k += wg_size) {
        spectra[(t * width + first_column) * n + k] = column_spectrum(u, k, 0u, t);
        if (first_column + 1u < width) {
            spectra[(t * width + first_column + 1u) * n + k] = column_spectrum(u, k, 1u, t);
        }
    }
}

// one workgroup per column of the frame and frame of the chunk, one line
@compute @workgroup_size(wg_size)
fn shift_columns_inverse(@builtin(workgroup_id) wid: vec3u, @builtin(local_invocation_index) lid: u32) {
    let column = wid.x;
    let t = wid.y;
    if (t >= chunk.x) {
        return;
    }
    let n = n_window_rows;
    for (var k = lid; k < n; k += wg_size) {
        line[k] = spectra[(t * width + column) * n + k];
    }
    workgroupBarrier();
    let result = transform(n, true, 0u, 0u, lid, wg_size);
    for (var r = lid; r < n_rows; r += wg_size) {
        window_rows[(t * n_rows + r) * width + column] = line[result + window_row(r)];
    }
}

// one workgroup per row of window_rows and frame of the chunk, one line
@compute @workgroup_size(wg_size)
fn shift_rows_forward(@builtin(workgroup_id) wid: vec3u, @builtin(local_invocation_index) lid: u32) {
    let row = wid.x;
    let t = wid.y;
    if (t >= chunk.x) {
        return;
    }
    for (var i = lid; i < n_window_cols; i += wg_size) {
        let x = u32(clamp(i32(i) - i32(col_offset), 0, i32(width) - 1));
        line[i] = window_rows[(t * n_rows + row) * width + x];
    }
    workgroupBarrier();
    let n = n_window_cols;
    let w = transform(n, false, 0u, 0u, lid, wg_size);
    for (var j = lid; j < n; j += wg_size) {
        spectra[(t * n_rows + row) * n + j] = line[w + j];
    }
}

// one workgroup per two rows of window_rows and frame of the chunk, one line; a row beyond n_rows reads the last row
// and is not stored
@compute @workgroup_size(wg_size)
fn shift_rows_inverse(@builtin(workgroup_id) wid: vec3u, @builtin(local_invocation_index) lid: u32) {
    let first = 2u * wid.x;
    let t = wid.y;
    if (t >= chunk.x) {
        return;
    }
    let n = n_window_cols;
    let w0 = (t * n_rows + first) * n;
    let w1 = (t * n_rows + min(first + 1u, n_rows - 1u)) * n;
    for (var j = lid; j < n; j += wg_size) {
        let m = (n - j) % n;
        line[j] = hermitian_parts(spectra[w0 + j], spectra[w0 + m], spectra[w1 + j], spectra[w1 + m], j, t);
    }
    workgroupBarrier();
    store_rows(first, t, transform(n, true, 0u, 0u, lid, wg_size), lid);
}
