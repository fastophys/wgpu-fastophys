// masknmf's apply_rigid_shifts (RigidRegistrationArray) for whole frames, on masknmf's window of each frame
// (_window_bounds): n_window_rows x n_window_cols pixels with the frame from row row_offset and column col_offset on,
// the rows and columns beyond the frame copies of its edge rows and columns. masknmf's 2D FFT, multiplication by the
// phase ramp of the shift and inverse FFT, as FFTs along the columns of the window and then along its rows, since the
// ramp is a product of a row term and a column term:
//
//     shift_columns: per column of the frame, FFT, times the row ramp of the frame, inverse FFT; the rows of the frame
//                    are kept in window_rows [n_frames of the chunk, height, width], complex. Two columns at a time:
//                    the FFT of the two real columns as the real and imaginary parts of one complex column, separated
//                    into the FFTs of the two. The columns of the window beyond the frame are copies of its edge
//                    columns, their results those of the edge columns.
//     shift_rows:    per row first_row:first_row + n_rows of the frame, the same along the row with the column ramp;
//                    the real part at the columns of the frame, rounded to int16 minus offset (32768 for uint16 movies)
//                    two per u32, or with float_output the values themselves, in out in tiles: the rows of each frame
//                    in tiles of tile_width pixels, the frames of each tile of a row contiguous, pixel (r, c) of frame
//                    t at ((r n_tiles + c / tile_width) n_out_frames + t) tile_width + c % tile_width. Two rows at a
//                    time: the real parts of their inverse FFTs as the real and imaginary parts of one inverse FFT, of
//                    the Hermitian parts of the products.
//
// The raw frames of a chunk are int16 or uint16 values, two per u32. The ramps include the 1 / n of each pair of
// transforms. The FFTs are Stockham FFTs of radices 4, 2, 3, 5 and 7 in workgroup memory, of one line by all wg_size
// invocations of a workgroup or of two lines by half of them each.

@group(0) @binding(0)
var<storage, read> raw: array<u32>;
// [n_frames, n_window_rows + n_window_cols], the row ramp then the column ramp of each frame of the movie
@group(0) @binding(1)
var<storage, read> ramps: array<vec2<f32>>;
// exp(-2 pi i m / n) for the length n of the transforms of the entry point
@group(0) @binding(2)
var<storage, read> twiddles: array<vec2<f32>>;
@group(0) @binding(3)
var<storage, read_write> window_rows: array<vec2<f32>>;
@group(0) @binding(4)
var<storage, read_write> out: array<u32>;
// x: frames of the chunk, y: its first frame in the movie, z: its first frame in out
@group(0) @binding(5)
var<uniform> chunk: vec4<u32>;

override height: u32;
override width: u32;
override n_window_rows: u32;
override n_window_cols: u32;
override row_offset: u32;
override col_offset: u32;
override first_row: u32;
override n_rows: u32;
override raw_unsigned: bool;
override offset: f32;
override float_output: bool;
// frames of out
override n_out_frames: u32;
override max_length: u32 = max(n_window_rows, n_window_cols);
// invocations per workgroup, even
override wg_size: u32;
override n_tiles: u32 = (width + tile_width - 1u) / tile_width;

const tile_width: u32 = 16u;

// the two lines of a workgroup, 2 max_length values each, line k from 2 max_length k, a line in the half at offset 0
// or max_length of its values
var<workgroup> line: array<vec2<f32>, 4u * max_length>;

// pixel (y, x) of frame t of the chunk
fn raw_value(t: u32, y: u32, x: u32) -> f32 {
    let index = (t * height + y) * width + x;
    let word = raw[index / 2u];
    let half = select(word & 0xffffu, word >> 16u, (index & 1u) == 1u);
    if (raw_unsigned) {
        return f32(half);
    }
    return f32(i32(half << 16u) >> 16u);
}

// the value rounded to int16 minus offset, in the low 16 bits
fn int16_bits(value: f32) -> u32 {
    return u32(i32(clamp(round(value) - offset, -32768.0, 32767.0))) & 0xffffu;
}

// cos and sin of 2 pi k / 3, 5 and 7 for the butterflies of radix 3, 5 and 7
const c3: f32 = -0.5;
const s3: f32 = 0.8660254037844386;
const c5_1: f32 = 0.30901699437494745;
const c5_2: f32 = -0.8090169943749475;
const s5_1: f32 = 0.9510565162951535;
const s5_2: f32 = 0.5877852522924731;
const c7_1: f32 = 0.6234898018587336;
const c7_2: f32 = -0.22252093395631434;
const c7_3: f32 = -0.9009688679024191;
const s7_1: f32 = 0.7818314824680298;
const s7_2: f32 = 0.9749279121818236;
const s7_3: f32 = 0.4338837391175582;

fn complex_mul(x: vec2<f32>, y: vec2<f32>) -> vec2<f32> {
    return vec2<f32>(x.x * y.x - x.y * y.y, x.x * y.y + x.y * y.x);
}

// -i d x
fn minus_i(x: vec2<f32>, d: f32) -> vec2<f32> {
    return d * vec2<f32>(x.y, -x.x);
}

// line[index] times exp(-2 pi i m / n), or its conjugate for d = -1
fn twiddled(index: u32, m: u32, d: f32) -> vec2<f32> {
    let w = twiddles[m];
    return complex_mul(line[index], vec2<f32>(w.x, d * w.y));
}

// The butterflies of a stage: the inputs line[input + q n_r] times their twiddles exp(-2 pi i q tw / n), their DFT of
// size r (inverse for d = -1) in line[output + k ns]

fn butterfly2(input: u32, output: u32, n_r: u32, ns: u32, tw: u32, d: f32) {
    let v0 = line[input];
    let v1 = twiddled(input + n_r, tw, d);
    line[output] = v0 + v1;
    line[output + ns] = v0 - v1;
}

fn butterfly3(input: u32, output: u32, n_r: u32, ns: u32, tw: u32, d: f32) {
    let v0 = line[input];
    let v1 = twiddled(input + n_r, tw, d);
    let v2 = twiddled(input + 2u * n_r, 2u * tw, d);
    let a1 = v1 + v2;
    let b1 = minus_i(v1 - v2, d) * s3;
    let x1 = v0 + a1 * c3;
    line[output] = v0 + a1;
    line[output + ns] = x1 + b1;
    line[output + 2u * ns] = x1 - b1;
}

fn butterfly4(input: u32, output: u32, n_r: u32, ns: u32, tw: u32, d: f32) {
    let v0 = line[input];
    let v1 = twiddled(input + n_r, tw, d);
    let v2 = twiddled(input + 2u * n_r, 2u * tw, d);
    let v3 = twiddled(input + 3u * n_r, 3u * tw, d);
    let t0 = v0 + v2;
    let t1 = v0 - v2;
    let t2 = v1 + v3;
    let t3 = minus_i(v1 - v3, d);
    line[output] = t0 + t2;
    line[output + ns] = t1 + t3;
    line[output + 2u * ns] = t0 - t2;
    line[output + 3u * ns] = t1 - t3;
}

fn butterfly5(input: u32, output: u32, n_r: u32, ns: u32, tw: u32, d: f32) {
    let v0 = line[input];
    let v1 = twiddled(input + n_r, tw, d);
    let v2 = twiddled(input + 2u * n_r, 2u * tw, d);
    let v3 = twiddled(input + 3u * n_r, 3u * tw, d);
    let v4 = twiddled(input + 4u * n_r, 4u * tw, d);
    let a1 = v1 + v4;
    let a2 = v2 + v3;
    let b1 = minus_i(v1 - v4, d);
    let b2 = minus_i(v2 - v3, d);
    let x1 = v0 + a1 * c5_1 + a2 * c5_2;
    let x2 = v0 + a1 * c5_2 + a2 * c5_1;
    let y1 = b1 * s5_1 + b2 * s5_2;
    let y2 = b1 * s5_2 - b2 * s5_1;
    line[output] = v0 + a1 + a2;
    line[output + ns] = x1 + y1;
    line[output + 2u * ns] = x2 + y2;
    line[output + 3u * ns] = x2 - y2;
    line[output + 4u * ns] = x1 - y1;
}

fn butterfly7(input: u32, output: u32, n_r: u32, ns: u32, tw: u32, d: f32) {
    let v0 = line[input];
    let v1 = twiddled(input + n_r, tw, d);
    let v2 = twiddled(input + 2u * n_r, 2u * tw, d);
    let v3 = twiddled(input + 3u * n_r, 3u * tw, d);
    let v4 = twiddled(input + 4u * n_r, 4u * tw, d);
    let v5 = twiddled(input + 5u * n_r, 5u * tw, d);
    let v6 = twiddled(input + 6u * n_r, 6u * tw, d);
    let a1 = v1 + v6;
    let a2 = v2 + v5;
    let a3 = v3 + v4;
    let b1 = minus_i(v1 - v6, d);
    let b2 = minus_i(v2 - v5, d);
    let b3 = minus_i(v3 - v4, d);
    let x1 = v0 + a1 * c7_1 + a2 * c7_2 + a3 * c7_3;
    let x2 = v0 + a1 * c7_2 + a2 * c7_3 + a3 * c7_1;
    let x3 = v0 + a1 * c7_3 + a2 * c7_1 + a3 * c7_2;
    let y1 = b1 * s7_1 + b2 * s7_2 + b3 * s7_3;
    let y2 = b1 * s7_2 - b2 * s7_3 - b3 * s7_1;
    let y3 = b1 * s7_3 - b2 * s7_1 + b3 * s7_2;
    line[output] = v0 + a1 + a2 + a3;
    line[output + ns] = x1 + y1;
    line[output + 2u * ns] = x2 + y2;
    line[output + 3u * ns] = x3 + y3;
    line[output + 4u * ns] = x3 - y3;
    line[output + 5u * ns] = x2 - y2;
    line[output + 6u * ns] = x1 - y1;
}

// the DFT of the n values of the line at base of line from offset start, inverse (with conjugate twiddles) if
// inverse, by n_invocations invocations, lid the index of the invocation among them; returns the offset of the result.
// Each stage of radix r combines r transforms of length ns into one of length ns r (Stockham, natural order).
fn transform(n: u32, inverse: bool, start: u32, base: u32, lid: u32, n_invocations: u32) -> u32 {
    let d = select(1.0, -1.0, inverse);
    var source = start;
    var ns = 1u;
    var remaining = n;
    while (remaining > 1u) {
        var r = 7u;
        if (remaining % 4u == 0u) {
            r = 4u;
        } else if (remaining % 2u == 0u) {
            r = 2u;
        } else if (remaining % 3u == 0u) {
            r = 3u;
        } else if (remaining % 5u == 0u) {
            r = 5u;
        }
        let destination = max_length - source;
        let n_r = n / r;
        let stride = n / (ns * r);
        for (var j = lid; j < n_r; j += n_invocations) {
            let position = j % ns;
            let input = base + source + j;
            let output = base + destination + (j - position) * r + position;
            let tw = position * stride;
            if (r == 4u) {
                butterfly4(input, output, n_r, ns, tw, d);
            } else if (r == 2u) {
                butterfly2(input, output, n_r, ns, tw, d);
            } else if (r == 3u) {
                butterfly3(input, output, n_r, ns, tw, d);
            } else if (r == 5u) {
                butterfly5(input, output, n_r, ns, tw, d);
            } else {
                butterfly7(input, output, n_r, ns, tw, d);
            }
        }
        workgroupBarrier();
        source = destination;
        ns *= r;
        remaining /= r;
    }
    return source;
}

// one workgroup per two adjacent columns of the frame and frame of the chunk
@compute @workgroup_size(wg_size)
fn shift_columns(@builtin(workgroup_id) wid: vec3u, @builtin(local_invocation_index) lid: u32) {
    let first_column = 2u * wid.x;
    let t = wid.y;
    if (t >= chunk.x) {
        return;
    }
    // the two columns as the real and imaginary parts of one complex column in line 0, a column beyond the frame its
    // last column
    for (var i = lid; i < n_window_rows; i += wg_size) {
        let y = u32(clamp(i32(i) - i32(row_offset), 0, i32(height) - 1));
        let x1 = min(first_column + 1u, width - 1u);
        line[i] = vec2<f32>(raw_value(t, y, first_column), raw_value(t, y, x1));
    }
    workgroupBarrier();
    let n = n_window_rows;
    let u = transform(n, false, 0u, 0u, lid, wg_size);
    // the FFTs of the two columns from U[k] and U[n - k], (U[k] + conj(U[n - k])) / 2 and (U[k] - conj(U[n - k])) / 2i,
    // times the ramp, into the other half of each line
    let ramp = (chunk.y + t) * (n_window_rows + n_window_cols);
    let other = max_length - u;
    for (var k = lid; k < n; k += wg_size) {
        let a = line[u + k];
        let b = line[u + (n - k) % n];
        let r = ramps[ramp + k];
        line[other + k] = complex_mul(vec2<f32>(a.x + b.x, a.y - b.y) * 0.5, r);
        line[2u * max_length + other + k] = complex_mul(vec2<f32>(a.y + b.y, b.x - a.x) * 0.5, r);
    }
    workgroupBarrier();
    let half = wg_size / 2u;
    let k = lid / half;
    let result = transform(n, true, other, 2u * max_length * k, lid % half, half);
    // adjacent invocations store the two columns of a row
    for (var e = lid; e < 2u * height; e += wg_size) {
        let y = e / 2u;
        let kk = e % 2u;
        if (first_column + kk < width) {
            let value = line[2u * max_length * kk + result + row_offset + y];
            window_rows[(t * height + y) * width + first_column + kk] = value;
        }
    }
}

// one workgroup per two rows first_row:first_row + n_rows of the frame and frame of the chunk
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
        let y = first_row + min(first + kk, n_rows - 1u);
        let x = u32(clamp(i32(i) - i32(col_offset), 0, i32(width) - 1));
        line[2u * max_length * kk + i] = window_rows[(t * height + y) * width + x];
    }
    workgroupBarrier();
    let n = n_window_cols;
    let half = wg_size / 2u;
    let k = lid / half;
    let w = transform(n, false, 0u, 2u * max_length * k, lid % half, half);
    // V = W times the ramp for each row, and h0 + i h1 with h the Hermitian part of V, (V[k] + conj(V[n - k])) / 2,
    // into the other half of line 0
    let ramp = (chunk.y + t) * (n_window_rows + n_window_cols) + n_window_rows;
    let other = max_length - w;
    for (var j = lid; j < n; j += wg_size) {
        let m = (n - j) % n;
        let r_j = ramps[ramp + j];
        let r_m = ramps[ramp + m];
        let v0 = complex_mul(line[w + j], r_j);
        let v0_m = complex_mul(line[w + m], r_m);
        let v1 = complex_mul(line[2u * max_length + w + j], r_j);
        let v1_m = complex_mul(line[2u * max_length + w + m], r_m);
        let h0 = vec2<f32>(v0.x + v0_m.x, v0.y - v0_m.y) * 0.5;
        let h1 = vec2<f32>(v1.x + v1_m.x, v1.y - v1_m.y) * 0.5;
        line[other + j] = vec2<f32>(h0.x - h1.y, h0.y + h1.x);
    }
    workgroupBarrier();
    let result = transform(n, true, other, 0u, lid, wg_size);
    // pairs of pixels, adjacent invocations store adjacent pairs of a row: the first row the real parts, the second
    // the imaginary parts
    for (var e = lid; e < width; e += wg_size) {
        let kk = e / (width / 2u);
        let x = 2u * (e % (width / 2u));
        if (first + kk < n_rows) {
            let pixels0 = line[result + col_offset + x];
            let pixels1 = line[result + col_offset + x + 1u];
            let value0 = select(pixels0.x, pixels0.y, kk == 1u);
            let value1 = select(pixels1.x, pixels1.y, kk == 1u);
            // pixels x and x + 1 are in the same tile, x is even
            let tile = (first + kk) * n_tiles + x / tile_width;
            let index = (tile * n_out_frames + chunk.z + t) * tile_width + x % tile_width;
            if (float_output) {
                out[index] = bitcast<u32>(value0);
                out[index + 1u] = bitcast<u32>(value1);
            } else {
                out[index / 2u] = int16_bits(value0) | (int16_bits(value1) << 16u);
            }
        }
    }
}
