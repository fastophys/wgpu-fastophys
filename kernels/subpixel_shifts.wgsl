// masknmf's subpixel_shift_method of estimate_rigid_shifts for the frames of a batch: the rounds of precision 0.1,
// 0.01 and 0.001, each with a subpixel_sums and a subpixel_step dispatch. A round evaluates the cross-correlation cc of
// a frame with the template, the inverse DFT of its fft_l2_objective F, at the rows h_a = h + spread[a] and the columns
// w_b = w + spread[b] of the grid of the round around the current shift (h, w), and moves to its maximum. masknmf does
// this in complex128. In float32, the sums are taken as the differences D(a, b) = cc(h_a, w_b) - cc(h0, w0) to the
// center (h0, w0) of the grid, which have the same maximum: with E0h = exp(2 pi i h0 f) and
// alpha_a = exp(2 pi i (h_a - h0) f) - 1 along the rows, and E0w and beta_b likewise along the columns,
//
//     C[l] = sum_k F[k, l] E0h[k],   Q_a[l] = sum_k F[k, l] E0h[k] alpha_a[k],
//     D(a, b) = Re sum_l E0w[l] (beta_b[l] (Q_a[l] + C[l]) + Q_a[l])
//
// alpha and beta are accurate relative to their size, and the largest terms of cc (F[0, 0] above all) are not in D.
//
//     subpixel_sums: C and Q_a of the columns of frame t, from the half spectrum F [frames, height, n_half] that
//                    fft_columns.wgsl writes: the columns l < n_half, and the mirrored columns width - l of the others
//                    from F[k, width - l] = conj(F[(height - k) % height, l]), into sums [frames, 14, width] (Q_a for
//                    a < 13, then C). One workgroup per wg_sums columns and frame.
//     subpixel_step: D, masknmf's choice of its maximum, the new shift into shifts; after the last round masknmf's
//                    wrap, clip and change of sign, into out. One workgroup per frame.
//
// The frequency f of index k of an axis of length n is torch's fftfreq, kappa / n + delta with kappa = k, or k - n
// from k >= (n + 1) / 2 on, delta its rounding in float32. The phases of E0 are computed in turns as
// (n0 kappa mod n) / n + r0 f + n0 delta for x = n0 + r0, n0 an integer, and then with cos_sin_turns.

// [frames, height, n_half]
@group(0) @binding(0)
var<storage, read> spectrum: array<vec2<f32>>;
// the shift (h, w) of each frame of the batch: the integer shifts of integer_shifts.wgsl, then those of each round
@group(0) @binding(1)
var<storage, read_write> shifts: array<vec2<f32>>;
// [frames, 14, width]
@group(0) @binding(2)
var<storage, read_write> sums: array<vec2<f32>>;
// (f, delta) of each row index, see above
@group(0) @binding(3)
var<storage, read> row_frequencies: array<vec2<f32>>;
// (f, delta) of each column index
@group(0) @binding(4)
var<storage, read> column_frequencies: array<vec2<f32>>;
// the grid of each round, masknmf's dim_spread, in 4 vec4s per round
@group(0) @binding(5)
var<storage, read> grids: array<vec4<f32>>;
// the shifts of the frames of the movie
@group(0) @binding(6)
var<storage, read_write> out: array<vec2<f32>>;

struct Round {
    // x: the round, y: the values of its grid, z: the index of the center of the grid, w: 1 in the last round
    round: vec4<u32>,
    // x: the frames of the dispatch, y: the first of them in out, z: the first of them in shifts
    batch: vec4<u32>,
}

@group(0) @binding(7)
var<uniform> step: Round;

override height: u32;
override width: u32;
override n_half: u32 = width / 2u + 1u;
// 1 / height and 1 / width in float32
override inverse_height: f32;
override inverse_width: f32;
override max_shift_rows: u32;
override max_shift_cols: u32;
// invocations per workgroup of subpixel_sums, the columns of a workgroup
override wg_sums: u32 = 64u;
// invocations per workgroup of subpixel_step, at least 169
override wg_step: u32 = 256u;
// the rows of the tables of subpixel_sums and the columns of those of subpixel_step at once
override chunk: u32 = 64u;

// the most values of a grid
const max_spread: u32 = 13u;

// the points of the grid of the frame, h + spread[a] or w + spread[a] in float32 as masknmf computes them. They are
// read from workgroup memory: the NVIDIA compiler simplified (h + spread[a]) - (h + spread[center]) to
// spread[a] - spread[center], which moves the points by up to half a float32 step of h.
var<workgroup> grid_points: array<f32, max_spread>;
// subpixel_sums: E0h of the rows of a chunk, and alpha_a in pairs, alpha_12 with 1 for C
var<workgroup> row_e0: array<vec2<f32>, chunk>;
var<workgroup> row_alpha: array<vec4<f32>, 7u * chunk>;
// subpixel_step: E0w, beta_b and the sums of the columns of a chunk, and D
var<workgroup> column_e0: array<vec2<f32>, chunk>;
var<workgroup> column_beta: array<vec2<f32>, max_spread * chunk>;
var<workgroup> chunk_sums: array<vec2<f32>, (max_spread + 1u) * chunk>;
var<workgroup> differences: array<f32, max_spread * max_spread>;

fn complex_mul(x: vec2<f32>, y: vec2<f32>) -> vec2<f32> {
    return vec2<f32>(x.x * y.x - x.y * y.y, x.x * y.y + x.y * y.x);
}

fn conj(x: vec2<f32>) -> vec2<f32> {
    return vec2<f32>(x.x, -x.y);
}

// value a of the grid of round r
fn spread(r: u32, a: u32) -> f32 {
    let values = grids[4u * r + a / 4u];
    return values[a % 4u];
}

// (cos, sin) of 2 pi c for c in [-0.5, 1.5]: the nearest quarter turn, then minimax polynomials of the remainder in
// [-1/8, 1/8] turns (Cephes' sinf and cosf)
fn cos_sin_turns(c: f32) -> vec2<f32> {
    let q = round(4.0 * c);
    let x = 6.283185307179586 * (c - 0.25 * q);
    let x2 = x * x;
    let s = x + x * x2 * (-1.6666654611e-1 + x2 * (8.3321608736e-3 + x2 * -1.9515295891e-4));
    let co_poly = 4.166664568298827e-2 + x2 * (-1.388731625493765e-3 + x2 * 2.443315711809948e-5);
    let co = 1.0 - 0.5 * x2 + x2 * x2 * co_poly;
    let quadrant = i32(q) & 3;
    if (quadrant == 0) {
        return vec2<f32>(co, s);
    }
    if (quadrant == 1) {
        return vec2<f32>(-s, co);
    }
    if (quadrant == 2) {
        return vec2<f32>(-co, -s);
    }
    return vec2<f32>(s, -co);
}

// exp(2 pi i t) - 1 for a number of turns t in [-0.5, 0.5], accurate relative to its size:
// (-2 sin(pi t)^2, sin(2 pi t))
fn expm1_turns(t: f32) -> vec2<f32> {
    let half = cos_sin_turns(0.5 * t).y;
    return vec2<f32>(-2.0 * half * half, cos_sin_turns(t).y);
}

// exp(2 pi i x f) for the frequency (f, delta) of index k of an axis of length n with 1 / n in float32 inverse_n, for
// x > -n: (n0 kappa) mod n is ((n0 + n) mod n) k mod n, from non-negative values only. The NVIDIA driver computed the
// remainder of a negative i32 as the remainder of the u32 with the same bits, which is wrong unless n divides 2^32.
fn exp_frequency(x: f32, k: u32, n: u32, frequency: vec2<f32>, inverse_n: f32) -> vec2<f32> {
    let n0 = floor(x);
    let r0 = x - n0;
    let m = ((u32(i32(n0) + i32(n)) % n) * k) % n;
    let turns = f32(m) * inverse_n + r0 * frequency.x + n0 * frequency.y;
    return cos_sin_turns(turns - floor(turns));
}

// alpha_a of the frequency f for the points of the grid in grid_points and its center h0, 0 beyond its n_spread points
fn alpha(a: u32, n_spread: u32, h0: f32, f: f32) -> vec2<f32> {
    if (a >= n_spread) {
        return vec2<f32>(0.0);
    }
    return expm1_turns((grid_points[a] - h0) * f);
}

// x times the complex values of y, two of them in a vec4
fn mul2(x: vec2<f32>, y: vec4<f32>) -> vec4<f32> {
    return x.x * y + x.y * vec4<f32>(-y.y, y.x, -y.w, y.z);
}

@compute @workgroup_size(wg_sums)
fn subpixel_sums(@builtin(workgroup_id) wid: vec3u, @builtin(local_invocation_index) lid: u32) {
    let t = wid.y;
    let l = wid.x * wg_sums + lid;
    let r = step.round.x;
    let n_spread = step.round.y;
    if (lid < max_spread) {
        grid_points[lid] = shifts[step.batch.z + t].x + spread(r, lid);
    }
    workgroupBarrier();
    let h0 = grid_points[step.round.z];
    // Q_a and C in pairs of complex values, C in the last half of q6
    var q0 = vec4<f32>(0.0);
    var q1 = vec4<f32>(0.0);
    var q2 = vec4<f32>(0.0);
    var q3 = vec4<f32>(0.0);
    var q4 = vec4<f32>(0.0);
    var q5 = vec4<f32>(0.0);
    var q6 = vec4<f32>(0.0);
    for (var k0 = 0u; k0 < height; k0 += chunk) {
        // E0h and alpha_a of the rows k0:k0 + chunk
        for (var e = lid; e < 8u * chunk; e += wg_sums) {
            let j = e % chunk;
            let p = e / chunk;
            let k = min(k0 + j, height - 1u);
            let frequency = row_frequencies[k];
            if (p == 7u) {
                row_e0[j] = exp_frequency(h0, k, height, frequency, inverse_height);
            } else {
                let second = select(alpha(2u * p + 1u, n_spread, h0, frequency.x), vec2<f32>(1.0, 0.0), p == 6u);
                row_alpha[7u * j + p] = vec4<f32>(alpha(2u * p, n_spread, h0, frequency.x), second);
            }
        }
        workgroupBarrier();
        if (l < n_half) {
            let n_rows = min(chunk, height - k0);
            for (var j = 0u; j < n_rows; j++) {
                let g = complex_mul(spectrum[(t * height + k0 + j) * n_half + l], row_e0[j]);
                q0 += mul2(g, row_alpha[7u * j]);
                q1 += mul2(g, row_alpha[7u * j + 1u]);
                q2 += mul2(g, row_alpha[7u * j + 2u]);
                q3 += mul2(g, row_alpha[7u * j + 3u]);
                q4 += mul2(g, row_alpha[7u * j + 4u]);
                q5 += mul2(g, row_alpha[7u * j + 5u]);
                q6 += mul2(g, row_alpha[7u * j + 6u]);
            }
        }
        workgroupBarrier();
    }
    if (l >= n_half) {
        return;
    }
    var q = array<vec4<f32>, 7>(q0, q1, q2, q3, q4, q5, q6);
    let c = q6.zw;
    let first = t * (max_spread + 1u) * width;
    sums[first + max_spread * width + l] = c;
    for (var a = 0u; a < max_spread; a++) {
        let pair = q[a / 2u];
        sums[first + a * width + l] = select(pair.xy, pair.zw, a % 2u == 1u);
    }
    // the mirrored column width - l: from the conjugates of the sums of column l, with the terms of the row
    // height / 2 of an even height computed again, since its frequency -1/2 is its own mirror
    if (l == 0u || width - l < n_half) {
        return;
    }
    var nyquist = vec2<f32>(0.0);
    var nyquist_conj = vec2<f32>(0.0);
    var f_nyquist = 0.0;
    if (height % 2u == 0u) {
        let value = spectrum[(t * height + height / 2u) * n_half + l];
        let frequency = row_frequencies[height / 2u];
        let e0 = exp_frequency(h0, height / 2u, height, frequency, inverse_height);
        nyquist = complex_mul(value, e0);
        nyquist_conj = complex_mul(conj(value), e0);
        f_nyquist = frequency.x;
    }
    let mirror = width - l;
    sums[first + max_spread * width + mirror] = conj(c - nyquist) + nyquist_conj;
    for (var a = 0u; a < max_spread; a++) {
        let pair = q[a / 2u];
        let q_a = select(pair.xy, pair.zw, a % 2u == 1u);
        let alpha_nyquist = alpha(a, n_spread, h0, f_nyquist);
        let value = conj(q_a - complex_mul(nyquist, alpha_nyquist)) + complex_mul(nyquist_conj, alpha_nyquist);
        sums[first + a * width + mirror] = value;
    }
}

@compute @workgroup_size(wg_step)
fn subpixel_step(@builtin(workgroup_id) wid: vec3u, @builtin(local_invocation_index) lid: u32) {
    let t = wid.x;
    let r = step.round.x;
    let n_spread = step.round.y;
    let center = step.round.z;
    let shift = shifts[step.batch.z + t];
    if (lid < max_spread) {
        grid_points[lid] = shift.y + spread(r, lid);
    }
    workgroupBarrier();
    let w0 = grid_points[center];
    let a = lid / n_spread;
    let b = lid % n_spread;
    let has_difference = lid < n_spread * n_spread;
    // D(a, b) of this invocation, a sum with Kahan's compensation
    var sum = 0.0;
    var compensation = 0.0;
    for (var l0 = 0u; l0 < width; l0 += chunk) {
        // E0w, beta_b and the sums of the columns l0:l0 + chunk
        for (var e = lid; e < (max_spread + 1u) * chunk; e += wg_step) {
            let j = e % chunk;
            let p = e / chunk;
            let l = min(l0 + j, width - 1u);
            let frequency = column_frequencies[l];
            if (p == max_spread) {
                column_e0[j] = exp_frequency(w0, l, width, frequency, inverse_width);
            } else {
                column_beta[p * chunk + j] = alpha(p, n_spread, w0, frequency.x);
            }
            chunk_sums[p * chunk + j] = sums[(t * (max_spread + 1u) + p) * width + l];
        }
        workgroupBarrier();
        if (has_difference) {
            let n_columns = min(chunk, width - l0);
            for (var j = 0u; j < n_columns; j++) {
                let c = chunk_sums[max_spread * chunk + j];
                let q = chunk_sums[a * chunk + j];
                let term = complex_mul(column_e0[j], complex_mul(column_beta[b * chunk + j], q + c) + q).x;
                let y = term - compensation;
                let total = sum + y;
                compensation = (total - sum) - y;
                sum = total;
            }
        }
        workgroupBarrier();
    }
    if (has_difference) {
        differences[lid] = sum;
    }
    workgroupBarrier();
    if (lid != 0u) {
        return;
    }
    // masknmf's maximum, the first in row-major order, then the center row and the center column if they are as good
    var best = differences[0];
    var best_index = 0u;
    for (var i = 1u; i < n_spread * n_spread; i++) {
        if (differences[i] > best) {
            best = differences[i];
            best_index = i;
        }
    }
    var max_row = best_index / n_spread;
    var max_column = best_index % n_spread;
    if (differences[center * n_spread + max_column] >= best) {
        max_row = center;
    }
    if (differences[max_row * n_spread + center] >= best) {
        max_column = center;
    }
    var new_shift = vec2<f32>(shift.x + spread(r, max_row), shift.y + spread(r, max_column));
    if (step.round.w == 0u) {
        shifts[step.batch.z + t] = new_shift;
        return;
    }
    // the shifts beyond the middle of the frame are negative, then clipped to the maximum shifts, and the shifts of the
    // template onto the frame become those of the frame onto the template
    if (abs(f32(height) - new_shift.x) <= abs(new_shift.x)) {
        new_shift.x -= f32(height);
    }
    if (abs(f32(width) - new_shift.y) <= abs(new_shift.y)) {
        new_shift.y -= f32(width);
    }
    new_shift.x = clamp(new_shift.x, -f32(max_shift_rows), f32(max_shift_rows));
    new_shift.y = clamp(new_shift.y, -f32(max_shift_cols), f32(max_shift_cols));
    out[step.batch.y + t] = -new_shift;
}
