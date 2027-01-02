// The sums of the first read of the out-of-core compression for masknmf's trend (MaximinSplineDetrend), for pieces of
// the movie: a piece is the frames f0:f1 of a part of the movie in which the first nonzero function of the spline basis
// does not change. With y[t] = frames[t, i] for pixel i, the frames less the offset, B[t, j] the value of function
// first + j of the basis at frame t, and D[t, j] that of function first - 1 + j of B[t] - B[t - 1] (0 at frame 0),
// the workgroups write for each pixel and each piece:
//
//   products[0] = sum over the frames t of the piece of y[t] B[t, 0:4]
//   products[1] = sum of (y[t] - y[t - 1]) D[t, 0:4], products[2] = sum of (y[t] - y[t - 1]) D[t, 4:8]
//   products[3] = sum of e[t] B[t, 0:4], e the lower envelope of y of maximin.wgsl
//
// basis holds B[t], D[t, 0:4] and D[t, 4:8] for the frames from sizes.x on. The envelope is that of maximin.wgsl for
// the whole movie (see there). A workgroup takes a segment of consecutive pieces (segments): the frames of the segment
// and its halo of 2 half_window + radius frames on each side go to workgroup memory, at the ends of the movie with the
// padding of edge_mode, so that the pieces of a segment share the halo of their envelope. The frames of the movie are
// in a ring buffer of ring_frames slots, frame t at slot t % ring_frames, which holds the frames that the pieces of a
// call need, in bands of rows (FrameBands in _bands.py): a dispatch takes the pixels of one band.
// The sums over the frames of a piece are summed in a tree, so that their rounding stays small.

// [ring_frames, rows of the band, width], the rows band.x:band.y of the frames
@group(0) @binding(0)
var<storage, read> frames: array<f32>;
// [2 radius + 1]
@group(0) @binding(2)
var<storage, read> weights: array<f32>;
// [n_anchor], the intercept weights of the lines of line_edges
@group(0) @binding(3)
var<storage, read> anchor: array<f32>;
// [frames of the table, 3]
@group(0) @binding(4)
var<storage, read> basis: array<vec4<f32>>;
// f0 and f1 of each piece of the call
@group(0) @binding(5)
var<storage, read> pieces: array<vec2<u32>>;
// the first piece of each segment of the call and its number of pieces
@group(0) @binding(11)
var<storage, read> segments: array<vec2<u32>>;
// [pieces of the call, n_pixels, 4]
@group(0) @binding(6)
var<storage, read_write> products: array<vec4<f32>>;
// x: the first frame of basis
@group(0) @binding(7)
var<uniform> sizes: vec4<u32>;
// x: the first row of the band, y: its end row
@group(0) @binding(8)
var<uniform> band: vec4<u32>;

override n_pixels: u32;
override width: u32;
// the frames of the movie
override n_frames: u32;
override ring_frames: u32;
override radius: u32;
override half_window: u32;
// floor(log2(2 half_window + 1))
override n_doublings: u32;
// masknmf's edge_mode "line": the frames of the pad on each side, 2 half_window + radius, and of the lines
override line_edges: bool = false;
override padding: u32 = 0u;
override n_anchor: u32 = 1u;
override n_extended: u32 = n_frames + 2u * padding;
// the largest extent of the stages of a segment, see OutOfCoreDetrender in _trend.py
override capacity: u32;

const wg_size: u32 = 256u;

var<workgroup> a: array<f32, capacity>;
var<workgroup> b: array<f32, capacity>;
// a0 and a1 of line_edges
var<workgroup> lines: vec2<f32>;
var<workgroup> partial: array<vec4<f32>, wg_size>;
// the segment of the workgroup, read with workgroupUniformLoad, since the loop over its pieces has barriers
var<workgroup> workgroup_segment: vec2<u32>;

// frame t of the movie for pixel local of the band, less the offset
fn trace_value(local: u32, t: u32) -> f32 {
    return frames[(t % ring_frames) * (band.y - band.x) * width + local];
}

// frame e of the extended trace of pixel local of the band: frame e - padding of the trace, or its point reflection
// beyond the trace
fn extended_value(local: u32, e: u32) -> f32 {
    if (e < padding) {
        return 2.0 * lines.x - trace_value(local, padding - e);
    }
    let t = e - padding;
    if (t >= n_frames) {
        return 2.0 * lines.y - trace_value(local, 2u * (n_frames - 1u) - t);
    }
    return trace_value(local, t);
}

// torch's reflect padding, for indices less than n_extended beyond the extended trace
fn reflect(q: i32) -> u32 {
    let last = i32(n_extended) - 1;
    return u32(last - abs(last - abs(q)));
}

fn extremum(x: f32, y: f32, use_max: bool) -> f32 {
    return select(min(x, y), max(x, y), use_max);
}

fn extremum4(x: vec4<f32>, y: vec4<f32>, use_max: bool) -> vec4<f32> {
    return select(min(x, y), max(x, y), use_max);
}

// value i of b if from_b, else of a
fn read_value(from_b: bool, i: u32) -> f32 {
    if (from_b) {
        return b[i];
    }
    return a[i];
}

// values i:i + 4 of b if from_b, else of a, the indices clamped to last
fn read4(from_b: bool, i: u32, last: u32) -> vec4<f32> {
    return vec4<f32>(
        read_value(from_b, min(i, last)),
        read_value(from_b, min(i + 1u, last)),
        read_value(from_b, min(i + 2u, last)),
        read_value(from_b, min(i + 3u, last)),
    );
}

// value i of b if to_b, else of a, set to x if i < length
fn write_value(to_b: bool, i: u32, length: u32, x: f32) {
    if (i < length) {
        if (to_b) {
            b[i] = x;
        } else {
            a[i] = x;
        }
    }
}

// the doublings of the rolling min (max with use_max) over the first n values of b (from_b) or a, returns whether the
// result is in b, as in maximin.wgsl
fn doubling(n: u32, from_b: bool, use_max: bool, lid: u32) -> bool {
    var length = n;
    var in_b = from_b;
    var d = 0u;
    if (n_doublings >= 3u) {
        length -= 7u;
        for (var base = 9u * lid; base < length; base += 9u * wg_size) {
            // the values base:base + 16 (v), the extrema of 2 (u), 4 (w) and 8 (z) consecutive ones from each
            let v0 = read4(in_b, base, length + 6u);
            let v1 = read4(in_b, base + 4u, length + 6u);
            let v2 = read4(in_b, base + 8u, length + 6u);
            let v3 = read4(in_b, base + 12u, length + 6u);
            let u0 = extremum4(v0, vec4<f32>(v0.yzw, v1.x), use_max);
            let u1 = extremum4(v1, vec4<f32>(v1.yzw, v2.x), use_max);
            let u2 = extremum4(v2, vec4<f32>(v2.yzw, v3.x), use_max);
            let u3 = extremum4(v3, vec4<f32>(v3.yzw, v3.w), use_max);
            let w0 = extremum4(u0, vec4<f32>(u0.zw, u1.xy), use_max);
            let w1 = extremum4(u1, vec4<f32>(u1.zw, u2.xy), use_max);
            let w2 = extremum4(u2, vec4<f32>(u2.zw, u3.xy), use_max);
            let w3 = extremum(u3.x, u3.z, use_max);
            let z0 = extremum4(w0, w1, use_max);
            let z1 = extremum4(w1, w2, use_max);
            let z2 = extremum(w2.x, w3, use_max);
            write_value(!in_b, base, length, z0.x);
            write_value(!in_b, base + 1u, length, z0.y);
            write_value(!in_b, base + 2u, length, z0.z);
            write_value(!in_b, base + 3u, length, z0.w);
            write_value(!in_b, base + 4u, length, z1.x);
            write_value(!in_b, base + 5u, length, z1.y);
            write_value(!in_b, base + 6u, length, z1.z);
            write_value(!in_b, base + 7u, length, z1.w);
            write_value(!in_b, base + 8u, length, z2);
        }
        in_b = !in_b;
        d = 3u;
        workgroupBarrier();
    }
    for (; d + 2u <= n_doublings; d += 2u) {
        let step = 1u << d;
        length -= 3u * step;
        if (in_b) {
            for (var q = lid; q < length; q += wg_size) {
                a[q] = extremum(
                    extremum(b[q], b[q + step], use_max), extremum(b[q + 2u * step], b[q + 3u * step], use_max), use_max
                );
            }
        } else {
            for (var q = lid; q < length; q += wg_size) {
                b[q] = extremum(
                    extremum(a[q], a[q + step], use_max), extremum(a[q + 2u * step], a[q + 3u * step], use_max), use_max
                );
            }
        }
        in_b = !in_b;
        workgroupBarrier();
    }
    if (d < n_doublings) {
        let step = 1u << d;
        length -= step;
        if (in_b) {
            for (var q = lid; q < length; q += wg_size) {
                a[q] = extremum(b[q], b[q + step], use_max);
            }
        } else {
            for (var q = lid; q < length; q += wg_size) {
                b[q] = extremum(a[q], a[q + step], use_max);
            }
        }
        in_b = !in_b;
        workgroupBarrier();
    }
    return in_b;
}

// the sum of x over the invocations of the workgroup, in a tree
fn workgroup_sum(x: vec4<f32>, lid: u32) -> vec4<f32> {
    partial[lid] = x;
    workgroupBarrier();
    for (var step = wg_size / 2u; step > 0u; step /= 2u) {
        if (lid < step) {
            partial[lid] += partial[lid + step];
        }
        workgroupBarrier();
    }
    let total = partial[0];
    workgroupBarrier();
    return total;
}

// workgroup x indexes the segments, y and z the pixels of the band as dispatch_grid's 2D grids
@compute @workgroup_size(wg_size)
fn trend_products(
    @builtin(workgroup_id) wid: vec3u,
    @builtin(num_workgroups) nwg: vec3u,
    @builtin(local_invocation_index) lid: u32,
) {
    let local = wid.z * nwg.y + wid.y;
    if (local >= (band.y - band.x) * width) {
        return;
    }
    let pixel = band.x * width + local;
    if (lid == 0u) {
        workgroup_segment = segments[wid.x];
    }
    let segment = workgroupUniformLoad(&workgroup_segment);
    let first_piece = segment.x;
    let end_piece = segment.x + segment.y;
    let window = 2u * half_window + 1u;
    // the offset of the second run of 2^n_doublings values of a window
    let second_run = window - (1u << n_doublings);

    // the frames of the segment in the extended trace, and those of the rolling min, the smoothed trace and the trace
    // that it needs
    let t0 = pieces[first_piece].x + padding;
    let t1 = pieces[end_piece - 1u].y + padding;
    let m_lo = select(0u, t0 - half_window, t0 >= half_window);
    let m_hi = min(n_extended, t1 + half_window);
    let s_lo = select(0u, t0 - 2u * half_window, t0 >= 2u * half_window);
    let s_hi = min(n_extended, t1 + 2u * half_window);
    let reach = 2u * half_window + radius;
    let x_lo = select(0u, t0 - reach, t0 >= reach);
    let x_hi = min(n_extended, t1 + reach);

    // a0 and a1 of the lines, by one invocation, the frames in order
    if (line_edges) {
        if (lid == 0u && (x_lo < padding || x_hi > padding + n_frames)) {
            var a0 = 0.0;
            var a1 = 0.0;
            for (var s = 0u; s < n_anchor; s++) {
                a0 = fma(anchor[s], trace_value(local, s), a0);
                a1 = fma(anchor[s], trace_value(local, n_frames - 1u - s), a1);
            }
            lines = vec2<f32>(a0, a1);
        }
        workgroupBarrier();
    }
    for (var t = x_lo + lid; t < x_hi; t += wg_size) {
        a[t - x_lo] = extended_value(local, t);
    }
    workgroupBarrier();

    // the products of the values of each piece and of their differences with the basis; at frame 0, whose differences
    // of the basis are 0, the difference of the values is that with itself
    for (var p = first_piece; p < end_piece; p++) {
        let piece = pieces[p];
        var values = vec4<f32>();
        var differences_low = vec4<f32>();
        var differences_high = vec4<f32>();
        for (var t = piece.x + lid; t < piece.y; t += wg_size) {
            let index = t + padding - x_lo;
            let y = a[index];
            let difference = vec4<f32>(y - a[max(index, 1u) - 1u]);
            let row = 3u * (t - sizes.x);
            values = fma(vec4<f32>(y), basis[row], values);
            differences_low = fma(difference, basis[row + 1u], differences_low);
            differences_high = fma(difference, basis[row + 2u], differences_high);
        }
        let values_sum = workgroup_sum(values, lid);
        let differences_low_sum = workgroup_sum(differences_low, lid);
        let differences_high_sum = workgroup_sum(differences_high, lid);
        if (lid == 0u) {
            let index = 4u * (p * n_pixels + pixel);
            products[index] = values_sum;
            products[index + 1u] = differences_low_sum;
            products[index + 2u] = differences_high_sum;
        }
    }

    // the smoothed trace in b, as in maximin.wgsl: the blocks j_lo:j_hi of 5 consecutive frames from s_lo whose taps
    // are all inside the trace one per invocation, the frames before and after the blocks one per invocation
    let j_lo = (max(radius, s_lo) - s_lo + 4u) / 5u;
    let blocks_end = min(s_hi, max(n_extended, radius) - radius);
    let j_hi = max(j_lo, (max(blocks_end, s_lo) - s_lo) / 5u);
    for (var j = j_lo + lid; j < j_hi; j += wg_size) {
        let start = s_lo + 5u * j - radius - x_lo;
        var x = vec4<f32>(a[start], a[start + 1u], a[start + 2u], a[start + 3u]);
        var x4 = a[start + 4u];
        var sum = fma(vec4<f32>(weights[0]), x, vec4<f32>(0.0));
        var sum4 = fma(weights[0], x4, 0.0);
        var k = 1u;
        for (; k + 3u <= 2u * radius; k += 4u) {
            let next = vec4<f32>(a[start + k + 4u], a[start + k + 5u], a[start + k + 6u], a[start + k + 7u]);
            x = vec4<f32>(x.yzw, x4);
            x4 = next.x;
            sum = fma(vec4<f32>(weights[k]), x, sum);
            sum4 = fma(weights[k], x4, sum4);
            x = vec4<f32>(x.yzw, x4);
            x4 = next.y;
            sum = fma(vec4<f32>(weights[k + 1u]), x, sum);
            sum4 = fma(weights[k + 1u], x4, sum4);
            x = vec4<f32>(x.yzw, x4);
            x4 = next.z;
            sum = fma(vec4<f32>(weights[k + 2u]), x, sum);
            sum4 = fma(weights[k + 2u], x4, sum4);
            x = vec4<f32>(x.yzw, x4);
            x4 = next.w;
            sum = fma(vec4<f32>(weights[k + 3u]), x, sum);
            sum4 = fma(weights[k + 3u], x4, sum4);
        }
        for (; k <= 2u * radius; k++) {
            x = vec4<f32>(x.yzw, x4);
            x4 = a[start + k + 4u];
            sum = fma(vec4<f32>(weights[k]), x, sum);
            sum4 = fma(weights[k], x4, sum4);
        }
        let q = 5u * j;
        b[q] = sum.x;
        b[q + 1u] = sum.y;
        b[q + 2u] = sum.z;
        b[q + 3u] = sum.w;
        b[q + 4u] = sum4;
    }
    let head_end = min(s_lo + 5u * j_lo, s_hi);
    let tail_start = max(min(s_lo + 5u * j_hi, s_hi), head_end);
    let n_head = head_end - s_lo;
    for (var i = wg_size - 1u - lid; i < n_head + s_hi - tail_start; i += wg_size) {
        let f = select(tail_start + i - n_head, s_lo + i, i < n_head);
        var sum = 0.0;
        for (var k = 0u; k <= 2u * radius; k++) {
            sum = fma(weights[k], a[reflect(i32(f + k) - i32(radius)) - x_lo], sum);
        }
        b[f - s_lo] = sum;
    }
    workgroupBarrier();

    // the rolling min from the smoothed trace padded around m_lo:m_hi in a
    let n_padded_s = m_hi - m_lo + 2u * half_window;
    for (var q = lid; q < n_padded_s; q += wg_size) {
        a[q] = b[reflect(i32(m_lo + q) - i32(half_window)) - s_lo];
    }
    workgroupBarrier();
    let min_in_b = doubling(n_padded_s, false, false, lid);

    // the rolling min padded around t0:t1 in the other array, then the rolling max
    let n_padded_m = t1 - t0 + 2u * half_window;
    for (var q = lid; q < n_padded_m; q += wg_size) {
        let k = reflect(i32(t0 + q) - i32(half_window)) - m_lo;
        if (min_in_b) {
            a[q] = min(b[k], b[k + second_run]);
        } else {
            b[q] = min(a[k], a[k + second_run]);
        }
    }
    workgroupBarrier();
    let max_in_b = doubling(n_padded_m, !min_in_b, true, lid);

    // the products of the envelope of each piece with the basis
    for (var p = first_piece; p < end_piece; p++) {
        let piece = pieces[p];
        var envelope = vec4<f32>();
        for (var t = piece.x + padding + lid; t < piece.y + padding; t += wg_size) {
            let k = t - t0;
            var value = 0.0;
            if (max_in_b) {
                value = max(b[k], b[k + second_run]);
            } else {
                value = max(a[k], a[k + second_run]);
            }
            envelope = fma(vec4<f32>(value), basis[3u * (t - padding - sizes.x)], envelope);
        }
        let envelope_sum = workgroup_sum(envelope, lid);
        if (lid == 0u) {
            products[4u * (p * n_pixels + pixel) + 3u] = envelope_sum;
        }
    }
}
