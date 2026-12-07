// The lower envelope of masknmf's MaximinSplineDetrend (_maximin) of each trace: the trace smoothed by a Gaussian of
// 2 radius + 1 taps, its rolling min over windows of 2 half_window + 1 frames, and the rolling max of that, each
// stage with torch's reflect padding of its input (index -q is q, index n_frames - 1 + q is n_frames - 1 - q).
//
// With line_edges, masknmf's edge_mode "line" (_maximin_line): the trace is padded once by padding = 2 half_window +
// radius frames on each side, by point reflection about a0 and a1, the values at the first and the last frame of
// least squares lines through the first and the last n_anchor frames (_point_reflect_pad): frame -q is 2 a0 - x[q],
// frame n_frames - 1 + q is 2 a1 - x[n_frames - 1 - q]. a0 and a1 are the sums of these frames times anchor, the
// intercept weights of the line. The stages then use no more padding: the smoothed trace has n_frames + 4 half_window
// frames, the rolling min n_frames + 2 half_window, the rolling max n_frames. The kernel computes the stages on the
// extended trace of n_extended = n_frames + 2 padding frames, frame padding its first frame, where they never reach
// beyond it; with padding 0 it is the trace itself.
//
// One workgroup per segment of segment_frames frames of a trace, the frames of the segment and its halo of
// 2 half_window + radius frames on each side in workgroup memory. The rolling min and max are computed by doubling:
// after doubling d, position q holds the min (max) of the 2^(d + 1) values from q, and the window from q is covered
// by the two runs of 2^n_doublings values at q and at q + window - 2^n_doublings. The passes alternate between the
// arrays a and b. The traces are in rows [n_traces, n_frames_padded], or with tiled in the compressor's tiles (see
// TILE_WIDTH in core/_tiles.py), the pixels of its rows in row-major order: float32 values, or with int16_values
// (tiled only) int16 values two per u32 (the one of the even index in the low 16 bits) to which offset is added. The
// envelope is written in rows [n_traces of the call, n_frames_padded], 0 in the frames beyond n_frames.

@group(0) @binding(0)
var<storage, read> traces: array<u32>;
// [2 radius + 1]
@group(0) @binding(1)
var<storage, read> weights: array<f32>;
@group(0) @binding(2)
var<storage, read_write> envelope: array<f32>;
// x: traces of the call, y: its first trace; a uniform since it changes with the calls
@group(0) @binding(3)
var<uniform> sizes: vec4<u32>;
// [n_anchor], the intercept weights of the lines of line_edges
@group(0) @binding(4)
var<storage, read> anchor: array<f32>;

override n_frames: u32;
override n_frames_padded: u32;
override radius: u32;
override half_window: u32;
// floor(log2(2 half_window + 1))
override n_doublings: u32;
override segment_frames: u32;
override tiled: bool;
// pixels of a row of the tiled movie and its tiles
override width: u32 = 1u;
override n_tiles: u32 = 1u;
override int16_values: bool = false;
// added to the int16 values
override offset: f32 = 0.0;
// masknmf's edge_mode "line": the frames of the pad on each side, 2 half_window + radius, and of the lines
override line_edges: bool = false;
override padding: u32 = 0u;
override n_anchor: u32 = 1u;
override n_extended: u32 = n_frames + 2u * padding;

const wg_size: u32 = 256u;
const tile_width: u32 = 16u;
// the largest extent of the stages of a segment, at most SEGMENT_CAPACITY (see SplineDetrender in _detrend.py)
override capacity: u32;

var<workgroup> a: array<f32, capacity>;
var<workgroup> b: array<f32, capacity>;
// a0 and a1 of line_edges
var<workgroup> lines: vec2<f32>;

fn trace_address(trace: u32, t: u32) -> u32 {
    if (tiled) {
        let row = trace / width;
        let col = trace % width;
        return ((row * n_tiles + col / tile_width) * n_frames + t) * tile_width + col % tile_width;
    }
    return trace * n_frames_padded + t;
}

// frame t of a trace
fn trace_value(trace: u32, t: u32) -> f32 {
    let index = trace_address(trace, t);
    if (int16_values) {
        let word = traces[index / 2u];
        let half = select(word & 0xffffu, word >> 16u, (index & 1u) == 1u);
        return f32(i32(half << 16u) >> 16u) + offset;
    }
    return bitcast<f32>(traces[index]);
}

// frame e of the extended trace: frame e - padding of the trace, or its point reflection beyond the trace
fn extended_value(trace: u32, e: u32) -> f32 {
    if (e < padding) {
        return 2.0 * lines.x - trace_value(trace, padding - e);
    }
    let t = e - padding;
    if (t >= n_frames) {
        return 2.0 * lines.y - trace_value(trace, 2u * (n_frames - 1u) - t);
    }
    return trace_value(trace, t);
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
// result is in b. The first 3 in one pass, in registers: each invocation the extrema of 9 consecutive windows of 8
// values from 16 in vec4s, faster than 3 passes, and an odd stride so that the invocations of a wave read different
// banks of workgroup memory. The others 2 per pass, the extremum of 4 values step apart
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

// workgroup x indexes the segments, y and z the traces as dispatch_grid's 2D grids
@compute @workgroup_size(wg_size)
fn maximin(
    @builtin(workgroup_id) wid: vec3u,
    @builtin(num_workgroups) nwg: vec3u,
    @builtin(local_invocation_index) lid: u32,
) {
    let trace = wid.z * nwg.y + wid.y;
    if (trace >= sizes.x) {
        return;
    }
    let source = sizes.y + trace;
    let window = 2u * half_window + 1u;
    // the offset of the second run of 2^n_doublings values of a window
    let second_run = window - (1u << n_doublings);

    // the frames of the segment in the extended trace, and those of the rolling min, the smoothed trace and the trace
    // that it needs
    let t0 = wid.x * segment_frames + padding;
    let t1 = min(n_frames, wid.x * segment_frames + segment_frames) + padding;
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
                a0 = fma(anchor[s], trace_value(source, s), a0);
                a1 = fma(anchor[s], trace_value(source, n_frames - 1u - s), a1);
            }
            lines = vec2<f32>(a0, a1);
        }
        workgroupBarrier();
    }
    for (var t = x_lo + lid; t < x_hi; t += wg_size) {
        a[t - x_lo] = extended_value(source, t);
    }
    workgroupBarrier();

    // the smoothed trace in b. The blocks j_lo:j_hi of 5 consecutive frames from s_lo whose taps are all inside the
    // trace, before blocks_end, one per invocation: an odd stride, so that the invocations of a wave read different
    // banks of workgroup memory, from 5 values of a that move by one per tap (x, x4), 4 taps per loop iteration. The
    // frames before and after the blocks one per invocation, from the last invocation on, which has the fewest blocks.
    // Each frame with the same fma either way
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

    // the rolling min from the smoothed trace padded around m_lo:m_hi: b itself where the segment needs no reflection
    // (always with line edges, whose pad covers the halo), else a copy of it with the reflection in a
    let n_padded_s = m_hi - m_lo + 2u * half_window;
    let in_trace = t0 >= 2u * half_window && t1 + 2u * half_window <= n_extended;
    if (!in_trace) {
        for (var q = lid; q < n_padded_s; q += wg_size) {
            a[q] = b[reflect(i32(m_lo + q) - i32(half_window)) - s_lo];
        }
        workgroupBarrier();
    }
    let min_in_b = doubling(n_padded_s, in_trace, false, lid);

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

    let row = trace * n_frames_padded;
    for (var t = t0 + lid; t < t1; t += wg_size) {
        let k = t - t0;
        if (max_in_b) {
            envelope[row + t - padding] = max(b[k], b[k + second_run]);
        } else {
            envelope[row + t - padding] = max(a[k], a[k + second_run]);
        }
    }
    if (t1 == n_frames + padding) {
        for (var t = n_frames + lid; t < n_frames_padded; t += wg_size) {
            envelope[row + t] = 0.0;
        }
    }
}
