// The lower envelope of masknmf's MaximinSplineDetrend (_maximin) of each trace: the trace smoothed by a Gaussian of
// 2 radius + 1 taps, its rolling min over windows of 2 half_window + 1 frames, and the rolling max of that, each
// stage with torch's reflect padding of its input (index -q is q, index n_frames - 1 + q is n_frames - 1 - q).
//
// One workgroup per segment of segment_frames frames of a trace, the frames of the segment and its halo of
// 2 half_window + radius frames on each side in workgroup memory. The rolling min and max are computed by doubling:
// after doubling d, position q holds the min (max) of the 2^(d + 1) values from q, and the window from q is covered
// by the two runs of 2^n_doublings values at q and at q + window - 2^n_doublings. The passes alternate between the
// arrays a and b. The traces are in rows [n_traces, n_frames_padded], or with tiled in the compressor's tiles (see
// TILE_WIDTH in _motion_correction.py), the pixels of its rows in row-major order. The envelope is written in rows
// [n_traces of the call, n_frames_padded], 0 in the frames beyond n_frames.

@group(0) @binding(0)
var<storage, read> traces: array<f32>;
// [2 radius + 1]
@group(0) @binding(1)
var<storage, read> weights: array<f32>;
@group(0) @binding(2)
var<storage, read_write> envelope: array<f32>;
// x: traces of the call, y: its first trace; a uniform since it changes with the calls
@group(0) @binding(3)
var<uniform> sizes: vec4<u32>;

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

const wg_size: u32 = 256u;
const tile_width: u32 = 16u;
// the largest extent of the stages of a segment, at most SEGMENT_CAPACITY (see SplineDetrender in _detrend.py)
override capacity: u32;

var<workgroup> a: array<f32, capacity>;
var<workgroup> b: array<f32, capacity>;

fn trace_address(trace: u32, t: u32) -> u32 {
    if (tiled) {
        let row = trace / width;
        let col = trace % width;
        return ((row * n_tiles + col / tile_width) * n_frames + t) * tile_width + col % tile_width;
    }
    return trace * n_frames_padded + t;
}

// torch's reflect padding, for indices less than n_frames beyond the trace
fn reflect(q: i32) -> u32 {
    let last = i32(n_frames) - 1;
    return u32(last - abs(last - abs(q)));
}

fn extremum(x: f32, y: f32, use_max: bool) -> f32 {
    return select(min(x, y), max(x, y), use_max);
}

// the doublings of the rolling min (max with use_max) over the first n values of b (from_b) or a, returns whether the
// result is in b. The first 3 in one pass, in registers: each invocation the extrema of 8 consecutive windows of 8
// values from 15, faster than 3 passes although invocations read values 8 apart. The others 2 per pass, the extremum
// of 4 values step apart
fn doubling(n: u32, from_b: bool, use_max: bool, lid: u32) -> bool {
    var length = n;
    var in_b = from_b;
    var d = 0u;
    if (n_doublings >= 3u) {
        length -= 7u;
        for (var base = 8u * lid; base < length; base += 8u * wg_size) {
            var v: array<f32, 15>;
            if (in_b) {
                for (var i = 0u; i < 15u; i++) {
                    v[i] = b[min(base + i, length + 6u)];
                }
            } else {
                for (var i = 0u; i < 15u; i++) {
                    v[i] = a[min(base + i, length + 6u)];
                }
            }
            for (var i = 0u; i < 14u; i++) {
                v[i] = extremum(v[i], v[i + 1u], use_max);
            }
            for (var i = 0u; i < 12u; i++) {
                v[i] = extremum(v[i], v[i + 2u], use_max);
            }
            for (var i = 0u; i < 8u; i++) {
                v[i] = extremum(v[i], v[i + 4u], use_max);
            }
            if (in_b) {
                for (var e = 0u; e < 8u; e++) {
                    if (base + e < length) {
                        a[base + e] = v[e];
                    }
                }
            } else {
                for (var e = 0u; e < 8u; e++) {
                    if (base + e < length) {
                        b[base + e] = v[e];
                    }
                }
            }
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

    // the frames of the segment, and those of the rolling min, the smoothed trace and the trace that it needs
    let t0 = wid.x * segment_frames;
    let t1 = min(n_frames, t0 + segment_frames);
    let m_lo = select(0u, t0 - half_window, t0 >= half_window);
    let m_hi = min(n_frames, t1 + half_window);
    let s_lo = select(0u, t0 - 2u * half_window, t0 >= 2u * half_window);
    let s_hi = min(n_frames, t1 + 2u * half_window);
    let reach = 2u * half_window + radius;
    let x_lo = select(0u, t0 - reach, t0 >= reach);
    let x_hi = min(n_frames, t1 + reach);

    for (var t = x_lo + lid; t < x_hi; t += wg_size) {
        a[t - x_lo] = traces[trace_address(source, t)];
    }
    workgroupBarrier();

    // the smoothed trace in b
    for (var t = s_lo + lid; t < s_hi; t += wg_size) {
        var sum = 0.0;
        for (var k = 0u; k <= 2u * radius; k++) {
            sum = fma(weights[k], a[reflect(i32(t + k) - i32(radius)) - x_lo], sum);
        }
        b[t - s_lo] = sum;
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

    let row = trace * n_frames_padded;
    for (var t = t0 + lid; t < t1; t += wg_size) {
        let k = t - t0;
        if (max_in_b) {
            envelope[row + t] = max(b[k], b[k + second_run]);
        } else {
            envelope[row + t] = max(a[k], a[k + second_run]);
        }
    }
    if (t1 == n_frames) {
        for (var t = n_frames + lid; t < n_frames_padded; t += wg_size) {
            envelope[row + t] = 0.0;
        }
    }
}
