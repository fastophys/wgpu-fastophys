// masknmf's MAD threshold and normalization of each pixel's trace r in local correlation images
// (get_local_correlation_structure, threshold_data_inplace): the lower median m of r over the frames (torch.median),
// the lower median MAD of |r - m|, the frames kept, |r - m| >= threshold = mad_threshold MAD (and r > m or r < m for
// the signs positive and negative, all frames for a mad_threshold of 0), the mean of r over them and
// inv = 1 / sqrt(sum over them of (r - mean)^2 + noise_term), 0 where the square root is below 1e-6.
// stats[q] = (m, threshold, mean, inv) for the rows q of traces.
//
// trace_statistics.wgsl with the slots of an invocation in the 8 vec4s k0 to k7 instead of an array, and the loops
// over the slots written out, slot j behind n_slots > j, so that every index is a constant, for the shaders map of the
// kernel config (_kernel_config.py): the RTX 3080 keeps the array keys of trace_statistics.wgsl in memory instead of
// registers, 128 bytes per invocation, and this version is 1.3-1.7x faster there. The same operations in the same
// order: on the 3080, the stats are bitwise equal to trace_statistics.wgsl's for a mad_threshold other than 0, as in
// every config of the pipeline. With a mad_threshold of 0, the compiler sees that every frame of the slots inside the
// trace is kept and fuses the multiply and the add of their squares, so inv differs by up to 1 ulp in some traces.
//
// One workgroup per trace, held in registers as n_slots vec4s of u32 keys per invocation: an order-preserving map of
// the floats, the frames beyond the movie mapped to the largest key. The k-th smallest key is found from the highest
// bit down, a bit set if at most k keys are below the prefix with it set, one workgroup count per bit. After
// compaction_bits bits the keys left in the range are moved to workgroup memory, one per invocation, if there are at
// most wg_size of them, so that each later count compares one key. For the MAD the keys are replaced by those of
// |r - m| and a mask of the frames with r < m, and the mean and normalizer take r as m +- |r - m|, which is r up to
// the rounding of r - m. The workgroup counts go through subgroups, of at least 32 invocations.

@group(0) @binding(0)
var<storage, read> traces: array<vec4<f32>>;
@group(0) @binding(1)
var<storage, read_write> stats: array<vec4<f32>>;
// x: the number of traces, y: the bits of the noise term T s^2; uniforms, since they change with the band and the pass
@group(0) @binding(2)
var<uniform> sizes: vec4<u32>;

override n_frames: u32;
// vec4s per row of traces
override n4: u32;
// vec4s of frames per invocation, at least n4 / wg_size and at most max_slots
override n_slots: u32;
override mad_threshold: f32;
// 0: unconstrained, 1: positive, 2: negative
override sign: u32;

// the smallest power of two of at least 64 invocations that hold the trace in at most max_slots vec4s each, set by
// LocalCorrelationImage: the counts wait on each other, smaller workgroups keep more traces in flight
override wg_size: u32;
// the slots k0 to k7
const max_slots: u32 = 8u;
const tol: f32 = 1e-6;
const no_key: u32 = 0xffffffffu;
// the bits of the k-th smallest key determined before the compaction
const compaction_bits: u32 = 12u;

// the keys of slot j in kj
var<private> k0: vec4<u32>;
var<private> k1: vec4<u32>;
var<private> k2: vec4<u32>;
var<private> k3: vec4<u32>;
var<private> k4: vec4<u32>;
var<private> k5: vec4<u32>;
var<private> k6: vec4<u32>;
var<private> k7: vec4<u32>;
// the frames with r < m, bit 4 j + i for component i of slot j
var<private> below_median: u32;
// (subgroup_invocation_id, subgroup_size, subgroup_id)
var<private> subgroup: vec3<u32>;

var<workgroup> subgroup_sums: array<f32, wg_size / 32u>;
var<workgroup> active_keys: array<u32, wg_size>;
var<workgroup> n_active: atomic<u32>;

// the sum over the workgroup: subgroupAdd, then every subgroup adds the subgroups' sums, at most one per invocation
fn workgroup_sum(x: f32) -> f32 {
    // subgroup_sums may still be read from the previous call
    workgroupBarrier();
    let s = subgroupAdd(x);
    if (subgroup.x == 0u) {
        subgroup_sums[subgroup.z] = s;
    }
    workgroupBarrier();
    let n_subgroups = wg_size / subgroup.y;
    return subgroupAdd(select(0.0, subgroup_sums[min(subgroup.x, wg_size / 32u - 1u)], subgroup.x < n_subgroups));
}

// the frames of the movie among the vec4 j of this invocation
fn frame_mask(j: u32, lid: u32) -> vec4<bool> {
    return vec4<u32>(4u * (lid + wg_size * j)) + vec4<u32>(0u, 1u, 2u, 3u) < vec4<u32>(n_frames);
}

// increasing with the float
fn to_key(x: vec4<f32>) -> vec4<u32> {
    let b = bitcast<vec4<u32>>(x);
    return select(b | vec4<u32>(0x80000000u), ~b, (b & vec4<u32>(0x80000000u)) != vec4<u32>());
}

fn from_key(k: vec4<u32>) -> vec4<f32> {
    return bitcast<vec4<f32>>(select(~k, k & vec4<u32>(0x7fffffffu), (k & vec4<u32>(0x80000000u)) != vec4<u32>()));
}

// the keys of the vec4 j of frames of this invocation, of trace q
fn load_keys(q: u32, j: u32, lid: u32) -> vec4<u32> {
    let t4 = lid + wg_size * j;
    let x = traces[q * n4 + min(t4, n4 - 1u)];
    return select(vec4<u32>(no_key), to_key(x), frame_mask(j, lid));
}

// moves the keys x in the range of prefix above bit to active_keys
fn compact_keys(x: vec4<u32>, bit: u32, prefix: u32) {
    if ((x.x >> bit) == (prefix >> bit) && x.x != no_key) {
        active_keys[atomicAdd(&n_active, 1u)] = x.x;
    }
    if ((x.y >> bit) == (prefix >> bit) && x.y != no_key) {
        active_keys[atomicAdd(&n_active, 1u)] = x.y;
    }
    if ((x.z >> bit) == (prefix >> bit) && x.z != no_key) {
        active_keys[atomicAdd(&n_active, 1u)] = x.z;
    }
    if ((x.w >> bit) == (prefix >> bit) && x.w != no_key) {
        active_keys[atomicAdd(&n_active, 1u)] = x.w;
    }
}

// 1 for each of the keys x below candidate
fn count_below(x: vec4<u32>, candidate: u32) -> vec4<u32> {
    return select(vec4<u32>(), vec4<u32>(1u), x < vec4<u32>(candidate));
}

// the k-th smallest of the keys
fn kth_smallest(k: u32, lid: u32) -> f32 {
    var prefix = 0u;
    // the keys below prefix and in [prefix, prefix + 2^bit)
    var below = 0.0;
    var in_range = f32(n_frames);
    var compacted = false;
    var own = no_key;
    // the keys below prefix at the compaction
    var base = 0.0;
    for (var bit = 32u; bit > 0u; bit--) {
        if (bit == 32u - compaction_bits) {
            if (lid == 0u) {
                atomicStore(&n_active, 0u);
            }
            workgroupBarrier();
            compacted = in_range <= f32(wg_size);
            base = below;
            if (compacted) {
                compact_keys(k0, bit, prefix);
                if (n_slots > 1u) {
                    compact_keys(k1, bit, prefix);
                }
                if (n_slots > 2u) {
                    compact_keys(k2, bit, prefix);
                }
                if (n_slots > 3u) {
                    compact_keys(k3, bit, prefix);
                }
                if (n_slots > 4u) {
                    compact_keys(k4, bit, prefix);
                }
                if (n_slots > 5u) {
                    compact_keys(k5, bit, prefix);
                }
                if (n_slots > 6u) {
                    compact_keys(k6, bit, prefix);
                }
                if (n_slots > 7u) {
                    compact_keys(k7, bit, prefix);
                }
            }
            workgroupBarrier();
            if (compacted && lid < atomicLoad(&n_active)) {
                own = active_keys[lid];
            }
        }
        let candidate = prefix | (1u << (bit - 1u));
        var count = 0.0;
        if (compacted) {
            count = select(0.0, 1.0, own < candidate);
        } else {
            var counts = vec4<u32>();
            counts += count_below(k0, candidate);
            if (n_slots > 1u) {
                counts += count_below(k1, candidate);
            }
            if (n_slots > 2u) {
                counts += count_below(k2, candidate);
            }
            if (n_slots > 3u) {
                counts += count_below(k3, candidate);
            }
            if (n_slots > 4u) {
                counts += count_below(k4, candidate);
            }
            if (n_slots > 5u) {
                counts += count_below(k5, candidate);
            }
            if (n_slots > 6u) {
                counts += count_below(k6, candidate);
            }
            if (n_slots > 7u) {
                counts += count_below(k7, candidate);
            }
            count = f32((counts.x + counts.y) + (counts.z + counts.w));
        }
        let total = workgroup_sum(count) + select(0.0, base, compacted);
        let lower = total - below;
        if (total <= f32(k)) {
            prefix = candidate;
            below = total;
            in_range -= lower;
        } else {
            in_range = lower;
        }
    }
    return from_key(vec4<u32>(prefix)).x;
}

// the keys of |r - m| of slot j from its keys x of r, and its frames with r < m in below_median
fn deviation_keys(x: vec4<u32>, j: u32, lid: u32, median: f32) -> vec4<u32> {
    let r = from_key(x);
    let below = r < vec4<f32>(median);
    below_median |= dot(select(vec4<u32>(), vec4<u32>(1u, 2u, 4u, 8u), below), vec4<u32>(1u)) << (4u * j);
    return select(vec4<u32>(no_key), to_key(abs(r - median)), frame_mask(j, lid));
}

// the frames of slot j with r < m
fn below_mask(j: u32) -> vec4<bool> {
    return ((vec4<u32>(below_median >> (4u * j)) >> vec4<u32>(0u, 1u, 2u, 3u)) & vec4<u32>(1u)) != vec4<u32>();
}

// r of slot j with keys x: from the keys, or m +- |r - m| when they hold |r - m|
fn trace(x: vec4<u32>, j: u32, median: f32) -> vec4<f32> {
    let y = from_key(x);
    if (mad_threshold == 0.0) {
        return y;
    }
    return vec4<f32>(median) + select(y, -y, below_mask(j));
}

fn kept(x: vec4<u32>, j: u32, lid: u32, threshold: f32) -> vec4<bool> {
    var keep = frame_mask(j, lid);
    if (mad_threshold != 0.0) {
        let d = from_key(x);
        keep &= d >= vec4<f32>(threshold);
        if (sign == 1u) {
            keep &= !below_mask(j) & (d > vec4<f32>());
        } else if (sign == 2u) {
            keep &= below_mask(j);
        }
    }
    return keep;
}

// the number and the sum of the kept frames
struct KeptSums {
    count: vec4<f32>,
    sum: vec4<f32>,
}

// s plus the kept frames of slot j with keys x
fn add_kept(s: KeptSums, x: vec4<u32>, j: u32, lid: u32, threshold: f32, median: f32) -> KeptSums {
    let keep = kept(x, j, lid, threshold);
    return KeptSums(
        s.count + select(vec4<f32>(), vec4<f32>(1.0), keep), s.sum + select(vec4<f32>(), trace(x, j, median), keep)
    );
}

// squares plus the squares of r - mean of the kept frames of slot j with keys x
fn add_squares(
    squares: vec4<f32>, x: vec4<u32>, j: u32, lid: u32, threshold: f32, median: f32, mean: f32
) -> vec4<f32> {
    let y = trace(x, j, median) - mean;
    return squares + select(vec4<f32>(), y * y, kept(x, j, lid, threshold));
}

@compute @workgroup_size(wg_size)
fn trace_statistics(
    @builtin(workgroup_id) wid: vec3u,
    @builtin(num_workgroups) nwg: vec3u,
    @builtin(local_invocation_index) lid: u32,
    @builtin(subgroup_invocation_id) subgroup_invocation: u32,
    @builtin(subgroup_size) subgroup_size: u32,
    @builtin(subgroup_id) subgroup_index: u32,
) {
    subgroup = vec3<u32>(subgroup_invocation, subgroup_size, subgroup_index);
    let q = wid.y * nwg.x + wid.x;
    if (q >= sizes.x) {
        return;
    }
    k0 = load_keys(q, 0u, lid);
    if (n_slots > 1u) {
        k1 = load_keys(q, 1u, lid);
    }
    if (n_slots > 2u) {
        k2 = load_keys(q, 2u, lid);
    }
    if (n_slots > 3u) {
        k3 = load_keys(q, 3u, lid);
    }
    if (n_slots > 4u) {
        k4 = load_keys(q, 4u, lid);
    }
    if (n_slots > 5u) {
        k5 = load_keys(q, 5u, lid);
    }
    if (n_slots > 6u) {
        k6 = load_keys(q, 6u, lid);
    }
    if (n_slots > 7u) {
        k7 = load_keys(q, 7u, lid);
    }

    var median = 0.0;
    var threshold = 0.0;
    if (mad_threshold != 0.0) {
        let k = (n_frames - 1u) / 2u;
        median = kth_smallest(k, lid);
        k0 = deviation_keys(k0, 0u, lid, median);
        if (n_slots > 1u) {
            k1 = deviation_keys(k1, 1u, lid, median);
        }
        if (n_slots > 2u) {
            k2 = deviation_keys(k2, 2u, lid, median);
        }
        if (n_slots > 3u) {
            k3 = deviation_keys(k3, 3u, lid, median);
        }
        if (n_slots > 4u) {
            k4 = deviation_keys(k4, 4u, lid, median);
        }
        if (n_slots > 5u) {
            k5 = deviation_keys(k5, 5u, lid, median);
        }
        if (n_slots > 6u) {
            k6 = deviation_keys(k6, 6u, lid, median);
        }
        if (n_slots > 7u) {
            k7 = deviation_keys(k7, 7u, lid, median);
        }
        threshold = kth_smallest(k, lid) * mad_threshold;
    }

    // the mean over the kept frames, then the sum of squares around it
    var s = add_kept(KeptSums(), k0, 0u, lid, threshold, median);
    if (n_slots > 1u) {
        s = add_kept(s, k1, 1u, lid, threshold, median);
    }
    if (n_slots > 2u) {
        s = add_kept(s, k2, 2u, lid, threshold, median);
    }
    if (n_slots > 3u) {
        s = add_kept(s, k3, 3u, lid, threshold, median);
    }
    if (n_slots > 4u) {
        s = add_kept(s, k4, 4u, lid, threshold, median);
    }
    if (n_slots > 5u) {
        s = add_kept(s, k5, 5u, lid, threshold, median);
    }
    if (n_slots > 6u) {
        s = add_kept(s, k6, 6u, lid, threshold, median);
    }
    if (n_slots > 7u) {
        s = add_kept(s, k7, 7u, lid, threshold, median);
    }
    let n_kept = workgroup_sum((s.count.x + s.count.y) + (s.count.z + s.count.w));
    let total = workgroup_sum((s.sum.x + s.sum.y) + (s.sum.z + s.sum.w));
    let mean = select(0.0, total / n_kept, n_kept > 0.0);
    var squares = add_squares(vec4<f32>(), k0, 0u, lid, threshold, median, mean);
    if (n_slots > 1u) {
        squares = add_squares(squares, k1, 1u, lid, threshold, median, mean);
    }
    if (n_slots > 2u) {
        squares = add_squares(squares, k2, 2u, lid, threshold, median, mean);
    }
    if (n_slots > 3u) {
        squares = add_squares(squares, k3, 3u, lid, threshold, median, mean);
    }
    if (n_slots > 4u) {
        squares = add_squares(squares, k4, 4u, lid, threshold, median, mean);
    }
    if (n_slots > 5u) {
        squares = add_squares(squares, k5, 5u, lid, threshold, median, mean);
    }
    if (n_slots > 6u) {
        squares = add_squares(squares, k6, 6u, lid, threshold, median, mean);
    }
    if (n_slots > 7u) {
        squares = add_squares(squares, k7, 7u, lid, threshold, median, mean);
    }
    let divisor = sqrt(workgroup_sum((squares.x + squares.y) + (squares.z + squares.w)) + bitcast<f32>(sizes.y));
    if (lid == 0u) {
        stats[q] = vec4<f32>(median, threshold, mean, select(1.0 / divisor, 0.0, divisor < tol));
    }
}
