// SPDX-License-Identifier: GPL-3.0-only
// Part of the deconvolution, a port of oasis 0.3.2 by Johannes Friedrich, under the GPL-3.0: see NOTICE.
//
// oasis's constrained_oasisAR1 with the arguments of its deconvolve (penalty 1, optimize_b, b_nonneg, max_iter 5), for
// the deconvolution of the browser version (Deconvolver of js/src/demix/deconvolution.js): for the trace y of each
// signal of a group, the calcium c of an AR(1) process, c[t] = g c[t - 1] + s[t] with the spikes s >= 0, and the
// baseline b >= 0, so that |y - b - c|^2 = thresh = sn^2 n_frames with the least sum of s, as oasis gives them after at
// most max_iterations updates of b and of the Lagrange multiplier lam.
//
// OASIS keeps c in pools of consecutive frames: in a pool of l frames from the frame t, c = max(v, 0) / w g^k at the
// frame t + k, for the sums v and w of its frames. A new pool goes onto the end of a stack, then merges into the pool
// before it while c would rise less from it than the decay predicts (oasis1strun and oasis). Each signal of the group
// has its state in state, its pools in pools from signal * n_frames on, in the order of their frames.
//
// The kernels, in their order:
// 1. The baseline: numpy's nanpercentile of y at 15, linear between the values of ranks percentile_rank and
//    percentile_rank + 1. A radix select of the keys of the values in 4 passes, each of 8 bits from the first:
//    select_counts counts the digits of the pass of the keys whose bits before them are those of the passes before,
//    and select_digit takes the digit of the key of rank percentile_rank. select_next finds the smallest key above
//    that key. initial_baseline: b = max(the percentile, 0), and the state for merge_frames.
// 2. merge_frames: the pools of y - b, frame by frame, one invocation per signal, in chunks of frames.
// 3. residual_sums and update_baseline: b = max(mean(y - c), 0), lam -= its change / (1 - g), and the last pool
//    v -= the change of lam g^l, for the sum of s instead of the sum of c. fit_sums and check_fit: RSS = |y - b - c|^2,
//    kappa, and whether an update follows: RSS not within 1e-4 thresh of thresh, a sum of c above 1e-9, and fewer than
//    max_iterations updates.
// 4. An update: shift_sums and update_shift, the shift dphi of lam that brings RSS to thresh to first order, and
//    b += dphi (1 - g). merge_pools: each pool v -= dphi (1 - g^l), and the pools merged again, in chunks of pools.
//    Then step 3.
// 5. outputs: calcium = c and spikes = s, s[t] = c[t] - g c[t - 1] and s[0] = 0, with b and lam of each signal.
//
// The kernels of the frames take a block of wg_size frames of each signal, or select_frames frames for the radix
// select, per workgroup: x the block, y the signal in the group. The kernels of a signal take a workgroup per signal,
// or an invocation per signal for merge_frames, merge_pools and initial_baseline.

// the pools of a signal: v and w, the first frame t and the frames l
struct Pool {
    v: f32,
    w: f32,
    t: u32,
    l: u32,
}

// the state of a signal of the group: b, g, lg = log(g), lam, thresh = sn^2 n_frames, RSS, kappa = the sum over the
// pools of (1 - g^l)^2 / w / n_frames / (1 - g), and dphi of the last update; the pools on the stack of merge_frames or
// merge_pools, the pools, and the pools that merge_pools reads; the updates, and 1 while they go on (oasis's count and
// its condition); the radix select: the bits found, the rank among the keys that start with them, and the keys equal
// to the key of rank percentile_rank. 64 bytes.
struct State {
    b: f32,
    g: f32,
    lg: f32,
    lam: f32,
    thresh: f32,
    rss: f32,
    kappa: f32,
    dphi: f32,
    stack: u32,
    count: u32,
    limit: u32,
    iterations: u32,
    working: u32,
    key: u32,
    rank: u32,
    equal: u32,
}

// the first signal of the group, its signals, and the chunk of frames or pools [first, last) of merge_frames or
// merge_pools
struct Group {
    first_signal: u32,
    n_signals: u32,
    first: u32,
    last: u32,
}

// the traces of all signals, [n_signals, n_frames_padded]
@group(0) @binding(0)
var<storage, read> traces: array<f32>;
@group(0) @binding(1)
var<storage, read_write> state: array<State>;
@group(0) @binding(2)
var<storage, read_write> pools: array<Pool>;
// the counts of the digits of the keys of each signal of the group in a pass, [n_signals of the group, 256]
@group(0) @binding(3)
var<storage, read_write> histogram: array<atomic<u32>>;
// the smallest key above that of rank percentile_rank of each signal of the group, inverted: 0 for none
@group(0) @binding(4)
var<storage, read_write> above: array<atomic<u32>>;
// the sums of each block of wg_size frames of each signal of the group, [n_signals of the group, n_blocks, 3]
@group(0) @binding(5)
var<storage, read_write> partials: array<f32>;
// g of each signal (trace_decay.wgsl) and sn of each signal (trace_noise.wgsl), [n_signals]
@group(0) @binding(6)
var<storage, read> decay: array<f32>;
@group(0) @binding(7)
var<storage, read> noise: array<f32>;
// c and s of all signals, [n_signals, n_frames_padded], 0 at the padded frames
@group(0) @binding(8)
var<storage, read_write> calcium: array<f32>;
@group(0) @binding(9)
var<storage, read_write> spikes: array<f32>;
// b and lam of each signal, [n_signals]
@group(0) @binding(10)
var<storage, read_write> baseline: array<f32>;
@group(0) @binding(11)
var<storage, read_write> lam: array<f32>;
// uniforms, since they change with the group, the chunk and the pass of the radix select
@group(0) @binding(12)
var<uniform> group: Group;
// the pass of the radix select in x
@group(0) @binding(13)
var<uniform> digit_pass: vec4<u32>;

override n_frames: u32;
override n_frames_padded: u32;
// the blocks of wg_size frames of a trace
override n_blocks: u32;
// numpy's virtual index of the 15th percentile, (n_frames - 1) 0.15: its floor and its fraction
override percentile_rank: u32;
override percentile_fraction: f32;
// oasis's max_iter
override max_iterations: u32 = 5u;

const wg_size: u32 = 256u;
// the frames of a workgroup of the radix select
const select_frames: u32 = 4u * wg_size;
// the invocations of a workgroup of the kernels with an invocation per signal: small, since the work of each signal is
// sequential, so that the signals spread over the GPU
const signal_wg_size: u32 = 32u;

// the counts of the digits of a workgroup of select_counts, and their inclusive prefix sums in select_digit
var<workgroup> digit_counts: array<atomic<u32>, wg_size>;
var<workgroup> prefix_sums: array<u32, wg_size>;
// select_digit: the bits found and the rank among the keys that start with them; select_next: the smallest key above
// that of rank percentile_rank, inverted
var<workgroup> found: vec2<u32>;
var<workgroup> workgroup_above: atomic<u32>;
// whether the updates of the signal of the workgroup go on
var<workgroup> signal_working: u32;

// a u32 whose order is that of the floats: the bits of a float with the sign bit set if it is positive, inverted if it
// is negative
fn get_key(x: f32) -> u32 {
    let bits = bitcast<u32>(x);
    return select(bits | 0x80000000u, ~bits, (bits & 0x80000000u) != 0u);
}

// the float of a key of get_key
fn get_value(key: u32) -> f32 {
    return bitcast<f32>(select(~key, key & 0x7fffffffu, (key & 0x80000000u) != 0u));
}

// g^k from lg = log(g), oasis's exp(lg * k)
fn power_of_g(lg: f32, k: u32) -> f32 {
    return select(exp(lg * f32(k)), 1.0, k == 0u);
}

// c at the frame t of its pool
fn get_calcium(pool: Pool, t: u32, lg: f32) -> f32 {
    return max(pool.v, 0.0) / pool.w * power_of_g(lg, t - pool.t);
}

// the index of the pool of the frame t among the count pools of a signal from pools[base] on
fn find_pool(base: u32, count: u32, t: u32) -> u32 {
    var low = 0u;
    var high = count;
    while (high - low > 1u) {
        let middle = (low + high) / 2u;
        if (pools[base + middle].t <= t) {
            low = middle;
        } else {
            high = middle;
        }
    }
    return low;
}

// pushes pool onto the stack of the n pools of a signal from pools[base] on, whose top pool is in top and the pool
// below it in below, and merges the top pool into the pool below it while c would rise less from it than the decay
// predicts, as the loops of oasis1strun and oasis. The pools below the top pool are in pools.
fn push_pool(
    pool: Pool,
    base: u32,
    lg: f32,
    n: ptr<function, u32>,
    top: ptr<function, Pool>,
    below: ptr<function, Pool>,
) {
    if (*n > 0u) {
        pools[base + *n - 1u] = *top;
        *below = *top;
    }
    *top = pool;
    *n += 1u;
    loop {
        if (*n < 2u) {
            break;
        }
        let decay_l = exp(lg * f32((*below).l));
        if (!((*below).v / (*below).w * decay_l > (*top).v / (*top).w)) {
            break;
        }
        var merged = *below;
        merged.v += (*top).v * decay_l;
        merged.w += (*top).w * exp(lg * 2.0 * f32((*below).l));
        merged.l += (*top).l;
        *top = merged;
        *n -= 1u;
        if (*n > 1u) {
            *below = pools[base + *n - 2u];
        }
    }
}

// the sum over the blocks of the signal of the workgroup of partial j, in the same order for each signal
fn sum_partials(signal: u32, j: u32, lid: u32) -> f32 {
    var sum = 0.0;
    for (var block = lid; block < n_blocks; block += wg_size) {
        sum += partials[(signal * n_blocks + block) * 3u + j];
    }
    return workgroup_sum(sum, lid);
}

// whether the updates of signal go on, for all invocations of the workgroup: a uniform value, so that the workgroup can
// return before its barriers
fn is_working(signal: u32, lid: u32) -> bool {
    if (lid == 0u) {
        signal_working = state[signal].working;
    }
    return workgroupUniformLoad(&signal_working) != 0u;
}

@compute @workgroup_size(wg_size)
fn select_counts(@builtin(workgroup_id) wid: vec3u, @builtin(local_invocation_index) lid: u32) {
    let signal = wid.y;
    let pass_index = digit_pass.x;
    let shift = 24u - 8u * pass_index;
    let prefix = state[signal].key;
    atomicStore(&digit_counts[lid], 0u);
    workgroupBarrier();
    let row = (group.first_signal + signal) * n_frames_padded;
    for (var j = 0u; j < select_frames / wg_size; j++) {
        let t = wid.x * select_frames + j * wg_size + lid;
        if (t < n_frames) {
            let key = get_key(traces[row + t]);
            if (pass_index == 0u || (key >> (shift + 8u)) == prefix) {
                atomicAdd(&digit_counts[(key >> shift) & 0xffu], 1u);
            }
        }
    }
    workgroupBarrier();
    let count = atomicLoad(&digit_counts[lid]);
    if (count > 0u) {
        atomicAdd(&histogram[signal * wg_size + lid], count);
    }
}

@compute @workgroup_size(wg_size)
fn select_digit(@builtin(workgroup_id) wid: vec3u, @builtin(local_invocation_index) lid: u32) {
    let signal = wid.x;
    let pass_index = digit_pass.x;
    if (lid == 0u) {
        let first_pass = vec2<u32>(0u, percentile_rank);
        found = select(vec2<u32>(state[signal].key, state[signal].rank), first_pass, pass_index == 0u);
    }
    let count = atomicLoad(&histogram[signal * wg_size + lid]);
    prefix_sums[lid] = count;
    workgroupBarrier();
    for (var offset = 1u; offset < wg_size; offset *= 2u) {
        var addend = 0u;
        if (lid >= offset) {
            addend = prefix_sums[lid - offset];
        }
        workgroupBarrier();
        prefix_sums[lid] += addend;
        workgroupBarrier();
    }
    // the digit whose keys hold the rank
    let before = prefix_sums[lid] - count;
    let rank = found.y;
    if (before <= rank && rank < before + count) {
        state[signal].key = (found.x << 8u) | lid;
        state[signal].rank = rank - before;
        state[signal].equal = count;
    }
}

@compute @workgroup_size(wg_size)
fn select_next(@builtin(workgroup_id) wid: vec3u, @builtin(local_invocation_index) lid: u32) {
    let signal = wid.y;
    let key_of_rank = state[signal].key;
    if (lid == 0u) {
        atomicStore(&workgroup_above, 0u);
    }
    workgroupBarrier();
    let row = (group.first_signal + signal) * n_frames_padded;
    var smallest = 0xffffffffu;
    for (var j = 0u; j < select_frames / wg_size; j++) {
        let t = wid.x * select_frames + j * wg_size + lid;
        if (t < n_frames) {
            let key = get_key(traces[row + t]);
            if (key > key_of_rank) {
                smallest = min(smallest, key);
            }
        }
    }
    atomicMax(&workgroup_above, ~smallest);
    workgroupBarrier();
    if (lid == 0u) {
        atomicMax(&above[signal], atomicLoad(&workgroup_above));
    }
}

@compute @workgroup_size(signal_wg_size)
fn initial_baseline(@builtin(global_invocation_id) gid: vec3u) {
    let signal = gid.x;
    if (signal >= group.n_signals) {
        return;
    }
    var s = state[signal];
    // the value of rank percentile_rank + 1: the same key while keys equal to it remain, else the smallest key above
    let low = get_value(s.key);
    let next = atomicLoad(&above[signal]);
    var high = low;
    if (s.rank + 1u >= s.equal && next != 0u) {
        high = get_value(~next);
    }
    // numpy's _lerp
    let difference = high - low;
    var percentile = low + difference * percentile_fraction;
    if (percentile_fraction >= 0.5) {
        percentile = high - difference * (1.0 - percentile_fraction);
    }
    let index = group.first_signal + signal;
    let sn = noise[index];
    s.b = max(percentile, 0.0);
    s.g = decay[index];
    s.lg = log(s.g);
    s.lam = 0.0;
    s.thresh = sn * sn * f32(n_frames);
    s.stack = 0u;
    s.count = 0u;
    s.iterations = 0u;
    s.working = 1u;
    state[signal] = s;
}

@compute @workgroup_size(signal_wg_size)
fn merge_frames(@builtin(global_invocation_id) gid: vec3u) {
    let signal = gid.x;
    if (signal >= group.n_signals) {
        return;
    }
    let s = state[signal];
    let base = signal * n_frames;
    let row = (group.first_signal + signal) * n_frames_padded;
    var n = s.stack;
    var top = Pool();
    var below = Pool();
    if (n > 0u) {
        top = pools[base + n - 1u];
    }
    if (n > 1u) {
        below = pools[base + n - 2u];
    }
    // the trace of the next frame is read before the merges of the frame
    let last = min(group.last, n_frames);
    var next = traces[row + group.first];
    for (var t = group.first; t < last; t++) {
        let y = next;
        next = traces[row + min(t + 1u, last - 1u)];
        push_pool(Pool(y - s.b, 1.0, t, 1u), base, s.lg, &n, &top, &below);
    }
    if (n > 0u) {
        pools[base + n - 1u] = top;
    }
    state[signal].stack = n;
    if (last == n_frames) {
        state[signal].count = n;
    }
}

@compute @workgroup_size(signal_wg_size)
fn merge_pools(@builtin(global_invocation_id) gid: vec3u) {
    let signal = gid.x;
    if (signal >= group.n_signals) {
        return;
    }
    let s = state[signal];
    if (s.working == 0u || group.first >= s.limit) {
        return;
    }
    let base = signal * n_frames;
    var n = s.stack;
    var top = Pool();
    var below = Pool();
    if (n > 0u) {
        top = pools[base + n - 1u];
    }
    if (n > 1u) {
        below = pools[base + n - 2u];
    }
    // the stack has fewer pools than the pools read, so its writes stay below the next pool, which is read first
    let last = min(group.last, s.limit);
    var next = pools[base + group.first];
    for (var r = group.first; r < last; r++) {
        var pool = next;
        next = pools[base + min(r + 1u, last - 1u)];
        pool.v -= s.dphi * (1.0 - exp(s.lg * f32(pool.l)));
        push_pool(pool, base, s.lg, &n, &top, &below);
    }
    if (n > 0u) {
        pools[base + n - 1u] = top;
    }
    state[signal].stack = n;
    if (last == s.limit) {
        state[signal].count = n;
    }
}

@compute @workgroup_size(wg_size)
fn residual_sums(@builtin(workgroup_id) wid: vec3u, @builtin(local_invocation_index) lid: u32) {
    let signal = wid.y;
    if (!is_working(signal, lid)) {
        return;
    }
    let s = state[signal];
    let base = signal * n_frames;
    let t = wid.x * wg_size + lid;
    var residual = 0.0;
    if (t < n_frames) {
        let pool = pools[base + find_pool(base, s.count, t)];
        residual = traces[(group.first_signal + signal) * n_frames_padded + t] - get_calcium(pool, t, s.lg);
    }
    let total = workgroup_sum(residual, lid);
    if (lid == 0u) {
        partials[(signal * n_blocks + wid.x) * 3u] = total;
    }
}

@compute @workgroup_size(wg_size)
fn fit_sums(@builtin(workgroup_id) wid: vec3u, @builtin(local_invocation_index) lid: u32) {
    let signal = wid.y;
    if (!is_working(signal, lid)) {
        return;
    }
    let s = state[signal];
    let base = signal * n_frames;
    let t = wid.x * wg_size + lid;
    var square = 0.0;
    var c = 0.0;
    var pool_term = 0.0;
    if (t < n_frames) {
        let pool = pools[base + find_pool(base, s.count, t)];
        c = get_calcium(pool, t, s.lg);
        let residual = traces[(group.first_signal + signal) * n_frames_padded + t] - s.b - c;
        square = residual * residual;
        // the term of kappa of the pool at its first frame
        if (t == pool.t) {
            let x = 1.0 - exp(s.lg * f32(pool.l));
            pool_term = x * x / pool.w;
        }
    }
    let totals = vec3<f32>(workgroup_sum(square, lid), workgroup_sum(c, lid), workgroup_sum(pool_term, lid));
    if (lid == 0u) {
        let first = (signal * n_blocks + wid.x) * 3u;
        partials[first] = totals.x;
        partials[first + 1u] = totals.y;
        partials[first + 2u] = totals.z;
    }
}

@compute @workgroup_size(wg_size)
fn shift_sums(@builtin(workgroup_id) wid: vec3u, @builtin(local_invocation_index) lid: u32) {
    let signal = wid.y;
    if (!is_working(signal, lid)) {
        return;
    }
    let s = state[signal];
    let base = signal * n_frames;
    let t = wid.x * wg_size + lid;
    var square = 0.0;
    var product = 0.0;
    if (t < n_frames) {
        let index = find_pool(base, s.count, t);
        let pool = pools[base + index];
        let residual = traces[(group.first_signal + signal) * n_frames_padded + t] - s.b - get_calcium(pool, t, s.lg);
        // oasis's tmp: (1 - g^l) / w g^k, in the last pool 1 / w g^k, less kappa
        let coefficient = select((1.0 - exp(s.lg * f32(pool.l))) / pool.w, 1.0 / pool.w, index == s.count - 1u);
        let x = coefficient * power_of_g(s.lg, t - pool.t) - s.kappa;
        square = x * x;
        product = residual * x;
    }
    let totals = vec2<f32>(workgroup_sum(square, lid), workgroup_sum(product, lid));
    if (lid == 0u) {
        let first = (signal * n_blocks + wid.x) * 3u;
        partials[first] = totals.x;
        partials[first + 1u] = totals.y;
    }
}

@compute @workgroup_size(wg_size)
fn update_baseline(@builtin(workgroup_id) wid: vec3u, @builtin(local_invocation_index) lid: u32) {
    let signal = wid.x;
    if (!is_working(signal, lid)) {
        return;
    }
    let total = sum_partials(signal, 0u, lid);
    if (lid == 0u) {
        var s = state[signal];
        let db = max(total / f32(n_frames), 0.0) - s.b;
        s.b += db;
        let dlam = -db / (1.0 - s.g);
        s.lam += dlam;
        let last = signal * n_frames + s.count - 1u;
        var pool = pools[last];
        pool.v -= dlam * exp(s.lg * f32(pool.l));
        pools[last] = pool;
        state[signal] = s;
    }
}

@compute @workgroup_size(wg_size)
fn check_fit(@builtin(workgroup_id) wid: vec3u, @builtin(local_invocation_index) lid: u32) {
    let signal = wid.x;
    if (!is_working(signal, lid)) {
        return;
    }
    let rss = sum_partials(signal, 0u, lid);
    let sum_c = sum_partials(signal, 1u, lid);
    let pool_sum = sum_partials(signal, 2u, lid);
    if (lid == 0u) {
        var s = state[signal];
        s.rss = rss;
        s.kappa = 1.0 / f32(n_frames) / (1.0 - s.g) * pool_sum;
        let misfit = abs(rss - s.thresh) > s.thresh * 1e-4;
        s.working = select(0u, 1u, misfit && sum_c > 1e-9 && s.iterations < max_iterations);
        state[signal] = s;
    }
}

@compute @workgroup_size(wg_size)
fn update_shift(@builtin(workgroup_id) wid: vec3u, @builtin(local_invocation_index) lid: u32) {
    let signal = wid.x;
    if (!is_working(signal, lid)) {
        return;
    }
    let aa = sum_partials(signal, 0u, lid);
    let bb = sum_partials(signal, 1u, lid);
    if (lid == 0u) {
        var s = state[signal];
        let cc = s.rss - s.thresh;
        var dphi = -bb / aa;
        if (bb * bb - aa * cc > 0.0) {
            dphi = (-bb + sqrt(bb * bb - aa * cc)) / aa;
        }
        dphi = max(dphi, -s.b / (1.0 - s.g));
        s.b += dphi * (1.0 - s.g);
        s.dphi = dphi;
        s.limit = s.count;
        s.stack = 0u;
        s.iterations += 1u;
        state[signal] = s;
    }
}

@compute @workgroup_size(wg_size)
fn outputs(@builtin(workgroup_id) wid: vec3u, @builtin(local_invocation_index) lid: u32) {
    let signal = wid.y;
    let s = state[signal];
    let index = group.first_signal + signal;
    let t = wid.x * wg_size + lid;
    if (t >= n_frames_padded) {
        return;
    }
    let base = signal * n_frames;
    var c = 0.0;
    var spike = 0.0;
    if (t < n_frames) {
        let pool_index = find_pool(base, s.count, t);
        let pool = pools[base + pool_index];
        c = get_calcium(pool, t, s.lg);
        if (t > 0u) {
            var before = pool;
            if (t == pool.t) {
                before = pools[base + pool_index - 1u];
            }
            spike = c - s.g * get_calcium(before, t - 1u, s.lg);
        }
    }
    calcium[index * n_frames_padded + t] = c;
    spikes[index * n_frames_padded + t] = spike;
    if (t == 0u) {
        baseline[index] = s.b;
        lam[index] = s.lam;
    }
}
