"""
The references and the views of the kernels of the deconvolution of the browser version (js/src/demix/deconvolution.js):
oasis's GetSn (trace_noise.wgsl), estimate_time_constant (trace_decay.wgsl) and constrained_oasisAR1 (oasis_ar1.wgsl),
for a group of signals. The kernels that merge pools and the kernels that update the state of a signal from its sums
repeat the float32 arithmetic of the kernels in their order, since their decisions and their differences of sums
depend on the rounding.
"""

import numpy as np

from references.common import KernelInputs, Reference, View

# the fields of the State and of the Pool of oasis_ar1.wgsl
STATE = np.dtype(
    [(name, "<f4") for name in ("b", "g", "lg", "lam", "thresh", "rss", "kappa", "dphi")]
    + [(name, "<u4") for name in ("stack", "count", "limit", "iterations", "working", "key", "rank", "equal")]
)
POOL = np.dtype([("v", "<f4"), ("w", "<f4"), ("t", "<u4"), ("l", "<u4")])
# the invocations of a workgroup of the kernels of the frames, and its frames in frame_sums, lag_sums and the radix
# select
WG_SIZE = 256
BLOCK_FRAMES = 1024
# the lags of the autocovariance, oasis's max_iter and the partial sums of a block of oasis_ar1.wgsl
N_LAGS = 12
MAX_ITERATIONS = 5
N_PARTIALS = 3
F32 = np.float32


def get_group(inputs: KernelInputs) -> tuple[int, int]:
    """the first signal and the signals of the group, from the uniform group"""
    group = inputs.before["group"]
    return int(group[0]), int(group[1])


def get_traces(inputs: KernelInputs, first: int, n: int) -> np.ndarray:
    """the traces of the n signals of the group from first on, [n, n_frames] float32"""
    n_frames, n_frames_padded = inputs.constants["n_frames"], inputs.constants["n_frames_padded"]
    rows = inputs.before["traces"][first * n_frames_padded : (first + n) * n_frames_padded]
    return rows.reshape(n, n_frames_padded)[:, :n_frames]


def get_keys(values: np.ndarray) -> np.ndarray:
    """get_key: the u32 of each float whose order is that of the floats"""
    bits = values.view(np.uint32)
    return np.where(bits & 0x80000000, ~bits, bits | 0x80000000).astype(np.uint32)


def get_value(key: int) -> np.float32:
    """get_value: the float of a key"""
    bits = (key & 0x7FFFFFFF) if key & 0x80000000 else (~key & 0xFFFFFFFF)
    return np.uint32(bits).view(np.float32)


def sum_lanes(values: np.ndarray) -> np.float32:
    """sum_partials of oasis_ar1.wgsl in float32: lane i sums the values i, i + WG_SIZE, ..., then a tree of lanes"""
    lanes = np.zeros(WG_SIZE, np.float32)
    for i, value in enumerate(values.astype(np.float32)):
        lanes[i % WG_SIZE] += value
    stride = WG_SIZE // 2
    while stride > 0:
        lanes[:stride] += lanes[stride : 2 * stride]
        stride //= 2
    return lanes[0]


def compute_noise_segments(inputs: KernelInputs) -> dict[str, np.ndarray]:
    """
    power[signal * n_segments + segment] = the sum over the bins of the band of |X_k|^2 of the segment of the trace of
    a signal of the group less its mean, times the window of tables
    """
    c = inputs.constants
    length, n_segments, n_frames_padded = c["segment_length"], c["n_segments"], c["n_frames_padded"]
    first, n = get_group(inputs)
    rows = inputs.before["traces"][first * n_frames_padded : (first + n) * n_frames_padded]
    rows = rows.reshape(n, n_frames_padded).astype(np.float64)
    segments = rows[:, (np.arange(n_segments) * c["segment_step"])[:, None] + np.arange(length)]
    segments = (segments - segments.mean(axis=2, keepdims=True)) * inputs.before["tables"][:length]
    spectra = np.abs(np.fft.fft(segments, axis=2)[..., c["first_bin"] : c["first_bin"] + c["n_bins"]]) ** 2
    power = inputs.before["power"].astype(np.float64)
    power[: n * n_segments] = spectra.sum(axis=2).ravel()
    return {"power": power}


def compute_noise_totals(inputs: KernelInputs) -> dict[str, np.ndarray]:
    """noise[first_signal + signal] = sqrt(power_scale times the sum of the power of the segments of the signal)"""
    n_segments = inputs.constants["n_segments"]
    first, n = get_group(inputs)
    power = inputs.before["power"][: n * n_segments].reshape(n, n_segments).astype(np.float64)
    noise = inputs.before["noise"].astype(np.float64)
    noise[first : first + n] = np.sqrt(power.sum(axis=1) * inputs.constants["power_scale"])
    return {"noise": noise}


def get_block_traces(inputs: KernelInputs, first: int, n: int, extra: int = 0) -> np.ndarray:
    """the traces of the group in float64 in n_blocks blocks of BLOCK_FRAMES frames and extra frames more, 0 after"""
    n_frames = inputs.constants["n_frames"]
    blocks = np.zeros((n, inputs.constants["n_blocks"] * BLOCK_FRAMES + extra))
    blocks[:, :n_frames] = get_traces(inputs, first, n)
    return blocks


def compute_frame_sums(inputs: KernelInputs) -> dict[str, np.ndarray]:
    """sums[signal * n_blocks + block] = the sum of the trace of a signal of the group over a block"""
    n_blocks = inputs.constants["n_blocks"]
    first, n = get_group(inputs)
    sums = inputs.before["sums"].astype(np.float64)
    sums[: n * n_blocks] = get_block_traces(inputs, first, n).reshape(n, n_blocks, BLOCK_FRAMES).sum(axis=2).ravel()
    return {"sums": sums}


def compute_lag_sums(inputs: KernelInputs) -> dict[str, np.ndarray]:
    """
    products[(signal * n_blocks + block) * n_lags + lag] = the sum over the frames t of a block of (y[t] - mean)
    (y[t + lag] - mean), 0 past the last frame, the mean from sums
    """
    n_frames, n_blocks = inputs.constants["n_frames"], inputs.constants["n_blocks"]
    first, n = get_group(inputs)
    mean = inputs.before["sums"][: n * n_blocks].reshape(n, n_blocks).astype(np.float64).sum(axis=1) / n_frames
    centered = get_block_traces(inputs, first, n, N_LAGS - 1)
    centered[:, :n_frames] -= mean[:, None]
    frames = (np.arange(n_blocks) * BLOCK_FRAMES)[:, None] + np.arange(BLOCK_FRAMES)
    lagged = np.stack([(centered[:, frames] * centered[:, frames + lag]).sum(axis=2) for lag in range(N_LAGS)], -1)
    products = inputs.before["products"].astype(np.float64)
    products[: n * n_blocks * N_LAGS] = lagged.ravel()
    return {"products": products}


def compute_decay_estimate(inputs: KernelInputs) -> dict[str, np.ndarray]:
    """
    decay[first_signal + signal] = 0.98 g, g the least squares solution of (xc[i] - sn^2 [i = 0]) g = xc[i + 1] for i =
    0..10, xc the sums of products over the blocks / n_frames, 0.95 for a g above 1 and 0.15 for a g below 0, each plus
    the deviate of the signal
    """
    n_frames, n_blocks = inputs.constants["n_frames"], inputs.constants["n_blocks"]
    first, n = get_group(inputs)
    products = inputs.before["products"][: n * n_blocks * N_LAGS].reshape(n, n_blocks, N_LAGS).astype(np.float64)
    xc = products.sum(axis=1) / n_frames
    a = xc[:, :-1].copy()
    a[:, 0] -= inputs.before["noise"][first : first + n].astype(np.float64) ** 2
    g = (a * xc[:, 1:]).sum(axis=1) / (a * a).sum(axis=1)
    deviates = inputs.before["deviates"][:n].astype(np.float64)
    decay = inputs.before["decay"].astype(np.float64)
    decay[first : first + n] = 0.98 * np.where(g > 1, 0.95 + deviates, np.where(g < 0, 0.15 + deviates, g))
    return {"decay": decay}


def compute_select_counts(inputs: KernelInputs) -> dict[str, np.ndarray]:
    """
    histogram[signal * 256 + digit] += the keys of the trace of a signal of the group whose digit of the pass is digit
    and whose bits before it are the key of its state (all keys in pass 0)
    """
    first, n = get_group(inputs)
    pass_index = int(inputs.before["digit_pass"][0])
    shift = 24 - 8 * pass_index
    keys = get_keys(get_traces(inputs, first, n))
    prefixes = inputs.before["state"].view(STATE)["key"]
    histogram = inputs.before["histogram"].astype(np.int64)
    for signal in range(n):
        signal_keys = keys[signal]
        if pass_index > 0:
            signal_keys = signal_keys[(signal_keys >> np.uint32(shift + 8)) == prefixes[signal]]
        digits = (signal_keys >> np.uint32(shift)) & np.uint32(0xFF)
        histogram[signal * 256 : (signal + 1) * 256] += np.bincount(digits, minlength=256)
    return {"histogram": histogram.astype(np.uint32)}


def compute_select_digit(inputs: KernelInputs) -> dict[str, np.ndarray]:
    """
    the state of each signal after a pass of the radix select: the digit whose keys hold the rank (percentile_rank in
    pass 0) appended to the key, the rank among the keys of that digit, and their number
    """
    n = inputs.grid[0]
    pass_index = int(inputs.before["digit_pass"][0])
    state = inputs.before["state"].view(STATE).copy()
    histogram = inputs.before["histogram"].astype(np.int64)
    for signal in range(n):
        counts = histogram[signal * 256 : (signal + 1) * 256]
        key, rank = int(state["key"][signal]), int(state["rank"][signal])
        if pass_index == 0:
            key, rank = 0, inputs.constants["percentile_rank"]
        before = np.cumsum(counts) - counts
        digit = int(np.flatnonzero((before <= rank) & (rank < before + counts))[0])
        state["key"][signal] = (int(key) << 8) | digit
        state["rank"][signal] = rank - before[digit]
        state["equal"][signal] = counts[digit]
    return {"state": state}


def compute_select_next(inputs: KernelInputs) -> dict[str, np.ndarray]:
    """above[signal] = the smallest key of the trace above the key of the state of the signal, inverted, 0 for none"""
    first, n = get_group(inputs)
    keys = get_keys(get_traces(inputs, first, n))
    found = inputs.before["state"].view(STATE)["key"]
    above = inputs.before["above"].copy()
    for signal in range(n):
        larger = keys[signal][keys[signal] > found[signal]]
        above[signal] = ~np.uint32(larger.min()) if larger.size > 0 else 0
    return {"above": above}


def compute_initial_baseline(inputs: KernelInputs) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    """
    the state of each signal of the group for merge_frames: b = max(numpy's linear interpolation between the values of
    ranks percentile_rank and percentile_rank + 1, 0), g of decay, lg = log(g), thresh = sn^2 n_frames and lam 0, an
    empty stack, and the updates on, in float32
    """
    first, n = get_group(inputs)
    fraction = F32(inputs.constants["percentile_fraction"])
    state = inputs.before["state"].view(STATE).copy()
    for signal in range(n):
        low = get_value(int(state["key"][signal]))
        next_key = int(inputs.before["above"][signal])
        high = low
        if state["rank"][signal] + 1 >= state["equal"][signal] and next_key != 0:
            high = get_value(~next_key & 0xFFFFFFFF)
        difference = high - low
        percentile = high - difference * (F32(1) - fraction) if fraction >= 0.5 else low + difference * fraction
        g = inputs.before["decay"][first + signal]
        sn = inputs.before["noise"][first + signal]
        values = {
            "b": max(percentile, F32(0)),
            "g": g,
            "lg": np.log(g),
            "lam": 0,
            "thresh": sn * sn * F32(inputs.constants["n_frames"]),
            "stack": 0,
            "count": 0,
            "iterations": 0,
            "working": 1,
        }
        for name, value in values.items():
            state[name][signal] = value
    return {"state": (state, get_field_scales(state))}


def get_field_scales(values: np.ndarray) -> np.ndarray:
    """the scale of each float field of a structured array: its largest magnitude, at least the smallest float"""
    scales = np.zeros_like(values)
    for name in values.dtype.names:
        if values.dtype[name].kind == "f":
            scales[name] = max(np.abs(values[name][np.isfinite(values[name])]).max(initial=0), np.finfo(F32).tiny)
    return scales


def push_pools(pools: np.ndarray, base: int, n: int, items, lg: np.float32) -> int:
    """
    push_pool of oasis_ar1.wgsl in float32 for each pool of items onto the stack of the n pools of a signal from
    pools[base] on; returns the pools of the stack
    """
    top = pools[base + n - 1].copy() if n > 0 else np.zeros((), POOL)
    below = pools[base + n - 2].copy() if n > 1 else np.zeros((), POOL)
    for item in items:
        if n > 0:
            pools[base + n - 1] = top
            below = top.copy()
        top = item
        n += 1
        while n > 1:
            decay = np.exp(lg * F32(below["l"]))
            if not (below["v"] / below["w"] * decay > top["v"] / top["w"]):
                break
            merged = below.copy()
            merged["v"] = below["v"] + top["v"] * decay
            merged["w"] = below["w"] + top["w"] * np.exp(lg * F32(2) * F32(below["l"]))
            merged["l"] = below["l"] + top["l"]
            top = merged
            n -= 1
            if n > 1:
                below = pools[base + n - 2].copy()
    if n > 0:
        pools[base + n - 1] = top
    return n


def compute_merge_frames(inputs: KernelInputs) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    """
    the pools of y - b of the frames [first, last) of the chunk of each signal of the group pushed onto its stack and
    merged, its stack in its state, and its pools after the last frame
    """
    n_frames = inputs.constants["n_frames"]
    signal_first, n = get_group(inputs)
    chunk_first, chunk_last = (int(word) for word in inputs.before["group"][2:4])
    last = min(chunk_last, n_frames)
    traces = get_traces(inputs, signal_first, n)
    state = inputs.before["state"].view(STATE).copy()
    pools = inputs.before["pools"].view(POOL).copy()
    for signal in range(n):
        s = state[signal]
        items = (
            np.array((traces[signal, t] - s["b"], 1, t, 1), POOL)[()] for t in range(chunk_first, last)
        )
        stack = push_pools(pools, signal * n_frames, int(s["stack"]), items, s["lg"])
        state["stack"][signal] = stack
        if last == n_frames:
            state["count"][signal] = stack
    return {"state": (state, get_field_scales(state)), "pools": (pools, get_field_scales(pools))}


def compute_merge_pools(inputs: KernelInputs) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    """
    the pools [first, last) of the chunk of each signal of the group whose updates go on, each with v -= dphi (1 - g^l),
    pushed onto its stack and merged, its stack in its state, and its pools after the last of its limit
    """
    n_frames = inputs.constants["n_frames"]
    _, n = get_group(inputs)
    chunk_first, chunk_last = (int(word) for word in inputs.before["group"][2:4])
    state = inputs.before["state"].view(STATE).copy()
    pools = inputs.before["pools"].view(POOL).copy()
    for signal in range(n):
        s = state[signal]
        if s["working"] == 0 or chunk_first >= s["limit"]:
            continue
        base = signal * n_frames
        last = min(chunk_last, int(s["limit"]))

        def shifted(r):
            pool = pools[base + r].copy()
            pool["v"] = pool["v"] - s["dphi"] * (F32(1) - np.exp(s["lg"] * F32(pool["l"])))
            return pool

        stack = push_pools(pools, base, int(s["stack"]), (shifted(r) for r in range(chunk_first, last)), s["lg"])
        state["stack"][signal] = stack
        if last == s["limit"]:
            state["count"][signal] = stack
    return {"state": (state, get_field_scales(state)), "pools": (pools, get_field_scales(pools))}


def get_signal_frames(inputs: KernelInputs, signal: int, s: np.ndarray) -> tuple[np.ndarray, ...]:
    """
    the pool of each frame of a signal of the group, its frame in its pool, its c in float64, and its pools as (v, w, t,
    l) in float64
    """
    n_frames = inputs.constants["n_frames"]
    pools = inputs.before["pools"].view(POOL)[signal * n_frames : signal * n_frames + int(s["count"])]
    v, w, t, l = (pools[name].astype(np.float64) for name in ("v", "w", "t", "l"))
    index = np.repeat(np.arange(len(pools)), pools["l"].astype(np.int64))
    k = np.arange(n_frames) - t[index]
    c = np.maximum(v[index], 0) / w[index] * np.exp(np.float64(s["lg"]) * k)
    return index, k, c, (v, w, t, l)


def compute_block_sums(inputs: KernelInputs, get_terms) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    """
    partials[(signal * n_blocks + block) * 3 + j] = the sum over the frames of a block of term j of get_terms(signal,
    state, frames of get_signal_frames), for each signal of the group whose updates go on; each sum by the largest of
    its term
    """
    n_frames, n_blocks = inputs.constants["n_frames"], inputs.constants["n_blocks"]
    first, n = get_group(inputs)
    traces = get_traces(inputs, first, n).astype(np.float64)
    state = inputs.before["state"].view(STATE)
    values = inputs.before["partials"].astype(np.float64)
    partials = get_partials(values, n_blocks)
    for signal in range(n):
        if state["working"][signal] == 0:
            continue
        terms = get_terms(traces[signal], state[signal], get_signal_frames(inputs, signal, state[signal]))
        for j, term in enumerate(terms):
            padded = np.zeros(n_blocks * WG_SIZE)
            padded[:n_frames] = term
            partials[signal, :, j] = padded.reshape(n_blocks, WG_SIZE).sum(axis=1)
    scales = np.full_like(values, np.finfo(F32).tiny)
    get_partials(scales, n_blocks)[:] = np.maximum(np.abs(partials[:n]).max(axis=(0, 1)), np.finfo(F32).tiny)
    return {"partials": (values, scales)}


def get_partials(values: np.ndarray, n_blocks: int) -> np.ndarray:
    """the partial sums of the signals of a group of the words of partials, a view [signal, block, partial]"""
    size = values.size // (n_blocks * N_PARTIALS) * n_blocks * N_PARTIALS
    return values[:size].reshape(-1, n_blocks, N_PARTIALS)


def compute_residual_sums(inputs: KernelInputs) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    """partial 0 of each block: the sum of y - c"""
    return compute_block_sums(inputs, lambda y, s, frames: [y - frames[2]])


def compute_fit_sums(inputs: KernelInputs) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    """
    partials 0 to 2 of each block: the sums of (y - b - c)^2, of c, and of (1 - g^l)^2 / w at the first frame of each
    pool
    """

    def get_terms(y, s, frames):
        index, k, c, (v, w, t, l) = frames
        pool_terms = np.where(k == 0, (1 - np.exp(np.float64(s["lg"]) * l[index])) ** 2 / w[index], 0)
        return [(y - np.float64(s["b"]) - c) ** 2, c, pool_terms]

    return compute_block_sums(inputs, get_terms)


def compute_shift_sums(inputs: KernelInputs) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    """
    partials 0 and 1 of each block: the sums of x^2 and of (y - b - c) x, x = (1 - g^l) / w g^k, 1 / w g^k in the last
    pool, less kappa
    """

    def get_terms(y, s, frames):
        index, k, c, (v, w, t, l) = frames
        lg = np.float64(s["lg"])
        first = np.where(index == len(v) - 1, 1 / w[index], (1 - np.exp(lg * l[index])) / w[index])
        x = first * np.exp(lg * k) - np.float64(s["kappa"])
        return [x * x, (y - np.float64(s["b"]) - c) * x]

    return compute_block_sums(inputs, get_terms)


def get_partial_sums(inputs: KernelInputs, signal: int, j: int) -> np.float32:
    """sum_partials of partial j of a signal, in float32 in the order of the kernel"""
    return sum_lanes(get_partials(inputs.before["partials"], inputs.constants["n_blocks"])[signal, :, j])


def compute_update_baseline(inputs: KernelInputs) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    """
    for each signal whose updates go on, in float32: db = max(the sum of y - c / n_frames, 0) - b, b += db, lam -= db /
    (1 - g), and the last pool v -= that change of lam g^l; each by the magnitudes of its terms
    """
    n_frames = inputs.constants["n_frames"]
    state = inputs.before["state"].view(STATE).copy()
    pools = inputs.before["pools"].view(POOL).copy()
    state_scales = np.zeros_like(state)
    pool_scales = np.zeros_like(pools)
    for signal in range(inputs.grid[0]):
        s = state[signal]
        if s["working"] == 0:
            continue
        db = max(get_partial_sums(inputs, signal, 0) / F32(n_frames), F32(0)) - s["b"]
        dlam = -db / (F32(1) - s["g"])
        last = signal * n_frames + int(s["count"]) - 1
        change = dlam * np.exp(s["lg"] * F32(pools["l"][last]))
        state_scales["b"][signal] = abs(s["b"]) + abs(db)
        state_scales["lam"][signal] = abs(s["lam"]) + abs(dlam)
        pool_scales["v"][last] = abs(pools["v"][last]) + abs(change)
        state["b"][signal] = s["b"] + db
        state["lam"][signal] = s["lam"] + dlam
        pools["v"][last] = pools["v"][last] - change
    return {"state": (state, with_tiny(state_scales)), "pools": (pools, with_tiny(pool_scales))}


def with_tiny(scales: np.ndarray) -> np.ndarray:
    """scales with the smallest float in place of 0 in the float fields"""
    for name in scales.dtype.names:
        if scales.dtype[name].kind == "f":
            scales[name] = np.maximum(scales[name], np.finfo(F32).tiny)
    return scales


def compute_check_fit(inputs: KernelInputs) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    """
    for each signal whose updates go on, in float32: RSS, kappa = the sum of the pool terms / n_frames / (1 - g), and
    whether the updates go on: RSS not within 1e-4 thresh of thresh, a sum of c above 1e-9, and fewer than 5 updates
    """
    n_frames = inputs.constants["n_frames"]
    state = inputs.before["state"].view(STATE).copy()
    for signal in range(inputs.grid[0]):
        s = state[signal]
        if s["working"] == 0:
            continue
        rss, sum_c, pool_sum = (get_partial_sums(inputs, signal, j) for j in range(N_PARTIALS))
        misfit = abs(rss - s["thresh"]) > s["thresh"] * F32(1e-4)
        state["rss"][signal] = rss
        state["kappa"][signal] = F32(1) / F32(n_frames) / (F32(1) - s["g"]) * pool_sum
        state["working"][signal] = int(misfit and sum_c > F32(1e-9) and s["iterations"] < MAX_ITERATIONS)
    return {"state": (state, get_field_scales(state))}


def compute_update_shift(inputs: KernelInputs) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    """
    for each signal whose updates go on, in float32: dphi from aa, bb and cc = RSS - thresh, at least -b / (1 - g), b +=
    dphi (1 - g), the pools of merge_pools, an empty stack and one more update; dphi by the magnitude of its terms
    """
    state = inputs.before["state"].view(STATE).copy()
    # the scales of b and dphi of each signal that updates: the magnitudes of their terms
    term_scales = {}
    for signal in range(inputs.grid[0]):
        s = state[signal]
        if s["working"] == 0:
            continue
        aa, bb = get_partial_sums(inputs, signal, 0), get_partial_sums(inputs, signal, 1)
        cc = s["rss"] - s["thresh"]
        discriminant = bb * bb - aa * cc
        dphi = -bb / aa
        if discriminant > 0:
            dphi = (-bb + np.sqrt(discriminant)) / aa
        dphi = max(dphi, -s["b"] / (F32(1) - s["g"]))
        change = dphi * (F32(1) - s["g"])
        dphi_scale = (abs(bb) + np.sqrt(abs(discriminant))) / abs(aa)
        term_scales[signal] = (abs(s["b"]) + dphi_scale * (F32(1) - s["g"]), dphi_scale)
        state["b"][signal] = s["b"] + change
        state["dphi"][signal] = dphi
        state["limit"][signal] = s["count"]
        state["stack"][signal] = 0
        state["iterations"][signal] = s["iterations"] + 1
    scales = get_field_scales(state)
    for signal, (b_scale, dphi_scale) in term_scales.items():
        scales["b"][signal] = b_scale
        scales["dphi"][signal] = dphi_scale
    return {"state": (state, with_tiny(scales))}


def compute_outputs(inputs: KernelInputs) -> dict[str, np.ndarray]:
    """
    calcium = c and spikes = c[t] - g c[t - 1], 0 at frame 0 and at the padded frames, of each signal of the group, in
    the rows of its index, and b and lam of each
    """
    n_frames, n_frames_padded = inputs.constants["n_frames"], inputs.constants["n_frames_padded"]
    first, n = get_group(inputs)
    state = inputs.before["state"].view(STATE)
    outputs = {name: inputs.before[name].astype(np.float64) for name in ("calcium", "spikes", "baseline", "lam")}
    for signal in range(n):
        s = state[signal]
        c = get_signal_frames(inputs, signal, s)[2]
        row = (first + signal) * n_frames_padded
        outputs["calcium"][row : row + n_frames_padded] = 0
        outputs["calcium"][row : row + n_frames] = c
        outputs["spikes"][row : row + n_frames_padded] = 0
        outputs["spikes"][row + 1 : row + n_frames] = c[1:] - np.float64(s["g"]) * c[:-1]
        outputs["baseline"][first + signal] = s["b"]
        outputs["lam"][first + signal] = s["lam"]
    return outputs


def get_trace_views(inputs: KernelInputs) -> dict[str, View]:
    """the traces of the group, one line each"""
    if "group" in inputs.before:
        first, n = get_group(inputs)
    else:
        first, n = 0, inputs.grid[0]
    n_frames_padded = inputs.constants["n_frames_padded"]
    views = {"traces": View("lines", (n, n_frames_padded), first * n_frames_padded)}
    if "group" in inputs.before:
        views["group"] = View("values", (4,))
    return views


def get_noise_views(inputs: KernelInputs) -> dict[str, View]:
    first, n = get_group(inputs)
    return {
        **get_trace_views(inputs),
        "power": View("lines", (n, inputs.constants["n_segments"])),
        "noise": View("line", (inputs.before["noise"].size,)),
    }


def get_decay_views(inputs: KernelInputs) -> dict[str, View]:
    first, n = get_group(inputs)
    n_blocks = inputs.constants["n_blocks"]
    return {
        **get_trace_views(inputs),
        "sums": View("lines", (n, n_blocks)),
        "products": View("lines", (n * n_blocks, N_LAGS)),
        "noise": View("line", (inputs.before["noise"].size,)),
        "decay": View("line", (inputs.before["decay"].size,)),
        **({"deviates": View("line", (n,))} if "deviates" in inputs.before else {}),
    }


def get_oasis_views(inputs: KernelInputs) -> dict[str, View]:
    views = {}
    n_frames = inputs.constants["n_frames"]
    n = get_group(inputs)[1] if "group" in inputs.before else inputs.grid[0]
    if "traces" in inputs.before:
        views.update(get_trace_views(inputs))
    for name, layout in {
        "state": View("values", (n * STATE.itemsize // 4,)),
        "pools": View("lines", (n, 4 * n_frames)),
        "histogram": View("lines", (n, 256)),
        "above": View("values", (n,)),
        "partials": View("lines", (n, inputs.constants["n_blocks"] * N_PARTIALS)),
        "digit_pass": View("values", (4,)),
    }.items():
        if name in inputs.before:
            views[name] = layout
    for name in ("calcium", "spikes"):
        if name in inputs.before:
            first = get_group(inputs)[0]
            n_frames_padded = inputs.constants["n_frames_padded"]
            views[name] = View("lines", (n, n_frames_padded), first * n_frames_padded)
    for name in ("decay", "noise", "baseline", "lam"):
        if name in inputs.before:
            views[name] = View("line", (inputs.before[name].size,))
    return views


REFERENCES = {
    "trace_noise.noise_segments": Reference(compute_noise_segments, 1e-5),
    "trace_noise.noise_totals": Reference(compute_noise_totals, 1e-6),
    "trace_decay.frame_sums": Reference(compute_frame_sums, 1e-6),
    "trace_decay.lag_sums": Reference(compute_lag_sums, 1e-5),
    "trace_decay.decay_estimate": Reference(compute_decay_estimate, 1e-5),
    "oasis_ar1.select_counts": Reference(compute_select_counts),
    "oasis_ar1.select_digit": Reference(compute_select_digit),
    "oasis_ar1.select_next": Reference(compute_select_next),
    "oasis_ar1.initial_baseline": Reference(compute_initial_baseline, 1e-6),
    "oasis_ar1.merge_frames": Reference(compute_merge_frames, 1e-5),
    "oasis_ar1.merge_pools": Reference(compute_merge_pools, 1e-5),
    "oasis_ar1.residual_sums": Reference(compute_residual_sums, 1e-5),
    "oasis_ar1.fit_sums": Reference(compute_fit_sums, 1e-5),
    "oasis_ar1.shift_sums": Reference(compute_shift_sums, 1e-5),
    "oasis_ar1.update_baseline": Reference(compute_update_baseline, 1e-6),
    "oasis_ar1.check_fit": Reference(compute_check_fit, 1e-6),
    "oasis_ar1.update_shift": Reference(compute_update_shift, 1e-6),
    "oasis_ar1.outputs": Reference(compute_outputs, 1e-5),
}

VIEWS = {
    **{name: get_noise_views for name in REFERENCES if name.startswith("trace_noise.")},
    **{name: get_decay_views for name in REFERENCES if name.startswith("trace_decay.")},
    **{name: get_oasis_views for name in REFERENCES if name.startswith("oasis_ar1.")},
}
