// numpy's integer, sorting and statistics functions that the ported modules of the demixer use, on typed arrays, with
// numpy's results: the browser version builds the same index structures as the Python version. Indices are Uint32Arrays.
// Each function names the numpy function it replaces.

/** the greatest common divisor of two integers, nonnegative, np.gcd */
export function gcd(a, b) {
    a = Math.abs(a);
    b = Math.abs(b);
    while (b !== 0) {
        [a, b] = [b, a % b];
    }
    return a;
}

/** np.bincount(x, weights, minlength): the count of each value of x [max(x) + 1, at least minlength], or with weights
 * the sum of the weights of each value (float64, summed in the order of x) */
export function bincount(x, minlength = 0, weights = null) {
    let n = minlength;
    for (let i = 0; i < x.length; i++) {
        n = Math.max(n, x[i] + 1);
    }
    const out = weights === null ? new Uint32Array(n) : new Float64Array(n);
    for (let i = 0; i < x.length; i++) {
        out[x[i]] += weights === null ? 1 : weights[i];
    }
    return out;
}

/** np.concatenate([[0], np.cumsum(counts)]): the first entry of each group of consecutive entries, then their end */
export function getPointers(counts) {
    const ptr = new Uint32Array(counts.length + 1);
    for (let i = 0; i < counts.length; i++) {
        ptr[i + 1] = ptr[i] + counts[i];
    }
    return ptr;
}

/** np.repeat(np.arange(n), np.diff(ptr)): the group of each entry of groups of consecutive entries, see getPointers */
export function getEntryGroups(ptr) {
    const groups = new Uint32Array(ptr[ptr.length - 1]);
    for (let g = 0; g + 1 < ptr.length; g++) {
        groups.fill(g, ptr[g], ptr[g + 1]);
    }
    return groups;
}

/** np.diff(ptr).max(initial=0): the largest group of consecutive entries, see getPointers */
export function getLargestGroup(ptr) {
    let largest = 0;
    for (let i = 0; i + 1 < ptr.length; i++) {
        largest = Math.max(largest, ptr[i + 1] - ptr[i]);
    }
    return largest;
}

/** np.repeat(values, counts): each value repeated counts times, in the typed array type of values */
export function repeat(values, counts) {
    let total = 0;
    for (let i = 0; i < counts.length; i++) {
        total += counts[i];
    }
    const out = new values.constructor(total);
    let k = 0;
    for (let i = 0; i < values.length; i++) {
        out.fill(values[i], k, k + counts[i]);
        k += counts[i];
    }
    return out;
}

/**
 * concatenated_ranges of python/w_fastophys/demix/_buffers.py: the concatenation of arange(start, start + length) for
 * each pair
 */
export function concatenatedRanges(starts, lengths) {
    let total = 0;
    for (let i = 0; i < lengths.length; i++) {
        total += lengths[i];
    }
    const out = new Uint32Array(total);
    let k = 0;
    for (let i = 0; i < starts.length; i++) {
        for (let j = 0; j < lengths[i]; j++) {
            out[k++] = starts[i] + j;
        }
    }
    return out;
}

/** np.argsort(keys, kind="stable"): the indices that sort keys, equal keys in the order of their indices */
export function argsort(keys) {
    const order = new Uint32Array(keys.length);
    for (let i = 0; i < order.length; i++) {
        order[i] = i;
    }
    return order.sort((i, j) => keys[i] - keys[j] || i - j);
}

/** np.argsort(keys, kind="stable") for integer keys from 0 to n - 1, by a counting sort */
export function countingArgsort(keys, n) {
    const next = getPointers(bincount(keys, n));
    const order = new Uint32Array(keys.length);
    for (let i = 0; i < keys.length; i++) {
        order[next[keys[i]]++] = i;
    }
    return order;
}

/** np.lexsort(keys): the indices that sort by the last array of keys, then by the one before it, and so on, the order
 * of the indices last */
export function lexsort(keys) {
    const order = new Uint32Array(keys[0].length);
    for (let i = 0; i < order.length; i++) {
        order[i] = i;
    }
    return order.sort((i, j) => {
        for (let k = keys.length - 1; k >= 0; k--) {
            const difference = keys[k][i] - keys[k][j];
            if (difference !== 0) {
                return difference;
            }
        }
        return i - j;
    });
}

/**
 * np.unique(values, return_index=True, return_inverse=True, return_counts=True): the sorted unique values, in the
 * typed array type of values, the index of the first occurrence of each, the index of each value in them, and the
 * count of each
 */
export function unique(values) {
    const order = argsort(values);
    const inverse = new Uint32Array(values.length);
    const firsts = [];
    for (let k = 0; k < order.length; k++) {
        if (k === 0 || values[order[k]] !== values[order[k - 1]]) {
            firsts.push(k);
        }
        inverse[order[k]] = firsts.length - 1;
    }
    const uniqueValues = new values.constructor(firsts.length);
    const index = new Uint32Array(firsts.length);
    const counts = new Uint32Array(firsts.length);
    firsts.forEach((k, u) => {
        uniqueValues[u] = values[order[k]];
        index[u] = order[k];
        counts[u] = (u + 1 < firsts.length ? firsts[u + 1] : order.length) - k;
    });
    return { values: uniqueValues, index, inverse, counts };
}

/** np.unique(values) without the arrays of return_index and the others: the sorted unique values, in the typed array
 * type of values */
export function sortedUnique(values) {
    const sorted = values.slice().sort();
    let n = 0;
    for (let i = 0; i < sorted.length; i++) {
        if (i === 0 || sorted[i] !== sorted[i - 1]) {
            sorted[n++] = sorted[i];
        }
    }
    return sorted.slice(0, n);
}

/** np.linspace(start, stop, num), float64: i (stop - start) / (num - 1) + start, the last one stop */
export function linspace(start, stop, num) {
    const step = num > 1 ? (stop - start) / (num - 1) : 0;
    const values = Array.from({ length: num }, (_, i) => i * step + start);
    if (num > 1) {
        values[num - 1] = stop;
    }
    return values;
}

/**
 * np.sum of float64 values, numpy's pairwise summation (pairwise_sum of its add reduction): fewer than 8 values from 0
 * in order, up to 128 values in 8 interleaved sums then ((r0 + r1) + (r2 + r3)) + ((r4 + r5) + (r6 + r7)) and the
 * values after the last multiple of 8, more values as the sums of two halves, the first a multiple of 8 long
 */
export function pairwiseSum(values, start = 0, n = values.length) {
    if (n < 8) {
        let sum = 0;
        for (let i = start; i < start + n; i++) {
            sum += values[i];
        }
        return sum;
    }
    if (n <= 128) {
        // numpy's 8 partial sums, in variables: arrays of them made garbage at each call
        let r0 = values[start];
        let r1 = values[start + 1];
        let r2 = values[start + 2];
        let r3 = values[start + 3];
        let r4 = values[start + 4];
        let r5 = values[start + 5];
        let r6 = values[start + 6];
        let r7 = values[start + 7];
        let i = 8;
        for (; i < n - (n % 8); i += 8) {
            const k = start + i;
            r0 += values[k];
            r1 += values[k + 1];
            r2 += values[k + 2];
            r3 += values[k + 3];
            r4 += values[k + 4];
            r5 += values[k + 5];
            r6 += values[k + 6];
            r7 += values[k + 7];
        }
        let sum = r0 + r1 + (r2 + r3) + (r4 + r5 + (r6 + r7));
        for (; i < n; i++) {
            sum += values[start + i];
        }
        return sum;
    }
    let half = Math.floor(n / 2);
    half -= half % 8;
    return pairwiseSum(values, start, half) + pairwiseSum(values, start + half, n - half);
}

/** x rounded to the nearest integer, ties to even (Python's round, cvRound and f64_roundToInt of softfloat) */
export function roundHalfEven(x) {
    const floor = Math.floor(x);
    const fraction = x - floor;
    return fraction > 0.5 || (fraction === 0.5 && floor % 2 !== 0) ? floor + 1 : floor;
}

/** np.argmax(values): the index of the first largest value, or of the first nan */
export function argmax(values) {
    let best = 0;
    for (let i = 0; i < values.length; i++) {
        if (Number.isNaN(values[i])) {
            return i;
        }
        if (values[i] > values[best]) {
            best = i;
        }
    }
    return best;
}

/** np.searchsorted(sorted, values, side): the index in sorted, ascending, where each value would be inserted, before
 * equal entries for side "left", after them for "right" */
export function searchsorted(sorted, values, side = "left") {
    const out = new Uint32Array(values.length);
    for (let i = 0; i < values.length; i++) {
        const value = values[i];
        let low = 0;
        let high = sorted.length;
        while (low < high) {
            const middle = (low + high) >>> 1;
            if (side === "left" ? sorted[middle] < value : sorted[middle] <= value) {
                low = middle + 1;
            } else {
                high = middle;
            }
        }
        out[i] = low;
    }
    return out;
}

/**
 * np.quantile(values, q) for a float q, with numpy's default method, linear: the sorted values interpolated at
 * q (n - 1) by numpy's _lerp. For a Float32Array each step is rounded to float32 as numpy computes it: the weight t
 * and 1 - t are Python floats, which numpy rounds to float32 where they multiply the values.
 */
export function quantile(values, q) {
    const sorted = Float64Array.from(values).sort();
    const index = q * (sorted.length - 1);
    const previous = Math.floor(index);
    const next = Math.min(previous + 1, sorted.length - 1);
    const round = values instanceof Float32Array ? Math.fround : (x) => x;
    const t = index - previous;
    const a = sorted[previous];
    const b = sorted[next];
    const difference = round(b - a);
    return t >= 0.5 ? round(b - round(difference * round(1 - t))) : round(a + round(difference * round(t)));
}

/**
 * The connected components of the graph of n nodes and the edges (edgesI[e], edgesJ[e]): the label of each node, the
 * smallest node of its component, as masknmf's despeckle labels the islands of a footprint. A union-find whose root is
 * the smallest node of a component.
 */
export function componentLabels(n, edgesI, edgesJ) {
    const parent = new Uint32Array(n);
    for (let i = 0; i < n; i++) {
        parent[i] = i;
    }
    const find = (i) => {
        while (parent[i] !== i) {
            parent[i] = parent[parent[i]];
            i = parent[i];
        }
        return i;
    };
    for (let e = 0; e < edgesI.length; e++) {
        const a = find(edgesI[e]);
        const b = find(edgesJ[e]);
        if (a < b) {
            parent[b] = a;
        } else if (b < a) {
            parent[a] = b;
        }
    }
    const labels = new Uint32Array(n);
    for (let i = 0; i < n; i++) {
        labels[i] = find(i);
    }
    return labels;
}
