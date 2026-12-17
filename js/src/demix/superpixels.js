// masknmf's pure superpixels (superpixel_init), as python/w_fastophys/demix/_superpixels.py: the superpixels of each
// patch and the selection of the pure ones by successive projection from the Gram matrix of their traces

import { argmax, bincount, concatenatedRanges, countingArgsort, getPointers, sortedUnique } from "../core/arrays.js";

/**
 * masknmf's patches of patchSize [height, width] pixels of the superpixels at the pixels peaks (row-major, their label
 * order), in row-major order as superpixel_init visits them.
 *
 * Returns [the patch of each superpixel, patchPtr [n_patches + 1], the superpixels of each patch in label order]
 */
export function getPatches(peaks, [height, width], [patchHeight, patchWidth]) {
    const nPatchCols = Math.ceil(width / patchWidth);
    const nPatches = Math.ceil(height / patchHeight) * nPatchCols;
    const patches = Uint32Array.from(
        peaks,
        (peak) =>
            Math.floor(Math.floor(peak / width) / patchHeight) * nPatchCols + Math.floor((peak % width) / patchWidth)
    );
    return [patches, getPointers(bincount(patches, nPatches)), countingArgsort(patches, nPatches)];
}

/**
 * The pairs of superpixels of a patch as the graph of trace_products.wgsl: for each superpixel the superpixels of its
 * patch with a larger label, in label order.
 *
 * Returns [neighborPtr [n_superpixels + 1], neighbors]
 */
export function getPatchPairs(patches, patchPtr, members) {
    const n = patches.length;
    // the position of each superpixel in its patch
    const rank = new Uint32Array(n);
    members.forEach((superpixel, k) => {
        rank[superpixel] = k - patchPtr[patches[superpixel]];
    });
    const counts = Uint32Array.from(patches, (patch, i) => patchPtr[patch + 1] - patchPtr[patch] - 1 - rank[i]);
    const starts = Uint32Array.from(patches, (patch, i) => patchPtr[patch] + rank[i] + 1);
    return [getPointers(counts), Uint32Array.from(concatenatedRanges(starts, counts), (k) => members[k])];
}

/**
 * masknmf's successive_projection of the traces of the superpixels of a patch, from their Gram matrix gram [k * k] and
 * L1 norms, in float64: the traces normalized to an L1 norm of 1, then as long as the largest norm of a trace after
 * the projection out of the traces selected, relative to its norm, is above threshold, the trace with it is selected,
 * of traces within 1e-6 of it the one with the largest norm. A trace of L1 norm 0 makes masknmf's normalized traces
 * nan, which selects nothing.
 *
 * Returns the indices of the selected traces, in the order of the selection.
 */
export function successiveProjection(gram, l1Norms, threshold) {
    const k = l1Norms.length;
    if (k === 0 || l1Norms.some((norm) => norm === 0)) {
        return [];
    }
    const g = Float64Array.from(gram, (value, index) => value / (l1Norms[Math.floor(index / k)] * l1Norms[index % k]));
    let squaredNorms = Float64Array.from({ length: k }, (_, i) => g[i * k + i]);
    const squaredNormsOrig = squaredNorms.slice();
    const normsOrig = squaredNormsOrig.map(Math.sqrt);
    // u_j^T m for the orthonormal directions u_j of the selected traces, of masknmf's Gram-Schmidt
    const projections = new Float64Array(k * k);
    const selected = [];
    const relativeNormsMax = () => Math.max(...squaredNorms.map((value, i) => Math.sqrt(value) / normsOrig[i]));
    while (selected.length < k && relativeNormsMax() > threshold) {
        const relative = squaredNorms.map((value, i) => value / squaredNormsOrig[i]);
        let position = argmax(relative);
        const largest = relative[position];
        const ties = [];
        relative.forEach((value, i) => {
            if ((largest - value) / largest <= 1e-6) {
                ties.push(i);
            }
        });
        if (ties.length > 1) {
            position = ties[argmax(ties.map((i) => squaredNormsOrig[i]))];
        }
        const j = selected.length;
        selected.push(position);
        // overlaps = projections[:j, position], projections[j] = (g[position] - overlaps @ projections[:j]) / norm
        let overlapsSquared = 0;
        for (let i = 0; i < j; i++) {
            overlapsSquared += projections[i * k + position] * projections[i * k + position];
        }
        const norm = Math.sqrt(g[position * k + position] - overlapsSquared);
        for (let col = 0; col < k; col++) {
            let projected = 0;
            for (let i = 0; i < j; i++) {
                projected += projections[i * k + position] * projections[i * k + col];
            }
            projections[j * k + col] = (g[position * k + col] - projected) / norm;
        }
        squaredNorms = squaredNorms.map((value, col) => Math.max(0, value - projections[j * k + col] ** 2));
    }
    return selected;
}

/**
 * masknmf's pure superpixels: successiveProjection in each patch, the Gram matrix of its traces from the products of
 * trace_products.wgsl on the graph of getPatchPairs.
 *
 * Returns the pure superpixels, sorted.
 */
export function selectPureSuperpixels(patchPtr, members, neighborPtr, products, selfProducts, l1Norms, threshold) {
    const pure = [];
    for (let p = 0; p + 1 < patchPtr.length; p++) {
        const patch = members.subarray(patchPtr[p], patchPtr[p + 1]);
        const k = patch.length;
        const gram = new Float64Array(k * k);
        for (let row = 0; row < k; row++) {
            gram[row * k + row] = selfProducts[patch[row]];
            for (let col = row + 1; col < k; col++) {
                gram[row * k + col] = gram[col * k + row] = products[neighborPtr[patch[row]] + col - row - 1];
            }
        }
        const l1 = Float64Array.from(patch, (superpixel) => l1Norms[superpixel]);
        for (const i of successiveProjection(gram, l1, threshold)) {
            pure.push(patch[i]);
        }
    }
    return sortedUnique(Uint32Array.from(pure));
}
