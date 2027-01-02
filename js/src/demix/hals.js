// masknmf's HALS updates on the GPU, as python/w_fastophys/demix/_buffers.py and _hals.py: the index structures of the
// spatial footprints a and of the kernels, SignalBuffers and HALS.

import {
    GEMM,
    checkBufferSize,
    createBuffer,
    createEmptyBuffer,
    dispatchGrid,
    getDevice,
    loadShader,
    nextPowerOfTwo,
    readBuffer,
    roundUp,
    setConstantsAndResources,
} from "../core/gpu.js";
import {
    argsort,
    bincount,
    concatenatedRanges,
    countingArgsort,
    getEntryGroups,
    getLargestGroup,
    getPointers,
    searchsorted,
    sortedUnique,
} from "../core/arrays.js";

// the WGSL files of HALS, for preloadShaders
export const HALS_SHADERS = [
    "gemm_nt.wgsl",
    "reductions.wgsl",
    "spatial_hals_bounds.wgsl",
    "spatial_hals_diff.wgsl",
    "temporal_gram.wgsl",
    "temporal_hals.wgsl",
    "temporal_hals_partials.wgsl",
    "temporal_hals_projection.wgsl",
    "temporal_hals_w_bounds.wgsl",
];

/** [q, r] of an integer key = q n + r */
function divmod(key, n) {
    const r = key % n;
    return [(key - r) / n, r];
}

/** the work items of up to itemSize consecutive rows of each group of rows: [first row of each, number of rows] */
function splitGroups(ptr, itemSize) {
    const firsts = [];
    const counts = [];
    for (let g = 0; g + 1 < ptr.length; g++) {
        for (let first = ptr[g]; first < ptr[g + 1]; first += itemSize) {
            firsts.push(first);
            counts.push(Math.min(itemSize, ptr[g + 1] - first));
        }
    }
    return [Uint32Array.from(firsts), Uint32Array.from(counts)];
}

/**
 * Groups of signals that are updated together, the blocks of masknmf's HALS updates.
 *
 * Same as masknmf's _compute_hals_schedule on a: networkx.coloring.greedy_color(graph, strategy="largest_first") on the
 * overlap graph of the entries of a, explicit zeros included, nodes are sorted by degree, ties in node order, where a
 * self loop adds 2 to the degree of every signal with entries. Each node gets the smallest color not used by its
 * neighbors. The signals of each color, sorted, are split into groups of at most frameBatchSize signals (null does not
 * split the colors). Groups are in color order. No two signals of a group overlap in a.
 *
 * hasSupport [n_signals] whether each signal has any entries in a, neighborPtr and neighbors the overlap graph of a,
 * see computeOverlapGraph. Returns [groupPtr [n_groups + 1], groupSignals [n_signals]]: the signals of group g are
 * groupSignals[groupPtr[g]:groupPtr[g + 1]]
 */
export function computeHalsSchedule(hasSupport, neighborPtr, neighbors, frameBatchSize = null) {
    const nSignals = hasSupport.length;
    if (nSignals === 0) {
        return [new Uint32Array(1), new Uint32Array(0)];
    }

    // stable sort, descending degree
    const order = argsort(
        Float64Array.from({ length: nSignals }, (_, i) => -(neighborPtr[i + 1] - neighborPtr[i] + 2 * hasSupport[i]))
    );

    const colors = new Int32Array(nSignals).fill(-1);
    // the last node with a neighbor of each color
    const usedBy = new Int32Array(nSignals + 1).fill(-1);
    for (const u of order) {
        for (let e = neighborPtr[u]; e < neighborPtr[u + 1]; e++) {
            const color = colors[neighbors[e]];
            if (color >= 0) {
                usedBy[color] = u;
            }
        }
        let color = 0;
        while (usedBy[color] === u) {
            color++;
        }
        colors[u] = color;
    }

    // signals of each color in index order, each color split into groups of at most frameBatchSize signals
    const groupSignals = argsort(colors);
    const colorPtr = getPointers(bincount(colors));
    const groupPtr = [];
    for (let color = 0; color + 1 < colorPtr.length; color++) {
        const [start, end] = [colorPtr[color], colorPtr[color + 1]];
        for (let first = start; first < end; first += frameBatchSize || end - start) {
            groupPtr.push(first);
        }
    }
    groupPtr.push(nSignals);
    return [Uint32Array.from(groupPtr), groupSignals];
}

/**
 * Signals whose supports share a pixel, from the (pixel, signal) coordinates of the entries. Returns [neighborPtr
 * [n_signals + 1], neighbors]: the neighbors of signal i are neighbors[neighborPtr[i]:neighborPtr[i + 1]], every edge
 * in both directions, sorted by (i, j), without self edges
 */
export function computeOverlapGraph(pixels, signals, nSignals, nPixels) {
    const byPixel = countingArgsort(pixels, nPixels);
    const bySignal = countingArgsort(signals, nSignals);
    const pixelSignals = new Uint32Array(pixels.length);
    const signalPixels = new Uint32Array(pixels.length);
    for (let k = 0; k < pixels.length; k++) {
        pixelSignals[k] = signals[byPixel[k]];
        signalPixels[k] = pixels[bySignal[k]];
    }
    const signalPtr = getPointers(bincount(signals, nSignals));
    return getOverlapGraph(signalPtr, signalPixels, getPointers(bincount(pixels, nPixels)), pixelSignals, nSignals);
}

/**
 * the overlap graph of computeOverlapGraph from the entries by signal (the pixels of signal i are
 * signalPixels[signalPtr[i]:signalPtr[i + 1]]) and by pixel (the signals at pixel p are
 * pixelSignals[pixelPtr[p]:pixelPtr[p + 1]])
 */
function getOverlapGraph(signalPtr, signalPixels, pixelPtr, pixelSignals, nSignals) {
    // the signals at the pixels of each signal, each once: foundBy holds the last signal that found each signal
    const foundBy = new Int32Array(nSignals).fill(-1);
    const neighborPtr = new Uint32Array(nSignals + 1);
    const lists = [];
    for (let i = 0; i < nSignals; i++) {
        const found = [];
        for (let k = signalPtr[i]; k < signalPtr[i + 1]; k++) {
            const pixel = signalPixels[k];
            for (let q = pixelPtr[pixel]; q < pixelPtr[pixel + 1]; q++) {
                const j = pixelSignals[q];
                if (j !== i && foundBy[j] !== i) {
                    foundBy[j] = i;
                    found.push(j);
                }
            }
        }
        lists.push(Uint32Array.from(found).sort());
        neighborPtr[i + 1] = neighborPtr[i] + found.length;
    }
    const neighbors = new Uint32Array(neighborPtr[nSignals]);
    lists.forEach((list, i) => neighbors.set(list, neighborPtr[i]));
    return [neighborPtr, neighbors];
}

/**
 * Index structures of the spatial footprints a, from the (pixel, signal) coordinates of its entries. Recomputed
 * whenever the support of a changes.
 *
 * Returns an object with:
 *
 * - order: permutation of the given entries into signal-major order
 * - aPtr, aPixels: signal-major entries, sorted by (signal, pixel)
 * - pixelPtr, pixelEntries, pixelSignals: pixel-major view, pixelEntries indexes the signal-major entries
 * - neighborPtr, neighbors, neighborReverse: overlap graph, signals whose supports share a pixel, sorted by (i, j),
 *   without self edges. neighborReverse[e] is the index of edge (j, i)
 * - upperPtr, upperEdges: edges (i, j) with j > i grouped by i
 * - pairPtr, pairBlocks, pairSignals, pairValueOffsets: (signal, block) pairs where the block overlaps the support of
 *   the signal, sorted by (signal, block), with the start of each pair's values in the per-pair buffers (one value per
 *   column of U in the block)
 * - nPairValues
 * - groupPtr, groupSignals: see computeHalsSchedule
 * - maxSignalPairs, maxNeighbors
 */
export function computeSignalStructures(pixels, signals, nSignals, compression, frameBatchSize = null) {
    const [height, width] = compression.fovShape;
    const cellSize = compression.cellSize;
    const nCellsX = compression.nCells[1];
    const [cellColPtr, cellCols] = compression.getCellStructure();
    const [blockColPtr, colBlock, blockRects] = compression.getBlockStructure();
    const nBlocks = blockColPtr.length - 1;
    const nPixels = height * width;
    const nEntries = pixels.length;

    // the entries sorted by (signal, pixel): by pixel, then stably by signal
    const byPixel = countingArgsort(pixels, nPixels);
    const pixelOrderSignals = new Uint32Array(nEntries);
    for (let k = 0; k < nEntries; k++) {
        pixelOrderSignals[k] = signals[byPixel[k]];
    }
    const bySignal = countingArgsort(pixelOrderSignals, nSignals);
    const order = new Uint32Array(nEntries);
    const aPixels = new Uint32Array(nEntries);
    const aSignals = new Uint32Array(nEntries);
    for (let k = 0; k < nEntries; k++) {
        const e = byPixel[bySignal[k]];
        order[k] = e;
        aPixels[k] = pixels[e];
        aSignals[k] = signals[e];
    }
    const aPtr = getPointers(bincount(aSignals, nSignals));

    // pixel-major view of the signal-major entries, the entries of a pixel in signal order
    const pixelEntries = countingArgsort(aPixels, nPixels);
    const pixelSignals = new Uint32Array(nEntries);
    for (let k = 0; k < nEntries; k++) {
        pixelSignals[k] = aSignals[pixelEntries[k]];
    }
    const pixelPtr = getPointers(bincount(aPixels, nPixels));

    // overlap graph of a, the reverse of each edge (i, j) by a binary search for i in the neighbors of j
    const [neighborPtr, neighbors] = getOverlapGraph(aPtr, aPixels, pixelPtr, pixelSignals, nSignals);
    const neighborReverse = new Uint32Array(neighbors.length);
    const upper = [];
    const upperCounts = new Uint32Array(nSignals);
    for (let i = 0; i < nSignals; i++) {
        for (let e = neighborPtr[i]; e < neighborPtr[i + 1]; e++) {
            const j = neighbors[e];
            let [low, high] = [neighborPtr[j], neighborPtr[j + 1]];
            while (low < high) {
                const middle = (low + high) >>> 1;
                if (neighbors[middle] < i) {
                    low = middle + 1;
                } else {
                    high = middle;
                }
            }
            neighborReverse[e] = low;
            if (j > i) {
                upper.push(e);
                upperCounts[i]++;
            }
        }
    }
    const upperEdges = Uint32Array.from(upper);
    const upperPtr = getPointers(upperCounts);

    // (signal, block) pairs: the blocks that contain a pixel of the signal, among the blocks of the columns of the cell
    // of the pixel, each once per signal (blockSeenBy holds the last signal that found each block), sorted. One block
    // per run of a cell's columns: the columns of a block are consecutive in a cell's columns, see CompressionBuffers.
    // A cell at the edge of the field of view has the columns of the blocks that touch it, which need not contain the
    // pixel
    const blockSeenBy = new Int32Array(nBlocks).fill(-1);
    const pairCounts = new Uint32Array(nSignals);
    const signalBlocks = [];
    for (let s = 0; s < nSignals; s++) {
        const blocks = [];
        for (let k = aPtr[s]; k < aPtr[s + 1]; k++) {
            const row = Math.floor(aPixels[k] / width);
            const col = aPixels[k] % width;
            const cell = Math.floor(row / cellSize) * nCellsX + Math.floor(col / cellSize);
            for (let c = cellColPtr[cell]; c < cellColPtr[cell + 1]; ) {
                const block = colBlock[cellCols[c]];
                const [blockRow, blockCol, blockRowEnd, blockColEnd] = blockRects.subarray(4 * block, 4 * block + 4);
                const contains = row >= blockRow && row < blockRowEnd && col >= blockCol && col < blockColEnd;
                if (contains && blockSeenBy[block] !== s) {
                    blockSeenBy[block] = s;
                    blocks.push(block);
                }
                c += blockColPtr[block + 1] - blockColPtr[block];
            }
        }
        signalBlocks.push(Uint32Array.from(blocks).sort());
        pairCounts[s] = blocks.length;
    }
    const pairPtr = getPointers(pairCounts);
    const pairBlocks = new Uint32Array(pairPtr[nSignals]);
    signalBlocks.forEach((blocks, s) => pairBlocks.set(blocks, pairPtr[s]));
    const pairSignals = getEntryGroups(pairPtr);
    const blockCounts = new Uint32Array(pairBlocks.length);
    for (let p = 0; p < pairBlocks.length; p++) {
        blockCounts[p] = blockColPtr[pairBlocks[p] + 1] - blockColPtr[pairBlocks[p]];
    }
    const pairValueOffsets = getPointers(blockCounts);

    // groups of signals that are updated together
    const hasSupport = new Uint8Array(nSignals);
    for (let s = 0; s < nSignals; s++) {
        hasSupport[s] = aPtr[s + 1] > aPtr[s];
    }
    const [groupPtr, groupSignals] = computeHalsSchedule(hasSupport, neighborPtr, neighbors, frameBatchSize);

    return {
        order,
        aPtr,
        aPixels,
        pixelPtr,
        pixelEntries,
        pixelSignals,
        neighborPtr,
        neighbors,
        neighborReverse,
        upperPtr,
        upperEdges,
        pairPtr,
        pairBlocks,
        pairSignals,
        pairValueOffsets: pairValueOffsets.subarray(0, pairBlocks.length),
        nPairValues: pairValueOffsets[pairBlocks.length],
        groupPtr,
        groupSignals,
        maxSignalPairs: Math.max(getLargestGroup(pairPtr), 1),
        maxNeighbors: Math.max(getLargestGroup(neighborPtr), 1),
    };
}

/**
 * Superblock of each block of U and the number of superblocks, see computeSuperblockStructures. From the position of
 * the block in the grid of blocks: the index of its first row and of its first column among those of all blocks. The
 * Python version takes the grid at a stride of one cell, the same grid when the blocks start every cell, as on a field
 * of view whose cells have 16 x 16 pixels in both versions. With cells of 16 x 16 pixels, the last block can start in
 * the cell of the block before it.
 */
export function computeBlockSuperblocks(compression, superblockSize) {
    const [, , blockRects] = compression.getBlockStructure();
    const nBlocks = blockRects.length / 4;
    const getSuperblockIndices = (offset) => {
        const starts = Array.from({ length: nBlocks }, (_, b) => blockRects[4 * b + offset]);
        const sorted = [...new Set(starts)].sort((a, b) => a - b);
        const index = new Map(sorted.map((start, i) => [start, i]));
        return Float64Array.from(starts, (start) => Math.floor(index.get(start) / superblockSize));
    };
    const superblockRows = getSuperblockIndices(0);
    const superblockCols = getSuperblockIndices(1);
    const nCols = Math.max(...superblockCols) + 1;
    const blockSuperblock = Uint32Array.from(superblockRows, (row, b) => row * nCols + superblockCols[b]);
    return [blockSuperblock, Math.max(...blockSuperblock) + 1];
}

/**
 * Index structures of the temporal partial products, from the (signal, block) pairs of computeSignalStructures.
 *
 * A superblock is a square of superblockSize x superblockSize blocks of U, and the superblocks partition the grid of
 * blocks. temporal_hals_partials writes one partial row per (signal, superblock) pair where the signal overlaps a block
 * of the superblock. Its work items are up to 32 of the signals of a superblock, and the columns of a work item are
 * those of the blocks that its signals overlap, block after block in block order, so that a work item reads only the
 * rows of V that it uses. The weights of a work item are one slab [column of the item, 16 signals] per 16 of its
 * signals, zero where a signal does not overlap the column's block.
 *
 * Returns an object with:
 *
 * - items: [n_items, 6] (first partial row, number of partial rows, start of the weights in vec4s, start and end of
 *   the item's blocks in itemBlocks, number of columns) of each work item, the partial rows of a work item are
 *   consecutive
 * - itemBlocks: the blocks of each work item
 * - wOffsets: [n_pairs] start of the weights of each (signal, block) pair in the weights of the work items, the
 *   weight of column r of the block is at wOffsets + 16 * r
 * - nW: number of weights of all work items
 * - signalPartialPtr, signalPartials: partial rows of each signal
 * - nPartialRows
 */
export function computeSuperblockStructures(structures, compression, superblockSize) {
    const [blockColPtr] = compression.getBlockStructure();
    const nBlocks = blockColPtr.length - 1;
    const nSignals = structures.pairPtr.length - 1;
    const { pairSignals, pairBlocks } = structures;
    const [blockSuperblock, nSuperblocks] = computeBlockSuperblocks(compression, superblockSize);

    // partial rows: (signal, superblock) pairs sorted by (superblock, signal)
    const pairPartialKeys = Float64Array.from(
        pairBlocks,
        (block, p) => blockSuperblock[block] * nSignals + pairSignals[p]
    );
    const partialKeys = sortedUnique(pairPartialKeys);
    const pairPartialRows = searchsorted(partialKeys, pairPartialKeys);
    const partialSuperblocks = Uint32Array.from(partialKeys, (key) => divmod(key, nSignals)[0]);
    const partialSignals = Uint32Array.from(partialKeys, (key) => key % nSignals);

    // work items of each superblock: its partial rows in groups of 32
    const superblockRowPtr = getPointers(bincount(partialSuperblocks, nSuperblocks));
    const [itemFirstRows, itemNRows] = splitGroups(superblockRowPtr, 32);
    const nItems = itemFirstRows.length;
    const rowItems = getEntryGroups(getPointers(itemNRows));
    const pairItems = Uint32Array.from(pairPartialRows, (row) => rowItems[row]);

    // blocks of each work item, in block order, and where their columns start in the columns of the item
    const pairItemBlockKeys = Float64Array.from(pairItems, (item, p) => item * nBlocks + pairBlocks[p]);
    const itemBlockKeys = sortedUnique(pairItemBlockKeys);
    const itemBlockItems = Uint32Array.from(itemBlockKeys, (key) => divmod(key, nBlocks)[0]);
    const itemBlocks = Uint32Array.from(itemBlockKeys, (key) => key % nBlocks);
    const itemBlockPtr = getPointers(bincount(itemBlockItems, nItems));
    const itemNCols = new Uint32Array(nItems);
    const colStarts = new Uint32Array(itemBlocks.length);
    itemBlocks.forEach((block, ib) => {
        const item = itemBlockItems[ib];
        colStarts[ib] = itemNCols[item];
        itemNCols[item] += blockColPtr[block + 1] - blockColPtr[block];
    });

    // weights of each (signal, block) pair: slab and slot of its partial row in its work item, columns of its block
    const itemNW = Uint32Array.from(itemNRows, (n, item) => 16 * Math.ceil(n / 16) * itemNCols[item]);
    const itemWStarts = getPointers(itemNW);
    const pairItemBlocks = searchsorted(itemBlockKeys, pairItemBlockKeys);
    const wOffsets = Uint32Array.from(pairItems, (item, p) => {
        const rowInItem = pairPartialRows[p] - itemFirstRows[item];
        return (
            itemWStarts[item] +
            16 * Math.floor(rowInItem / 16) * itemNCols[item] +
            16 * colStarts[pairItemBlocks[p]] +
            (rowInItem % 16)
        );
    });

    const items = new Uint32Array(6 * nItems);
    for (let item = 0; item < nItems; item++) {
        items.set(
            [
                itemFirstRows[item],
                itemNRows[item],
                itemWStarts[item] / 4,
                itemBlockPtr[item],
                itemBlockPtr[item + 1],
                itemNCols[item],
            ],
            6 * item
        );
    }
    return {
        items,
        itemBlocks,
        wOffsets,
        nW: itemWStarts[nItems],
        signalPartialPtr: getPointers(bincount(partialSignals, nSignals)),
        signalPartials: argsort(partialSignals),
        nPartialRows: partialKeys.length,
    };
}

/**
 * Work items of spatial_hals_diff, from the (signal, block) pairs of computeSignalStructures.
 *
 * A work item is a superblock of 2 x 2 blocks, see computeSuperblockStructures, and up to 32 of the signals that
 * overlap its blocks. The rows of V of a work item are the columns of U of the blocks that overlap one of its signals,
 * block after block in block order.
 *
 * Returns an object with:
 *
 * - items: [n_items, 12] (first column of U of each of up to 4 blocks, first row of each block in the rows of the
 *   work item, number of rows, number of signals, 2 zeros) of each work item, unused blocks start at the number of
 *   rows
 * - itemSignals: [n_items, 32] signals of each work item, 0 in unused slots
 * - itemPairOffsets: [n_items, 32, 4] start of the values in diff of the (signal, block) pair of each signal and block
 *   of each work item, 0xFFFFFFFF where the signal does not overlap the block
 * - maxSuperblockSignals: max number of signals that overlap the blocks of a superblock, a superblock with more than
 *   32 has several work items
 */
export function computeDiffStructures(structures, compression) {
    const [blockColPtr] = compression.getBlockStructure();
    const nBlocks = blockColPtr.length - 1;
    const nSignals = structures.pairPtr.length - 1;
    const { pairSignals, pairBlocks } = structures;
    const [blockSuperblock, nSuperblocks] = computeBlockSuperblocks(compression, 2);

    // signals of each superblock: (superblock, signal) keys sorted by (superblock, signal), in work items of up to 32
    const pairKeyValues = Float64Array.from(
        pairBlocks,
        (block, p) => blockSuperblock[block] * nSignals + pairSignals[p]
    );
    const keys = sortedUnique(pairKeyValues);
    const pairKeys = searchsorted(keys, pairKeyValues);
    const keySuperblocks = Uint32Array.from(keys, (key) => divmod(key, nSignals)[0]);
    const superblockKeyPtr = getPointers(bincount(keySuperblocks, nSuperblocks));
    const [itemFirstKeys, itemNSignals] = splitGroups(superblockKeyPtr, 32);
    const nItems = itemFirstKeys.length;
    const keyItems = getEntryGroups(getPointers(itemNSignals));
    const keySlots = Uint32Array.from(keyItems, (item, k) => k - itemFirstKeys[item]);

    // blocks of each work item: the blocks that overlap one of its signals, in block order
    const pairItems = Uint32Array.from(pairKeys, (key) => keyItems[key]);
    const pairItemBlockValues = Float64Array.from(pairItems, (item, p) => item * nBlocks + pairBlocks[p]);
    const itemBlockKeys = sortedUnique(pairItemBlockValues);
    const pairItemBlocks = searchsorted(itemBlockKeys, pairItemBlockValues);
    const ibItems = Uint32Array.from(itemBlockKeys, (key) => divmod(key, nBlocks)[0]);
    const ibBlocks = Uint32Array.from(itemBlockKeys, (key) => key % nBlocks);
    const itemBlockPtr = getPointers(bincount(ibItems, nItems));
    if (getLargestGroup(itemBlockPtr) > 4) {
        throw new Error(
            "spatial_hals_diff supports work items of up to 4 blocks, the blocks of U must start at different cells"
        );
    }
    const ibSlots = Uint32Array.from(ibItems, (item, ib) => ib - itemBlockPtr[item]);

    // first row of each block in the rows of its work item
    const itemNRows = new Uint32Array(nItems);
    const ibRowStarts = Uint32Array.from(ibBlocks, (block, ib) => {
        const start = itemNRows[ibItems[ib]];
        itemNRows[ibItems[ib]] += blockColPtr[block + 1] - blockColPtr[block];
        return start;
    });

    const items = new Uint32Array(12 * nItems);
    ibItems.forEach((item, ib) => {
        items[12 * item + ibSlots[ib]] = blockColPtr[ibBlocks[ib]];
    });
    for (let item = 0; item < nItems; item++) {
        items.fill(itemNRows[item], 12 * item + 4, 12 * item + 8);
    }
    ibItems.forEach((item, ib) => {
        items[12 * item + 4 + ibSlots[ib]] = ibRowStarts[ib];
    });
    for (let item = 0; item < nItems; item++) {
        items[12 * item + 8] = itemNRows[item];
        items[12 * item + 9] = itemNSignals[item];
    }

    const itemSignals = new Uint32Array(32 * nItems);
    keys.forEach((key, k) => {
        itemSignals[32 * keyItems[k] + keySlots[k]] = key % nSignals;
    });

    const itemPairOffsets = new Uint32Array(128 * nItems).fill(0xffffffff);
    pairItems.forEach((item, p) => {
        itemPairOffsets[4 * (32 * item + keySlots[pairKeys[p]]) + ibSlots[pairItemBlocks[p]]] =
            structures.pairValueOffsets[p];
    });

    return {
        items,
        itemSignals,
        itemPairOffsets,
        maxSuperblockSignals: getLargestGroup(superblockKeyPtr),
    };
}

/**
 * Work items of spatial_hals, from the groups and the entries of computeSignalStructures: up to 64 entries of one
 * signal, so that the entries of a large signal are spread over many workgroups.
 *
 * Returns [items [n_items, 2] (signal, first entry) of each work item, the items of a group in the order of its
 * signals; groupItems [n_groups, 2] (first work item, number of work items) of each group]
 */
export function computeSpatialItems(structures) {
    const { aPtr, groupSignals, groupPtr } = structures;
    const items = [];
    // the first work item of the signals of groupSignals from each position on
    const itemPtr = new Uint32Array(groupSignals.length + 1);
    groupSignals.forEach((signal, position) => {
        for (let first = aPtr[signal]; first < aPtr[signal + 1]; first += 64) {
            items.push(signal, first);
        }
        itemPtr[position + 1] = items.length / 2;
    });
    const groupItems = new Uint32Array(2 * (groupPtr.length - 1));
    for (let g = 0; g + 1 < groupPtr.length; g++) {
        groupItems[2 * g] = itemPtr[groupPtr[g]];
        groupItems[2 * g + 1] = itemPtr[groupPtr[g + 1]] - itemPtr[groupPtr[g]];
    }
    return [Uint32Array.from(items), groupItems];
}

/**
 * Spatial footprints a, temporal traces c, static baseline b and the factorized ring term on the GPU, with the index
 * structures of a. Created by fromBuffers.
 */
export class SignalBuffers {
    /**
     * Signals from the (pixel, signal) coordinates of the entries of a, sorted by (signal, pixel), and its values, c
     * and b on the GPU as buffers holds them: aValues in the order of the entries, temporalDemixed [n_signals,
     * n_frames_padded] and b [n_pixels]. Without a ring term, see setRingTermBuffers. frameBatchSize: masknmf's
     * frame_batch_size, the max number of signals of a group, null does not split the groups
     */
    static fromBuffers(
        compression,
        pixels,
        signals,
        nSignals,
        aValues,
        temporalDemixed,
        b,
        { frameBatchSize = null } = {}
    ) {
        const signalBuffers = Object.create(SignalBuffers.prototype);
        signalBuffers._setStructures(compression, pixels, signals, nSignals, frameBatchSize);
        if (signalBuffers._structures.order.some((entry, e) => entry !== e)) {
            throw new Error("the entries must be sorted by (signal, pixel), the order of aValues");
        }
        Object.assign(signalBuffers._buffers, { aValues, temporalDemixed, b });
        signalBuffers.setFactorizedRingTerm(null);
        return signalBuffers;
    }

    /** the index structures of a (see computeSignalStructures) on the host and in buffers */
    _setStructures(compression, pixels, signals, nSignals, frameBatchSize) {
        this._compression = compression;
        this._nSignals = nSignals;
        this._structures = computeSignalStructures(pixels, signals, nSignals, compression, frameBatchSize);
        this._buffers = Object.fromEntries(
            [
                "aPtr",
                "aPixels",
                "pixelPtr",
                "pixelEntries",
                "pixelSignals",
                "neighborPtr",
                "neighbors",
                "neighborReverse",
                "upperPtr",
                "upperEdges",
                "pairPtr",
                "pairBlocks",
                "pairSignals",
                "pairValueOffsets",
                "groupSignals",
            ].map((name) => [name, createBuffer(this._structures[name])])
        );
    }

    /**
     * [q0 [rank, ring_rank], q1 [ring_rank, n_frames]], row-major Float32Arrays, or null. Stored with the ring rank
     * padded to a multiple of 4, as q0, q1 and q1^T, in new buffers: a HALS that uses these signals needs
     * HALS.setSignals afterwards.
     */
    setFactorizedRingTerm(factorizedRingTerm) {
        const compression = this._compression;
        if (factorizedRingTerm === null) {
            this._ringRank = 0;
            for (const name of ["ringLeft", "ringRight", "ringRightT"]) {
                this._buffers[name] = createEmptyBuffer(0);
            }
            return;
        }

        const [q0, q1] = factorizedRingTerm;
        const { rank, nFrames, nFramesPadded } = compression;
        const ringRank = q0.length / rank;
        this._ringRank = ringRank;
        const rrp = this.ringRankPadded;

        const q0Padded = new Float32Array(rank * rrp);
        for (let k = 0; k < rank; k++) {
            q0Padded.set(q0.subarray(k * ringRank, (k + 1) * ringRank), k * rrp);
        }
        const q1Padded = new Float32Array(rrp * nFramesPadded);
        const q1PaddedT = new Float32Array(nFramesPadded * rrp);
        for (let r = 0; r < ringRank; r++) {
            for (let t = 0; t < nFrames; t++) {
                q1Padded[r * nFramesPadded + t] = q1[r * nFrames + t];
                q1PaddedT[t * rrp + r] = q1[r * nFrames + t];
            }
        }
        this._buffers.ringLeft = createBuffer(q0Padded);
        this._buffers.ringRight = createBuffer(q1Padded);
        this._buffers.ringRightT = createBuffer(q1PaddedT);
    }

    /**
     * The factorized ring term of rank ringRank in GPU buffers: q0 [rank, ring_rank_padded], q1 [ring_rank_padded,
     * n_frames_padded] and q1^T, as setFactorizedRingTerm stores them. A HALS that uses these signals needs
     * HALS.setSignals afterwards if the buffers or ringRankPadded changed.
     */
    setRingTermBuffers(ringLeft, ringRight, ringRightT, ringRank) {
        Object.assign(this._buffers, { ringLeft, ringRight, ringRightT });
        this._ringRank = ringRank;
    }

    /**
     * The signals indices (sorted), as masknmf's index_select of a and c: their entries of a and their traces in new
     * buffers, with the same b and ring term buffers
     */
    indexSelect(indices, { frameBatchSize = null } = {}) {
        const device = getDevice();
        const s = this._structures;
        const counts = Uint32Array.from(indices, (i) => s.aPtr[i + 1] - s.aPtr[i]);
        const entries = concatenatedRanges(Uint32Array.from(indices, (i) => s.aPtr[i]), counts);
        const pixels = Uint32Array.from(entries, (e) => s.aPixels[e]);
        const entrySignals = getEntryGroups(getPointers(counts));

        const aValues = createEmptyBuffer(4 * pixels.length);
        const temporalDemixed = createEmptyBuffer(4 * indices.length * this._compression.nFramesPadded);
        const encoder = device.createCommandEncoder();
        this.encodeCopy(encoder, indices, aValues, temporalDemixed);
        device.queue.submit([encoder.finish()]);

        const b = this._buffers;
        const signalBuffers = SignalBuffers.fromBuffers(
            this._compression,
            pixels,
            entrySignals,
            indices.length,
            aValues,
            temporalDemixed,
            b.b,
            { frameBatchSize }
        );
        signalBuffers.setRingTermBuffers(b.ringLeft, b.ringRight, b.ringRightT, this._ringRank);
        return signalBuffers;
    }

    /**
     * copy the entries of a and the traces of the signals indices (sorted) to aValues from firstEntry and
     * temporalDemixed from firstRow, in runs of consecutive signals
     */
    encodeCopy(encoder, indices, aValues, temporalDemixed, firstEntry = 0, firstRow = 0) {
        const aPtr = this._structures.aPtr;
        const rowSize = 4 * this._compression.nFramesPadded;
        let entry = firstEntry;
        let row = firstRow;
        for (let start = 0; start < indices.length; ) {
            let end = start + 1;
            while (end < indices.length && indices[end] === indices[end - 1] + 1) {
                end++;
            }
            const [first, last] = [indices[start], indices[end - 1] + 1];
            const nEntries = aPtr[last] - aPtr[first];
            if (nEntries > 0) {
                encoder.copyBufferToBuffer(this._buffers.aValues, 4 * aPtr[first], aValues, 4 * entry, 4 * nEntries);
            }
            encoder.copyBufferToBuffer(
                this._buffers.temporalDemixed,
                rowSize * first,
                temporalDemixed,
                rowSize * row,
                rowSize * (end - start)
            );
            entry += nEntries;
            row += end - start;
            start = end;
        }
    }

    get nSignals() {
        return this._nSignals;
    }

    /** rank of the factorized ring term, 0 if there is no ring term */
    get ringRank() {
        return this._ringRank;
    }

    /** rank of the factorized ring term padded to a multiple of 4, 0 if there is no ring term */
    get ringRankPadded() {
        return roundUp(this._ringRank, 4);
    }

    /** host index structures, see computeSignalStructures */
    get structures() {
        return this._structures;
    }

    get buffers() {
        return this._buffers;
    }

    /**
     * the spatial footprints as their entries, sorted by (signal, pixel), copied back from the GPU: { pixels, signals,
     * values }
     */
    async getA() {
        const s = this._structures;
        return {
            pixels: s.aPixels,
            signals: getEntryGroups(s.aPtr),
            values: await readBuffer(this._buffers.aValues, Float32Array, s.aPixels.length),
        };
    }

    /** temporal traces [n_frames, n_signals], copied back from the GPU */
    async getC() {
        const { nFrames, nFramesPadded } = this._compression;
        const n = this._nSignals;
        const padded = await readBuffer(this._buffers.temporalDemixed, Float32Array, n * nFramesPadded);
        const c = new Float32Array(nFrames * n);
        for (let s = 0; s < n; s++) {
            for (let t = 0; t < nFrames; t++) {
                c[t * n + s] = padded[s * nFramesPadded + t];
            }
        }
        return c;
    }

    /** temporal trace of one signal [n_frames], copied back from the GPU */
    getTrace(signal) {
        const { nFrames, nFramesPadded } = this._compression;
        return readBuffer(this._buffers.temporalDemixed, Float32Array, nFrames, { offset: 4 * signal * nFramesPadded });
    }

    /** static baseline [n_pixels], copied back from the GPU */
    getB() {
        const [height, width] = this._compression.fovShape;
        return readBuffer(this._buffers.b, Float32Array, height * width);
    }

    /**
     * the factorized ring term [q0 [rank, ring_rank], q1 [ring_rank, n_frames]], row-major, copied back from the GPU,
     * or null if there is no ring term
     */
    async getFactorizedRingTerm() {
        if (this._ringRank === 0) {
            return null;
        }
        const { rank, nFrames, nFramesPadded } = this._compression;
        const ringRank = this._ringRank;
        const rrp = this.ringRankPadded;
        const q0Padded = await readBuffer(this._buffers.ringLeft, Float32Array, rank * rrp);
        const q1Padded = await readBuffer(this._buffers.ringRight, Float32Array, rrp * nFramesPadded);
        const q0 = new Float32Array(rank * ringRank);
        for (let k = 0; k < rank; k++) {
            q0.set(q0Padded.subarray(k * rrp, k * rrp + ringRank), k * ringRank);
        }
        const q1 = new Float32Array(ringRank * nFrames);
        for (let r = 0; r < ringRank; r++) {
            q1.set(q1Padded.subarray(r * nFramesPadded, r * nFramesPadded + nFrames), r * nFrames);
        }
        return [q0, q1];
    }
}

/** Spatial and temporal HALS updates of masknmf's localNMF on the GPU */
export class HALS {
    static defaultTuning = {
        // tuned for the Radeon 780M with tune_hals.py; pairs of frames per workgroup of temporal_hals_partials
        partialsWgSize: 256,
        // side of the superblocks in blocks of U
        partialsSuperblockSize: 4,
        // frames per chunk staged through workgroup memory, in vec4s, a power of two
        diffChunk4: 8,
        temporalHalsWgSize: 64,
    };

    /** compression: CompressionBuffers, signals: SignalBuffers, tuning: pipeline constants, see HALS.defaultTuning */
    constructor(compression, signals, tuning = null) {
        this._compression = compression;
        this._tuning = { ...HALS.defaultTuning, ...(tuning ?? {}) };

        if (compression.maxBlockCols > 32) {
            throw new Error(
                `spatial_hals_diff supports blocks of up to 32 columns of U, got: ${compression.maxBlockCols}`
            );
        }
        // spatial_hals_diff stages the rows of V of up to 4 blocks and 32 rows of c, each invocation at most 8 vec4s
        const chunk4 = this._tuning.diffChunk4;
        if (Math.ceil((4 * compression.maxBlockCols * chunk4) / 256) + Math.ceil((32 * chunk4) / 256) > 8) {
            throw new Error(
                `spatial_hals_diff stages at most 8 vec4s per invocation, diffChunk4 is too large: ${chunk4}`
            );
        }

        // sizes of the workgroup arrays, see setSignals
        this._workgroupArraySizes = { maxSignalPairs: 1, maxNeighbors: 1 };

        // temporary buffers that are reused by setSignals when they are large enough
        this._temp = { ringTerm: null, partial: null };

        this._temporalGram = loadShader("temporal_gram.wgsl", { reductions: true });
        this._spatialHalsDiff = loadShader("spatial_hals_diff.wgsl");
        this._spatialHalsUDiff = loadShader("spatial_hals_bounds.wgsl", { entryPoint: "spatial_hals_bounds_u_diff" });
        this._spatialHals = loadShader("spatial_hals_bounds.wgsl");
        this._temporalHalsW = loadShader("temporal_hals_w_bounds.wgsl");
        this._temporalHalsRingW = loadShader("temporal_hals_projection.wgsl", {
            entryPoint: "temporal_hals_ring_w",
            reductions: true,
        });
        this._temporalHalsProjection = loadShader("temporal_hals_projection.wgsl", { reductions: true });
        this._temporalHalsPartials = loadShader("temporal_hals_partials.wgsl");
        this._temporalHalsShaders = new Map(
            [true, false].map((cNonneg) => [cNonneg, loadShader("temporal_hals.wgsl")])
        );
        // ring_c = c q1^T, reduction over frames, split-K
        this._ringCGemm = new GEMM("ring_c");
        // ring term of the cumulator = ring_w q1, read by temporal_hals: gemm_nt with q1^T, as the Python version
        // without subgroups of 64
        this._ringTermGemm = new GEMM("ring_term");

        this.setSignals(signals);
    }

    /**
     * Use new signals, e.g. after the support of a changed, or the same signals after their factorized ring term was
     * set. Pipelines are only recreated when a workgroup array has to grow.
     */
    setSignals(signals) {
        this._signals = signals;
        const compression = this._compression;
        const tuning = this._tuning;

        const s = signals.structures;
        const buf = signals.buffers;
        const nSignals = signals.nSignals;
        const rrp = signals.ringRankPadded;
        const nFramesPadded = compression.nFramesPadded;
        const tiles = compression.spatialCompressed;

        // index structures of the temporal partial products
        this._superblockStructures = computeSuperblockStructures(s, compression, tuning.partialsSuperblockSize);
        const sb = this._superblockStructures;
        const sbBuf = Object.fromEntries(
            ["items", "itemBlocks", "wOffsets", "signalPartialPtr", "signalPartials"].map((name) => [
                name,
                createBuffer(sb[name]),
            ])
        );

        // work items of spatial_hals_diff
        this._diffStructures = computeDiffStructures(s, compression);
        const diffBuf = Object.fromEntries(
            ["items", "itemSignals", "itemPairOffsets"].map((name) => [name, createBuffer(this._diffStructures[name])])
        );

        // work items of spatial_hals, and the first work item and number of work items of each group
        const [spatialItems, spatialGroups] = computeSpatialItems(s);
        this._spatialGroups = spatialGroups;
        this._nSpatialItems = spatialItems.length / 2;
        const spatialItemsBuffer = createBuffer(spatialItems);

        Object.assign(this._temp, {
            cSum: createEmptyBuffer(4 * nSignals),
            cSq: createEmptyBuffer(4 * nSignals),
            gram: createEmptyBuffer(4 * s.neighbors.length),
            ata: createEmptyBuffer(4 * s.neighbors.length),
            atb: createEmptyBuffer(4 * nSignals),
            aSq: createEmptyBuffer(4 * nSignals),
            diff: createEmptyBuffer(4 * s.nPairValues),
            uDiff: createEmptyBuffer(4 * s.aPixels.length),
            // weights of the work items of temporal_hals_partials, a new buffer so that the weights where a signal does
            // not overlap a block are zero
            w: createEmptyBuffer(4 * sb.nW),
            ringC: createEmptyBuffer(4 * nSignals * Math.max(rrp, 1)),
            ringW: createEmptyBuffer(4 * nSignals * Math.max(rrp, 1)),
        });

        // the buffers with a row per signal and frame are only reallocated when they have to grow
        this._temp.ringTerm = checkBufferSize(this._temp.ringTerm, 4 * nSignals * nFramesPadded);
        this._temp.partial = checkBufferSize(this._temp.partial, 4 * sb.nPartialRows * nFramesPadded);

        // uniform with a row per dispatch, so that an update is recorded without writing to buffers: (start in
        // groupSignals, number of signals) of each group
        const groups = Array.from(
            { length: s.groupPtr.length - 1 },
            (_, g) => new Uint32Array([s.groupPtr[g], s.groupPtr[g + 1] - s.groupPtr[g]])
        );

        // maxSignalPairs and maxNeighbors set the sizes of workgroup arrays. They are rounded up to a power of two and
        // never decreased, so that the pipelines are only recreated when one of them grows past a power of two
        const sizes = this._workgroupArraySizes;
        for (const name of Object.keys(sizes)) {
            sizes[name] = Math.max(sizes[name], nextPowerOfTwo(s[name]));
        }

        setConstantsAndResources(
            this._temporalGram,
            { n_frames_padded: nFramesPadded },
            {
                0: buf.temporalDemixed,
                1: buf.upperPtr,
                2: buf.upperEdges,
                3: buf.neighbors,
                4: buf.neighborReverse,
                5: this._temp.cSum,
                6: this._temp.cSq,
                7: this._temp.gram,
            }
        );

        setConstantsAndResources(
            this._spatialHalsDiff,
            {
                n_frames_padded: nFramesPadded,
                max_rows: 4 * compression.maxBlockCols,
                chunk4: tuning.diffChunk4,
            },
            {
                0: compression.temporalCompressed,
                1: buf.temporalDemixed,
                2: diffBuf.items,
                3: diffBuf.itemSignals,
                4: diffBuf.itemPairOffsets,
                5: buf.ringLeft,
                6: this._temp.ringC,
                7: this._temp.cSq,
                8: this._temp.diff,
            }
        );
        this._spatialHalsDiff.setUniform(9, new Uint32Array([rrp]));

        const spatialHalsConstants = {
            cell_size: compression.cellSize,
            fov_width: compression.fovShape[1],
            max_signal_pairs: sizes.maxSignalPairs,
            max_neighbors: sizes.maxNeighbors,
        };
        setConstantsAndResources(this._spatialHalsUDiff, spatialHalsConstants, {
            1: spatialItemsBuffer,
            2: buf.aPtr,
            3: buf.aPixels,
            8: tiles.cellColPtr,
            9: tiles.cellCols,
            10: tiles.tiles,
            11: compression.colBlock,
            12: compression.blockColPtr,
            13: buf.pairPtr,
            14: buf.pairBlocks,
            15: buf.pairValueOffsets,
            16: this._temp.diff,
            23: this._temp.uDiff,
        });
        // all work items in one dispatch
        this._spatialHalsUDiff.setUniform(0, new Uint32Array([0, this._nSpatialItems]));

        setConstantsAndResources(this._spatialHals, spatialHalsConstants, {
            1: spatialItemsBuffer,
            2: buf.aPtr,
            3: buf.aPixels,
            4: buf.aValues,
            5: buf.pixelPtr,
            6: buf.pixelEntries,
            7: buf.pixelSignals,
            17: buf.neighborPtr,
            18: buf.neighbors,
            19: this._temp.gram,
            20: this._temp.cSum,
            21: this._temp.cSq,
            22: buf.b,
            23: this._temp.uDiff,
        });
        this._spatialHals.setUniform(
            0,
            Array.from({ length: spatialGroups.length / 2 }, (_, g) => spatialGroups.subarray(2 * g, 2 * g + 2))
        );

        setConstantsAndResources(
            this._temporalHalsW,
            {
                cell_size: compression.cellSize,
                fov_width: compression.fovShape[1],
                max_block_cells: compression.maxBlockCells,
            },
            {
                0: buf.aPtr,
                1: buf.aPixels,
                2: buf.aValues,
                3: tiles.cellColPtr,
                4: tiles.cellCols,
                5: tiles.tiles,
                6: compression.blockColPtr,
                7: compression.blockRects,
                8: buf.pairSignals,
                9: buf.pairBlocks,
                10: sbBuf.wOffsets,
                11: this._temp.w,
            }
        );
        this._temporalHalsW.setUniform(12, new Uint32Array([s.pairBlocks.length]));

        setConstantsAndResources(
            this._temporalHalsRingW,
            {},
            {
                6: compression.blockColPtr,
                7: buf.pairPtr,
                8: buf.pairBlocks,
                9: sbBuf.wOffsets,
                10: this._temp.w,
                11: buf.ringLeft,
                12: this._temp.ringW,
                14: this._temp.atb,
            }
        );
        this._temporalHalsRingW.setUniform(19, new Uint32Array([rrp]));

        setConstantsAndResources(
            this._temporalHalsProjection,
            {},
            {
                0: buf.aPtr,
                1: buf.aPixels,
                2: buf.aValues,
                3: buf.pixelPtr,
                4: buf.pixelEntries,
                5: buf.pixelSignals,
                13: buf.b,
                14: this._temp.atb,
                15: this._temp.aSq,
                16: buf.neighborPtr,
                17: buf.neighbors,
                18: this._temp.ata,
            }
        );

        setConstantsAndResources(
            this._temporalHalsPartials,
            { n_frames_padded: nFramesPadded, wg_size: tuning.partialsWgSize },
            {
                0: sbBuf.items,
                1: compression.temporalCompressed,
                2: compression.blockColPtr,
                3: sbBuf.itemBlocks,
                4: this._temp.w,
                5: this._temp.partial,
            }
        );

        for (const [cNonneg, shader] of this._temporalHalsShaders) {
            setConstantsAndResources(
                shader,
                {
                    n_frames: compression.nFrames,
                    n_frames_padded: nFramesPadded,
                    c_nonneg: cNonneg,
                    wg_size: tuning.temporalHalsWgSize,
                },
                {
                    1: buf.groupSignals,
                    2: buf.temporalDemixed,
                    3: this._temp.ringTerm,
                    4: buf.neighborPtr,
                    5: buf.neighbors,
                    6: this._temp.ata,
                    7: this._temp.aSq,
                    8: this._temp.partial,
                    9: sbBuf.signalPartialPtr,
                    10: sbBuf.signalPartials,
                    11: this._temp.atb,
                }
            );
            shader.setUniform(0, groups);
            shader.setUniform(12, new Uint32Array([rrp]));
        }

        if (rrp > 0) {
            this._ringCGemm.setArguments(
                buf.temporalDemixed,
                buf.ringRight,
                this._temp.ringC,
                nSignals,
                rrp,
                nFramesPadded
            );
            this._ringTermGemm.setArguments(
                this._temp.ringW,
                buf.ringRightT,
                this._temp.ringTerm,
                nSignals,
                nFramesPadded,
                rrp
            );
        }
    }

    /** host index structures of the temporal partial products, see computeSuperblockStructures */
    get superblockStructures() {
        return this._superblockStructures;
    }

    /** host index structures of spatial_hals_diff, see computeDiffStructures */
    get diffStructures() {
        return this._diffStructures;
    }

    /**
     * masknmf spatial_update_hals, updates the values of a on its support. Recorded into encoder if given, otherwise
     * submitted.
     */
    spatialUpdate(encoder = null) {
        const device = getDevice();
        const commandEncoder = encoder ?? device.createCommandEncoder();
        this.encodeSpatialSums(commandEncoder);
        this.encodeSpatialUpdate(commandEncoder);
        if (encoder === null) {
            device.queue.submit([commandEncoder.finish()]);
        }
    }

    /**
     * The sums over the frames of spatialUpdate into spatialSums: cSum, cSq and the gram of the overlapping signals
     * (temporal_gram.wgsl), then diff (spatial_hals_diff.wgsl), divided by diffDivisor [n_signals] if given, by cSq
     * otherwise
     */
    encodeSpatialSums(encoder, diffDivisor = null) {
        const nSignals = this._signals.nSignals;

        this._temporalGram.encode(encoder, ...dispatchGrid(nSignals));

        if (this._signals.ringRankPadded > 0) {
            this._ringCGemm.encode(encoder);
        }

        const nItems = this._diffStructures.items.length / 12;
        if (nItems > 0) {
            setConstantsAndResources(this._spatialHalsDiff, {}, { 7: diffDivisor ?? this._temp.cSq });
            this._spatialHalsDiff.encode(encoder, ...dispatchGrid(nItems));
        }
    }

    /** the update of the values of a of spatialUpdate from the sums in spatialSums */
    encodeSpatialUpdate(encoder) {
        if (this._nSpatialItems > 0) {
            this._spatialHalsUDiff.encode(encoder, ...dispatchGrid(this._nSpatialItems));
        }
        for (let group = 0; group < this._spatialGroups.length / 2; group++) {
            const count = this._spatialGroups[2 * group + 1];
            if (count > 0) {
                this._spatialHals.encode(encoder, ...dispatchGrid(count), 1, group);
            }
        }
    }

    /**
     * the buffers of the sums of encodeSpatialSums: cSum, cSq [n_signals], gram [n_neighbors] and diff
     * [n_pair_values]
     */
    get spatialSums() {
        const { cSum, cSq, gram, diff } = this._temp;
        return { cSum, cSq, gram, diff };
    }

    /** the buffer of c q1^T [n_signals, ring_rank_padded] of encodeSpatialSums when the signals have a ring term */
    get ringC() {
        return this._temp.ringC;
    }

    /** masknmf temporal_update_hals, updates c. Recorded into encoder if given, otherwise submitted. */
    temporalUpdate(cNonneg = true, encoder = null) {
        const device = getDevice();
        const commandEncoder = encoder ?? device.createCommandEncoder();
        const compression = this._compression;
        const nSignals = this._signals.nSignals;
        const n4 = compression.nFramesPadded / 4;

        const nPairs = this._signals.structures.pairBlocks.length;
        if (nPairs > 0) {
            this._temporalHalsW.encode(commandEncoder, ...dispatchGrid(nPairs));
        }
        if (this._signals.ringRankPadded > 0) {
            this._temporalHalsRingW.encode(commandEncoder, ...dispatchGrid(nSignals));
        }
        this._temporalHalsProjection.encode(commandEncoder, ...dispatchGrid(nSignals));

        if (this._signals.ringRankPadded > 0) {
            this._ringTermGemm.encode(commandEncoder);
        }

        const nItems = this._superblockStructures.items.length / 6;
        if (nItems > 0) {
            this._temporalHalsPartials.encode(
                commandEncoder,
                Math.ceil(compression.nFramesPadded / 2 / this._tuning.partialsWgSize),
                nItems
            );
        }

        const shader = this._temporalHalsShaders.get(cNonneg);
        const nWorkgroupsFrames = Math.ceil(n4 / this._tuning.temporalHalsWgSize);
        const groupPtr = this._signals.structures.groupPtr;
        for (let group = 0; group + 1 < groupPtr.length; group++) {
            shader.encode(commandEncoder, nWorkgroupsFrames, groupPtr[group + 1] - groupPtr[group], 1, group);
        }

        if (encoder === null) {
            device.queue.submit([commandEncoder.finish()]);
        }
    }
}
