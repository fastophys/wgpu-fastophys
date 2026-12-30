// masknmf's merge of signals (merge_components) on the GPU, as python/w_fastophys/demix/_merge.py: SignalMerger

import {
    GPUComputation,
    createBuffer,
    createEmptyBuffer,
    getDevice,
    nextPowerOfTwo,
    readBuffer,
    setConstantsAndResources,
} from "../core/gpu.js";
import { componentLabels, getEntryGroups, getPointers, searchsorted, sortedUnique } from "../core/arrays.js";
import { SignalBuffers } from "./hals.js";

// the WGSL files of SignalMerger, for preloadShaders
export const MERGE_SHADERS = ["rank_1_nmf_fit.wgsl", "reductions.wgsl"];

/**
 * The connected components of the graph of the pairs [n_pairs, 2] (flat, row-major) as networkx gives them to masknmf:
 * in the order of the first appearance of their nodes in the pairs, as nx.Graph.add_edges_from adds the nodes and
 * nx.connected_components visits them, the members of each sorted
 */
export function getComponents(pairs) {
    const nodes = sortedUnique(pairs);
    const index = new Map(Array.from(nodes, (node, i) => [node, i]));
    const labels = componentLabels(
        nodes.length,
        Uint32Array.from({ length: pairs.length / 2 }, (_, p) => index.get(pairs[2 * p])),
        Uint32Array.from({ length: pairs.length / 2 }, (_, p) => index.get(pairs[2 * p + 1]))
    );
    const components = new Map();
    for (const node of pairs) {
        const label = labels[index.get(node)];
        if (!components.has(label)) {
            components.set(label, []);
        }
    }
    nodes.forEach((node, i) => {
        components.get(labels[i]).push(node);
    });
    return [...components.values()];
}

/**
 * masknmf's merge_components after its merge test (CorrelationImages.getMergePairs): the connected components of the
 * pairs to merge, each replaced by the rank-1 nonnegative fit of its members' a_j c_j^T (rank_1_NMF_fit, see
 * rank_1_nmf_fit.wgsl). The signals in no pair are kept in their order and the merged ones follow in the order of the
 * components, as networkx gives them to masknmf.
 */
export class SignalMerger extends GPUComputation {
    /**
     * compression: CompressionBuffers. frameBatchSize: masknmf's frame_batch_size for the groups of the new signals,
     * see SignalBuffers
     */
    constructor(compression, frameBatchSize = null) {
        super();
        this._compression = compression;
        this._frameBatchSize = frameBatchSize;
    }

    /**
     * masknmf's rank_1_NMF_fit of each component, members sorted, over the union of its members' pixels with the index
     * in aValues of each member's entry at each of them, [n_union, n_members] flat (rank_1_nmf_fit.wgsl). Returns
     * [the spatial fits, float32 over the unions one after the other, the temporal fits [n_components,
     * n_frames_padded] on the GPU].
     */
    async _fit(signals, components, unions, entries) {
        const comp = this._compression;
        const n4 = comp.nFramesPadded / 4;
        const memberPtr = getPointers(components.map((members) => members.length));
        const unionPtr = getPointers(unions.map((union) => union.length));
        const entryPtr = getPointers(entries.map((memberEntries) => memberEntries.length));
        const nComponents = components.length;
        const nUnion = unionPtr[nComponents];
        const spatialFits = createEmptyBuffer(4 * nUnion);
        const temporalFits = createEmptyBuffer(16 * nComponents * n4);
        const shader = this._shader("rank_1_nmf_fit", null, { reductions: true });
        // a power of two, so that the pipeline is recreated only when the largest component doubles
        const maxMembers = Math.max(nextPowerOfTwo(Math.max(...components.map((members) => members.length))), 16);
        const allEntries = new Uint32Array(entryPtr[nComponents]);
        entries.forEach((memberEntries, g) => allEntries.set(memberEntries, entryPtr[g]));
        setConstantsAndResources(
            shader,
            { n_frames: comp.nFrames, n4, max_members: maxMembers },
            {
                0: createBuffer(memberPtr),
                1: createBuffer(Uint32Array.from(components.flat())),
                2: createBuffer(unionPtr),
                3: createBuffer(entryPtr),
                4: createBuffer(allEntries),
                5: signals.buffers.aValues,
                6: signals.buffers.temporalDemixed,
                7: spatialFits,
                8: createEmptyBuffer(4 * nUnion),
                9: temporalFits,
            }
        );
        const encoder = this._newEncoder();
        shader.encode(encoder, nComponents);
        this._submit(encoder);
        return [await readBuffer(spatialFits, Float32Array, nUnion), temporalFits];
    }

    /**
     * Merge the signals of the pairs [n_pairs, 2] (flat, row-major). The new signals keep the ring term and b of
     * signals, their groups are computed from the new a, as masknmf does after a merge. Without pairs, signals and all
     * their indices are returned.
     *
     * Returns [the new signals, the old index of each of the first preserved.length new signals]
     */
    async merge(signals, pairs) {
        const device = getDevice();
        const comp = this._compression;
        const n = signals.nSignals;
        if (pairs.length === 0) {
            return [signals, Uint32Array.from({ length: n }, (_, i) => i)];
        }
        const { aPtr, aPixels } = signals.structures;
        const n4 = comp.nFramesPadded / 4;

        // masknmf's components, their members sorted
        const components = getComponents(pairs);
        const inPairs = new Uint8Array(n);
        pairs.forEach((signal) => {
            inPairs[signal] = 1;
        });
        const preserved = Uint32Array.from({ length: n }, (_, i) => i).filter((i) => !inPairs[i]);

        // the union of the members' pixels and the index in aValues of each member's entry at each of them
        const unions = [];
        const entries = [];
        for (const members of components) {
            const memberPixels = members.flatMap((j) => [...aPixels.subarray(aPtr[j], aPtr[j + 1])]);
            const union = sortedUnique(Uint32Array.from(memberPixels));
            const memberEntries = new Uint32Array(union.length * members.length).fill(0xffffffff);
            members.forEach((j, k) => {
                searchsorted(union, aPixels.subarray(aPtr[j], aPtr[j + 1])).forEach((position, e) => {
                    memberEntries[position * members.length + k] = aPtr[j] + e;
                });
            });
            unions.push(union);
            entries.push(memberEntries);
        }
        const unionPtr = getPointers(unions.map((union) => union.length));

        const nComponents = components.length;
        const [spatial, temporalFits] = await this._fit(signals, components, unions, entries);

        // the nonzero entries of each fit are the support of its merged signal
        const mergedPixels = [];
        const mergedValues = [];
        const mergedCounts = unions.map((union, g) => {
            let count = 0;
            union.forEach((pixel, i) => {
                const value = spatial[unionPtr[g] + i];
                if (value !== 0) {
                    mergedPixels.push(pixel);
                    mergedValues.push(value);
                    count++;
                }
            });
            return count;
        });

        // new a and c: the preserved signals' entries and traces, then those of the merged signals
        const nNew = preserved.length + nComponents;
        const newPtr = getPointers([...Array.from(preserved, (j) => aPtr[j + 1] - aPtr[j]), ...mergedCounts]);
        const pixels = new Uint32Array(newPtr[nNew]);
        preserved.forEach((j, k) => pixels.set(aPixels.subarray(aPtr[j], aPtr[j + 1]), newPtr[k]));
        pixels.set(mergedPixels, newPtr[preserved.length]);

        const aValues = createEmptyBuffer(4 * newPtr[nNew]);
        const temporalDemixed = createEmptyBuffer(16 * nNew * n4);
        const encoder = this._newEncoder();
        signals.encodeCopy(encoder, preserved, aValues, temporalDemixed);
        encoder.copyBufferToBuffer(temporalFits, 0, temporalDemixed, 16 * n4 * preserved.length, 16 * n4 * nComponents);
        this._submit(encoder);
        if (newPtr[nNew] > newPtr[preserved.length]) {
            device.queue.writeBuffer(aValues, 4 * newPtr[preserved.length], Float32Array.from(mergedValues));
        }

        const b = signals.buffers;
        const merged = SignalBuffers.fromBuffers(
            comp,
            pixels,
            getEntryGroups(newPtr),
            nNew,
            aValues,
            temporalDemixed,
            b.b,
            { frameBatchSize: this._frameBatchSize }
        );
        merged.setRingTermBuffers(b.ringLeft, b.ringRight, b.ringRightT, signals.ringRank);
        return [merged, preserved];
    }
}
