// masknmf's superpixel initialization and demixing loop on the GPU, as python/w_fastophys/demix/_demixer.py: Demixer,
// and masknmf's despeckle of the footprints

import {
    GPUComputation,
    createBuffer,
    createEmptyBuffer,
    dispatchGrid,
    getDevice,
    readBuffer,
    readBuffers,
    roundUp,
    setConstantsAndResources,
    writeBuffer,
} from "../core/gpu.js";
import {
    bincount,
    componentLabels,
    countingArgsort,
    getEntryGroups,
    getPointers,
    linspace,
} from "../core/arrays.js";
import { CELL_SIZE, getCellColumnCounts, getColumnBlocks } from "../compress/compression.js";
import { measureDeviceMemory } from "../compress/compressor.js";
import { MAX_ENVELOPE_BYTES } from "../core/detrender.js";
import { BACKGROUND_SHADERS, FluctuatingBaseline } from "./background.js";
import { CORRELATION_SHADERS, CorrelationImages } from "./correlation.js";
import { HALS, HALS_SHADERS, SignalBuffers, computeHalsSchedule, computeOverlapGraph } from "./hals.js";
import { LOCAL_CORRELATION_SHADERS, LocalCorrelationImage } from "./local_correlation.js";
import { MERGE_SHADERS, SignalMerger } from "./merge.js";
import { getDemixingResults } from "./results.js";
import { getPatchPairs, getPatches, selectPureSuperpixels } from "./superpixels.js";
import { WINDOWS_SHADERS, WindowedCorrelationImage, getWindowFrames, getWindowReport } from "./windows.js";

// the WGSL files of Demixer, for preloadShaders
export const DEMIXER_SHADERS = [
    ...new Set([
        ...BACKGROUND_SHADERS,
        ...CORRELATION_SHADERS,
        ...HALS_SHADERS,
        ...LOCAL_CORRELATION_SHADERS,
        ...MERGE_SHADERS,
        ...WINDOWS_SHADERS,
        "a_spmm_t.wgsl",
        "a_spmv.wgsl",
        "local_peaks.wgsl",
        "reductions.wgsl",
        "row_sums.wgsl",
        "trace_products.wgsl",
    ]),
];

// the neighbors (dy, dx) of masknmf's despeckle for 4- and 8-connectivity
const DESPECKLE_OFFSETS = {
    4: [
        [-1, 0],
        [0, -1],
        [0, 1],
        [1, 0],
    ],
    8: [
        [-1, -1],
        [-1, 0],
        [-1, 1],
        [0, -1],
        [0, 1],
        [1, -1],
        [1, 0],
        [1, 1],
    ],
};

// the part of the GPU memory that the device can allocate, less MEMORY_MARGIN_BYTES, that the estimate of the steps in
// the GPU memory may take (Demixer.fitsGpuMemory), as the chunks of V of OutOfCoreDemixer that stay on the GPU
const MEMORY_PART = 0.8;
const MEMORY_MARGIN_BYTES = 2 ** 29;

/**
 * masknmf's despeckle (masknmf.demixing.despeckle) of the footprints a, given as their entries sorted by (signal,
 * pixel) and their float32 values: zeros are dropped, and the islands of at most maxSpeckleSize pixels that do not hold
 * their footprint's brightest pixel (by |value|), of the whole footprint and of its bright pixels, |value| >=
 * relThreshold times the footprint's peak, where the faint pixels do not connect. Repeated until nothing changes.
 * Islands of connectivity 4 or 8.
 *
 * Returns [n_entries] Uint8Array, 1 for the entries kept
 */
export function despeckle(
    pixels,
    signals,
    values,
    nSignals,
    [height, width],
    { maxSpeckleSize = 3, connectivity = 8, relThreshold = 0.1 } = {}
) {
    const offsets = DESPECKLE_OFFSETS[connectivity];
    // the nonzero entries, their magnitudes and the peak of each signal, -1 without entries
    const nonzero = [];
    values.forEach((value, e) => {
        if (value !== 0) {
            nonzero.push(e);
        }
    });
    const magnitude = Float32Array.from(nonzero, (e) => Math.abs(values[e]));
    const peak = new Float32Array(nSignals).fill(-1);
    nonzero.forEach((e, k) => {
        peak[signals[e]] = Math.max(peak[signals[e]], magnitude[k]);
    });
    // the threshold of the bright pixels of each signal, in float32 as torch computes it
    const brightThreshold = peak.map((value) => Math.fround(Math.fround(relThreshold) * value));

    // the index in members of the member at each pixel of the signal at hand, -1 elsewhere
    const memberAt = new Int32Array(height * width).fill(-1);
    // masknmf's _not_speckle: whether each of members, indices into nonzero in order, is in an island larger than
    // maxSpeckleSize or one that holds its footprint's peak
    const notSpeckle = (members) => {
        const n = members.length;
        const edgesI = [];
        const edgesJ = [];
        for (let start = 0; start < n; ) {
            const signal = signals[nonzero[members[start]]];
            let end = start;
            while (end < n && signals[nonzero[members[end]]] === signal) {
                end++;
            }
            for (let i = start; i < end; i++) {
                memberAt[pixels[nonzero[members[i]]]] = i;
            }
            for (let i = start; i < end; i++) {
                const pixel = pixels[nonzero[members[i]]];
                const [y, x] = [Math.floor(pixel / width), pixel % width];
                for (const [dy, dx] of offsets) {
                    const [yy, xx] = [y + dy, x + dx];
                    if (yy >= 0 && yy < height && xx >= 0 && xx < width && memberAt[yy * width + xx] >= 0) {
                        edgesI.push(i);
                        edgesJ.push(memberAt[yy * width + xx]);
                    }
                }
            }
            for (let i = start; i < end; i++) {
                memberAt[pixels[nonzero[members[i]]]] = -1;
            }
            start = end;
        }
        // masknmf's _component_labels: the smallest member of each island
        const labels = componentLabels(n, edgesI, edgesJ);
        const sizes = bincount(labels, n);
        const holdsPeak = new Uint8Array(n);
        members.forEach((k, i) => {
            if (magnitude[k] === peak[signals[nonzero[k]]]) {
                holdsPeak[labels[i]] = 1;
            }
        });
        return Uint8Array.from(labels, (label) => sizes[label] > maxSpeckleSize || holdsPeak[label]);
    };

    // removing a speck can cut a faint bridge and leave a new small island, so repeat until nothing changes
    const keep = new Uint8Array(nonzero.length).fill(1);
    for (;;) {
        const members = [];
        keep.forEach((kept, k) => {
            if (kept) {
                members.push(k);
            }
        });
        // rule 1: small islands of the whole footprint
        const ok = notSpeckle(members);
        // rule 2: small islands among the bright pixels, where the faint halo does not count as a connection
        const bright = [];
        members.forEach((k, i) => {
            if (magnitude[k] >= brightThreshold[signals[nonzero[k]]]) {
                bright.push(i);
            }
        });
        const brightOk = notSpeckle(bright.map((i) => members[i]));
        bright.forEach((i, j) => {
            ok[i] &= brightOk[j];
        });
        if (ok.every((value) => value)) {
            break;
        }
        ok.forEach((value, i) => {
            if (!value) {
                keep[members[i]] = 0;
            }
        });
    }
    const kept = new Uint8Array(pixels.length);
    nonzero.forEach((e, k) => {
        kept[e] = keep[k];
    });
    return kept;
}

/** masknmf's NoSignalsDetectedError */
export class NoSignalsDetectedError extends Error {
    constructor(message) {
        super(message);
        this.name = "NoSignalsDetectedError";
    }
}

/**
 * masknmf's despeckle_spatial: the signals (SignalBuffers) without the entries of a that masknmf's despeckle drops, its
 * zeros and its small detached islands, with the same c, b and ring term, their groups computed with frameBatchSize
 */
export async function despeckleSignals(
    compression,
    signals,
    maxSpeckleSize,
    connectivity,
    relThreshold,
    frameBatchSize
) {
    const s = signals.structures;
    const b = signals.buffers;
    // the entries of a, by (signal, pixel)
    const entrySignals = getEntryGroups(s.aPtr);
    const values = await readBuffer(b.aValues, Float32Array, s.aPixels.length);
    const keep = despeckle(s.aPixels, entrySignals, values, signals.nSignals, compression.fovShape, {
        maxSpeckleSize,
        connectivity,
        relThreshold,
    });
    const kept = [];
    keep.forEach((isKept, e) => {
        if (isKept) {
            kept.push(e);
        }
    });
    const despeckled = SignalBuffers.fromBuffers(
        compression,
        Uint32Array.from(kept, (e) => s.aPixels[e]),
        Uint32Array.from(kept, (e) => entrySignals[e]),
        signals.nSignals,
        createBuffer(Float32Array.from(kept, (e) => values[e])),
        b.temporalDemixed,
        b.b,
        { frameBatchSize }
    );
    despeckled.setRingTermBuffers(b.ringLeft, b.ringRight, b.ringRightT, signals.ringRank);
    return despeckled;
}

/**
 * masknmf's alternating_least_squares_affine_fit of traces c [n_frames, n] to the footprints a, its entries
 * { pixels, signals, values } sorted by (signal, pixel): the scales m [n] of the traces, nonnegative if cNonneg, and
 * the baseline b that minimize ||U V - a diag(m) c^T - b 1^T||, by 25 rounds of a coordinate descent on m in masknmf's
 * groups of signals (color_and_get_tensors, groups of at most 1500) and the b of m. In float64 from sums over the
 * supports or the frames: c_i . (a^T U V)_i = (a_i^T U) W_i with W = V c^T [rank, wStride] of at least n columns,
 * c_i . c_j of getTraceProduct(i, j) on the overlapping signals, cSq and cSums, the squares and the sums of c [n], and
 * a^T b from a^T 1 (b starts at 1) and a^T (U v_mean), uvMean [n_pixels]. u is U, the entries { rows, cols, values } in
 * coalesced order. Returns m, a Float64Array.
 */
export function fitAffineScales(
    { pixels, signals, values },
    u,
    w,
    wStride,
    getTraceProduct,
    cSq,
    cSums,
    uvMean,
    nFrames,
    cNonneg
) {
    const n = cSq.length;
    const nPixels = uvMean.length;
    const rank = w.length / wStride;

    // c_i . (a^T U V)_i = (a_i^T U) W_i, a^T U from the rows of U at the pixels of a, U in coalesced order
    const uPtr = getPointers(bincount(u.rows, nPixels));
    const aPtr = getPointers(bincount(signals, n));
    const atu = new Float64Array(rank);
    // the signal of the last sum of each column of U, and the columns of the signal at hand
    const summedBy = new Int32Array(rank).fill(-1);
    const ctauv = new Float64Array(n);
    for (let s = 0; s < n; s++) {
        const columns = [];
        for (let e = aPtr[s]; e < aPtr[s + 1]; e++) {
            for (let f = uPtr[pixels[e]]; f < uPtr[pixels[e] + 1]; f++) {
                const k = u.cols[f];
                if (summedBy[k] !== s) {
                    summedBy[k] = s;
                    atu[k] = 0;
                    columns.push(k);
                }
                atu[k] += values[e] * u.values[f];
            }
        }
        for (const k of columns) {
            ctauv[s] += atu[k] * w[k * wStride + s];
        }
    }

    // a^T a on the overlapping signals in CSR, by pair key i n + j, and c^T c on them; a^T 1 and a^T (U v_mean)
    const byPixel = countingArgsort(pixels, nPixels);
    const pixelPtr = getPointers(bincount(pixels, nPixels));
    const pairs = new Map();
    for (let p = 0; p < nPixels; p++) {
        for (let x = pixelPtr[p]; x < pixelPtr[p + 1]; x++) {
            for (let y = pixelPtr[p]; y < pixelPtr[p + 1]; y++) {
                const [ei, ej] = [byPixel[x], byPixel[y]];
                const key = signals[ei] * n + signals[ej];
                pairs.set(key, (pairs.get(key) ?? 0) + values[ei] * values[ej]);
            }
        }
    }
    const keys = Float64Array.from(pairs.keys()).sort();
    const ataPtr = getPointers(bincount(Uint32Array.from(keys, (key) => Math.floor(key / n)), n));
    const ataCols = Uint32Array.from(keys, (key) => key % n);
    const ata = Float64Array.from(keys, (key) => pairs.get(key));
    const ataCtc = new Float64Array(ata.length);
    const aSq = new Float64Array(n);
    for (let i = 0; i < n; i++) {
        for (let e = ataPtr[i]; e < ataPtr[i + 1]; e++) {
            ataCtc[e] = ata[e] * getTraceProduct(i, ataCols[e]);
            if (ataCols[e] === i) {
                aSq[i] = ata[e];
            }
        }
    }
    const aSums = new Float64Array(n);
    const aUvMean = new Float64Array(n);
    for (let s = 0; s < n; s++) {
        for (let e = aPtr[s]; e < aPtr[s + 1]; e++) {
            aSums[s] += values[e];
            aUvMean[s] += values[e] * uvMean[pixels[e]];
        }
    }

    // masknmf's groups: the colors of the overlap graph of a, in groups of at most 1500 signals
    const hasSupport = Uint8Array.from({ length: n }, (_, s) => aPtr[s + 1] > aPtr[s]);
    const [neighborPtr, neighbors] = computeOverlapGraph(pixels, signals, n, nPixels);
    const [groupPtr, groupSignals] = computeHalsSchedule(hasSupport, neighborPtr, neighbors, 1500);

    // np.nan_to_num(x, nan=0.0)
    const nanToNum = (x) => {
        if (Number.isNaN(x)) {
            return 0;
        }
        return Math.max(-Number.MAX_VALUE, Math.min(Number.MAX_VALUE, x));
    };
    const m = new Float64Array(n).fill(1);
    let atb = aSums;
    const steps = new Float64Array(n);
    for (let round = 0; round < 25; round++) {
        for (let group = 0; group + 1 < groupPtr.length; group++) {
            const members = groupSignals.subarray(groupPtr[group], groupPtr[group + 1]);
            for (const i of members) {
                let product = 0;
                for (let e = ataPtr[i]; e < ataPtr[i + 1]; e++) {
                    product += ataCtc[e] * m[ataCols[e]];
                }
                steps[i] = nanToNum((ctauv[i] - atb[i] * cSums[i] - product) / (cSq[i] * aSq[i]));
            }
            for (const i of members) {
                m[i] += steps[i];
                if (cNonneg) {
                    m[i] = Math.max(m[i], 0);
                }
            }
        }
        const next = new Float64Array(n);
        for (let i = 0; i < n; i++) {
            let product = 0;
            for (let e = ataPtr[i]; e < ataPtr[i + 1]; e++) {
                product += ata[e] * ((m[ataCols[e]] * cSums[ataCols[e]]) / nFrames);
            }
            next[i] = aUvMean[i] - product;
        }
        atb = next;
    }
    return m;
}

/**
 * masknmf's demixing of a dataset (InitializingState, DemixingState) on the GPU: initializeSignals finds new signals in
 * the residual of the signals by superpixels, initializeSignalsCustom takes given footprints and traces, demix runs a
 * pass from initial signals one iteration at a time, the signals of the current iteration in signals, and computes
 * masknmf's outputs at the end of the pass, which getResults reads back as masknmf's DemixingResults. The local
 * correlation images of a movie of more frames than a window (getWindowFrames) are the largest value of each pixel over
 * windows that overlap by half, as those of OutOfCoreDemixer. Created by create.
 */
export class Demixer extends GPUComputation {
    /**
     * compression: CompressionBuffers. compressionResults: the result of Compressor.compress, U for the ring model.
     * frameBatchSize: masknmf's frame_batch_size (SignalDemixer's default), the max number of signals of a group.
     * windowFrames: the frames of the windows of the local correlation images; a movie of at most these frames has the
     * image of all its frames, as masknmf; null: those of getWindowFrames. Without the correlation images, see create.
     */
    constructor(compression, compressionResults, { frameBatchSize = 5000, windowFrames = null } = {}) {
        super();
        this._compression = compression;
        this._compressionResults = compressionResults;
        this._frameBatchSize = frameBatchSize;
        this._correlation = null;
        this._merger = new SignalMerger(compression, frameBatchSize);
        // the frames of the windows of the local correlation images: a movie of at most these frames has the image of
        // all its frames, a movie of more frames the largest value of each pixel over windows of these frames that
        // overlap by half, as OutOfCoreDemixer, and the image of the last windows and its buffer
        this.windowFrames = getWindowFrames(compression.nFrames, windowFrames);
        this._localCorrelation = null;
        this._windows = null;
        if (compression.nFrames <= this.windowFrames) {
            this._localCorrelation = new LocalCorrelationImage(compression);
        } else {
            this._windows = new WindowedCorrelationImage(
                compression,
                compressionResults.meanImage,
                compressionResults.noiseStdImage,
                compression.nFrames,
                this.windowFrames,
                LocalCorrelationImage,
                frameBatchSize
            );
        }
        this._windowImage = null;
        this._windowImageBuffer = null;
        // the ring model of the downsampling factor and ring radius of the last pass
        this._background = null;
        this._backgroundParameters = null;
        this._hals = null;
        this._signals = null;
        this._backgroundRank = null;
        // whether the outputs of the last pass of demix are computed
        this._passDone = false;
        // [madThreshold, carryBackground] of the local correlation image of initializeSignals, null after a pass
        this._initializationImage = null;
        // the local correlation image, superpixels and pure superpixels of the last initializeSignals
        this._superpixels = null;
        // x of a_spmm_t for a^T 1
        const [height, width] = compression.fovShape;
        this._ones = createBuffer(new Float32Array(height * width).fill(1));
    }

    /** the Demixer of compression with its CorrelationImages, see the constructor */
    static async create(compression, compressionResults, options = {}) {
        const demixer = new Demixer(compression, compressionResults, options);
        demixer._correlation = await CorrelationImages.create(compression);
        return demixer;
    }

    /**
     * An estimate of the GPU memory of nDemixings demixings of a compression in the GPU memory, as the one-photon
     * pipeline holds two, from its shape, rank and U on the CPU (the result of Compressor.compress, or an
     * OutOfCoreCompression), with the ring model of downsamplingFactor: V and U and its local projector in tiles
     * (CompressionBuffers), and for each demixing the local correlation image of a window of the frames of
     * getWindowFrames with windowFrames, the three buffers of the Gram matrices of the cells of CorrelationImages, the
     * work buffers of the ring model for its largest rank (backgroundSketch + 5 columns of FluctuatingBaseline) as they
     * grow, and the buffers of the signals for a signal per 200 pixels, at least 1000, as the estimate of
     * OutOfCoreDemixer (_getReservedBytes)
     */
    static getMemoryBytes({ shape, rank, u }, downsamplingFactor, { windowFrames = null, nDemixings = 1 } = {}) {
        const [nFrames, height, width] = shape;
        const nPixels = height * width;
        const frames4 = roundUp(nFrames, 4);
        const window4 = roundUp(getWindowFrames(nFrames, windowFrames), 4);
        const counts = getCellColumnCounts(getColumnBlocks(u, rank, [height, width]), rank, [height, width]);
        const nTileCols = counts.reduce((total, n) => total + n, 0);
        const gramSize = counts.reduce((total, n) => total + roundUp(n, 4) ** 2, 0);
        // V, and U and its local projector in tiles
        const compressionBytes = 4 * rank * frames4 + 2 * 4 * CELL_SIZE ** 2 * nTileCols;
        // V of a window or V - q0 q1, the traces of a band of rows and the band before, the partial sums and the
        // envelopes of the detrender of a band of the local correlation image
        let bytes = 4 * rank * window4 + 4 * (CELL_SIZE + 1) * width * window4 + 128 * nPixels;
        bytes += Math.min(MAX_ENVELOPE_BYTES, 4 * CELL_SIZE * width * window4);
        // the Gram matrices of the cells of CorrelationImages, and their copies for the ring model and the background
        // correlation images
        bytes += 3 * 4 * gramSize;
        // the downsampled movie and its copies [n_bins4, frames], the random matrix, the rows of Q^T M, q1 and q1^T
        // [k8, frames], left_t, x_t and wx_t [k8, n_pixels] and the partial sums of the two projections [k8, tile
        // columns of U] each up to 1.5 times its size as checkBufferSize grows it, and p1, z, phi, the products and
        // V q1^T [rank, k8] of the ring model
        const nBins4 = roundUp(Math.ceil(height / downsamplingFactor) * Math.ceil(width / downsamplingFactor), 4);
        const k8 = roundUp(300 + 5, 8);
        bytes += 4 * 4 * nBins4 * frames4 + 4 * 4 * k8 * frames4;
        bytes += Math.floor(1.5 * 4 * k8 * (3 * nPixels + 2 * nTileCols)) + 5 * 4 * rank * k8;
        // W and the sums of the signals [rank, n4], and six buffers of their frames: c, the ring term and the partial
        // sums of HALS, c~ of CorrelationImages twice, and the copy of a merge or a deletion
        const n4 = roundUp(Math.max(1000, Math.floor(nPixels / 200)), 4);
        bytes += 4 * 4 * rank * n4 + 6 * 4 * n4 * frames4;
        return compressionBytes + nDemixings * bytes;
    }

    /**
     * Whether the demixing of compression runs in the GPU memory with an estimate of bytes of GPU memory for the steps
     * after the compression (getMemoryBytes): V [rank, nFrames] in one storage binding, as CompressionBuffers holds
     * it, the windows of the local correlation images (getWindowFrames with windowFrames) within the frames of
     * LocalCorrelationImage (getMaxFrames), and bytes within MEMORY_PART of the GPU memory that the device can allocate
     * less MEMORY_MARGIN_BYTES (measureDeviceMemory). Else the page runs these steps out of core (OutOfCoreDemixer).
     * The Python version has no such check.
     */
    static async fitsGpuMemory(compression, bytes, windowFrames = null) {
        const device = getDevice();
        const nFrames = compression.shape[0];
        const bindingBytes = Math.min(device.limits.maxStorageBufferBindingSize, device.limits.maxBufferSize);
        if (4 * compression.rank * roundUp(nFrames, 4) > bindingBytes) {
            return false;
        }
        if (roundUp(getWindowFrames(nFrames, windowFrames), 4) > LocalCorrelationImage.getMaxFrames()) {
            return false;
        }
        const free = await measureDeviceMemory(device, 2 ** 28, MEMORY_MARGIN_BYTES + Math.ceil(bytes / MEMORY_PART));
        return bytes <= MEMORY_PART * (free - MEMORY_MARGIN_BYTES);
    }

    /**
     * masknmf's superpixel initialization (InitializingState._initialize_signals_superpixels, superpixel_init) on the
     * residual of signals, the signals of the last pass of demix, with their ring term if carryBackground, or on U V
     * before the first pass. The local correlation image of the residual with madThreshold and sign, its traces
     * detrended by detrender, a SplineDetrender of windowFrames frames, if given, is computed again after a pass or
     * when madThreshold or carryBackground change, masknmf ignores a change of sign or detrender. Its peaks above
     * madCorrelationThreshold, the max of their windows of minPeakDistance pixels around them, are one-pixel signals,
     * updated with the signals by one temporal and one spatial HALS update without a ring term. Of them the pure
     * superpixels of each patch of patchSize [height, width] pixels are selected by successive projection with
     * residualThreshold. onProgress(what, done, total), if given, is called at the start of each window of the local
     * correlation image and once the GPU has run each band of it, done of total windows done (getWindowReport), and
     * once the peaks are found, before the selection of the pure superpixels, without done and total.
     *
     * Returns the signals, unchanged, followed by the pure superpixels, with the ring term of the signals if
     * carryBackground, as SignalBuffers. The signals of the Demixer do not change. Throws NoSignalsDetectedError
     * without peaks or pure superpixels.
     */
    async initializeSignals({
        madThreshold = 1,
        madCorrelationThreshold = 0.9,
        minPeakDistance = 3,
        residualThreshold = 0.3,
        patchSize = [100, 100],
        detrender = null,
        sign = "unconstrained",
        carryBackground = false,
        onProgress = null,
    } = {}) {
        let signals = this._signals;
        if (signals !== null && !carryBackground && signals.ringRank > 0) {
            signals = this._withoutRingTerm(signals);
        }
        // the progress of the local correlation image, until the readback of its peaks has waited for its bands, or an
        // error
        const [reportWindows, stopWindows] = getWindowReport(onProgress);
        let peaks;
        try {
            const [imageThreshold, imageCarryBackground] = this._initializationImage ?? [];
            if (imageThreshold !== madThreshold || imageCarryBackground !== carryBackground) {
                await this._computeImage(madThreshold, sign, signals, detrender, reportWindows);
                this._initializationImage = [madThreshold, carryBackground];
            }
            peaks = await this._getSuperpixels(madCorrelationThreshold, minPeakDistance);
        } finally {
            stopWindows();
        }
        onProgress?.("pure superpixels");
        const superpixels = this._updateSuperpixels(signals, peaks);
        const nOld = signals === null ? 0 : signals.nSignals;
        const pure = await this._selectPureSuperpixels(superpixels, nOld, peaks, patchSize, residualThreshold);
        const purePeaks = Uint32Array.from(pure, (i) => peaks[i]);
        this._superpixels = [await this._getImage(), peaks, purePeaks];

        // the signals, as they are, followed by the pure superpixels as superpixels has them
        const initialized = this._extendSignals(signals, purePeaks);
        const b = initialized.buffers;
        const nOldEntries = signals === null ? 0 : signals.structures.aPixels.length;
        const encoder = this._newEncoder();
        const pureSignals = Uint32Array.from(pure, (i) => nOld + i);
        superpixels.encodeCopy(encoder, pureSignals, b.aValues, b.temporalDemixed, nOldEntries, nOld);
        this._submit(encoder);
        if (signals !== null && signals.ringRank > 0) {
            const ring = signals.buffers;
            initialized.setRingTermBuffers(ring.ringLeft, ring.ringRight, ring.ringRightT, signals.ringRank);
        }
        return initialized;
    }

    /**
     * masknmf's custom initialization (InitializingState._initialize_signals_custom, process_custom_signals) from
     * spatial footprints, the entries of a [n_pixels, n] as SignalBuffers.getA gives them, { pixels, signals, values }
     * sorted by (signal, pixel), whose entries (explicit zeros included) are the supports, and their traces
     * temporalFootprints [n_frames, n] row-major: the traces scaled by masknmf's affine fit (_fitAffineScales), the
     * signals whose scaled trace is 0 dropped. Not ported: masknmf's initialization without traces.
     *
     * Returns the signals of the last pass of demix, unchanged and without their ring term, followed by the custom
     * signals (masknmf's append_signals), as SignalBuffers. The signals of the Demixer do not change. Throws
     * NoSignalsDetectedError if no signals remain.
     */
    async initializeSignalsCustom(spatialFootprints, temporalFootprints, { cNonneg = true } = {}) {
        const comp = this._compression;
        const { nFrames, nFramesPadded } = comp;
        const [height, width] = comp.fovShape;
        const n = temporalFootprints.length / nFrames;
        const { pixels, signals, values } = spatialFootprints;
        if (!Number.isInteger(n)) {
            throw new Error(
                `Data mismatch: ${temporalFootprints.length} trace values are not traces of the ${nFrames} time ` +
                    "points of the video data"
            );
        }
        const nSpatial = signals.reduce((max, signal) => Math.max(max, signal + 1), 0);
        if (nSpatial > n) {
            throw new Error(`Provided different number of temporal (${n}) vs spatial (${nSpatial}) signals.`);
        }

        const m = await this._fitAffineScales(spatialFootprints, temporalFootprints, n, cNonneg);
        const c = Float32Array.from(temporalFootprints, (value, e) => value * Math.fround(m[e % n]));
        // the signals whose scaled trace has a norm other than 0, the norm in float32 as numpy computes it
        const newIndex = new Int32Array(n).fill(-1);
        let nKept = 0;
        for (let s = 0; s < n; s++) {
            let squares = 0;
            for (let t = 0; t < nFrames; t++) {
                squares = Math.fround(squares + Math.fround(c[t * n + s] * c[t * n + s]));
            }
            if (squares !== 0) {
                newIndex[s] = nKept++;
            }
        }

        // the signals of the last pass, followed by the kept signals
        const old = this._signals;
        const nOld = old === null ? 0 : old.nSignals;
        if (nOld + nKept === 0) {
            throw new NoSignalsDetectedError("No custom signals have a trace other than 0.");
        }
        const kept = [];
        signals.forEach((signal, e) => {
            if (newIndex[signal] >= 0) {
                kept.push(e);
            }
        });
        const oldPixels = old === null ? new Uint32Array(0) : old.structures.aPixels;
        const allPixels = new Uint32Array(oldPixels.length + kept.length);
        allPixels.set(oldPixels);
        allPixels.set(Uint32Array.from(kept, (e) => pixels[e]), oldPixels.length);
        const allSignals = new Uint32Array(allPixels.length);
        allSignals.set(old === null ? new Uint32Array(0) : getEntryGroups(old.structures.aPtr));
        allSignals.set(Uint32Array.from(kept, (e) => nOld + newIndex[signals[e]]), oldPixels.length);
        const aValues = createEmptyBuffer(4 * allPixels.length);
        const temporalDemixed = createEmptyBuffer(4 * (nOld + nKept) * nFramesPadded);
        if (old !== null) {
            const encoder = this._newEncoder();
            old.encodeCopy(encoder, Uint32Array.from({ length: nOld }, (_, i) => i), aValues, temporalDemixed);
            this._submit(encoder);
        }
        writeBuffer(aValues, Float32Array.from(kept, (e) => values[e]), 4 * oldPixels.length);
        const traces = new Float32Array(nKept * nFramesPadded);
        for (let s = 0; s < n; s++) {
            if (newIndex[s] >= 0) {
                for (let t = 0; t < nFrames; t++) {
                    traces[newIndex[s] * nFramesPadded + t] = c[t * n + s];
                }
            }
        }
        writeBuffer(temporalDemixed, traces, 4 * nOld * nFramesPadded);
        return SignalBuffers.fromBuffers(
            comp,
            allPixels,
            allSignals,
            nOld + nKept,
            aValues,
            temporalDemixed,
            createEmptyBuffer(4 * height * width),
            { frameBatchSize: this._frameBatchSize }
        );
    }

    /**
     * masknmf's alternating_least_squares_affine_fit of the traces c [n_frames, n] to the footprints a
     * (fitAffineScales), W = V c^T from a GEMM over the frames. Returns the scales m of the traces, a Float64Array.
     */
    async _fitAffineScales(footprints, c, n, cNonneg) {
        const comp = this._compression;
        const { nFrames, nFramesPadded, rank } = comp;
        const [height, width] = comp.fovShape;
        const nPixels = height * width;
        const n4 = roundUp(n, 4);

        // W = V c^T [rank, n4]
        const cT = new Float32Array(n4 * nFramesPadded);
        for (let t = 0; t < nFrames; t++) {
            for (let s = 0; s < n; s++) {
                cT[s * nFramesPadded + t] = c[t * n + s];
            }
        }
        const cTBuffer = this._buffer("custom_c_t", cT.byteLength);
        writeBuffer(cTBuffer, cT);
        const w = this._buffer("custom_w", 4 * rank * n4);
        const encoder = this._newEncoder();
        const g = this._gemm("custom_w", { nSplits: 8, accumulateSplits: true });
        g.setArguments(comp.temporalCompressed, cTBuffer, w, rank, n4, nFramesPadded);
        g.encode(encoder);
        this._submit(encoder);
        const [wValues, uvMean] = await readBuffers([
            [w, Float32Array, rank * n4],
            [this._correlation.stdCorrImgMean, Float32Array, nPixels],
        ]);
        // the products, squares and sums of the traces from their rows in c^T, in float64
        const getTraceProduct = (i, j) => {
            const [ci, cj] = [i * nFramesPadded, j * nFramesPadded];
            let product = 0;
            for (let t = 0; t < nFrames; t++) {
                product += cT[ci + t] * cT[cj + t];
            }
            return product;
        };
        const cSq = new Float64Array(n);
        const cSums = new Float64Array(n);
        for (let s = 0; s < n; s++) {
            for (let t = s * nFramesPadded; t < s * nFramesPadded + nFrames; t++) {
                cSq[s] += cT[t] * cT[t];
                cSums[s] += cT[t];
            }
        }
        const u = this._compressionResults.u;
        return fitAffineScales(footprints, u, wValues, n4, getTraceProduct, cSq, cSums, uvMean, nFrames, cNonneg);
    }

    /**
     * masknmf's peaks of the local correlation image (find_local_peaks_2d), the pixels of the superpixels in row-major
     * order, see local_peaks.wgsl
     */
    async _getSuperpixels(madCorrelationThreshold, minPeakDistance) {
        const [height, width] = this._compression.fovShape;
        const peaks = this._buffer("peaks", 4 * height * width);
        const shader = this._shader("local_peaks");
        setConstantsAndResources(
            shader,
            { height, width, radius: minPeakDistance, threshold: madCorrelationThreshold },
            { 0: this._getImageBuffer(), 1: peaks }
        );
        const encoder = this._newEncoder();
        shader.encode(encoder, ...dispatchGrid(Math.ceil((height * width) / 256)));
        this._submit(encoder);
        const isPeak = await readBuffer(peaks, Uint32Array, height * width);
        const pixels = [];
        isPeak.forEach((value, pixel) => {
            if (value !== 0) {
                pixels.push(pixel);
            }
        });
        if (pixels.length === 0) {
            throw new NoSignalsDetectedError(
                "No Signals passed correlation threshold. Lower the threshold or verify input data quality."
            );
        }
        return Uint32Array.from(pixels);
    }

    /**
     * masknmf's local correlation image of the residual of signals, or of U V without signals, with madThreshold and
     * sign, its traces detrended by detrender, a SplineDetrender of windowFrames frames, if given: that of all frames
     * (LocalCorrelationImage), or for a movie of more than windowFrames frames the largest value of each pixel over its
     * windows (WindowedCorrelationImage), with V, c and q1 of the frames of each window from their buffers on the GPU
     * (gather_columns.wgsl). reportWindows(done, nWindows), if given, gets the progress of the windows, see
     * WindowedCorrelationImage.compute
     */
    async _computeImage(madThreshold, sign, signals, detrender, reportWindows = null) {
        if (this._localCorrelation !== null) {
            // all frames in one window
            reportWindows?.(0, 1);
            await this._localCorrelation.compute(this._correlation.robustNoise, {
                madThreshold,
                sign,
                signals,
                detrender,
                onBand: reportWindows === null ? null : (band, nBands) => reportWindows(band / nBands, 1),
            });
            return;
        }
        const comp = this._compression;
        const window = this.windowFrames;
        const windowPadded = roundUp(window, 4);
        // the columns of the frames of the window from first of x [nRows, nFramesPadded] into out
        const gather = (key, x, nRows, first, out) => {
            const shader = this._shader("gather_columns", key);
            const columns = createBuffer(Uint32Array.from({ length: window }, (_, f) => first + f));
            setConstantsAndResources(
                shader,
                { n_rows: nRows, x_stride: comp.nFramesPadded, n_columns: window, n_out_cols: windowPadded },
                { 0: x, 1: columns, 2: out }
            );
            const encoder = this._newEncoder();
            shader.encode(encoder, Math.ceil(windowPadded / 256), ...dispatchGrid(nRows));
            this._submit(encoder);
            columns.destroy();
        };
        const writes = {
            writeV: (first, v) => gather("window_v", comp.temporalCompressed, comp.rank, first, v),
            writeC: (first, c) => gather("window_c", signals.buffers.temporalDemixed, signals.nSignals, first, c),
            writeQ1: (first, q1) => gather("window_q1", signals.buffers.ringRight, signals.ringRankPadded, first, q1),
        };
        const image = await this._windows.compute(writes, {
            madThreshold,
            sign,
            signals,
            detrender,
            onProgress: reportWindows,
        });
        this._windowImageBuffer?.destroy();
        this._windowImage = image;
        this._windowImageBuffer = createBuffer(image);
    }

    /** the buffer of the image of the last _computeImage [height * width] */
    _getImageBuffer() {
        return this._localCorrelation !== null ? this._localCorrelation.image : this._windowImageBuffer;
    }

    /** the image of the last _computeImage [height * width] */
    async _getImage() {
        if (this._localCorrelation !== null) {
            return this._localCorrelation.getImage();
        }
        return Float32Array.from(this._windowImage);
    }

    /**
     * new signals: those of signals (SignalBuffers or null), their a and c copied, followed by signals of one entry
     * each at pixels, their a and c 0, b 0, the groups of the support of a, without a ring term
     */
    _extendSignals(signals, pixels) {
        const comp = this._compression;
        const [height, width] = comp.fovShape;
        const nOld = signals === null ? 0 : signals.nSignals;
        const n = nOld + pixels.length;
        const oldPixels = signals === null ? new Uint32Array(0) : signals.structures.aPixels;
        const oldSignals = signals === null ? new Uint32Array(0) : getEntryGroups(signals.structures.aPtr);
        const aValues = createEmptyBuffer(4 * (oldPixels.length + pixels.length));
        const temporalDemixed = createEmptyBuffer(4 * n * comp.nFramesPadded);
        if (signals !== null) {
            const encoder = this._newEncoder();
            signals.encodeCopy(encoder, Uint32Array.from({ length: nOld }, (_, i) => i), aValues, temporalDemixed);
            this._submit(encoder);
        }
        const allPixels = new Uint32Array(oldPixels.length + pixels.length);
        allPixels.set(oldPixels);
        allPixels.set(pixels, oldPixels.length);
        const allSignals = new Uint32Array(allPixels.length);
        allSignals.set(oldSignals);
        allSignals.set(Uint32Array.from(pixels, (_, i) => nOld + i), oldSignals.length);
        return SignalBuffers.fromBuffers(
            comp,
            allPixels,
            allSignals,
            n,
            aValues,
            temporalDemixed,
            createEmptyBuffer(4 * height * width),
            { frameBatchSize: this._frameBatchSize }
        );
    }

    /**
     * masknmf's spatial_temporal_ini_uv: signals (SignalBuffers or null) followed by a one-pixel signal of value 1 and
     * trace 0 at each peak, updated by a temporal and then a spatial HALS update without a ring term, the groups of the
     * support of a, with masknmf's baseline b = x - a mean(c), x = U mean(V) - a mean(c) of the traces before the
     * updates.
     */
    _updateSuperpixels(signals, peaks) {
        const comp = this._compression;
        const [height, width] = comp.fovShape;
        const superpixels = this._extendSignals(signals, peaks);
        const n = superpixels.nSignals;
        const nOldEntries = signals === null ? 0 : signals.structures.aPixels.length;
        const b = superpixels.buffers;
        getDevice().queue.writeBuffer(b.aValues, 4 * nOldEntries, new Float32Array(peaks.length).fill(1));
        if (this._hals === null) {
            this._hals = new HALS(comp, superpixels);
        } else {
            this._hals.setSignals(superpixels);
        }

        const c = b.temporalDemixed;
        const sums = this._buffer("superpixel_sums", 4 * n);
        const x = this._buffer("superpixel_x", 4 * height * width);
        const encoder = this._newEncoder();
        this._encodeRowSums(encoder, "superpixel_sums", c, comp.nFramesPadded, 0, comp.nFrames, sums, n);
        this._encodeASpmv(encoder, superpixels, sums, this._correlation.stdCorrImgMean, x);
        this._encodeASpmv(encoder, superpixels, sums, x, b.b);
        this._hals.temporalUpdate(true, encoder);
        this._encodeRowSums(encoder, "superpixel_sums", c, comp.nFramesPadded, 0, comp.nFrames, sums, n);
        this._encodeASpmv(encoder, superpixels, sums, x, b.b);
        this._hals.spatialUpdate(encoder);
        this._submit(encoder);
        return superpixels;
    }

    /** out = x - a (sums / n_frames) for the a of signals, see a_spmv.wgsl */
    _encodeASpmv(encoder, signals, sums, x, out) {
        const comp = this._compression;
        const [height, width] = comp.fovShape;
        const b = signals.buffers;
        const shader = this._shader("a_spmv");
        setConstantsAndResources(
            shader,
            { n_pixels: height * width, n_frames: comp.nFrames },
            {
                0: b.pixelPtr,
                1: b.pixelEntries,
                2: b.pixelSignals,
                3: b.aValues,
                4: sums,
                5: x,
                6: out,
            }
        );
        shader.encode(encoder, ...dispatchGrid(Math.ceil((height * width) / 256)));
    }

    /**
     * masknmf's pure superpixels, of the superpixels after the first nOld signals of superpixels: successive
     * projection in each patch of patchSize pixels, from the products of their traces (trace_products.wgsl on the
     * pairs of each patch) and their sums, the L1 norms of the nonnegative traces.
     *
     * Returns the pure superpixels, indices of the superpixels, sorted.
     */
    async _selectPureSuperpixels(superpixels, nOld, peaks, patchSize, residualThreshold) {
        const comp = this._compression;
        const n = superpixels.nSignals;
        const c = superpixels.buffers.temporalDemixed;
        const [patches, patchPtr, members] = getPatches(peaks, comp.fovShape, patchSize);
        const [neighborPtr, neighbors] = getPatchPairs(patches, patchPtr, members);
        const products = this._buffer("superpixel_products", 4 * neighbors.length);
        const selfProducts = this._buffer("superpixel_self_products", 4 * n);
        const shader = this._shader("trace_products", "superpixels", { reductions: true });
        // the graph of all signals, the first nOld without pairs
        const graphPtr = new Uint32Array(nOld + neighborPtr.length);
        graphPtr.set(neighborPtr, nOld);
        setConstantsAndResources(
            shader,
            { n4: comp.nFramesPadded / 4 },
            {
                0: c,
                1: c,
                2: createBuffer(graphPtr),
                3: createBuffer(Uint32Array.from(neighbors, (j) => nOld + j)),
                4: products,
                5: selfProducts,
            }
        );
        shader.setUniform(6, new Uint32Array([n, 0, 0, 0]));
        const encoder = this._newEncoder();
        shader.encode(encoder, ...dispatchGrid(n));
        this._submit(encoder);
        const [productValues, selfProductValues, sums] = await readBuffers([
            [products, Float32Array, neighbors.length],
            [selfProducts, Float32Array, n],
            [this._buffer("superpixel_sums", 4 * n), Float32Array, n],
        ]);
        const pure = selectPureSuperpixels(
            patchPtr,
            members,
            neighborPtr,
            productValues,
            selfProductValues.subarray(nOld),
            sums.subarray(nOld),
            residualThreshold
        );
        if (pure.length === 0) {
            throw new NoSignalsDetectedError(
                "No pure superpixels passed the residual threshold. Lower the threshold or verify input data quality."
            );
        }
        return pure;
    }

    /**
     * A pass of masknmf's demix from signals (SignalBuffers), with its parameters: an async generator that yields each
     * iteration after it. b of signals is set to 0, as masknmf's static baseline is in its loop. The temporal update of
     * the last iteration is unconstrained. The random matrices of the ring model are drawn on the GPU from seed. The
     * pass starts from the ring term of signals and its rank with carryBackground, as masknmf's SignalDemixer.demix,
     * otherwise without a ring term. Every updateFrequency iterations the supports are updated (_updateSupports). With
     * maxSpeckleSize, the footprints are despeckled after the last iteration (_despeckle), then the ring term, if the
     * ring model runs, and c are updated once more, c unconstrained, and the signals whose trace is identically zero
     * are deleted. Then with reassignBackground, if the signals have a ring term, the part of it that the Laplacian
     * attributes to the signals moves into c, unconstrained (FluctuatingBaseline.reassignBackgroundToSignal), and out
     * of the ring term (FluctuatingBaseline.applyReassignmentBackgroundTerm). After the last iteration the generator
     * computes the outputs of the pass: the residual and background-to-signal correlation images and the global
     * residual correlation image, its traces detrended by detrender, a SplineDetrender of windowFrames frames, if
     * given. Not ported: denoise, which is a no-op in masknmf, and the refit of dilated supports after the last
     * iteration.
     */
    async *demix(
        signals,
        {
            maxiter = 25,
            supportThreshold = 0.9,
            deletionThreshold = 0.2,
            minBrightness = 1.0,
            ringModelStartPt = 0,
            backgroundDownsamplingFactor = 20,
            ringRadius = 10,
            mergeThreshold = 0.8,
            mergeOverlapThreshold = 0.4,
            updateFrequency = 4,
            cNonneg = true,
            reassignBackground = false,
            detrender = null,
            sign = "unconstrained",
            seed = 0,
            carryBackground = false,
            maxSpeckleSize = 3,
            speckleConnectivity = 8,
            speckleRelThreshold = 0.1,
        } = {}
    ) {
        if (!carryBackground && signals.ringRank > 0) {
            signals = this._withoutRingTerm(signals);
        }

        // masknmf's schedules
        let supportThresholds = supportThreshold;
        if (Array.isArray(supportThreshold)) {
            if (supportThreshold.length === 2) {
                supportThresholds = linspace(supportThreshold[0], supportThreshold[1], maxiter);
            } else if (supportThreshold.length !== maxiter) {
                throw new Error(`Length of list supportThreshold is not equal to maxiter, which is ${maxiter}`);
            }
        } else if (typeof supportThreshold === "number") {
            supportThresholds = new Array(maxiter).fill(supportThreshold);
        } else {
            throw new Error(`supportThreshold has invalid type: ${typeof supportThreshold}`);
        }
        const minBrightnessList =
            minBrightness === null ? new Array(maxiter).fill(null) : linspace(0, minBrightness, maxiter);

        // the start of the pass, masknmf's DemixingState and the start of its demix
        this._passDone = false;
        // the end of the pass writes the global residual correlation image over the image of initializeSignals
        this._initializationImage = null;
        const encoder = this._newEncoder();
        encoder.clearBuffer(signals.buffers.b);
        this._submit(encoder);
        const [factor, radius] = this._backgroundParameters ?? [];
        if (factor !== backgroundDownsamplingFactor || radius !== ringRadius) {
            this._background = new FluctuatingBaseline(this._compression, this._compressionResults.u, {
                downsamplingFactor: backgroundDownsamplingFactor,
                ringRadius,
            });
            this._backgroundParameters = [backgroundDownsamplingFactor, ringRadius];
        }
        this._setSignals(signals);
        this._backgroundRank = signals.ringRank > 0 ? signals.ringRank : null;
        // update uses seed and seed + 1 when it estimates the background rank
        let nextSeed = seed;

        let backgroundEnabled = false;
        // whether W and the uv norms of the last support update are those of the current c and ring term
        let supportsCurrent = false;
        for (let iteration = 0; iteration < maxiter; iteration++) {
            if (ringModelStartPt !== null && iteration >= ringModelStartPt) {
                backgroundEnabled = true;
            }
            if (backgroundEnabled) {
                await this._updateRingTerm(nextSeed);
                nextSeed += 2;
            }
            await this._updateSignals(cNonneg && iteration < maxiter - 1);
            supportsCurrent = false;
            if (updateFrequency && (iteration + 1) % updateFrequency === 0) {
                await this._updateSupports(
                    mergeThreshold,
                    mergeOverlapThreshold,
                    supportThresholds[iteration],
                    deletionThreshold,
                    minBrightnessList[iteration]
                );
                supportsCurrent = true;
            }
            yield iteration;
        }

        if (maxSpeckleSize) {
            // masknmf's despeckle_spatial and the refit after it: the ring term if the ring model runs, and c,
            // unconstrained. Its static baseline updates set b to 0
            await this._despeckle(maxSpeckleSize, speckleConnectivity, speckleRelThreshold);
            if (backgroundEnabled) {
                await this._updateRingTerm(nextSeed);
                nextSeed += 2;
            }
            const encoder = this._newEncoder();
            this._hals.temporalUpdate(false, encoder);
            this._submit(encoder);
            await this._deleteZeroTraces();
            supportsCurrent = false;
        }

        if (reassignBackground && this._signals.ringRank > 0) {
            const offset = Math.max(1, Math.floor(ringRadius / 2));
            const xQ1 = await this._background.reassignBackgroundToSignal(offset, false);
            this._background.applyReassignmentBackgroundTerm(xQ1);
            supportsCurrent = false;
        }

        // the outputs of the pass, with W for the last c and the uv norms for the last ring term: those of the support
        // update of the last iteration if it had one, its merges, deletions and expansion keep c and the ring term
        const final = this._signals;
        if (supportsCurrent) {
            this._correlation.updateResidual(final);
        } else {
            this._correlation.setUvNorms(final);
            this._correlation.updateResidual(final, new Uint32Array(0));
        }
        this._correlation.setBackgroundImages(final);
        await this._computeImage(1, sign, final, detrender);
        this._passDone = true;
    }

    /**
     * masknmf's despeckle_spatial: the signals without the entries of a that masknmf's despeckle drops, its zeros and
     * its small detached islands, with the same c, b and ring term
     */
    async _despeckle(maxSpeckleSize, connectivity, relThreshold) {
        this._setSignals(
            await despeckleSignals(
                this._compression,
                this._signals,
                maxSpeckleSize,
                connectivity,
                relThreshold,
                this._frameBatchSize
            )
        );
    }

    /**
     * masknmf's deletion after an unconstrained temporal update: of the signals whose trace is identically zero, as a
     * trace fit to the compression centered over the frames can sum to 0
     */
    async _deleteZeroTraces() {
        const { nFrames, nFramesPadded } = this._compression;
        const signals = this._signals;
        const c = await readBuffer(signals.buffers.temporalDemixed, Float32Array, signals.nSignals * nFramesPadded);
        const keep = [];
        for (let s = 0; s < signals.nSignals; s++) {
            if (c.subarray(s * nFramesPadded, s * nFramesPadded + nFrames).some((value) => value !== 0)) {
                keep.push(s);
            }
        }
        this._keepSignals(Uint32Array.from(keep));
    }

    /**
     * masknmf's merge_signals and support_update_routine. The ring term is the one of this iteration for both of its
     * residual correlation images, merges and deletions keep it.
     */
    async _updateSupports(mergeThreshold, mergeOverlapThreshold, supportThreshold, deletionThreshold, minBrightness) {
        const correlation = this._correlation;
        correlation.setUvNorms(this._signals);
        const pairs = await correlation.getMergePairs(this._signals, mergeThreshold, mergeOverlapThreshold);
        let [signals, preserved] = await this._merger.merge(this._signals, pairs);
        correlation.updateResidual(signals, preserved);
        const keep = await correlation.getSignalsToKeep(deletionThreshold, minBrightness);
        // masknmf estimates the background rank again after a deletion test with minBrightness
        if (minBrightness !== null) {
            this._backgroundRank = null;
        }
        if (keep.length < signals.nSignals) {
            signals = signals.indexSelect(keep, { frameBatchSize: this._frameBatchSize });
            correlation.updateResidual(signals, keep);
        }
        this._setSignals(await correlation.expandMasks(supportThreshold, this._frameBatchSize));
    }

    /** signals with the buffers of a, c and b of signals, without a ring term */
    _withoutRingTerm(signals) {
        const s = signals.structures;
        const b = signals.buffers;
        return SignalBuffers.fromBuffers(
            this._compression,
            s.aPixels,
            getEntryGroups(s.aPtr),
            signals.nSignals,
            b.aValues,
            b.temporalDemixed,
            b.b,
            { frameBatchSize: this._frameBatchSize }
        );
    }

    /** the signals of the HALS updates and the ring model */
    _setSignals(signals) {
        this._signals = signals;
        if (this._hals === null) {
            this._hals = new HALS(this._compression, signals);
        } else {
            this._hals.setSignals(signals);
        }
        this._background.setSignals(signals);
    }

    /** masknmf's fluctuating_baseline_update, which estimates the background rank when it is null */
    async _updateRingTerm(seed) {
        const signals = this._signals;
        const ringLeft = signals.buffers.ringLeft;
        this._backgroundRank = await this._background.update(this._backgroundRank, seed);
        // the ring term is in new buffers when its padded rank changed
        if (signals.buffers.ringLeft !== ringLeft) {
            this._hals.setSignals(signals);
        }
    }

    /**
     * masknmf's spatial and temporal updates, each followed by the deletion of the signals whose a or c is 0. The
     * temporal update is recorded while the spatial one runs, and again after a deletion. A trace that can be negative
     * can sum to 0: after an unconstrained temporal update, the test is that of _deleteZeroTraces.
     */
    async _updateSignals(cNonneg) {
        let encoder = this._newEncoder();
        this._hals.spatialUpdate(encoder);
        const aSums = this._encodeASums(encoder);
        this._submit(encoder);
        encoder = this._newEncoder();
        this._hals.temporalUpdate(cNonneg, encoder);
        let cSums = this._encodeCSums(encoder);
        if (await this._deleteZeroSignals(aSums)) {
            encoder = this._newEncoder();
            this._hals.temporalUpdate(cNonneg, encoder);
            cSums = this._encodeCSums(encoder);
        }
        this._submit(encoder);
        if (cNonneg) {
            await this._deleteZeroSignals(cSums);
        } else {
            await this._deleteZeroTraces();
        }
    }

    /** masknmf's a^T 1 of the signals, see a_spmm_t.wgsl */
    _encodeASums(encoder) {
        const [height, width] = this._compression.fovShape;
        const signals = this._signals;
        const b = signals.buffers;
        const sums = this._buffer("a_sums", 4 * signals.nSignals);
        const shader = this._shader("a_spmm_t", "a_sums");
        setConstantsAndResources(
            shader,
            { n_pixels: height * width, n_j: 1 },
            { 0: b.aPtr, 1: b.aPixels, 2: b.aValues, 3: this._ones, 4: sums }
        );
        shader.setUniform(5, new Uint32Array([signals.nSignals, 0, 0, 0]));
        shader.encode(encoder, 1, signals.nSignals);
        return sums;
    }

    /** masknmf's sums of the traces over the frames */
    _encodeCSums(encoder) {
        const comp = this._compression;
        const signals = this._signals;
        const sums = this._buffer("c_sums", 4 * signals.nSignals);
        const c = signals.buffers.temporalDemixed;
        this._encodeRowSums(encoder, "c_sums", c, comp.nFramesPadded, 0, comp.nFrames, sums, signals.nSignals);
        return sums;
    }

    /**
     * masknmf's delete_comp of the signals whose sums are 0 and its update_hals_scheduler. Returns whether signals were
     * deleted.
     */
    async _deleteZeroSignals(sums) {
        const values = await readBuffer(sums, Float32Array, this._signals.nSignals);
        const keep = [];
        values.forEach((value, signal) => {
            if (value !== 0) {
                keep.push(signal);
            }
        });
        return this._keepSignals(Uint32Array.from(keep));
    }

    /**
     * masknmf's delete_comp of the signals not in keep, sorted indices, and its update_hals_scheduler. Returns whether
     * signals were deleted.
     */
    _keepSignals(keep) {
        const signals = this._signals;
        if (keep.length === signals.nSignals) {
            return false;
        }
        if (keep.length === 0) {
            throw new Error("All Components are slated to be deleted");
        }
        this._setSignals(signals.indexSelect(keep, { frameBatchSize: this._frameBatchSize }));
        return true;
    }

    /** the signals of the current iteration of demix, new ones after each change of the signals */
    get signals() {
        return this._signals;
    }

    /** masknmf's background rank, null until the ring model estimates it */
    get backgroundRank() {
        return this._backgroundRank;
    }

    /**
     * [the local correlation image [height * width] of the last initializeSignals, the pixels of its superpixels, the
     * pixels of its pure superpixels], row-major. null before the first initialization.
     */
    getSuperpixels() {
        return this._superpixels;
    }

    /** masknmf's DemixingResults of the last pass of demix, see getDemixingResults */
    async getResults() {
        if (!this._passDone) {
            throw new Error("getResults needs a finished pass of demix");
        }
        return getDemixingResults(this._compressionResults, this._signals, this._correlation, await this._getImage());
    }

    /**
     * frees the buffers by name, and those of the windows of the local correlation images and of their image, now, see
     * GPUComputation.destroy
     */
    destroy() {
        this._windows?.destroy();
        this._windowImageBuffer?.destroy();
        this._windowImageBuffer = null;
        super.destroy();
    }
}
