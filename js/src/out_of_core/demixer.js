// masknmf's demixing of an out-of-core compression, with V read from its file in chunks of frames: OutOfCoreDemixer, as
// python/w_fastophys/out_of_core/_demixer.py.

import { measureDeviceMemory } from "../compress/compressor.js";
import { bincount, getEntryGroups, getPointers, linspace, pairwiseSum } from "../core/arrays.js";
import { MAX_ENVELOPE_BYTES } from "../core/detrender.js";
import {
    GPUComputation,
    UPLOAD_CHUNK_BYTES,
    UploadPool,
    createBuffer,
    createEmptyBuffer,
    createReadbackBuffer,
    dispatchGrid,
    encodeReadback,
    getDevice,
    getReadbackBytes,
    pollUntil,
    readBuffer,
    readBuffers,
    roundUp,
    setConstantsAndResources,
    writeBuffer,
} from "../core/gpu.js";
import { CorrelationImages } from "../demix/correlation.js";
import { DEMIXER_SHADERS, NoSignalsDetectedError, despeckleSignals, fitAffineScales } from "../demix/demixer.js";
import { HALS, SignalBuffers } from "../demix/hals.js";
import { SignalMerger } from "../demix/merge.js";
import { getDemixingResults } from "../demix/results.js";
import { getPatchPairs, getPatches, selectPureSuperpixels } from "../demix/superpixels.js";
import { OutOfCoreFluctuatingBaseline, RING_CHUNK_VALUES } from "./background.js";
import { OUT_OF_CORE_DETRENDER_SHADERS } from "./detrender.js";
import { destroySpatialBuffers, getSpatialBuffers } from "./filters.js";
import { OutOfCoreSignalBuffers } from "./frames.js";
import { OUT_OF_CORE_LOCAL_CORRELATION_SHADERS, OutOfCoreLocalCorrelationImage } from "./local_correlation.js";
import { GpuSums, addFloat64ToSums, addToSums } from "./sums.js";

// the WGSL files of OutOfCoreDemixer, with those of its local correlation images and of their detrender, for
// preloadShaders
export const OUT_OF_CORE_DEMIXER_SHADERS = [
    ...new Set([
        ...DEMIXER_SHADERS,
        ...OUT_OF_CORE_LOCAL_CORRELATION_SHADERS,
        ...OUT_OF_CORE_DETRENDER_SHADERS,
        "out_of_core/add_into.wgsl",
        "out_of_core/normal_frames.wgsl",
        "out_of_core/subtract_ring.wgsl",
        "out_of_core/superpixel_traces.wgsl",
        "out_of_core/v_columns.wgsl",
    ]),
];

// the frames of the windows of the local correlation image of an initialization, which overlap by half
export const WINDOW_FRAMES = 10000;
// the bytes of V of a chunk of frames by default
const CHUNK_BYTES = 2 ** 26;
// the part of the free GPU memory, less the estimated buffers that the steps make later, that the chunks of V that stay
// on the GPU take, and the bytes that it leaves free besides
const RESIDENT_PART = 0.8;
const RESIDENT_MARGIN_BYTES = 2 ** 29;

/**
 * the first frames of the windows of windowFrames frames every windowFrames / 2 frames, the last one ending at the last
 * frame, as get_window_starts of the Python version
 */
export function getWindowStarts(nFrames, windowFrames) {
    if (nFrames <= windowFrames) {
        return [0];
    }
    const starts = [];
    for (let first = 0; first <= nFrames - windowFrames; first += Math.floor(windowFrames / 2)) {
        starts.push(first);
    }
    if (starts.at(-1) + windowFrames !== nFrames) {
        starts.push(nFrames - windowFrames);
    }
    return starts;
}

/** the values of x at indices, a typed array of the type of x */
function take(x, indices) {
    return x.constructor.from(indices, (i) => x[i]);
}

/** the columns indices of x [nRows, nCols], row-major, as numpy's x[:, indices]: [nRows, indices.length] */
function takeColumns(x, nCols, indices) {
    const nRows = x.length / nCols;
    const m = indices.length;
    const out = new x.constructor(nRows * m);
    for (let r = 0; r < nRows; r++) {
        for (let j = 0; j < m; j++) {
            out[r * m + j] = x[r * nCols + indices[j]];
        }
    }
    return out;
}

/** the rows indices of x [*, nCols], row-major: [indices.length, nCols] */
function takeRows(x, nCols, indices) {
    const out = new x.constructor(indices.length * nCols);
    indices.forEach((i, k) => out.set(x.subarray(i * nCols, (i + 1) * nCols), k * nCols));
    return out;
}

/**
 * Sums over all frames of the traces c of signals: their sums [n] and max |c| [n], their means and the norms of c less
 * the mean [n] and the sums of the standardized traces c~ [n] (standardize.wgsl), V c [rank, n] and c c^T [n, n], and
 * with a ring term c q1^T [n, ringRankPadded], Float64Arrays, row-major. As TraceSums of the Python version.
 */
export class TraceSums {
    constructor(sums, maxAbs, vc, cc, { means = null, norms = null, tildeSums = null, cq = null } = {}) {
        Object.assign(this, { sums, maxAbs, vc, cc, means, norms, tildeSums, cq });
    }

    /** the number of signals */
    get n() {
        return this.sums.length;
    }

    /** the sums of the signals indices */
    select(indices) {
        const n = this.n;
        const pick = (x) => (x === null ? null : take(x, indices));
        const cc = new Float64Array(indices.length * indices.length);
        indices.forEach((i, a) => indices.forEach((j, b) => (cc[a * indices.length + b] = this.cc[i * n + j])));
        const vc = takeColumns(this.vc, n, indices);
        return new TraceSums(take(this.sums, indices), take(this.maxAbs, indices), vc, cc, {
            means: pick(this.means),
            norms: pick(this.norms),
            tildeSums: pick(this.tildeSums),
            cq: this.cq === null ? null : takeRows(this.cq, this.cq.length / n, indices),
        });
    }
}

/**
 * The CorrelationImages of a movie of chunk frames whose V each chunk overwrites (OutOfCoreDemixer), over all nFrames
 * frames: the Gram matrices of the cells summed over the chunks of readChunks, an async generator that writes V of
 * each chunk into the buffer of the movie, and vSums, the row sums of V over all frames. Their standardized traces, W
 * and the products of the traces come from the sums traceSums of the signals, as masknmf's formulas give them from the
 * frames: c~ = (c - m) / |c - m|, W = V c~ = (V c - V 1 m) / |c - m|, c_s . c~_i = (c_s . c_i - m_i sum(c_s)) /
 * |c_i - m_i|, 0 where the norm is 0. The products with the ring term q1 come from ringSums, V q1^T, q1 q1^T and q1 1,
 * and from c q1^T of traceSums: c~ q1^T = (c q1^T - m (q1 1)^T) / |c - m|. As OutOfCoreCorrelationImages of the Python
 * version.
 */
export class OutOfCoreCorrelationImages extends CorrelationImages {
    constructor(compression, nFrames, readChunks, vSums) {
        super(compression);
        this._allFrames = nFrames;
        this._readChunks = readChunks;
        this._allVSums = vSums;
        // the sums of the current signals (TraceSums) and of the current ring term ({ vQ1, q1Gram, q1Sums })
        this.traceSums = null;
        this.ringSums = null;
    }

    get nFrames() {
        return this._allFrames;
    }

    async _encodeVGram() {
        const comp = this._compression;
        const v = comp.temporalCompressed;
        const nFramesPadded = comp.nFramesPadded;
        const gram = this._buffer("chunk_gram", 4 * this._gramSize);
        const total = new Float64Array(this._gramSize);
        for await (const _ of this._readChunks()) {
            const encoder = this._newEncoder();
            this._encodeCellGram(encoder, "v", v, v, nFramesPadded, nFramesPadded, gram, true);
            this._submit(encoder);
            addToSums(total, await readBuffer(gram, Float32Array, this._gramSize));
        }
        writeBuffer(this._gram, Float32Array.from(total));
        writeBuffer(this._vSums, Float32Array.from(this._allVSums));
    }

    _encodeStandardize(encoder, signals) {
        const sums = this.traceSums;
        const n = signals.nSignals;
        const stats = this._buffer("stats", 16 * n);
        const maxAbs = this._buffer("max_abs", 4 * n);
        const values = new Float32Array(4 * n);
        for (let i = 0; i < n; i++) {
            values.set([sums.means[i], sums.norms[i], sums.tildeSums[i], sums.sums[i]], 4 * i);
        }
        writeBuffer(stats, values);
        writeBuffer(maxAbs, Float32Array.from(sums.maxAbs));
        return [null, stats, maxAbs];
    }

    _encodeW(encoder, key, cTilde, signalIndices, out) {
        const sums = this.traceSums;
        const rank = this._compression.rank;
        const n = sums.n;
        const m = signalIndices.length;
        const m4 = roundUp(m, 4);
        const w = new Float32Array(rank * m4);
        signalIndices.forEach((signal, j) => {
            const norm = sums.norms[signal];
            if (norm === 0) {
                return;
            }
            const mean = sums.means[signal];
            for (let r = 0; r < rank; r++) {
                w[r * m4 + j] = (sums.vc[r * n + signal] - this._allVSums[r] * mean) / norm;
            }
        });
        writeBuffer(out, w);
    }

    _encodeTraceProducts(encoder, key, signals, cTilde, graph, graphBuffers, products, selfProducts) {
        const [neighborPtr, neighbors] = graph;
        const sums = this.traceSums;
        const n = signals.nSignals;
        const values = new Float32Array(neighbors.length);
        for (let i = 0; i < n; i++) {
            const norm = sums.norms[i];
            for (let e = neighborPtr[i]; e < neighborPtr[i + 1]; e++) {
                const s = neighbors[e];
                values[e] = norm === 0 ? 0 : (sums.cc[s * n + i] - sums.means[i] * sums.sums[s]) / norm;
            }
        }
        if (neighbors.length > 0) {
            writeBuffer(products, values);
        }
        if (selfProducts !== null) {
            const diagonal = Float32Array.from({ length: n }, (_, i) =>
                sums.norms[i] === 0 ? 0 : (sums.cc[i * n + i] - sums.means[i] * sums.sums[i]) / sums.norms[i]
            );
            writeBuffer(selfProducts, diagonal);
        }
    }

    /** the sums values, float32, into the buffer name */
    _writeSums(name, values) {
        const buffer = this._buffer(name, 4 * values.length);
        writeBuffer(buffer, Float32Array.from(values));
        return buffer;
    }

    _encodeVQ1() {
        return this._writeSums("x", this.ringSums.vQ1);
    }

    _encodeQ1Gram() {
        return this._writeSums("h", this.ringSums.q1Gram);
    }

    _encodeQ1Sums(encoder, signals) {
        const q1Sums = new Float64Array(4 * signals.ringRankPadded);
        q1Sums.set(this.ringSums.q1Sums);
        return this._writeSums("q1_sums", q1Sums);
    }

    _encodeCQ1(encoder, cTilde, signals) {
        const sums = this.traceSums;
        const n = signals.nSignals;
        const rrp = signals.ringRankPadded;
        const q1Sums = this.ringSums.q1Sums;
        const cQ1 = new Float64Array(roundUp(n, 4) * rrp);
        for (let i = 0; i < n; i++) {
            const norm = sums.norms[i];
            if (norm !== 0) {
                for (let r = 0; r < rrp; r++) {
                    cQ1[i * rrp + r] = (sums.cq[i * rrp + r] - sums.means[i] * q1Sums[r]) / norm;
                }
            }
        }
        return this._writeSums("c_q1", cQ1);
    }
}

/**
 * The SignalMerger of OutOfCoreDemixer, its rank-1 fits by fit(signals, components, unions, entries) over all frames,
 * as OutOfCoreMerger of the Python version
 */
export class OutOfCoreMerger extends SignalMerger {
    constructor(compression, frameBatchSize, fit) {
        super(compression, frameBatchSize);
        this._fitFrames = fit;
    }

    _fit(signals, components, unions, entries) {
        return this._fitFrames(signals, components, unions, entries);
    }
}

/**
 * masknmf's demixing (InitializingState, DemixingState) of an out-of-core compression (OutOfCoreCompression), V read
 * from its file in chunks of chunkFrames frames, by default chunks of CHUNK_BYTES of V, the traces and the ring term in
 * the memory of the page. The first chunks of V stay on the GPU after their first read, as many as fit
 * (_getResidentChunks); the others go to the GPU as the rows of the file, and v_columns.wgsl selects their columns,
 * offsets and transposes them. initializeSignals finds new signals, before the first pass from the largest value of
 * each pixel over the local correlation images of windows of windowFrames frames that overlap by half, each as the
 * Demixer computes it for a movie of these frames (getCorrelationImage), after a pass from those of the residual of
 * its signals; its other steps use all frames. initializeSignalsCustom fits given signals. demix runs a pass from
 * initial signals, whose outputs getResults gives. As OutOfCoreDemixer of the Python version.
 *
 * Signals of this demixer (OutOfCoreSignals) are objects { aPixels, aSignals, aValues, nSignals, c }: the entries of a
 * sorted by (signal, pixel), and the trace of each signal, a Float32Array of n_frames values.
 */
export class OutOfCoreDemixer extends GPUComputation {
    /**
     * compression: OutOfCoreCompression. windowFrames: the frames of the windows of the local correlation image, at
     * most the frames of the compression. chunkFrames: the frames of V read at once. frameBatchSize: masknmf's
     * frame_batch_size (SignalDemixer's default), the max number of signals of a group
     */
    constructor(compression, { windowFrames = WINDOW_FRAMES, chunkFrames = null, frameBatchSize = 5000 } = {}) {
        super();
        const nFrames = compression.shape[0];
        this._compression = compression;
        this.windowFrames = Math.min(windowFrames, nFrames);
        chunkFrames ??= Math.max(64, Math.floor(CHUNK_BYTES / (4 * compression.rank) / 4) * 4);
        this._chunkFrames = Math.min(chunkFrames, nFrames);
        this._frameBatchSize = frameBatchSize;
        // the columns of the file of V and their offsets for v_columns.wgsl, the chunks of V that stay on the GPU by
        // index, their most number, set at the first read, the reads of the rows of the file of V of the next chunk,
        // { first, pieces } with the pieces of _readPieces, the buffers of the reads of pieces that are free, and the
        // mapped buffers of the uploads of the rows, c, q1 and q1^T of the chunks, at most two chunks of rows: these
        // buffers take GPU memory on the RTX A1000, where the demixing of a movie of 100,000 frames ran out of it with
        // 48 MiB more of them
        this._vColumns = createBuffer(Uint32Array.from(compression.vColumns));
        this._vOffsets = createBuffer(Float32Array.from(compression.vOffsets ?? new Float32Array(compression.rank)));
        this._resident = new Map();
        this._nResident = null;
        this._prefetched = null;
        this._readBuffers = [];
        this._uploads = new UploadPool(2 * 4 * this._chunkFrames * compression.vFileColumns);
        // the buffers of the readbacks of _readInChunks that are not in use, for the next chunks, and the sums over the
        // chunks of the read of V and c of the temporal update of HALS (_readTraces) on the GPU
        this._staging = [];
        this._traceSums = new GpuSums();
        // c Omega of the random matrices of Y of the read of _readTraces before a support update, for the correction of
        // Y after it (_correctNextY): { rows: the rows of c of the signals, products: a Map of key to c Omega }
        this._yTraces = null;
        // U, its local projector and the images on the GPU without V, for movies of the frames of windows and chunks
        this._spatial = getSpatialBuffers(compression);
        // the movie of a chunk of frames, whose buffer of V each chunk overwrites
        this._movie = this._spatial.withTemporal(
            this._buffer("v", 4 * compression.rank * roundUp(this._chunkFrames, 4)),
            compression.meanImage,
            compression.noiseStdImage,
            this._chunkFrames
        );
        // the mean of the rows of V over all frames, float64, from the reads of the windows or of a custom
        // initialization, that from the windows, and the robust noise term of each window by its first frame
        this._vMean = null;
        this._windowVMean = null;
        this._windowNoise = new Map();
        // the movie of windowFrames frames of getCorrelationImage and its local correlation image, made at the first
        // use
        this._windowMovie = null;
        this._windowLocal = null;
        // the local correlation image, the peaks and the pure superpixels of the last initializeSignals
        this._superpixels = null;
        // whether the outputs of the last pass of demix are computed, and its global residual correlation image, which
        // getResidualImage computes with the sign of the pass
        this._passDone = false;
        this._residualImage = null;
        this._residualSign = null;
        // the signals of demix, their traces in the rows rows of c [cRows, n_frames], a signal per row, the rows in
        // use, and the steps of demix: the ring model of the downsampling factor and ring radius of the last pass, the
        // background rank, q1 of the ring term [n_frames, q1Stride] and the sums of q1 of the last ring update
        this._signals = null;
        this.rows = null;
        this._c = null;
        this._cRows = 0;
        this._nRows = 0;
        // the values of c of a chunk for its buffer (_writeC), and those of q1 and q1^T for theirs (_writeQ1)
        this._cChunk = null;
        this._q1Chunks = null;
        this._hals = null;
        this._correlation = null;
        this._merger = null;
        this._background = null;
        this._backgroundParameters = null;
        this._backgroundRank = null;
        this._ringSums = null;
        this._q1 = null;
        this._q1Stride = 0;
        this._merged = null;
        this._nextSeed = 0;
    }

    /**
     * masknmf's superpixel initialization (InitializingState._initialize_signals_superpixels, superpixel_init), as
     * Demixer.initializeSignals, of U V before the first pass, or of the residual of the signals of the last pass of
     * demix, with their ring term if carryBackground. The peaks above madCorrelationThreshold of the local correlation
     * image of getCorrelationImage with madThreshold, sign and detrender, the max of their windows of minPeakDistance
     * pixels around them, are one-pixel signals, updated with the signals by one temporal and one spatial HALS update
     * over all frames (spatial_temporal_ini_uv). Of them the pure superpixels of each patch of patchSize pixels are
     * selected by successive projection with residualThreshold, from the products of their traces over all frames.
     * onProgress(what), if given, is called once the peaks are found.
     *
     * Returns the signals, unchanged, followed by the pure superpixels, their traces in the memory of the page, without
     * a ring term: demix starts without one. The signals of the demixer do not change. Throws NoSignalsDetectedError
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
        const parameters = [madThreshold, madCorrelationThreshold, minPeakDistance, residualThreshold, patchSize];
        if (this._signals !== null) {
            return this._initializeOnResidual(...parameters, detrender, sign, carryBackground, onProgress);
        }
        const comp = this._compression;
        const [nFrames, height, width] = comp.shape;
        const image = await this.getCorrelationImage(madThreshold, sign, detrender);
        const peaks = await this._findPeaks(image, madCorrelationThreshold, minPeakDistance);
        onProgress?.("the pure superpixels");
        const [patches, patchPtr, members] = getPatches(peaks, [height, width], patchSize);
        const [neighborPtr, neighbors] = getPatchPairs(patches, patchPtr, members);
        const rows = this._getURows(peaks);
        const baselines = Float64Array.from({ length: peaks.length }, (_, k) => {
            let sum = 0;
            for (let e = rows.indptr[k]; e < rows.indptr[k + 1]; e++) {
                sum += rows.data[e] * this._vMean[rows.indices[e]];
            }
            return sum;
        });
        const traces = new Float32Array(nFrames * peaks.length);
        const [sums, selfProducts, pairProducts, vProducts] = await this._getSuperpixelSums(
            rows,
            Float32Array.from(baselines),
            neighborPtr,
            neighbors,
            traces
        );

        // masknmf's spatial HALS update (spatial_update_hals) of the values 1 with the traces c, with the baseline
        // b = U mean(V) - mean(c) after the temporal update: a = max(1 + U V c / |c|^2 - c^T c / |c|^2 - b sum(c) /
        // |c|^2, 0), as each signal is the only one at its pixel
        const a = Float32Array.from({ length: peaks.length }, (_, k) => {
            let weighted = 0;
            for (let e = rows.indptr[k]; e < rows.indptr[k + 1]; e++) {
                weighted += rows.data[e] * vProducts[e];
            }
            const term1 = weighted / selfProducts[k];
            const term2 = selfProducts[k] / selfProducts[k];
            const b = baselines[k] - sums[k] / nFrames;
            return Math.max(1.0 + term1 - term2 - b * (sums[k] / selfProducts[k]), 0.0);
        });
        const pure = selectPureSuperpixels(
            patchPtr,
            members,
            neighborPtr,
            pairProducts,
            selfProducts,
            sums,
            residualThreshold
        );
        if (pure.length === 0) {
            throw new NoSignalsDetectedError(
                "No pure superpixels passed the residual threshold. Lower the threshold or verify input data quality."
            );
        }
        const purePeaks = take(peaks, pure);
        this._superpixels = [image, peaks, purePeaks];
        return {
            aPixels: purePeaks,
            aSignals: Uint32Array.from(pure, (_, i) => i),
            aValues: take(a, pure),
            nSignals: pure.length,
            c: getRows(traces, nFrames, pure),
        };
    }

    /**
     * initializeSignals after a pass, as Demixer.initializeSignals: the local correlation image of the residual of the
     * signals, with their ring term if carryBackground, then masknmf's spatial_temporal_ini_uv without a ring term of
     * the signals followed by a one-pixel signal of value 1 and trace 0 at each peak, with masknmf's baseline
     * b = x - a mean(c), x = U mean(V) - a mean(c) of the traces before the updates: one read of V and c for the
     * temporal update and the sums of the spatial update and of the pure superpixels, which keeps the traces, then the
     * spatial update
     */
    async _initializeOnResidual(
        madThreshold,
        madCorrelationThreshold,
        minPeakDistance,
        residualThreshold,
        patchSize,
        detrender,
        sign,
        carryBackground,
        onProgress
    ) {
        const comp = this._compression;
        const [nFrames, height, width] = comp.shape;
        const nPixels = height * width;
        const nPadded = roundUp(this._chunkFrames, 4);
        const old = this._signals;
        const nOld = old.nSignals;
        const oldPixels = Uint32Array.from(old.structures.aPixels);
        const oldEntrySignals = getEntryGroups(old.structures.aPtr);
        const oldValues = await readBuffer(old.buffers.aValues, Float32Array, oldPixels.length);
        const withoutRing = SignalBuffers.fromBuffers(
            this._movie,
            oldPixels,
            oldEntrySignals,
            nOld,
            old.buffers.aValues,
            old.buffers.temporalDemixed,
            old.buffers.b,
            { frameBatchSize: this._frameBatchSize }
        );
        const imageSignals = carryBackground ? old : withoutRing;
        const image = await this.getCorrelationImage(madThreshold, sign, detrender, imageSignals);
        const peaks = await this._findPeaks(image, madCorrelationThreshold, minPeakDistance);
        onProgress?.("the pure superpixels");
        const n = nOld + peaks.length;
        const pixels = new Uint32Array(n - nOld + oldPixels.length);
        pixels.set(oldPixels);
        pixels.set(peaks, oldPixels.length);
        const entrySignals = new Uint32Array(pixels.length);
        entrySignals.set(oldEntrySignals);
        entrySignals.set(Uint32Array.from(peaks, (_, i) => nOld + i), oldPixels.length);
        const values = new Float32Array(pixels.length);
        values.set(oldValues);
        values.fill(1, oldPixels.length);
        const superpixels = SignalBuffers.fromBuffers(
            this._movie,
            pixels,
            entrySignals,
            n,
            createBuffer(values),
            createEmptyBuffer(4 * n * nPadded),
            createEmptyBuffer(4 * nPixels),
            { frameBatchSize: this._frameBatchSize }
        );
        this._hals.setSignals(superpixels);

        // x and b from the sums of the traces before the updates, those of the pass and zeros: a (sums / n_frames)
        // summed at each pixel in the order of the signals, as scipy's product
        const oldSums = new Float64Array(n);
        oldSums.set(this._correlation.traceSums.sums);
        const getAMeans = (sums) => {
            const product = new Float64Array(nPixels);
            for (let e = 0; e < pixels.length; e++) {
                product[pixels[e]] += values[e] * (sums[entrySignals[e]] / nFrames);
            }
            return product;
        };
        const uvMean = this._getUVMean();
        const oldMeans = getAMeans(oldSums);
        const x = uvMean.map((value, p) => value - oldMeans[p]);
        const getB = (sums) => {
            const means = getAMeans(sums);
            return Float32Array.from(x, (value, p) => value - means[p]);
        };
        writeBuffer(superpixels.buffers.b, getB(oldSums));

        // one read: the temporal update, the sums of the spatial update, the sums of the traces and the products of
        // those of the peaks of each patch (trace_products.wgsl, the signals before them without pairs). traces gets
        // the traces of the signals, unchanged, then the new ones of the peaks
        const [patches, patchPtr, members] = getPatches(peaks, [height, width], patchSize);
        const [neighborPtr, neighbors] = getPatchPairs(patches, patchPtr, members);
        const graphPtr = new Uint32Array(nOld + neighborPtr.length);
        graphPtr.set(neighborPtr, nOld);
        const products = this._shader("trace_products", "superpixels", { reductions: true });
        setConstantsAndResources(
            products,
            { n4: nPadded / 4 },
            {
                0: superpixels.buffers.temporalDemixed,
                1: superpixels.buffers.temporalDemixed,
                2: createBuffer(graphPtr),
                3: createBuffer(Uint32Array.from(neighbors, (j) => nOld + j)),
                4: this._buffer("pair_products", 4 * neighbors.length),
                5: this._buffer("self_products", 4 * n),
            }
        );
        products.setUniform(6, new Uint32Array([n, 0, 0, 0]));
        const traces = new Float32Array(nFrames * n);
        const s = superpixels.structures;
        const sizes = { cSum: n, cSq: n, gram: s.neighbors.length, diff: s.nPairValues };
        const sums = Object.fromEntries(Object.entries(sizes).map(([name, size]) => [name, new Float64Array(size)]));
        const sumNames = Object.keys(sizes).filter((name) => sizes[name] > 0);
        const cSums = new Float64Array(n);
        const pairProducts = new Float64Array(neighbors.length);
        const selfProducts = new Float64Array(n);
        const ones = this._buffer("ones", 4 * n);
        writeBuffer(ones, new Float32Array(n).fill(1));
        const c = new Float32Array(n * nPadded);
        for (let first = 0; first < nFrames; first += this._chunkFrames) {
            const last = Math.min(first + this._chunkFrames, nFrames);
            await this._writeV(first, last);
            c.fill(0);
            for (let i = 0; i < nOld; i++) {
                const start = this.rows[i] * nFrames;
                c.set(this._c.subarray(start + first, start + last), i * nPadded);
            }
            writeBuffer(superpixels.buffers.temporalDemixed, c);
            const encoder = this._newEncoder();
            this._hals.temporalUpdate(true, encoder);
            this._hals.encodeSpatialSums(encoder, ones);
            products.encode(encoder, ...dispatchGrid(n));
            this._submit(encoder);
            this._prefetchV(last);
            // c and the sums of the chunk in one transfer
            const reads = [
                [superpixels.buffers.temporalDemixed, Float32Array, n * nPadded],
                ...sumNames.map((name) => [this._hals.spatialSums[name], Float32Array, sizes[name]]),
            ];
            if (neighbors.length > 0) {
                reads.push([this._buffers.get("pair_products"), Float32Array, neighbors.length]);
            }
            reads.push([this._buffers.get("self_products"), Float32Array, n]);
            const results = await readBuffers(reads);
            const newC = results[0];
            for (let i = 0; i < n; i++) {
                const source = i < nOld ? c : newC;
                traces.set(source.subarray(i * nPadded, i * nPadded + last - first), i * nFrames + first);
            }
            for (let i = 0; i < n; i++) {
                cSums[i] += pairwiseSum(newC, i * nPadded, last - first);
            }
            sumNames.forEach((name, k) => addToSums(sums[name], results[1 + k]));
            if (neighbors.length > 0) {
                addToSums(pairProducts, results[1 + sumNames.length]);
            }
            addToSums(selfProducts, results.at(-1));
        }

        // the spatial update with b from the new traces, then the pure superpixels
        writeBuffer(superpixels.buffers.b, getB(cSums));
        this._spatialUpdate(sums, superpixels);
        const newValues = await readBuffer(superpixels.buffers.aValues, Float32Array, pixels.length);
        const pure = selectPureSuperpixels(
            patchPtr,
            members,
            neighborPtr,
            pairProducts,
            selfProducts.subarray(nOld),
            cSums.subarray(nOld),
            residualThreshold
        );
        if (pure.length === 0) {
            throw new NoSignalsDetectedError(
                "No pure superpixels passed the residual threshold. Lower the threshold or verify input data quality."
            );
        }
        const purePeaks = take(peaks, pure);
        this._superpixels = [image, peaks, purePeaks];
        const aPixels = new Uint32Array(oldPixels.length + pure.length);
        aPixels.set(oldPixels);
        aPixels.set(purePeaks, oldPixels.length);
        const aSignals = new Uint32Array(aPixels.length);
        aSignals.set(oldEntrySignals);
        aSignals.set(Uint32Array.from(pure, (_, i) => nOld + i), oldPixels.length);
        const aValues = new Float32Array(aPixels.length);
        aValues.set(oldValues);
        aValues.set(Float32Array.from(pure, (i) => newValues[oldPixels.length + i]), oldPixels.length);
        const rows = new Uint32Array(nOld + pure.length);
        rows.set(Uint32Array.from({ length: nOld }, (_, i) => i));
        rows.set(Uint32Array.from(pure, (i) => nOld + i), nOld);
        return { aPixels, aSignals, aValues, nSignals: nOld + pure.length, c: getRows(traces, nFrames, rows) };
    }

    /**
     * masknmf's custom initialization (InitializingState._initialize_signals_custom, process_custom_signals) of
     * signals, footprints and traces of the same frames, as Demixer.initializeSignalsCustom: the traces scaled by
     * masknmf's affine fit (fitAffineScales, from V c^T, c^T c and the sums of c in one read), the signals whose
     * scaled trace is 0 dropped.
     *
     * Returns the signals of the last pass of demix, unchanged, followed by the custom signals, their traces in the
     * memory of the page. The signals of the demixer do not change.
     */
    async initializeSignalsCustom(signals, { cNonneg = true } = {}) {
        const comp = this._compression;
        const nFrames = comp.shape[0];
        const rank = comp.rank;
        const nPadded = roundUp(this._chunkFrames, 4);
        const n = signals.nSignals;
        const n4 = roundUp(n, 4);
        const sourceC = signals.c;

        // W = V c^T, c^T c and the sums of c over all frames, and the sums of the rows of V
        const w = new Float64Array(rank * n);
        const ctc = new Float64Array(n * n);
        const cSums = new Float64Array(n);
        const vSums = new Float64Array(rank);
        const cT = this._buffer("custom_c_t", 4 * n4 * nPadded);
        const wChunk = this._buffer("custom_w", 4 * rank * n4);
        const padded = new Float32Array(n4 * nPadded);
        const vPadded = new Float64Array(nPadded);
        for (let first = 0; first < nFrames; first += this._chunkFrames) {
            const last = Math.min(first + this._chunkFrames, nFrames);
            const nt = last - first;
            await this._writeV(first, last);
            padded.fill(0);
            for (let i = 0; i < n; i++) {
                padded.set(sourceC[i].subarray(first, last), i * nPadded);
            }
            writeBuffer(cT, padded);
            const encoder = this._newEncoder();
            const g = this._gemm("custom_w");
            g.setArguments(this._buffers.get("v"), cT, wChunk, rank, n4, nPadded);
            g.encode(encoder);
            this._submit(encoder);
            this._prefetchV(last);
            // the sums of the rows of V in the layout of the buffer of the movie, on the host
            const v = await comp.readV(first, last);
            for (let r = 0; r < rank; r++) {
                vPadded.fill(0);
                for (let t = 0; t < nt; t++) {
                    vPadded[t] = v[t * rank + r];
                }
                vSums[r] += pairwiseSum(Float32Array.from(vPadded), 0, nPadded);
            }
            const wValues = await readBuffer(wChunk, Float32Array, rank * n4);
            for (let r = 0; r < rank; r++) {
                for (let i = 0; i < n; i++) {
                    w[r * n + i] += wValues[r * n4 + i];
                }
            }
            for (let i = 0; i < n; i++) {
                const ci = i * nPadded;
                for (let j = 0; j < n; j++) {
                    let product = 0;
                    for (let t = 0; t < nt; t++) {
                        product += padded[ci + t] * padded[j * nPadded + t];
                    }
                    ctc[i * n + j] += product;
                }
                let sum = 0;
                for (let t = 0; t < nt; t++) {
                    sum += padded[ci + t];
                }
                cSums[i] += sum;
            }
        }
        this._vMean = Float64Array.from(vSums, (sum) => sum / nFrames);
        const cSq = Float64Array.from({ length: n }, (_, i) => ctc[i * n + i]);
        const footprints = { pixels: signals.aPixels, signals: signals.aSignals, values: signals.aValues };
        const scales = Float32Array.from(
            fitAffineScales(
                footprints,
                comp.u,
                w,
                n,
                (i, j) => ctc[i * n + j],
                cSq,
                cSums,
                this._getUVMean(),
                nFrames,
                cNonneg
            )
        );

        // the traces of the signals of the last pass, then the scaled ones, the signals whose scaled trace is 0 dropped
        const nOld = this._signals === null ? 0 : this._signals.nSignals;
        const traces = new Float32Array(n * nFrames);
        const norms = new Float64Array(n);
        for (let i = 0; i < n; i++) {
            const trace = sourceC[i];
            let norm = 0;
            for (let t = 0; t < nFrames; t++) {
                const value = Math.fround(trace[t] * scales[i]);
                traces[i * nFrames + t] = value;
                norm += value * value;
            }
            norms[i] = norm;
        }
        const newIndex = new Int32Array(n).fill(-1);
        const keep = [];
        norms.forEach((norm, i) => {
            if (norm !== 0) {
                newIndex[i] = keep.length;
                keep.push(i);
            }
        });
        const entries = [];
        signals.aSignals.forEach((signal, e) => {
            if (newIndex[signal] >= 0) {
                entries.push(e);
            }
        });
        let pixels = Uint32Array.from(entries, (e) => signals.aPixels[e]);
        let entrySignals = Uint32Array.from(entries, (e) => nOld + newIndex[signals.aSignals[e]]);
        let values = Float32Array.from(entries, (e) => signals.aValues[e]);
        let c = getRows(traces, nFrames, keep);
        if (this._signals !== null) {
            const previous = await this.getSignals();
            const join = (x, y) => {
                const joined = new x.constructor(x.length + y.length);
                joined.set(x);
                joined.set(y, x.length);
                return joined;
            };
            pixels = join(previous.aPixels, pixels);
            entrySignals = join(previous.aSignals, entrySignals);
            values = join(previous.aValues, values);
            c = [...previous.c, ...c];
        }
        // the entries sorted by (signal, pixel)
        const order = Array.from(pixels, (_, e) => e).sort(
            (p, q) => entrySignals[p] - entrySignals[q] || pixels[p] - pixels[q]
        );
        return {
            aPixels: take(pixels, order),
            aSignals: take(entrySignals, order),
            aValues: take(values, order),
            nSignals: nOld + keep.length,
            c,
        };
    }

    /** the signals of demix, of its last iteration or the end of its last pass, with their traces */
    async getSignals() {
        const signals = this._signals;
        const s = signals.structures;
        return {
            aPixels: Uint32Array.from(s.aPixels),
            aSignals: getEntryGroups(s.aPtr),
            aValues: await readBuffer(signals.buffers.aValues, Float32Array, s.aPixels.length),
            nSignals: signals.nSignals,
            c: getRows(this._c, this._compression.shape[0], this.rows),
        };
    }

    /**
     * The largest value of each pixel over masknmf's local correlation images of U V, or of the residual U V - a c^T -
     * U q0 q1 of signals, the signals of demix with their ring term, in windows of windowFrames frames every
     * windowFrames / 2 frames, the last one ending at the last frame (getWindowStarts): each as the Demixer computes it
     * for a movie of the frames of the window, with the robust noise term of these frames (CorrelationImages), with the
     * kernels of OutOfCoreLocalCorrelationImage, its traces detrended by detrender, a SplineDetrender of windowFrames
     * frames, if given, an OutOfCoreSplineDetrender from the page. c and q1 of each window come from their arrays. V of
     * a window goes to the GPU as the rows of the file of V (_writeWindowV). With a ring term, V - q0 q1 of the window
     * replaces V in its buffer (out_of_core/subtract_ring.wgsl), and its local correlation image is that of the signals
     * without the ring term.
     * Keeps the mean of the rows of V over all frames, computed at the first call from the frames of each window after
     * those of the window before. Returns the image [height * width].
     */
    async getCorrelationImage(madThreshold = 1, sign = "unconstrained", detrender = null, signals = null) {
        const comp = this._compression;
        const [nFrames, height, width] = comp.shape;
        const rank = comp.rank;
        const window = this.windowFrames;
        const nFramesPadded = roundUp(window, 4);
        // the movie of a window and its local correlation image, kept so that the largest buffers are not made again
        // for each image, and the signals on the movie, whose V and c each window overwrites
        if (this._windowLocal === null) {
            const vBuffer = createEmptyBuffer(4 * rank * nFramesPadded);
            this._windowMovie = this._spatial.withTemporal(vBuffer, comp.meanImage, comp.noiseStdImage, window);
            this._windowLocal = new OutOfCoreLocalCorrelationImage(this._windowMovie);
        }
        const [movie, local] = [this._windowMovie, this._windowLocal];
        const vBuffer = movie.temporalCompressed;
        let windowSignals = null;
        let subtract = null;
        let windowQ1 = null;
        const rrp = signals === null ? 0 : signals.ringRankPadded;
        if (signals !== null) {
            const s = signals.structures;
            windowSignals = SignalBuffers.fromBuffers(
                movie,
                s.aPixels,
                getEntryGroups(s.aPtr),
                signals.nSignals,
                signals.buffers.aValues,
                createEmptyBuffer(4 * signals.nSignals * nFramesPadded),
                signals.buffers.b,
                { frameBatchSize: this._frameBatchSize }
            );
            if (signals.ringRank > 0) {
                // V - q0 q1 of the window in place, q1 of its frames in a buffer of their own
                windowQ1 = this._buffer("window_q1", 4 * rrp * nFramesPadded);
                subtract = this._shader("out_of_core/subtract_ring");
                setConstantsAndResources(
                    subtract,
                    { rank, n4: nFramesPadded / 4, ring_rank_padded: rrp },
                    { 0: vBuffer, 1: signals.buffers.ringLeft, 2: windowQ1 }
                );
            }
        }
        const image = new Float32Array(height * width).fill(-Infinity);
        // the sums of the rows of V for their mean, at the first call
        const vSums = this._windowVMean === null ? new Float64Array(rank) : null;
        let previousEnd = 0;
        for (const first of getWindowStarts(nFrames, window)) {
            // the frames of the window after those of the window before, from the file, for the sums
            if (vSums !== null) {
                const start = Math.max(previousEnd, first);
                const v = await comp.readV(start, first + window);
                const windowSums = new Float64Array(rank);
                for (let t = 0; t < first + window - start; t++) {
                    for (let r = 0; r < rank; r++) {
                        windowSums[r] += v[t * rank + r];
                    }
                }
                addFloat64ToSums(vSums, windowSums);
            }
            previousEnd = first + window;

            // V of the window on the GPU, for its robust noise term and the image
            await this._writeWindowV(first);
            if (!this._windowNoise.has(first)) {
                const correlation = await CorrelationImages.create(movie);
                this._windowNoise.set(first, correlation.robustNoise);
                correlation.destroy();
            }
            if (windowSignals !== null) {
                const c = new Float32Array(signals.nSignals * nFramesPadded);
                for (let i = 0; i < signals.nSignals; i++) {
                    const start = this.rows[i] * nFrames + first;
                    c.set(this._c.subarray(start, start + window), i * nFramesPadded);
                }
                writeBuffer(windowSignals.buffers.temporalDemixed, c);
            }
            if (subtract !== null) {
                const q1 = new Float32Array(rrp * nFramesPadded);
                for (let t = 0; t < window; t++) {
                    for (let r = 0; r < rrp; r++) {
                        q1[r * nFramesPadded + t] = this._q1[(first + t) * this._q1Stride + r];
                    }
                }
                writeBuffer(windowQ1, q1);
                const encoder = this._newEncoder();
                // workgroups of 256 vec4s of frames of 8 rows
                subtract.encode(encoder, Math.ceil(nFramesPadded / 4 / 256), Math.ceil(rank / 8));
                this._submit(encoder);
            }
            await local.compute(this._windowNoise.get(first), {
                madThreshold,
                sign,
                signals: windowSignals,
                detrender,
            });
            const windowImage = await local.getImage();
            windowImage.forEach((value, p) => (image[p] = Math.max(image[p], value)));
        }
        if (vSums !== null) {
            this._windowVMean = Float64Array.from(vSums, (sum) => sum / nFrames);
        }
        this._vMean = this._windowVMean;
        return image;
    }

    /**
     * [the local correlation image [height * width], the peaks, the pure superpixels] of the last initializeSignals,
     * pixels in row-major order, or null
     */
    getSuperpixels() {
        return this._superpixels;
    }

    /**
     * A pass of masknmf's demix from signals, the signals of initializeSignals or initializeSignalsCustom, as
     * Demixer.demix with its parameters, without a ring term at the start: an async generator that yields each
     * iteration after it and computes the outputs of the pass after the last one, which getResults gives, except the
     * global residual correlation image, which getResults computes. c [cRows, n_frames] holds the traces of the
     * current signals in its rows rows, a signal per row, with room for the merged signals, and q1 [n_frames,
     * ringRankPadded] the ring term, a frame per row, float32 in the memory of the page.
     *
     * Each iteration reads V and c once, in chunks of frames: the spatial update from the sums over all frames of the
     * read before, then the temporal update of each chunk, with the sums of its new c for the next spatial update (HALS
     * of a movie of chunk frames, its V and c those of the chunk). The temporal update of the last iteration is
     * unconstrained. b is 0, as masknmf's static baseline in its loop. The signals whose a or c is 0 after its update
     * are deleted, as Demixer deletes them. Every updateFrequency iterations, the support update of Demixer
     * (_updateSupports) from the sums of the traces over all frames (TraceSums). From iteration ringModelStartPt on,
     * the ring update of each iteration (OutOfCoreFluctuatingBaseline) reads V and c twice per SVD, except Y of its
     * SVDs, which the read of the iteration before computes when no support update comes between, and Y of the second
     * SVD of an estimate of the background rank, which the read of Y of the first one computes (getYRequests). q1 and
     * its sums over all frames come from the sums of the last SVD, and the sums of the spatial update from those of the
     * read before without a ring term (_updateRingRight); after a deletion of signals whose trace is 0, from one more
     * read of V and c (_readRingRight). With maxSpeckleSize, the footprints are despeckled after the last iteration
     * (despeckleSignals), then the ring term, if the ring model runs, and c are updated once more, c unconstrained, and
     * the signals whose trace is identically zero are deleted. Then with reassignBackground and a ring term, the part
     * of it that the Laplacian attributes to the signals moves into c (_reassignBackground). The outputs: the residual
     * and background-to-signal correlation images from the sums of the last traces over all frames.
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
            maxSpeckleSize = 3,
            speckleConnectivity = 8,
            speckleRelThreshold = 0.1,
        } = {}
    ) {
        if (maxiter < 1) {
            throw new Error("the out-of-core demix needs at least one iteration");
        }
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
        const comp = this._compression;
        const [nFrames, height, width] = comp.shape;
        const nSignals = signals.nSignals;
        const nPadded = roundUp(this._chunkFrames, 4);
        const movie = this._movie;
        // the signals on the movie of a chunk of frames, whose buffer of c each chunk overwrites
        const signalBuffers = SignalBuffers.fromBuffers(
            movie,
            Uint32Array.from(signals.aPixels),
            Uint32Array.from(signals.aSignals),
            nSignals,
            createBuffer(Float32Array.from(signals.aValues)),
            createEmptyBuffer(4 * nSignals * nPadded),
            createEmptyBuffer(4 * height * width),
            { frameBatchSize: this._frameBatchSize }
        );
        if (this._hals === null) {
            this._hals = new HALS(movie, signalBuffers);
            const vSums = Float64Array.from(this._vMean, (mean) => mean * nFrames);
            const readChunks = () => this._readVChunks();
            this._correlation = await OutOfCoreCorrelationImages.create(movie, nFrames, readChunks, vSums);
            this._merger = new OutOfCoreMerger(movie, this._frameBatchSize, (...args) => this._fitMerges(...args));
        } else {
            this._hals.setSignals(signalBuffers);
        }
        const [factor, radius] = this._backgroundParameters ?? [];
        if (factor !== backgroundDownsamplingFactor || radius !== ringRadius) {
            this._background = new OutOfCoreFluctuatingBaseline(
                movie,
                comp.u,
                { downsamplingFactor: backgroundDownsamplingFactor, ringRadius },
                nFrames,
                (encodeChunk, addChunk) => this._readInChunksWithC(encodeChunk, addChunk)
            );
            this._backgroundParameters = [backgroundDownsamplingFactor, ringRadius];
        }
        this._signals = signalBuffers;
        this._background.setSignals(signalBuffers);
        this._backgroundRank = null;
        // the seed of the next ring update, which uses it and the next one when it estimates the background rank
        this._nextSeed = seed;
        // c of this pass, with room for the merged signals: a merge of k signals adds one, so fewer than nSignals are
        // added in a pass
        this._cRows = 2 * nSignals;
        this._c = new Float32Array(this._cRows * nFrames);
        this._q1 = null;
        this._q1Stride = 0;
        this._nRows = nSignals;
        this.rows = Int32Array.from({ length: nSignals }, (_, i) => i);

        this._passDone = false;
        // the spatial sums of the signals without a ring term, and Y of the ring update of the first iteration
        let { sums } = await this._readTraces({
            source: signals,
            yRequest: ringModelStartPt === 0 ? this._getYRequest() : null,
        });
        let backgroundEnabled = false;
        // whether W of the correlation images is that of the current c, after a support update
        let supportsCurrent = false;
        let traceSums = null;
        for (let iteration = 0; iteration < maxiter; iteration++) {
            if (ringModelStartPt !== null && iteration >= ringModelStartPt) {
                backgroundEnabled = true;
            }
            if (backgroundEnabled) {
                await this._updateRingTerm(this._takeSeed());
                sums = await this._updateRingRight(sums);
            } else if (sums === null) {
                ({ sums } = await this._readTraces());
            }
            this._spatialUpdate(sums);
            const s = this._signals.structures;
            const a = await readBuffer(this._signals.buffers.aValues, Float32Array, s.aPixels.length);
            const aSums = new Float64Array(this._signals.nSignals);
            getEntryGroups(s.aPtr).forEach((signal, e) => (aSums[signal] += a[e]));
            this._keepSignals(nonzeroIndices(aSums));
            const nonneg = cNonneg && iteration < maxiter - 1;
            const supports = Boolean(updateFrequency) && (iteration + 1) % updateFrequency === 0;
            // the outputs need the sums of the last traces
            const dense = supports || (iteration === maxiter - 1 && !maxSpeckleSize);
            // Y of the ring update of the next iteration, whose M is that of the new traces, with a support update
            // between them also c Omega for the correction of Y after it (_updateSupports), and the random matrices
            // of an estimate of the background rank if it estimates the rank again
            const nextRing = ringModelStartPt !== null && iteration + 1 >= ringModelStartPt;
            let yRequest = null;
            if (nextRing && iteration < maxiter - 1) {
                yRequest = this._getYRequest(supports && minBrightnessList[iteration] !== null);
            }
            let nonzero, cSums;
            ({ sums, nonzero, cSums, traceSums } = await this._readTraces({
                update: nonneg,
                dense,
                yRequest,
                yTraces: supports && yRequest !== null,
            }));
            // masknmf's deletion of the traces that sum to 0, or after an unconstrained update that are identically 0
            const keep = nonneg ? nonzeroIndices(cSums) : nonzeroIndices(nonzero);
            if (this._keepSignals(keep)) {
                sums = null;
                if (dense) {
                    traceSums = traceSums.select(keep);
                }
            }
            supportsCurrent = supports;
            if (supports) {
                sums = await this._updateSupports(
                    traceSums,
                    mergeThreshold,
                    mergeOverlapThreshold,
                    supportThresholds[iteration],
                    deletionThreshold,
                    minBrightnessList[iteration]
                );
            }
            yield iteration;
        }

        if (maxSpeckleSize) {
            // masknmf's despeckle_spatial and the refit after it: the ring term if the ring model runs, and c,
            // unconstrained
            this._setSignals(
                await despeckleSignals(
                    movie,
                    this._signals,
                    maxSpeckleSize,
                    speckleConnectivity,
                    speckleRelThreshold,
                    this._frameBatchSize
                )
            );
            if (backgroundEnabled) {
                await this._updateRingTerm(this._takeSeed());
                await this._updateRingRight(null, false);
            }
            let nonzero;
            ({ nonzero, traceSums } = await this._readTraces({ update: false, dense: true }));
            const keep = nonzeroIndices(nonzero);
            if (this._keepSignals(keep)) {
                traceSums = traceSums.select(keep);
            }
            supportsCurrent = false;
        }
        if (supportsCurrent) {
            // the sums of the signals after the support update, with their statistics
            traceSums = this._correlation.traceSums;
        }
        if (reassignBackground && this._signals.ringRank > 0) {
            traceSums = await this._reassignBackground(traceSums, Math.max(1, Math.floor(ringRadius / 2)));
            supportsCurrent = false;
        }

        // the outputs of the pass, as Demixer computes them: W of the support update of the last iteration if it had
        // one, its merges, deletions and expansion keep c
        const correlation = this._correlation;
        if (supportsCurrent) {
            correlation.updateResidual(this._signals);
        } else {
            traceSums.means = Float64Array.from(traceSums.sums, (sum) => sum / nFrames);
            [traceSums.norms, traceSums.tildeSums] = this._readTraceStats(this.rows, traceSums.means);
            correlation.traceSums = traceSums;
            correlation.setUvNorms(this._signals);
            correlation.updateResidual(this._signals, new Uint32Array(0));
        }
        correlation.setBackgroundImages(this._signals);
        // the GPU memory of the work buffers of the ring update, the next update makes them again
        this._background.destroy();
        // the global residual correlation image of the pass, computed by getResults
        this._residualImage = null;
        this._residualSign = sign;
        this._passDone = true;
    }

    /**
     * The global residual correlation image of the last pass of demix: getCorrelationImage of its signals with a
     * madThreshold of 1 and the sign of the pass, detrended by detrender, a SplineDetrender of windowFrames frames, if
     * given, computed at the first call
     */
    async getResidualImage(detrender = null) {
        if (!this._passDone) {
            throw new Error("the global residual correlation image needs a finished pass of demix");
        }
        if (this._residualImage === null) {
            this._residualImage = await this.getCorrelationImage(1, this._residualSign, detrender, this._signals);
        }
        return this._residualImage;
    }

    /**
     * masknmf's DemixingResults of the last pass of demix (getDemixingResults), with V in chunks of frames from its
     * file (OutOfCoreCompression.getTemporalChunks) and the traces and q1 from the memory of the page, its global
     * residual correlation image of getResidualImage with detrender
     */
    async getResults(detrender = null) {
        if (!this._passDone) {
            throw new Error("getResults needs a finished pass of demix");
        }
        const image = await this.getResidualImage(detrender);
        const comp = this._compression;
        const [spatialTrendBasis, temporalTrendBasis] = comp.getTrendBases();
        const compressionResults = {
            shape: comp.shape,
            rank: comp.rank,
            u: comp.u,
            uLocalProjector: comp.uLocalProjector,
            v: comp.getTemporalChunks(),
            meanImage: comp.meanImage,
            noiseStdImage: comp.noiseStdImage,
            spatialTrendBasis,
            temporalTrendBasis,
        };
        const [c, ringTerm] = [this.getTraces(), await this.getFactorizedRingTerm()];
        return getDemixingResults(compressionResults, this._signals, this._correlation, image, c, ringTerm);
    }

    /** the signals of the current iteration of demix on the movie of a chunk of frames */
    get signals() {
        return this._signals;
    }

    /** the CorrelationImages of demix, over all frames */
    get correlation() {
        return this._correlation;
    }

    /** masknmf's background rank, null until the ring model estimates it */
    get backgroundRank() {
        return this._backgroundRank;
    }

    /**
     * the current signals of demix for the frames, the contours and the plots of the page (OutOfCoreSignalBuffers):
     * their traces and q1 of the current iteration from the memory of the page
     */
    getSignalBuffers() {
        const nFrames = this._compression.shape[0];
        const [c, rows] = [this._c, Int32Array.from(this.rows)];
        const n = rows.length;
        const getTraceRows = (first, last) => {
            const values = new Float32Array((last - first) * n);
            for (let i = 0; i < n; i++) {
                const start = rows[i] * nFrames;
                for (let t = first; t < last; t++) {
                    values[(t - first) * n + i] = c[start + t];
                }
            }
            return values;
        };
        const [q1, q1Stride] = [this._q1, this._q1Stride];
        const getQ1Rows =
            q1 === null || this._signals.ringRank === 0
                ? null
                : (first, last) => q1.slice(first * q1Stride, last * q1Stride);
        return new OutOfCoreSignalBuffers(this._signals, nFrames, getTraceRows, getQ1Rows);
    }

    /** the traces of the current signals, [n_frames, n_signals] float32 */
    getTraces() {
        const nFrames = this._compression.shape[0];
        const n = this.rows.length;
        const c = new Float32Array(nFrames * n);
        for (let i = 0; i < n; i++) {
            const start = this.rows[i] * nFrames;
            for (let t = 0; t < nFrames; t++) {
                c[t * n + i] = this._c[start + t];
            }
        }
        return c;
    }

    /** the factorized ring term [q0 [rank, ring_rank], q1 [ring_rank, n_frames]] of the current signals, or null */
    async getFactorizedRingTerm() {
        const signals = this._signals;
        if (signals.ringRank === 0) {
            return null;
        }
        const comp = this._compression;
        const nFrames = comp.shape[0];
        const [r, rrp] = [signals.ringRank, signals.ringRankPadded];
        const left = await readBuffer(signals.buffers.ringLeft, Float32Array, comp.rank * rrp);
        const q0 = new Float32Array(comp.rank * r);
        for (let k = 0; k < comp.rank; k++) {
            q0.set(left.subarray(k * rrp, k * rrp + r), k * r);
        }
        const q1 = new Float32Array(r * nFrames);
        for (let t = 0; t < nFrames; t++) {
            for (let j = 0; j < r; j++) {
                q1[j * nFrames + t] = this._q1[t * this._q1Stride + j];
            }
        }
        return [q0, q1];
    }

    /**
     * masknmf's delete_comp of the signals not in keep, sorted indices, and its update_hals_scheduler. Returns whether
     * signals were deleted.
     */
    _keepSignals(keep) {
        if (keep.length === this._signals.nSignals) {
            return false;
        }
        if (keep.length === 0) {
            throw new Error("All Components are slated to be deleted");
        }
        this._setSignals(this._signals.indexSelect(Uint32Array.from(keep), { frameBatchSize: this._frameBatchSize }));
        this.rows = take(this.rows, keep);
        return true;
    }

    /** the signals of the HALS updates and the ring model */
    _setSignals(signals) {
        this._signals = signals;
        this._hals.setSignals(signals);
        this._background.setSignals(signals);
    }

    /**
     * masknmf's fluctuating_baseline_update over all frames (OutOfCoreFluctuatingBaseline.update), which estimates the
     * background rank when it is null
     */
    async _updateRingTerm(seed) {
        const signals = this._signals;
        const ringLeft = signals.buffers.ringLeft;
        this._backgroundRank = await this._background.update(this._backgroundRank, seed);
        // the ring term is in new buffers when its padded rank changed
        if (signals.buffers.ringLeft !== ringLeft) {
            this._hals.setSignals(signals);
        }
    }

    /** the seed of the next ring update, after which the one of the update after it */
    _takeSeed() {
        const seed = this._nextSeed;
        this._nextSeed += 2;
        return seed;
    }

    /**
     * the columns and the seeds of the random matrices of the next ring update, with estimate those of an estimate of
     * the background rank, for Y from a read of _readTraces (OutOfCoreFluctuatingBaseline.getYRequests)
     */
    _getYRequest(estimate = false) {
        return this._background.getYRequests(estimate ? null : this._backgroundRank, this._nextSeed);
    }

    /** q1 [n_frames, ring rank padded] of the current ring term, made again when the padded rank changes */
    _checkQ1() {
        const rrp = this._signals.ringRankPadded;
        if (this._q1 === null || this._q1Stride !== rrp) {
            this._q1 = new Float32Array(this._compression.shape[0] * rrp);
            this._q1Stride = rrp;
        }
    }

    /**
     * q1 of the ring term of the last ring update into q1 and its sums over all frames, from the sums of its last SVD
     * (OutOfCoreFluctuatingBaseline.writeRingRight). With spatial, returns the sums of HALS.encodeSpatialSums with the
     * new ring term from sums, those of the current signals without a ring term: diff less q0 (c q1^T)
     * (_addRingTerm). Without sums, a read of V and c computes them (_readRingRight).
     */
    async _updateRingRight(sums, spatial = true) {
        if (spatial && sums === null) {
            return this._readRingRight();
        }
        const comp = this._compression;
        const signals = this._signals;
        const rrp = signals.ringRankPadded;
        this._checkQ1();
        const [ring, cq] = await this._background.writeRingRight(this._q1, signals.ringRank, rrp);
        this._ringSums = ring;
        this._correlation.ringSums = ring;
        if (!spatial) {
            return null;
        }
        const q0 = await readBuffer(signals.buffers.ringLeft, Float32Array, comp.rank * rrp);
        return this._addRingTerm(sums, q0, cq, -1.0);
    }

    /**
     * The sums of HALS.encodeSpatialSums of the current signals with sign q0[k] . cq[i] added to the value of diff of
     * each column k of U of each pair of a signal i and a block, q0 [rank, ring_rank_padded] and cq = c q1^T
     * [n_signals, ring_rank_padded]
     */
    _addRingTerm(sums, q0, cq, sign) {
        const s = this._signals.structures;
        const [blockColPtr] = this._spatial.getBlockStructure();
        const rrp = this._signals.ringRankPadded;
        const diff = Float64Array.from(sums.diff);
        for (let p = 0; p < s.pairBlocks.length; p++) {
            const block = s.pairBlocks[p];
            const signal = s.pairSignals[p];
            const offset = s.pairValueOffsets[p];
            for (let k = blockColPtr[block]; k < blockColPtr[block + 1]; k++) {
                let value = 0;
                for (let j = 0; j < rrp; j++) {
                    value += q0[k * rrp + j] * cq[signal * rrp + j];
                }
                diff[offset + k - blockColPtr[block]] += sign * value;
            }
        }
        return { ...sums, diff };
    }

    /**
     * masknmf's reassign_background_to_signal, c unconstrained, and apply_reassignment_background_term over all frames:
     * X of FluctuatingBaseline.getReassignment, c += (X q1)^T in one pass over c and q1, then q0 -= P^T a C with C =
     * (X q1) q1^T = X H, H = q1 q1^T. Returns the sums of the new traces from traceSums, those of the old ones, and the
     * sums of q1 (_readRingRight): V c^T + (V q1^T) X^T, c c^T + c q1^T X^T + X q1 c^T + X H X^T, c q1^T + X H and the
     * sums + X q1 1, with max |c| from the read.
     */
    async _reassignBackground(traceSums, laplacianOffset) {
        const nFrames = this._compression.shape[0];
        const rank = this._compression.rank;
        const x = Float64Array.from(await this._background.getReassignment(laplacianOffset));
        const n = this.rows.length;
        const rrp = this._q1Stride;
        const maxAbs = new Float64Array(n);
        for (let t = 0; t < nFrames; t++) {
            for (let i = 0; i < n; i++) {
                let value = 0;
                for (let r = 0; r < rrp; r++) {
                    value += this._q1[t * rrp + r] * x[i * rrp + r];
                }
                const index = this.rows[i] * nFrames + t;
                const c = Math.fround(this._c[index] + value);
                this._c[index] = c;
                maxAbs[i] = Math.max(maxAbs[i], Math.abs(c));
            }
        }
        const ring = this._ringSums;
        const xH = matmul(x, ring.q1Gram, n, rrp, rrp);
        this._background.applyReassignment(xH);
        const cq = traceSums.cq;
        const xT = transpose(x, n, rrp);
        const cqXT = matmul(cq, xT, n, rrp, n);
        const xCqT = transpose(cqXT, n, n);
        const xHXT = matmul(xH, xT, n, rrp, n);
        const vQ1XT = matmul(ring.vQ1, xT, rank, rrp, n);
        const xQ1Sums = matmul(x, ring.q1Sums, n, rrp, 1);
        return new TraceSums(
            traceSums.sums.map((sum, i) => sum + xQ1Sums[i]),
            maxAbs,
            traceSums.vc.map((value, i) => value + vQ1XT[i]),
            traceSums.cc.map((value, i) => value + cqXT[i] + xCqT[i] + xHXT[i]),
            { cq: cq.map((value, i) => value + xH[i]) }
        );
    }

    /**
     * masknmf's merge_signals and support_update_routine, as Demixer._updateSupports, from the sums traceSums of the
     * traces of the current signals over all frames: their statistics (_readTraceStats), the merges with their fits
     * over all frames (_fitMerges), and after a merge or deletion the sums of the new signals. With c Omega of the main
     * read before it (_yTraces), Y of the next ring update for the new signals (_correctNextY). Returns the sums of the
     * spatial update of the new signals (_getSpatialSums).
     */
    async _updateSupports(
        traceSums,
        mergeThreshold,
        mergeOverlapThreshold,
        supportThreshold,
        deletionThreshold,
        minBrightness
    ) {
        const [oldSignals, oldRows] = [this._signals, this.rows];
        let oldValues = null;
        if (this._yTraces !== null) {
            const s = oldSignals.structures;
            oldValues = await readBuffer(oldSignals.buffers.aValues, Float32Array, s.aPixels.length);
        }
        const correlation = this._correlation;
        correlation.setUvNorms(this._signals);
        traceSums.means = Float64Array.from(traceSums.sums, (sum) => sum / this._compression.shape[0]);
        [traceSums.norms, traceSums.tildeSums] = this._readTraceStats(this.rows, traceSums.means);
        correlation.traceSums = traceSums;
        const pairs = await correlation.getMergePairs(this._signals, mergeThreshold, mergeOverlapThreshold);
        this._merged = null;
        let [signals, preserved] = await this._merger.merge(this._signals, pairs);
        if (this._merged !== null) {
            traceSums = this._addMergedSums(traceSums, preserved);
            const rows = new Int32Array(preserved.length + this._merged.rows.length);
            rows.set(take(this.rows, preserved));
            rows.set(this._merged.rows, preserved.length);
            this.rows = rows;
            correlation.traceSums = traceSums;
        }
        correlation.updateResidual(signals, preserved);
        const keep = await correlation.getSignalsToKeep(deletionThreshold, minBrightness);
        // masknmf estimates the background rank again after a deletion test with minBrightness
        if (minBrightness !== null) {
            this._backgroundRank = null;
        }
        if (keep.length < signals.nSignals) {
            signals = signals.indexSelect(keep, { frameBatchSize: this._frameBatchSize });
            traceSums = traceSums.select(keep);
            this.rows = take(this.rows, keep);
            correlation.traceSums = traceSums;
            correlation.updateResidual(signals, keep);
        }
        this._setSignals(await correlation.expandMasks(supportThreshold, this._frameBatchSize));
        if (this._yTraces !== null) {
            await this._correctNextY(oldSignals, oldValues, oldRows);
        }
        return this._getSpatialSums(traceSums);
    }

    /**
     * Y of the next ring update for the signals after a support update, without a read
     * (OutOfCoreFluctuatingBaseline.correctNextY): c Omega of the signals before it, oldSignals with the values
     * oldValues and the rows oldRows of c, and of the signals after it whose trace did not change from the read of
     * _readTraces (_yTraces), that of the merged signals from _fitMerges
     */
    async _correctNextY(oldSignals, oldValues, oldRows) {
        const traces = this._yTraces;
        this._yTraces = null;
        // the index of the products of each row of c
        const positions = new Map(Array.from(traces.rows, (row, i) => [row, i]));
        const mergedPositions =
            this._merged === null ? new Map() : new Map(Array.from(this._merged.rows, (row, i) => [row, i]));
        const oldProducts = new Map();
        const newProducts = new Map();
        for (const [key, products] of traces.products) {
            const k8 = products.length / traces.rows.length;
            oldProducts.set(
                key,
                takeRows(
                    products,
                    k8,
                    Array.from(oldRows, (row) => positions.get(row))
                )
            );
            const next = new Float64Array(this.rows.length * k8);
            this.rows.forEach((row, i) => {
                const [source, position] = positions.has(row)
                    ? [products, positions.get(row)]
                    : [this._merged.tOmega.get(key), mergedPositions.get(row)];
                next.set(source.subarray(position * k8, (position + 1) * k8), i * k8);
            });
            newProducts.set(key, next);
        }
        const s = this._signals.structures;
        const newValues = await readBuffer(this._signals.buffers.aValues, Float32Array, s.aPixels.length);
        const background = this._background;
        background.correctNextY(
            [background.getDownsampledFootprints(oldSignals, oldValues), oldProducts],
            [background.getDownsampledFootprints(this._signals, newValues), newProducts]
        );
    }

    /**
     * the sums of HALS.encodeSpatialSums over all frames of the current signals (diff not divided by cSq) from the
     * sums of their traces
     */
    _getSpatialSums(traceSums) {
        const s = this._signals.structures;
        const n = this._signals.nSignals;
        const [blockColPtr] = this._spatial.getBlockStructure();
        const gram = new Float64Array(s.neighbors.length);
        for (let i = 0; i < n; i++) {
            for (let e = s.neighborPtr[i]; e < s.neighborPtr[i + 1]; e++) {
                gram[e] = traceSums.cc[i * n + s.neighbors[e]];
            }
        }
        const diff = new Float64Array(s.nPairValues);
        for (let p = 0; p < s.pairBlocks.length; p++) {
            const [block, signal, offset] = [s.pairBlocks[p], s.pairSignals[p], s.pairValueOffsets[p]];
            for (let k = blockColPtr[block]; k < blockColPtr[block + 1]; k++) {
                diff[offset + k - blockColPtr[block]] = traceSums.vc[k * n + signal];
            }
        }
        return {
            cSum: Float64Array.from(traceSums.sums),
            cSq: Float64Array.from({ length: n }, (_, i) => traceSums.cc[i * n + i]),
            gram,
            diff,
        };
    }

    /** V of each chunk of frames written into its buffer (_writeV), yields [the first frame, the end frame] */
    async *_readVChunks() {
        const nFrames = this._compression.shape[0];
        for (let first = 0; first < nFrames; first += this._chunkFrames) {
            const last = Math.min(first + this._chunkFrames, nFrames);
            await this._writeV(first, last);
            yield [first, last];
        }
    }

    /**
     * [the norms |c - m| of the traces in the rows rows of c less their means, the sums of the standardized traces
     * (c - m) / |c - m|, 0 where the norm is 0], as standardize.wgsl computes them
     */
    _readTraceStats(rows, means) {
        const nFrames = this._compression.shape[0];
        const c = this._c;
        const n = rows.length;
        const squares = new Float64Array(n);
        const sums = new Float64Array(n);
        const chunkSquares = new Float64Array(n);
        const chunkSums = new Float64Array(n);
        for (let first = 0; first < nFrames; first += this._chunkFrames) {
            const last = Math.min(first + this._chunkFrames, nFrames);
            for (let i = 0; i < n; i++) {
                const start = rows[i] * nFrames;
                let squareSum = 0;
                let sum = 0;
                for (let t = start + first; t < start + last; t++) {
                    const centered = c[t] - means[i];
                    squareSum += centered * centered;
                    sum += centered;
                }
                chunkSquares[i] = squareSum;
                chunkSums[i] = sum;
            }
            addFloat64ToSums(squares, chunkSquares);
            addFloat64ToSums(sums, chunkSums);
        }
        const norms = squares.map(Math.sqrt);
        return [norms, sums.map((sum, i) => (norms[i] > 0 ? sum / norms[i] : 0))];
    }

    /**
     * masknmf's rank_1_NMF_fit of each component of the merge over all frames, as rank_1_nmf_fit.wgsl computes it: 5
     * reads of the traces of the members, s and the norms on the host. The last read writes the temporal fits t to new
     * rows of c and sums them with the traces, and with V on the GPU, t in float32 as c holds it, a read of V
     * (_readInChunks), into _merged. Returns [the spatial fits, a buffer of temporal fits, which c replaces].
     */
    async _fitMerges(signals, components, unions, entries) {
        const comp = this._compression;
        const nFrames = comp.shape[0];
        const rank = comp.rank;
        const nPadded = roundUp(this._chunkFrames, 4);
        const nComponents = components.length;
        const nComponents4 = roundUp(nComponents, 4);
        const s = signals.structures;
        const aValues = await readBuffer(signals.buffers.aValues, Float32Array, s.aPixels.length);
        const membersAll = Uint32Array.from(new Set(components.flat())).sort();
        const positionOf = new Map(Array.from(membersAll, (member, i) => [member, i]));
        const fits = components.map((members, g) => {
            const union = unions[g];
            const memberEntries = entries[g];
            const m = members.length;
            const a = new Float64Array(union.length * m);
            memberEntries.forEach((entry, i) => {
                a[i] = entry !== 0xffffffff ? aValues[Math.min(entry, aValues.length - 1)] : 0;
            });
            const spatial = Float64Array.from({ length: union.length }, (_, p) => {
                let sum = 0;
                for (let j = 0; j < m; j++) {
                    sum += a[p * m + j];
                }
                return sum / m;
            });
            return {
                positions: Uint32Array.from(members, (member) => positionOf.get(member)),
                a,
                s: spatial,
                mask: Uint8Array.from(spatial, (value) => value > 0),
                nUnion: union.length,
            };
        });
        if (this._nRows + nComponents > this._cRows) {
            throw new Error("c has no room for the merged signals");
        }
        const newRows = Int32Array.from({ length: nComponents }, (_, g) => this._nRows + g);
        this._nRows += nComponents;
        const nSignals = signals.nSignals;
        const ring = signals.ringRank > 0;
        const rrp = signals.ringRankPadded;
        const merged = {
            sums: new Float64Array(nComponents),
            maxAbs: new Float64Array(nComponents),
            vt: new Float64Array(rank * nComponents),
            ct: new Float64Array(nSignals * nComponents),
            tt: new Float64Array(nComponents * nComponents),
            tq: ring ? new Float64Array(nComponents * rrp) : null,
        };
        const allRows = Int32Array.from(membersAll, (member) => this.rows[member]);

        // t of the chunk first:last [nt, n_components] from the fits, and the sums of the fits, those of the chunk
        // added to them
        const fitChunk = (first, last) => {
            const nt = last - first;
            const t = new Float64Array(nt * nComponents);
            fits.forEach((fit, g) => {
                const m = fit.positions.length;
                // the index in c of the first frame of the chunk of each member
                const starts = Int32Array.from(fit.positions, (position) => allRows[position] * nFrames + first);
                const dots = new Float64Array(m);
                let tNorm = 0;
                for (let f = 0; f < nt; f++) {
                    let value = 0;
                    for (let j = 0; j < m; j++) {
                        value += this._c[starts[j] + f] * fit.d[j];
                    }
                    value = Math.max(value / fit.sNorm, 0);
                    t[f * nComponents + g] = value;
                    for (let j = 0; j < m; j++) {
                        dots[j] += this._c[starts[j] + f] * value;
                    }
                    tNorm += value * value;
                }
                addFloat64ToSums(fit.dots, dots);
                fit.tNorm += tNorm;
            });
            return t;
        };

        // t of each chunk of the last read by its first frame, until addChunk adds it, and for the correction of Y of
        // the next ring update after the support update t Omega [n_components4, k8] of each of its random matrices
        const chunkFits = new Map();
        const requests = this._yTraces === null ? [] : Array.from(this._yTraces.products.keys(), parseYKey);
        const tOmegas = [];
        const encodeChunk = (encoder, first, last) => {
            const nt = last - first;
            const t = fitChunk(first, last);
            const t4 = new Float32Array(nComponents4 * nPadded);
            for (let f = 0; f < nt; f++) {
                for (let g = 0; g < nComponents; g++) {
                    const value = Math.fround(t[f * nComponents + g]);
                    this._c[newRows[g] * nFrames + first + f] = value;
                    t4[g * nPadded + f] = value;
                }
            }
            chunkFits.set(first, t);
            const tBuffer = this._buffer("merge_t", t4.byteLength);
            writeBuffer(tBuffer, t4);
            const vt = this._buffer("merge_vt", 4 * rank * nComponents4);
            const g = this._gemm("merge_vt");
            g.setArguments(this._buffers.get("v"), tBuffer, vt, rank, nComponents4, nPadded);
            g.encode(encoder);
            let omegaOutputs = [];
            if (requests.length > 0) {
                const background = this._background;
                omegaOutputs = background.encodeOmegaProducts(encoder, requests, tBuffer, nComponents4, first, last);
                if (tOmegas.length === 0) {
                    tOmegas.push(...omegaOutputs.map(([, length]) => new Float64Array(length)));
                }
            }
            return [[vt, rank * nComponents4], ...omegaOutputs];
        };
        const addChunk = (values, first, last) => {
            const nt = last - first;
            const t = chunkFits.get(first);
            chunkFits.delete(first);
            const vtValues = values[0];
            for (let r = 0; r < rank; r++) {
                for (let g = 0; g < nComponents; g++) {
                    merged.vt[r * nComponents + g] += vtValues[r * nComponents4 + g];
                }
            }
            tOmegas.forEach((sums, i) => addToSums(sums, values[1 + i]));
            const ct = new Float64Array(nSignals * nComponents);
            const tt = new Float64Array(nComponents * nComponents);
            const tSums = new Float64Array(nComponents);
            const tq = ring ? new Float64Array(nComponents * rrp) : null;
            // the index in c of the first frame of the chunk of each signal
            const starts = Int32Array.from(this.rows, (row) => row * nFrames + first);
            for (let f = 0; f < nt; f++) {
                for (let g = 0; g < nComponents; g++) {
                    const value = t[f * nComponents + g];
                    for (let i = 0; i < nSignals; i++) {
                        ct[i * nComponents + g] += this._c[starts[i] + f] * value;
                    }
                    for (let h = 0; h < nComponents; h++) {
                        tt[g * nComponents + h] += value * t[f * nComponents + h];
                    }
                    tSums[g] += value;
                    merged.maxAbs[g] = Math.max(merged.maxAbs[g], Math.abs(value));
                    if (ring) {
                        for (let r = 0; r < rrp; r++) {
                            tq[g * rrp + r] += value * this._q1[(first + f) * this._q1Stride + r];
                        }
                    }
                }
            }
            addFloat64ToSums(merged.ct, ct);
            addFloat64ToSums(merged.tt, tt);
            addFloat64ToSums(merged.sums, tSums);
            if (ring) {
                addFloat64ToSums(merged.tq, tq);
            }
        };

        for (let iteration = 0; iteration < 5; iteration++) {
            for (const fit of fits) {
                const m = fit.positions.length;
                let norm = 0;
                for (let p = 0; p < fit.nUnion; p++) {
                    norm += fit.s[p] * fit.s[p];
                }
                fit.d = Float64Array.from({ length: m }, (_, j) => {
                    let sum = 0;
                    for (let p = 0; p < fit.nUnion; p++) {
                        sum += fit.a[p * m + j] * fit.s[p];
                    }
                    return sum;
                });
                fit.sNorm = norm === 0 ? 1 : norm;
                fit.dots = new Float64Array(m);
                fit.tNorm = 0;
            }
            if (iteration < 4) {
                for (let first = 0; first < nFrames; first += this._chunkFrames) {
                    fitChunk(first, Math.min(first + this._chunkFrames, nFrames));
                }
            } else {
                await this._readInChunks(encodeChunk, addChunk);
            }
            for (const fit of fits) {
                const m = fit.positions.length;
                const tNorm = fit.tNorm === 0 ? 1 : fit.tNorm;
                fit.s = Float64Array.from({ length: fit.nUnion }, (_, p) => {
                    let sum = 0;
                    for (let j = 0; j < m; j++) {
                        sum += fit.a[p * m + j] * fit.dots[j];
                    }
                    return Math.max((sum / tNorm) * fit.mask[p], 0);
                });
            }
        }
        merged.rows = newRows;
        merged.tOmega = new Map(
            requests.map(([k, seed], i) => {
                const k8 = tOmegas[i].length / nComponents4;
                return [`${k},${seed}`, tOmegas[i].slice(0, nComponents * k8)];
            })
        );
        this._merged = merged;
        const n4 = roundUp(this._chunkFrames, 4) / 4;
        const spatial = new Float32Array(fits.reduce((total, fit) => total + fit.nUnion, 0));
        let offset = 0;
        for (const fit of fits) {
            spatial.set(fit.s, offset);
            offset += fit.nUnion;
        }
        return [spatial, this._buffer("temporal_fits", 16 * nComponents * n4)];
    }

    /**
     * the sums of the signals after a merge: those of the preserved signals, then those of the merged ones from
     * _fitMerges, with their statistics (_readTraceStats)
     */
    _addMergedSums(traceSums, preserved) {
        const merged = this._merged;
        const nFrames = this._compression.shape[0];
        const rank = this._compression.rank;
        const means = Float64Array.from(merged.sums, (sum) => sum / nFrames);
        const [norms, tildeSums] = this._readTraceStats(merged.rows, means);
        const n = traceSums.n;
        const nKept = preserved.length;
        const nMerged = merged.sums.length;
        const nNew = nKept + nMerged;
        const join = (x, y) => {
            const joined = new Float64Array(x.length + y.length);
            joined.set(x);
            joined.set(y, x.length);
            return joined;
        };
        const vc = new Float64Array(rank * nNew);
        for (let r = 0; r < rank; r++) {
            preserved.forEach((i, j) => (vc[r * nNew + j] = traceSums.vc[r * n + i]));
            for (let g = 0; g < nMerged; g++) {
                vc[r * nNew + nKept + g] = merged.vt[r * nMerged + g];
            }
        }
        const cc = new Float64Array(nNew * nNew);
        preserved.forEach((i, a) => {
            preserved.forEach((j, b) => (cc[a * nNew + b] = traceSums.cc[i * n + j]));
            for (let g = 0; g < nMerged; g++) {
                const value = merged.ct[i * nMerged + g];
                cc[a * nNew + nKept + g] = value;
                cc[(nKept + g) * nNew + a] = value;
            }
        });
        for (let g = 0; g < nMerged; g++) {
            for (let h = 0; h < nMerged; h++) {
                cc[(nKept + g) * nNew + nKept + h] = merged.tt[g * nMerged + h];
            }
        }
        let cq = null;
        if (merged.tq !== null) {
            const rrp = merged.tq.length / nMerged;
            cq = join(takeRows(traceSums.cq, rrp, preserved), merged.tq);
        }
        return new TraceSums(
            join(take(traceSums.sums, preserved), merged.sums),
            join(take(traceSums.maxAbs, preserved), merged.maxAbs),
            vc,
            cc,
            {
                means: join(take(traceSums.means, preserved), means),
                norms: join(take(traceSums.norms, preserved), norms),
                tildeSums: join(take(traceSums.tildeSums, preserved), tildeSums),
                cq,
            }
        );
    }

    /**
     * One read of V and c in chunks. With source, the signals of initializeSignals or initializeSignalsCustom, c is
     * their traces, written to c. With update, a boolean, c of each chunk is read from c, updated by
     * HALS.temporalUpdate with cNonneg update, q1 of the chunk from q1 if the signals have a ring term, and written
     * back. Otherwise c is read from c.
     *
     * Returns { sums, nonzero, cSums, traceSums }: the sums over all frames of HALS.encodeSpatialSums of each chunk
     * without a ring term, float64, diff not divided by cSq: with a ring term, q0 (c q1^T) from the sums of c q1^T of
     * the chunks is added back to diff (_addRingTerm). With update, also whether each new trace is nonzero at a frame
     * and its sums, and with dense the TraceSums of the new traces (without their statistics): V c and c c^T from GEMMs
     * of each chunk, and c q1^T with a ring term. With yRequest, a list of [columns, seed], the read also computes
     * Y = M Omega of the new traces for the SVDs of the ring model with these columns and seeds
     * (OutOfCoreFluctuatingBaseline.encodeY, setNextY), and with yTraces c Omega of the new traces for the correction
     * of Y after a support update (_yTraces).
     */
    async _readTraces({ source = null, update = null, dense = false, yRequest = null, yTraces = false } = {}) {
        const comp = this._compression;
        const [nFrames, rank] = [comp.shape[0], comp.rank];
        const nPadded = roundUp(this._chunkFrames, 4);
        const signals = this._signals;
        const hals = this._hals;
        const nSignals = signals.nSignals;
        const n4 = roundUp(nSignals, 4);
        const rrp = signals.ringRankPadded;
        const s = signals.structures;
        const sizes = { cSum: nSignals, cSq: nSignals, gram: s.neighbors.length, diff: s.nPairValues };
        const nonzero = new Uint8Array(nSignals);
        const cSums = new Float64Array(nSignals);
        const maxAbs = new Float64Array(nSignals);
        const sumNames = Object.keys(sizes).filter((name) => sizes[name] > 0);
        const ones = this._buffer("ones", 4 * nSignals);
        writeBuffer(ones, new Float32Array(nSignals).fill(1));
        const cBuffer = signals.buffers.temporalDemixed;
        const readsC = source !== null || update !== null;
        // the numbers of the requests of Y and of c Omega of yRequest, set by the first chunk
        let nYs = 0;
        let nOmegas = 0;

        // c of the chunk into c of all frames, with whether each trace is nonzero, its largest magnitude and its sums
        const accumulate = (values, first, last) => {
            if (!readsC) {
                return;
            }
            const c = values[0];
            for (let i = 0; i < nSignals; i++) {
                const start = i * nPadded;
                this._c.set(c.subarray(start, start + last - first), this.rows[i] * nFrames + first);
                let any = false;
                let largest = maxAbs[i];
                for (let t = start; t < start + last - first; t++) {
                    const value = c[t];
                    any ||= value !== 0;
                    largest = Math.max(largest, Math.abs(value));
                }
                nonzero[i] ||= any;
                maxAbs[i] = largest;
                cSums[i] += pairwiseSum(c, start, last - first);
            }
        };

        const encodeChunk = async (encoder, first, last) => {
            await this._writeC(first, last, source);
            if (rrp > 0) {
                await this._writeQ1(first, last);
            }
            if (update !== null) {
                hals.temporalUpdate(update, encoder);
            }
            hals.encodeSpatialSums(encoder, ones);
            let c4 = null;
            if (dense || yTraces) {
                // c in rows padded to a multiple of 4
                c4 = this._buffer("c4", 4 * n4 * nPadded);
                encoder.clearBuffer(c4);
                encoder.copyBufferToBuffer(cBuffer, 0, c4, 0, 4 * nSignals * nPadded);
            }
            if (dense) {
                // V c^T, c c^T and c q1^T of the chunk
                const vcChunk = this._buffer("vc", 4 * rank * n4);
                let g = this._gemm("vc");
                g.setArguments(this._buffers.get("v"), c4, vcChunk, rank, n4, nPadded);
                g.encode(encoder);
                const ccChunk = this._buffer("cc", 4 * n4 * n4);
                g = this._gemm("cc");
                g.setArguments(c4, c4, ccChunk, n4, n4, nPadded);
                g.encode(encoder);
                if (rrp > 0) {
                    const cqChunk = this._buffer("cq", 4 * n4 * rrp);
                    g = this._gemm("cq");
                    g.setArguments(c4, signals.buffers.ringRight, cqChunk, n4, rrp, nPadded);
                    g.encode(encoder);
                }
            }
            const yOutputs = yRequest === null ? [] : this._background.encodeY(encoder, yRequest, first, last);
            const omegaOutputs = yTraces
                ? this._background.encodeOmegaProducts(encoder, yRequest, c4, n4, first, last, false)
                : [];
            // the sums of the chunk added on the GPU, and c of the chunk downloaded
            const firstChunk = first === 0;
            const sumsOf = this._traceSums;
            for (const name of sumNames) {
                sumsOf.encodeAdd(encoder, name, hals.spatialSums[name], sizes[name], firstChunk);
            }
            if (dense) {
                sumsOf.encodeAdd(encoder, "vc", this._buffers.get("vc"), rank * n4, firstChunk);
                sumsOf.encodeAdd(encoder, "cc", this._buffers.get("cc"), n4 * n4, firstChunk);
                if (rrp > 0) {
                    sumsOf.encodeAdd(encoder, "cq", this._buffers.get("cq"), n4 * rrp, firstChunk);
                }
            }
            if (rrp > 0) {
                sumsOf.encodeAdd(encoder, "ringC", hals.ringC, nSignals * rrp, firstChunk);
            }
            yOutputs.forEach(([buffer, length], i) => sumsOf.encodeAdd(encoder, `y${i}`, buffer, length, firstChunk));
            omegaOutputs.forEach(([buffer, length], i) =>
                sumsOf.encodeAdd(encoder, `cOmega${i}`, buffer, length, firstChunk)
            );
            [nYs, nOmegas] = [yOutputs.length, omegaOutputs.length];
            return readsC ? [[cBuffer, nSignals * nPadded]] : [];
        };

        await this._readInChunks(encodeChunk, accumulate);
        // the sums over all frames, float64, in their layouts on the host
        const totals = await this._traceSums.read();
        const sums = Object.fromEntries(
            Object.entries(sizes).map(([name, size]) => [name, size > 0 ? totals[name] : new Float64Array(0)])
        );
        let spatialSums = sums;
        if (rrp > 0) {
            const q0 = await readBuffer(signals.buffers.ringLeft, Float32Array, rank * rrp);
            spatialSums = this._addRingTerm(sums, q0, totals.ringC, 1.0);
        }
        if (yRequest !== null) {
            this._background.setNextY(yRequest.slice(0, nYs).map((request, i) => [request, totals[`y${i}`]]));
        }
        if (yTraces) {
            const products = new Map(
                yRequest.slice(0, nOmegas).map(([k, seed], i) => {
                    const cOmega = totals[`cOmega${i}`];
                    const k8 = cOmega.length / n4;
                    return [`${k},${seed}`, cOmega.slice(0, k8 * nSignals)];
                })
            );
            this._yTraces = { rows: Int32Array.from(this.rows), products };
        }
        let traceSums = null;
        if (dense) {
            const vc = new Float64Array(rank * nSignals);
            for (let r = 0; r < rank; r++) {
                vc.set(totals.vc.subarray(r * n4, r * n4 + nSignals), r * nSignals);
            }
            const cc = new Float64Array(nSignals * nSignals);
            for (let i = 0; i < nSignals; i++) {
                cc.set(totals.cc.subarray(i * n4, i * n4 + nSignals), i * nSignals);
            }
            const cq = rrp > 0 ? totals.cq.slice(0, nSignals * rrp) : null;
            traceSums = new TraceSums(Float64Array.from(cSums), maxAbs, vc, cc, { cq });
        }
        return { sums: spatialSums, nonzero, cSums, traceSums };
    }

    /**
     * One read of V and c in chunks after a ring update: q1 of each chunk (OutOfCoreFluctuatingBaseline
     * .encodeRingRight) into the buffers of the ring term and q1, and the sums over all frames of q1 for the
     * correlation images: V q1^T, q1 q1^T and q1 1, products of each chunk on the GPU in float32 summed over the
     * chunks there (GpuSums). With spatial, returns the sums of HALS.encodeSpatialSums of each chunk with the new ring
     * term, diff not divided by cSq, summed in the same way.
     */
    async _readRingRight(spatial = true) {
        const comp = this._compression;
        const rank = comp.rank;
        const nPadded = roundUp(this._chunkFrames, 4);
        const signals = this._signals;
        const nSignals = signals.nSignals;
        const rrp = signals.ringRankPadded;
        this._checkQ1();
        const s = signals.structures;
        const sizes = { cSum: nSignals, cSq: nSignals, gram: s.neighbors.length, diff: s.nPairValues };
        const ones = this._buffer("ones", 4 * nSignals);
        writeBuffer(ones, new Float32Array(nSignals).fill(1));
        const vQ1 = this._buffer("v_q1", 4 * rank * rrp);
        const q1Gram = this._buffer("q1_gram", 4 * rrp * rrp);
        const q1Sums = this._buffer("q1_sums", 4 * rrp);
        const sumNames = spatial ? Object.keys(sizes).filter((name) => sizes[name] > 0) : [];

        // the sums of the chunk added on the GPU, and q1 of the chunk downloaded
        const encodeChunk = (encoder, first) => {
            this._background.encodeRingRight(encoder);
            if (spatial) {
                this._hals.encodeSpatialSums(encoder, ones);
            }
            const q1 = signals.buffers.ringRight;
            let g = this._gemm("v_q1");
            g.setArguments(this._buffers.get("v"), q1, vQ1, rank, rrp, nPadded);
            g.encode(encoder);
            g = this._gemm("q1_gram");
            g.setArguments(q1, q1, q1Gram, rrp, rrp, nPadded);
            g.encode(encoder);
            // q1 is 0 beyond the frames of the chunk, as M
            this._encodeRowSums(encoder, "q1", q1, nPadded, 0, nPadded, q1Sums, rrp);
            const firstChunk = first === 0;
            const sumsOf = this._traceSums;
            sumsOf.encodeAdd(encoder, "vQ1", vQ1, rank * rrp, firstChunk);
            sumsOf.encodeAdd(encoder, "q1Gram", q1Gram, rrp * rrp, firstChunk);
            sumsOf.encodeAdd(encoder, "q1Sums", q1Sums, rrp, firstChunk);
            for (const name of sumNames) {
                sumsOf.encodeAdd(encoder, name, this._hals.spatialSums[name], sizes[name], firstChunk);
            }
            return [[q1, rrp * nPadded]];
        };
        const addChunk = ([q1], first, last) => {
            for (let t = 0; t < last - first; t++) {
                for (let r = 0; r < rrp; r++) {
                    this._q1[(first + t) * rrp + r] = q1[r * nPadded + t];
                }
            }
        };

        await this._readInChunksWithC(encodeChunk, addChunk);
        // the sums over all frames, float64
        const totals = await this._traceSums.read();
        const ring = { vQ1: totals.vQ1, q1Gram: totals.q1Gram, q1Sums: totals.q1Sums };
        this._ringSums = ring;
        this._correlation.ringSums = ring;
        if (!spatial) {
            return null;
        }
        return Object.fromEntries(
            Object.entries(sizes).map(([name, size]) => [name, size > 0 ? totals[name] : new Float64Array(0)])
        );
    }

    /** _readInChunks with c of the current signals of each chunk written into its buffer before encodeChunk */
    _readInChunksWithC(encodeChunk, addChunk) {
        return this._readInChunks(async (encoder, first, last) => {
            await this._writeC(first, last);
            return encodeChunk(encoder, first, last);
        }, addChunk);
    }

    /**
     * c of the frames first:last into its buffer, 0 beyond them, through the mapped buffers of the UploadPool, as the
     * rows of V: the traces of the current signals, or with source those of its signals (OutOfCoreSignals). The values
     * go through an array of the chunk that the calls reuse: a new array of a chunk took about half as long as its
     * writeBuffer in Firefox, and a writeBuffer about 6 times as long as the copy of its bytes into a mapped buffer
     */
    async _writeC(first, last, source = null) {
        const nFrames = this._compression.shape[0];
        const nPadded = roundUp(this._chunkFrames, 4);
        const n = this._signals.nSignals;
        if (this._cChunk === null || this._cChunk.length < n * nPadded) {
            this._cChunk = new Float32Array(n * nPadded);
        }
        const c = this._cChunk;
        for (let i = 0; i < n; i++) {
            // the values of the trace of signal i, and the index of its first frame in them
            const [values, offset] = source === null ? [this._c, this.rows[i] * nFrames] : [source.c[i], 0];
            c.set(values.subarray(offset + first, offset + last), i * nPadded);
            c.fill(0, i * nPadded + last - first, (i + 1) * nPadded);
        }
        await this._uploads.write(this._signals.buffers.temporalDemixed, c.subarray(0, n * nPadded));
    }

    /**
     * q1 of the ring term of the frames first:last into its buffers, q1 and q1^T, 0 beyond them, through the mapped
     * buffers of the UploadPool, from two arrays of the chunk that the calls reuse
     */
    async _writeQ1(first, last) {
        if (this._q1 === null) {
            return;
        }
        const nPadded = roundUp(this._chunkFrames, 4);
        const rrp = this._signals.ringRankPadded;
        if (this._q1Chunks === null || this._q1Chunks[0].length !== rrp * nPadded) {
            this._q1Chunks = [new Float32Array(rrp * nPadded), new Float32Array(nPadded * rrp)];
        }
        const [q1, q1T] = this._q1Chunks;
        const n = last - first;
        for (let t = 0; t < n; t++) {
            for (let r = 0; r < rrp; r++) {
                const value = this._q1[(first + t) * this._q1Stride + r];
                q1[r * nPadded + t] = value;
                q1T[t * rrp + r] = value;
            }
        }
        // the frames beyond the chunk, which hold values of a longer chunk before
        for (let r = 0; r < rrp; r++) {
            q1.fill(0, r * nPadded + n, (r + 1) * nPadded);
        }
        q1T.fill(0, n * rrp);
        const b = this._signals.buffers;
        await this._uploads.write(b.ringRight, q1);
        await this._uploads.write(b.ringRightT, q1T);
    }

    /**
     * HALS.encodeSpatialUpdate from the sums of _readTraces, diff divided by cSq as masknmf divides it, for signals,
     * the signals of the HALS, by default those of demix
     */
    _spatialUpdate(sums, signals = null) {
        const s = (signals ?? this._signals).structures;
        const [blockColPtr] = this._spatial.getBlockStructure();
        const diff = new Float32Array(sums.diff.length);
        for (let p = 0; p < s.pairBlocks.length; p++) {
            const [block, signal, offset] = [s.pairBlocks[p], s.pairSignals[p], s.pairValueOffsets[p]];
            for (let k = 0; k < blockColPtr[block + 1] - blockColPtr[block]; k++) {
                diff[offset + k] = sums.diff[offset + k] / sums.cSq[signal];
            }
        }
        for (const [name, values] of Object.entries({ ...sums, diff })) {
            if (values.length > 0) {
                writeBuffer(this._hals.spatialSums[name], Float32Array.from(values));
            }
        }
        const encoder = this._newEncoder();
        this._hals.encodeSpatialUpdate(encoder);
        this._submit(encoder);
    }

    /**
     * V of the chunk of frames first:last into the buffer of the movie [rank, chunk frames rounded up to 4], 0 beyond
     * them: a copy of its buffer if the chunk stays on the GPU, else v_columns.wgsl from the rows of the file of V,
     * which _prefetchV reads for this chunk or _uploadRows reads now; the read of the rows of the next chunk starts
     * once these are here. The first chunks of V stay on the GPU after their first read, as many as _getResidentChunks
     * gives. Into encoder if given, else submitted.
     */
    async _writeV(first, last, encoder = null) {
        const comp = this._compression;
        const chunk = Math.floor(first / this._chunkFrames);
        const nPadded = roundUp(this._chunkFrames, 4);
        const nbytes = 4 * comp.rank * nPadded;
        const v = this._buffers.get("v");
        const submit = encoder === null;
        const commandEncoder = encoder ?? this._newEncoder();
        if (this._resident.has(chunk)) {
            commandEncoder.copyBufferToBuffer(this._resident.get(chunk), 0, v, 0, nbytes);
        } else {
            await this._uploadRows(first, last, last);
            this._encodeVColumns(commandEncoder, "chunk", v, nPadded, last - first, 0, nPadded);
            this._nResident ??= await this._getResidentChunks();
            if (this._resident.size < this._nResident) {
                const resident = createEmptyBuffer(nbytes);
                commandEncoder.copyBufferToBuffer(v, 0, resident, 0, nbytes);
                this._resident.set(chunk, resident);
            }
        }
        if (submit) {
            this._submit(commandEncoder);
        }
    }

    /**
     * One read of V in chunks of frames: for each chunk first:last, V into the buffer of the movie (_writeV), then
     * encodeChunk(encoder, first, last) encodes the work of the chunk and returns the reads [buffer, length] of its
     * float32 results, which the same submission copies into a buffer that maps for reading. addChunk(values, first,
     * last) adds the values of the reads, in their order, chunk after chunk: views of the mapped buffer, with no copy,
     * which the unmap after addChunk makes empty, so addChunk copies the values that it keeps. The work of the next
     * chunk is encoded and submitted while the GPU works on the chunk before it, and the rows of V of the next chunk
     * are read from the file while the rows of a chunk go to the GPU (_uploadRows), or after the submission of a chunk
     * that stays on the GPU (_prefetchV). The values of a chunk are added after the submission of the next two chunks,
     * so that its readback has ended then and the page does not wait for it.
     */
    async _readInChunks(encodeChunk, addChunk) {
        const nFrames = this._compression.shape[0];
        // the readbacks of the last two chunks, which wait for their addChunk, the first one first
        const pending = [];
        const finish = async ({ staging, offsets, reads, mapping, first, last }) => {
            await pollUntil(mapping);
            const mapped = staging.getMappedRange();
            const values = reads.map(([, arrayType, length], i) => new arrayType(mapped, offsets[i], length));
            await addChunk(values, first, last);
            staging.unmap();
            this._returnStaging(staging);
        };
        for (let first = 0; first < nFrames; first += this._chunkFrames) {
            const last = Math.min(first + this._chunkFrames, nFrames);
            const encoder = this._newEncoder();
            await this._writeV(first, last, encoder);
            const reads = (await encodeChunk(encoder, first, last)).map(([buffer, length]) => [
                buffer,
                Float32Array,
                length,
            ]);
            const [staging, offsets] = encodeReadback(encoder, reads, this._takeStaging(getReadbackBytes(reads)));
            this._submit(encoder);
            const mapping = staging.mapAsync(GPUMapMode.READ);
            this._prefetchV(last);
            if (pending.length === 2) {
                await finish(pending.shift());
            }
            pending.push({ staging, offsets, reads, mapping, first, last });
        }
        for (const chunk of pending) {
            await finish(chunk);
        }
    }

    /**
     * a buffer of the readbacks of _readInChunks of at least nbytes, unmapped: one that the chunks before used, or a
     * new one, a quarter larger, so that the next reads use it again
     */
    _takeStaging(nbytes) {
        const index = this._staging.findIndex((buffer) => buffer.size >= nbytes);
        if (index >= 0) {
            return this._staging.splice(index, 1)[0];
        }
        return createReadbackBuffer(roundUp(Math.max(Math.ceil(1.25 * nbytes), 4), 4));
    }

    /**
     * staging, a buffer of _takeStaging, unmapped, back for the next chunks: three such buffers suffice, one for the
     * chunk that _readInChunks encodes and two for the chunks whose readbacks wait, so the smallest of more goes
     */
    _returnStaging(staging) {
        this._staging.push(staging);
        if (this._staging.length > 3) {
            this._staging.sort((a, b) => a.size - b.size);
            this._staging.shift().destroy();
        }
    }

    /**
     * V of the window of frames from first into the buffer of the movie of a window [rank, windowFrames rounded up to
     * 4], 0 beyond them: v_columns.wgsl from the rows of the file of V of each chunk of frames of the window
     */
    async _writeWindowV(first) {
        const window = this.windowFrames;
        const nPadded = roundUp(window, 4);
        const v = this._windowMovie.temporalCompressed;
        // the read of the next chunk is not that of these rows
        this._dropPrefetch();
        for (let start = 0; start < window; start += this._chunkFrames) {
            const n = Math.min(this._chunkFrames, window - start);
            await this._uploadRows(first + start, first + start + n, start + n < window ? first + start + n : null);
            const encoder = this._newEncoder();
            // the last chunk also writes the zeros of the columns beyond the window
            const columns = start + n < window ? n : nPadded - start;
            this._encodeVColumns(encoder, "window", v, nPadded, n, start, columns);
            this._submit(encoder);
        }
    }

    /**
     * v_columns.wgsl of the shader of key: the rows of the file of V of nFrames frames in their buffer, selected,
     * offset and transposed into the columns firstColumn to firstColumn + nColumns of v [rank, nCols], 0 in those
     * beyond the frames. The uniform of the shader holds the last values given at the submission.
     */
    _encodeVColumns(encoder, key, v, nCols, nFrames, firstColumn, nColumns) {
        const comp = this._compression;
        const shader = this._shader("out_of_core/v_columns", key);
        setConstantsAndResources(
            shader,
            { rank: comp.rank, n_file_columns: comp.vFileColumns, n_cols: nCols },
            { 0: this._getRowsBuffer(), 1: this._vColumns, 2: this._vOffsets, 3: v }
        );
        shader.setUniform(4, new Uint32Array([nFrames, firstColumn, nColumns, 0]));
        // tiles of 32 rows of v and 32 columns
        shader.encode(encoder, Math.ceil(comp.rank / 32), Math.ceil(nColumns / 32));
    }

    /**
     * the rows of the file of V of the frames first:last into their buffer on the GPU [chunk frames, vFileColumns],
     * piece by piece as the worker reads them (_readPieces), through the mapped buffers of an UploadPool: the pieces
     * that _prefetchV reads, if it reads these rows, else read now. The reads of the rows from next, the rows that the
     * caller writes next if not null, queue behind these (_prefetchV), so that they run while these go to the GPU. The
     * copies come after the GPU work submitted before, which may still read the rows before them
     */
    async _uploadRows(first, last, next = null) {
        let pieces;
        if (this._prefetched !== null && this._prefetched.first === first) {
            pieces = this._prefetched.pieces;
            this._prefetched = null;
        } else {
            this._dropPrefetch();
            pieces = this._readPieces(first, last);
        }
        if (next !== null) {
            this._prefetchV(next);
        }
        const rowBytes = 4 * this._compression.vFileColumns;
        for (const [start, read] of pieces) {
            const rows = await read;
            await this._uploads.write(this._getRowsBuffer(), rows, rowBytes * (start - first));
            this._readBuffers.push(rows.buffer);
        }
    }

    /**
     * the reads of the rows of the file of V of the chunk from frame first, while the rows before them go to the GPU
     * and the GPU works on the chunk before, unless these rows are read already, the chunk stays on the GPU or first is
     * the end of the frames
     */
    _prefetchV(first) {
        if (this._prefetched !== null && this._prefetched.first === first) {
            return;
        }
        const nFrames = this._compression.shape[0];
        this._dropPrefetch();
        if (first >= nFrames || this._resident.has(Math.floor(first / this._chunkFrames))) {
            return;
        }
        const last = Math.min(first + this._chunkFrames, nFrames);
        this._prefetched = { first, pieces: this._readPieces(first, last) };
    }

    /**
     * the reads of the rows of the file of V of the frames first:last in pieces, one buffer of the uploads each
     * (UPLOAD_CHUNK_BYTES), into buffers of _readBuffers, which come back with the rows: [the first frame of the piece,
     * the promise of its rows] of each piece, in their order, which is that of the reads in the worker
     */
    _readPieces(first, last) {
        const nColumns = this._compression.vFileColumns;
        const pieceFrames = Math.max(1, Math.floor(UPLOAD_CHUNK_BYTES / (4 * nColumns)));
        const pieces = [];
        for (let start = first; start < last; start += pieceFrames) {
            const buffer = this._readBuffers.pop() ?? new ArrayBuffer(4 * pieceFrames * nColumns);
            const read = this._compression.vFile.read(start, Math.min(start + pieceFrames, last), buffer);
            // an error of the read shows where _uploadRows awaits it
            read.catch(() => {});
            pieces.push([start, read]);
        }
        return pieces;
    }

    /** the reads of _prefetchV dropped: their buffers back into _readBuffers once they are read */
    _dropPrefetch() {
        for (const [, read] of this._prefetched?.pieces ?? []) {
            read.then((rows) => this._readBuffers.push(rows.buffer), () => {});
        }
        this._prefetched = null;
    }

    /** the buffer of the rows of the file of V of a chunk [chunk frames, vFileColumns] */
    _getRowsBuffer() {
        return this._buffer("v_rows", 4 * this._chunkFrames * this._compression.vFileColumns);
    }

    /**
     * The number of chunks of V that stay on the GPU: RESIDENT_PART of the free GPU memory less the estimated buffers
     * that the steps make later (_getReservedBytes) and RESIDENT_MARGIN_BYTES, at most all chunks
     */
    async _getResidentChunks() {
        const comp = this._compression;
        const nChunks = Math.ceil(comp.shape[0] / this._chunkFrames);
        const chunkBytes = 4 * comp.rank * roundUp(this._chunkFrames, 4);
        const reserved = this._getReservedBytes() + RESIDENT_MARGIN_BYTES;
        const free = await measureDeviceMemory(
            getDevice(),
            2 ** 28,
            reserved + Math.floor(((nChunks + 1) * chunkBytes) / RESIDENT_PART)
        );
        return Math.min(nChunks, Math.floor(Math.max(0, RESIDENT_PART * (free - reserved)) / chunkBytes));
    }

    /**
     * An estimate of the GPU memory of the buffers that the steps make after the first read: the movie of a window and
     * its local correlation image if they are not made yet, the envelopes of its detrender, the Gram matrices of the
     * cells of CorrelationImages, the work buffers of the ring model for its largest rank (backgroundSketch + 5 columns
     * of FluctuatingBaseline) as they grow, and the buffers of the signals of HALS, CorrelationImages, the reads and
     * the windows for a signal per 200 pixels, at least 1000
     */
    _getReservedBytes() {
        const comp = this._compression;
        const [, height, width] = comp.shape;
        const nPixels = height * width;
        const window4 = roundUp(this.windowFrames, 4);
        const chunk4 = roundUp(this._chunkFrames, 4);
        const cellSize = this._spatial.cellSize;
        let reserved = 0;
        if (this._windowLocal === null) {
            // V of the window, the traces of a band of rows and the band before, the partial sums
            reserved += 4 * comp.rank * window4 + 4 * (cellSize + 1) * width * window4 + 128 * nPixels;
        }
        // the envelopes of the detrender of a band of the local correlation image
        reserved += Math.min(MAX_ENVELOPE_BYTES, 4 * cellSize * width * window4);
        const [cellColPtr, cellCols] = this._spatial.getCellStructure();
        let gramSize = 0;
        for (let cell = 0; cell + 1 < cellColPtr.length; cell++) {
            gramSize += roundUp(cellColPtr[cell + 1] - cellColPtr[cell], 4) ** 2;
        }
        reserved += 6 * 4 * gramSize;
        // left_t, x_t and wx_t [k8, n_pixels] and the partial sums of the two projections [k8, tile columns of U] of
        // the ring model, each up to 1.5 times its size as checkBufferSize grows it, p1, z, phi, the products and
        // V q1^T [rank, k8], and the rows of Q^T M and of q1 of writeRingRight
        const k8 = roundUp(300 + 5, 8);
        reserved += Math.floor(1.5 * 4 * k8 * (3 * nPixels + 2 * cellCols.length)) + 5 * 4 * comp.rank * k8;
        reserved += 2 * 4 * Math.min(comp.shape[0] * k8, RING_CHUNK_VALUES);
        // W and the sums [rank, n4] of the signals, their rows of frames of a chunk, and their traces in a window
        const n4 = roundUp(Math.max(1000, Math.floor(nPixels / 200)), 4);
        reserved += 4 * 4 * comp.rank * n4 + 24 * 4 * n4 * chunk4 + 4 * n4 * window4;
        // the mapped buffers of the uploads of the rows of the file of V
        reserved += this._uploads.maxBytes;
        return reserved;
    }

    /**
     * frees the GPU memory of the demixer now: the chunks of V, the buffers by name (GPUComputation.destroy), U and the
     * images of its movies, V of the movie of a window, the buffers of its local correlation image, correlation images
     * and merger, of the readbacks, of the uploads of the rows of V and of the sums of its reads. The signals and the
     * ring term stay, for the frames of the page that show them
     */
    destroy() {
        this._prefetched = null;
        this._uploads.destroy();
        this._resident.forEach((buffer) => buffer.destroy());
        this._resident.clear();
        this._windowLocal?.destroy();
        this._correlation?.destroy();
        this._merger?.destroy();
        for (const movie of [this._movie, this._windowMovie]) {
            movie?.meanImage.destroy();
            movie?.noiseVarianceImage.destroy();
        }
        this._windowMovie?.temporalCompressed.destroy();
        this._windowMovie = this._windowLocal = null;
        destroySpatialBuffers(this._spatial);
        this._vColumns.destroy();
        this._vOffsets.destroy();
        this._staging.forEach((buffer) => buffer.destroy());
        this._staging = [];
        this._traceSums.destroy();
        super.destroy();
    }

    /**
     * masknmf's peaks of the local correlation image image [height * width] (find_local_peaks_2d), as Demixer finds
     * them (local_peaks.wgsl): the pixels of the superpixels in row-major order
     */
    async _findPeaks(image, madCorrelationThreshold, minPeakDistance) {
        const [, height, width] = this._compression.shape;
        const peaks = this._buffer("peaks", 4 * height * width);
        const shader = this._shader("local_peaks");
        setConstantsAndResources(
            shader,
            { height, width, radius: minPeakDistance, threshold: madCorrelationThreshold },
            { 0: createBuffer(Float32Array.from(image)), 1: peaks }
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

    /** the rows of U at pixels in CSR, { indptr, indices, data }: the entries of U are in coalesced order */
    _getURows(pixels) {
        const comp = this._compression;
        const [, height, width] = comp.shape;
        const u = comp.u;
        const uPtr = getPointers(bincount(u.rows, height * width));
        const indptr = getPointers(Array.from(pixels, (pixel) => uPtr[pixel + 1] - uPtr[pixel]));
        const indices = new Uint32Array(indptr.at(-1));
        const data = new Float32Array(indptr.at(-1));
        pixels.forEach((pixel, k) => {
            indices.set(u.cols.subarray(uPtr[pixel], uPtr[pixel + 1]), indptr[k]);
            data.set(u.values.subarray(uPtr[pixel], uPtr[pixel + 1]), indptr[k]);
        });
        return { indptr, indices, data };
    }

    /** U mean(V) [n_pixels], float64, from the entries of U in their order, as scipy's product */
    _getUVMean() {
        const comp = this._compression;
        const [, height, width] = comp.shape;
        const { rows, cols, values } = comp.u;
        const product = new Float64Array(height * width);
        for (let e = 0; e < rows.length; e++) {
            product[rows[e]] += values[e] * this._vMean[cols[e]];
        }
        return product;
    }

    /**
     * the traces of one-pixel signals of value 1 at the pixels of the rows of U rows after a temporal HALS update from
     * 0, max(U[p] V - baselines, 0), in the frames first:last, into the buffer that it returns, [n_signals, chunk
     * frames rounded up to 4], 0 beyond the frames (superpixel_traces.wgsl). Keeps V of these frames for
     * _getSuperpixelSums. rowBuffers holds the buffers of the rows and of baselines
     */
    async _encodeTraces(rowBuffers, nSignals, first, last) {
        const n4 = roundUp(this._chunkFrames, 4) / 4;
        await this._writeV(first, last);
        const c = this._buffer("traces", 16 * nSignals * n4);
        const shader = this._shader("out_of_core/superpixel_traces");
        setConstantsAndResources(
            shader,
            { n4, n_peaks: nSignals },
            { ...rowBuffers, 4: this._buffers.get("v"), 5: c }
        );
        shader.setUniform(9, new Uint32Array([last - first, 0, 0, 0]));
        const encoder = this._newEncoder();
        shader.encode(encoder, ...dispatchGrid(Math.ceil((nSignals * n4) / 64)));
        this._submit(encoder);
        return c;
    }

    /**
     * The sums over all frames of the traces of the one-pixel signals at the pixels of the rows of U rows
     * (_encodeTraces), V read once in chunks: the sum of each trace, its product with itself and with the traces of the
     * pairs of neighbors of getPatchPairs (trace_products.wgsl), and V c at the nonzero columns of rows
     * (superpixel_traces.wgsl). The traces go to traces [n_signals, n_frames]. Returns [sums, self products, pair
     * products, V c at the nonzeros of rows], float64.
     */
    async _getSuperpixelSums(rows, baselines, neighborPtr, neighbors, traces) {
        const nFrames = this._compression.shape[0];
        const n4 = roundUp(this._chunkFrames, 4) / 4;
        const nSignals = rows.indptr.length - 1;
        const nnz = rows.data.length;
        const counts = [nSignals, nSignals, neighbors.length, nnz];
        const totals = counts.map((count) => new Float64Array(count));
        const names = ["sums", "self_products", "pair_products", "v_products"];
        const products = this._shader("out_of_core/superpixel_traces", null, { entryPoint: "superpixel_products" });
        const pairs = this._shader("trace_products", "superpixels", { reductions: true });
        const graph = { 2: createBuffer(neighborPtr), 3: createBuffer(neighbors) };
        const entryPeaks = createBuffer(getEntryGroups(rows.indptr));
        const columns = createBuffer(rows.indices);
        const rowBuffers = {
            0: createBuffer(rows.indptr),
            1: columns,
            2: createBuffer(rows.data),
            3: createBuffer(baselines),
        };
        for (let first = 0; first < nFrames; first += this._chunkFrames) {
            const last = Math.min(first + this._chunkFrames, nFrames);
            const c = await this._encodeTraces(rowBuffers, nSignals, first, last);
            const encoder = this._newEncoder();
            const sums = this._buffer("sums", 4 * nSignals);
            this._encodeRowSums(encoder, "traces", c, 4 * n4, 0, last - first, sums, nSignals);
            setConstantsAndResources(
                pairs,
                { n4 },
                {
                    0: c,
                    1: c,
                    ...graph,
                    4: this._buffer("pair_products", 4 * neighbors.length),
                    5: this._buffer("self_products", 4 * nSignals),
                }
            );
            pairs.setUniform(6, new Uint32Array([nSignals, 0, 0, 0]));
            pairs.encode(encoder, ...dispatchGrid(nSignals));
            setConstantsAndResources(
                products,
                { n4, nnz },
                {
                    1: columns,
                    4: this._buffers.get("v"),
                    6: c,
                    7: entryPeaks,
                    8: this._buffer("v_products", 4 * nnz),
                }
            );
            products.encode(encoder, ...dispatchGrid(Math.ceil(nnz / 64)));
            this._submit(encoder);
            this._prefetchV(last);
            // the traces and the sums of the chunk in one transfer
            const parts = names.map((name, k) => [k, name]).filter(([k]) => counts[k] > 0);
            const values = await readBuffers([
                [c, Float32Array, nSignals * 4 * n4],
                ...parts.map(([k, name]) => [this._buffers.get(name), Float32Array, counts[k]]),
            ]);
            for (let i = 0; i < nSignals; i++) {
                const start = i * 4 * n4;
                traces.set(values[0].subarray(start, start + last - first), i * nFrames + first);
            }
            parts.forEach(([k], index) => addToSums(totals[k], values[1 + index]));
        }
        return totals;
    }
}

/** the indices of the values of x that are not 0 */
function nonzeroIndices(x) {
    const indices = [];
    x.forEach((value, i) => {
        if (value !== 0) {
            indices.push(i);
        }
    });
    return Uint32Array.from(indices);
}

/** the rows indices of x [*, rowLength], views of x */
function getRows(x, rowLength, indices) {
    return Array.from(indices, (row) => x.subarray(row * rowLength, (row + 1) * rowLength));
}

/** [k, seed] of a key of the Y of a random matrix */
function parseYKey(key) {
    return key.split(",").map(Number);
}

/** x [m, inner] times y [inner, n], float64 row-major values: [m, n] */
function matmul(x, y, m, inner, n) {
    const out = new Float64Array(m * n);
    for (let i = 0; i < m; i++) {
        for (let j = 0; j < n; j++) {
            let sum = 0;
            for (let l = 0; l < inner; l++) {
                sum += x[i * inner + l] * y[l * n + j];
            }
            out[i * n + j] = sum;
        }
    }
    return out;
}

/** x [m, n] transposed, [n, m] */
function transpose(x, m, n) {
    const out = new Float64Array(m * n);
    for (let i = 0; i < m; i++) {
        for (let j = 0; j < n; j++) {
            out[j * m + i] = x[i * n + j];
        }
    }
    return out;
}
