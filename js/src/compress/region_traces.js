// The traces of a region of the field of view for the compression tab of main.js: the mean over the pixels of the
// region in each frame, of the movie that the compression read (before the compression) and of the compressed movie in
// the units of the movie (after the compression). The compressed movie is masknmf's CompressionArray with rescale and
// its trend: U V times the noise std image, plus the mean image, plus the trend. Its mean over the region is the sum
// of w_j V[j, t] over the columns j of U, with the weights w_j from U and the noise std image on the CPU, computed on
// the GPU into a buffer that the line plots read (weighted_rows of region_traces.wgsl), plus the mean and the trend of
// the region from the CPU. Before the compression, the trace is the mean of the rows of the region read from the file,
// on the CPU; for a raw movie with a motion correction, the mean of its motion corrected rows on the GPU (region_means
// of region_traces.wgsl): MotionCorrection corrects only the rows of the region, from the rows of the raw frames that
// they need, as it corrects the row groups of the compression. Also the lines of the signal plots of the demixing tab:
// the traces of signals times a scale, and masknmf's compression_array_roi_averages, the mean of U V without rescaling
// over the support of a footprint, both with weighted_rows.

import {
    GPUComputation,
    dispatchGrid,
    readBuffer,
    roundUp,
    setConstantsAndResources,
    writeBuffer,
} from "../core/gpu.js";
import { bincount, getPointers } from "../core/arrays.js";
import { MOTION_CORRECTION_SHADERS, MotionCorrection } from "../motion_correct/motion_correction.js";

// the WGSL files of RegionTraces, with those of its MotionCorrection, for preloadShaders
export const REGION_TRACES_SHADERS = ["region_traces.wgsl", ...MOTION_CORRECTION_SHADERS];

// the most bytes of the rows of each read of the file for the trace before the compression, as float32 values
const READ_BYTES = 2 ** 26;

/**
 * the mean and the trend of the compressed movie over the region pixels in each frame into base, a typed array of at
 * least the frames of compression: the mean of the mean image over the pixels, plus the sums of masknmf's spatial
 * trend basis over them times its temporal trend basis divided by the pixels; returns base
 */
function getRegionBase(compression, pixels, base) {
    const { shape, meanImage, spatialTrendBasis, temporalTrendBasis } = compression;
    const [nFrames, height, width] = shape;
    const n = pixels.length;
    const splineRank = spatialTrendBasis === null ? 0 : spatialTrendBasis.length / (height * width);
    const trendSums = new Float64Array(splineRank);
    let meanSum = 0;
    for (const pixel of pixels) {
        meanSum += meanImage[pixel];
        for (let r = 0; r < splineRank; r++) {
            trendSums[r] += spatialTrendBasis[pixel * splineRank + r];
        }
    }
    for (let t = 0; t < nFrames; t++) {
        let value = meanSum / n;
        for (let r = 0; r < splineRank; r++) {
            value += (trendSums[r] / n) * temporalTrendBasis[r * nFrames + t];
        }
        base[t] = value;
    }
    return base;
}

/**
 * The traces of the regions of a compression, a region the indices of its pixels in the field of view, sorted:
 * compression is the result of Compressor.compress, compressionBuffers its CompressionBuffers on the GPU
 */
export class RegionTraces extends GPUComputation {
    constructor(compression, compressionBuffers) {
        super();
        const [nFrames, height, width] = compression.shape;
        this._compression = compression;
        this._compressionBuffers = compressionBuffers;
        // the length of the rows of the traces, as V holds the frames, also for the buffers of one frame of an
        // out-of-core compression
        this._nFramesPadded = roundUp(nFrames, 4);
        // the entries of U of each pixel: U is in coalesced order, by pixel, then by column
        this._pixelPtr = getPointers(bincount(compression.u.rows, height * width));
    }

    /**
     * The trace of the compressed movie over the region pixels: { buffer, getValue }, its values in buffer on the GPU,
     * one per frame, until the next call, and getValue(t), its value at frame t from V on the CPU
     */
    getCompressedTrace(pixels) {
        const { shape, v } = this._compression;
        const nFrames = shape[0];
        const { nFramesPadded, temporalCompressed } = this._compressionBuffers;
        const { components, weights } = this._getColumnWeights(pixels, true);
        const base = getRegionBase(this._compression, pixels, new Float32Array(nFramesPadded));
        const baseBuffer = this._buffer("base", 4 * nFramesPadded);
        writeBuffer(baseBuffer, base);
        const trace = this._buffer("trace", 4 * nFramesPadded);
        this._encodeWeightedRows("trace", temporalCompressed, [{ components, weights, offset: 0 }], baseBuffer, trace);
        const getValue = (t) => {
            let value = base[t];
            for (let j = 0; j < components.length; j++) {
                value += weights[j] * v[components[j] * nFrames + t];
            }
            return value;
        };
        return { buffer: trace, getValue };
    }

    /**
     * The trace of the compressed movie over the region pixels as getCompressedTrace gives it, for an out-of-core
     * compression whose V stays in its file (an OutOfCoreCompression as the compression of the constructor): the sums
     * of w_j V[j, t] from the chunks of V read from its file on the CPU, plus the mean and the trend of the region, the
     * trend from the basis of its detrender, or from its trend bases (fromCompression). onProgress(nDone, nFrames), if
     * given, runs after each chunk.
     */
    async getFileCompressedTrace(pixels, onProgress = null) {
        const compression = this._compression;
        const { meanImage, trendCoefficients, detrender, streamingChunkFrames, rank } = compression;
        const [nFrames, height, width] = compression.shape;
        const n = pixels.length;
        const { components, weights } = this._getColumnWeights(pixels, true);
        // the mean of the region and its trend in each frame: from the trend bases if the compression has them, else
        // the coefficients of the trend summed over the region times the basis less its mean over the frames, which
        // has 4 nonzero functions at each frame
        const base = new Float64Array(nFrames);
        if (trendCoefficients === null) {
            getRegionBase(compression, pixels, base);
        } else {
            let meanSum = 0;
            for (const pixel of pixels) {
                meanSum += meanImage[pixel];
            }
            base.fill(meanSum / n);
            const basisRank = detrender.rank;
            const trendSums = new Float64Array(basisRank);
            for (let r = 0; r < basisRank; r++) {
                for (const pixel of pixels) {
                    trendSums[r] += trendCoefficients[r * height * width + pixel];
                }
            }
            const [first, values] = detrender.getFrameBasis(0, nFrames);
            const basisMeans = new Float64Array(basisRank);
            for (let t = 0; t < nFrames; t++) {
                for (let i = 0; i < 4; i++) {
                    basisMeans[first[t] + i] += values[4 * t + i] / nFrames;
                }
            }
            const constant = trendSums.reduce((total, sum, r) => total - (sum / n) * basisMeans[r], 0);
            for (let t = 0; t < nFrames; t++) {
                let value = constant;
                for (let i = 0; i < 4; i++) {
                    value += (trendSums[first[t] + i] / n) * values[4 * t + i];
                }
                base[t] += value;
            }
        }
        const trace = new Float32Array(roundUp(nFrames, 4));
        for (let start = 0; start < nFrames; start += streamingChunkFrames) {
            const stop = Math.min(start + streamingChunkFrames, nFrames);
            const rows = await compression.readV(start, stop);
            for (let t = start; t < stop; t++) {
                let value = base[t];
                const offset = (t - start) * rank;
                for (let j = 0; j < components.length; j++) {
                    value += weights[j] * rows[offset + components[j]];
                }
                trace[t] = value;
            }
            onProgress?.(stop, nFrames);
        }
        const buffer = this._buffer("file trace", trace.byteLength);
        writeBuffer(buffer, trace);
        return { buffer, getValue: (t) => trace[t] };
    }

    /**
     * The traces of signals into out from row row on, rows of n_frames_padded values: in row row + i the row signals[i]
     * of traces, the traces of the signals [n_signals, n_frames_padded], times scales[i], plus constants[i] if given.
     * Submits the work.
     */
    writeScaledTraces(traces, signals, scales, out, row = 0, constants = null) {
        const nFramesPadded = this._nFramesPadded;
        const terms = signals.map((signal, i) => ({
            components: Uint32Array.of(signal),
            weights: Float32Array.of(scales[i]),
            offset: (row + i) * nFramesPadded,
            constant: constants?.[i] ?? 0,
        }));
        this._encodeWeightedRows("scaled", traces, terms, this._getZeros(), out);
    }

    /**
     * masknmf's compression_array_roi_averages into out from row row on, rows of n_frames_padded values: in row row + i
     * the mean of the compressed movie U V without rescaling over regions[i], the pixels of a region. Submits the work.
     */
    writeCompressedMeans(regions, out, row = 0) {
        const { nFramesPadded, temporalCompressed } = this._compressionBuffers;
        const terms = regions.map((pixels, i) => ({
            ...this._getColumnWeights(pixels, false),
            offset: (row + i) * nFramesPadded,
        }));
        this._encodeWeightedRows("means", temporalCompressed, terms, this._getZeros(), out);
    }

    /**
     * the rows of writeCompressedMeans, [regions.length, n_frames_padded] float32, for an out-of-core compression whose
     * V stays in its file (an OutOfCoreCompression as the compression of the constructor): the sums of w_j V[j, t] from
     * the chunks of V read from its file on the CPU
     */
    async getFileCompressedMeans(regions) {
        const compression = this._compression;
        const { streamingChunkFrames, rank } = compression;
        const nFrames = compression.shape[0];
        const nFramesPadded = this._nFramesPadded;
        const terms = regions.map((pixels) => this._getColumnWeights(pixels, false));
        const means = new Float32Array(regions.length * nFramesPadded);
        for (let start = 0; start < nFrames; start += streamingChunkFrames) {
            const stop = Math.min(start + streamingChunkFrames, nFrames);
            const rows = await compression.readV(start, stop);
            terms.forEach(({ components, weights }, i) => {
                for (let t = start; t < stop; t++) {
                    let value = 0;
                    const offset = (t - start) * rank;
                    for (let j = 0; j < components.length; j++) {
                        value += weights[j] * rows[offset + components[j]];
                    }
                    means[i * nFramesPadded + t] = value;
                }
            });
        }
        return means;
    }

    /**
     * The trace of the movie that the compression read over the region pixels, a Float32Array of one value per frame:
     * the mean of the rows of the region read from movie, in reads of at most READ_BYTES, or with motionCorrection,
     * for a raw movie, the mean of its motion corrected rows on the GPU (_getCorrectedTrace). onProgress(nDone,
     * nFrames) runs after each read.
     */
    async getMovieTrace(movie, motionCorrection, pixels, onProgress) {
        const [nFrames, , width] = this._compression.shape;
        const rows = [Math.floor(pixels[0] / width), Math.floor(pixels[pixels.length - 1] / width) + 1];
        if (motionCorrection !== null) {
            return this._getCorrectedTrace(movie, motionCorrection, pixels, rows, onProgress);
        }
        const [firstRow, lastRow] = rows;
        const offsets = Uint32Array.from(pixels, (pixel) => pixel - firstRow * width);
        const trace = new Float32Array(nFrames);
        const chunkFrames = Math.max(1, Math.floor(READ_BYTES / (4 * (lastRow - firstRow) * width)));
        for (let start = 0; start < nFrames; start += chunkFrames) {
            const stop = Math.min(start + chunkFrames, nFrames);
            const frames = await movie.readRowsPerFrame(start, stop, firstRow, lastRow);
            frames.forEach((values, i) => {
                let sum = 0;
                for (const offset of offsets) {
                    sum += values[offset];
                }
                trace[start + i] = sum / offsets.length;
            });
            onProgress(stop, nFrames);
        }
        return trace;
    }

    /**
     * the weights of the columns of U for the mean over the region pixels of U, or with noise of the noise std image
     * times U: { components, weights }, the columns of U with entries in the region and their weights
     */
    _getColumnWeights(pixels, noise) {
        const { u, noiseStdImage } = this._compression;
        const sums = new Map();
        for (const pixel of pixels) {
            const scale = noise ? noiseStdImage[pixel] : 1;
            for (let entry = this._pixelPtr[pixel]; entry < this._pixelPtr[pixel + 1]; entry++) {
                const column = u.cols[entry];
                sums.set(column, (sums.get(column) ?? 0) + scale * u.values[entry]);
            }
        }
        return {
            components: Uint32Array.from(sums.keys()),
            weights: Float32Array.from(sums.values(), (sum) => sum / pixels.length),
        };
    }

    /** a buffer of n_frames_padded zeros, the base of the traces without one */
    _getZeros() {
        return this._buffer("zeros", 4 * this._nFramesPadded);
    }

    /**
     * Sums of the rows of matrix, rows of n_frames_padded values, with weighted_rows of region_traces.wgsl, one
     * dispatch per trace: for each { components, weights, offset, constant } of traces, the sum of weights[j] times the
     * row components[j], plus base and constant (0 if not given), into out from the value offset on. key names the
     * shader of the buffers. Submits the work.
     */
    _encodeWeightedRows(key, matrix, traces, base, out) {
        const nFrames = this._compression.shape[0];
        const nFramesPadded = this._nFramesPadded;
        const nTerms = traces.reduce((total, trace) => total + trace.components.length, 0);
        const components = new Uint32Array(Math.max(1, nTerms));
        const weights = new Float32Array(Math.max(1, nTerms));
        // the terms of each dispatch, the first value of its trace, its first term, and the bits of its constant
        const rows = [];
        let first = 0;
        for (const trace of traces) {
            components.set(trace.components, first);
            weights.set(trace.weights, first);
            const row = new Uint32Array([trace.components.length, trace.offset, first, 0]);
            new Float32Array(row.buffer)[3] = trace.constant ?? 0;
            rows.push(row);
            first += trace.components.length;
        }
        const buffers = {
            components: this._buffer(`components ${key}`, 4 * components.length),
            weights: this._buffer(`weights ${key}`, 4 * weights.length),
        };
        writeBuffer(buffers.components, components);
        writeBuffer(buffers.weights, weights);
        const shader = this._shader("region_traces", key, { entryPoint: "weighted_rows" });
        setConstantsAndResources(
            shader,
            { n_frames: nFrames, n_frames_padded: nFramesPadded },
            { 4: matrix, 5: buffers.components, 6: buffers.weights, 7: base, 8: out }
        );
        shader.setUniform(9, rows);
        const encoder = this._newEncoder();
        rows.forEach((_, entry) => shader.encode(encoder, ...dispatchGrid(Math.ceil(nFrames / 64)), 1, entry));
        this._submit(encoder);
    }

    /**
     * the mean over the region pixels of each frame of a raw movie motion corrected on the GPU with the shifts of
     * motionCorrection: the rows [firstRow, lastRow) of the region corrected (MotionCorrection.correctRows), and the
     * mean of each frame of each chunk of them (region_means), read back at the end
     */
    async _getCorrectedTrace(movie, motionCorrection, pixels, [firstRow, lastRow], onProgress) {
        const [nFrames, , width] = this._compression.shape;
        const wordsPerRow = Math.ceil(width / 2);
        const pixelWords = Uint32Array.from(pixels, (pixel) => {
            const [row, column] = [Math.floor(pixel / width) - firstRow, pixel % width];
            return 2 * (row * wordsPerRow + Math.floor(column / 2)) + (column % 2);
        });
        const words = this._buffer("pixel_words", 4 * pixels.length);
        writeBuffer(words, pixelWords);
        const means = this._buffer("means", 4 * nFrames);
        const correction = new MotionCorrection(movie, motionCorrection);
        try {
            const shader = this._shader("region_traces", null, { entryPoint: "region_means" });
            setConstantsAndResources(shader, { offset: correction.offset }, { 1: words, 2: means });
            const wordsPerFrame = (lastRow - firstRow) * wordsPerRow;
            await correction.correctRows(firstRow, lastRow, (encoder, rows, start, stop) => {
                shader.setResource(0, rows);
                shader.setUniform(3, new Uint32Array([stop - start, start, pixels.length, wordsPerFrame]));
                shader.encode(encoder, ...dispatchGrid(Math.ceil((stop - start) / 64)));
                onProgress(stop, nFrames);
            });
            return await readBuffer(means, Float32Array, nFrames);
        } finally {
            correction.destroy();
        }
    }
}
