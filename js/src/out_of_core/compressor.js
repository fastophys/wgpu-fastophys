// masknmf's compression of a long movie out of core (docs/out_of_core/out_of_core_svd.pdf), see OutOfCoreCompressor,
// as python/w_fastophys/out_of_core/_compressor.py.

import { UploadPool, createEmptyBuffer, getDevice } from "../core/gpu.js";
import {
    CORRECTION_BYTES,
    N_SIMULATIONS,
    checkFovSize,
    constructWeightingScheme,
    filterByFailures,
    getBlockStarts,
    getSeeds,
    getSpatialRoughness,
    measureDeviceMemory,
    percentile,
    updateBlockSizes,
} from "../compress/compressor.js";
import {
    MotionCorrection,
    PiecewiseRigidMotionCorrector,
    constructMocoTemplate,
} from "../motion_correct/motion_correction.js";
import { getMeanAndNoiseStd } from "./decomposition.js";
import { CYCLED_GRAM_BYTES, FIRST_READ_SHADERS, FirstRead } from "./first_read.js";
import { GRAM_DECOMPOSITION_SHADERS, GramDecomposition } from "./gram_decomposition.js";
import { OutOfCoreMotionCorrection, getTileBytes } from "./motion_correction.js";
import { SECOND_READ_SHADERS, SecondRead, TemporalSums } from "./second_read.js";
import { SIMULATION_COLUMNS, THRESHOLD_SHADERS, getRoughnessStatistics } from "./thresholds.js";
import { VFile } from "./v_file.js";

// the WGSL files of the OutOfCoreCompressor, for preloadShaders
export const OUT_OF_CORE_SHADERS = [
    ...new Set([...FIRST_READ_SHADERS, ...GRAM_DECOMPOSITION_SHADERS, ...SECOND_READ_SHADERS, ...THRESHOLD_SHADERS]),
];

// the frames of masknmf's first template, the median of the first frames
const TEMPLATE_FRAMES = 500;
// the most bytes of free GPU memory that getStreamingLayout measures, and the part of them that a chunk takes
const MAX_MEASURED_BYTES = 4 * 2 ** 30;
const CHUNK_PART = 0.5;
// the frames that a motion correction corrects at once, masknmf's frame_batch_size, and the most frames of a read of a
// movie without one
const BATCH_FRAMES = 300;
// without a motion correction: the most bytes of the UploadPool of the frames of the reads, which the layout counts,
// and the most bytes of the float32 rows of the batches read ahead while the GPU works on a batch (readBatches)
const FRAME_UPLOAD_BYTES = 2 ** 26;
const READ_AHEAD_BYTES = 2 ** 29;
// the bytes of V of a chunk of frames of OutOfCoreCompression.fromCompression without a given chunk, as the chunks of
// OutOfCoreDemixer
const FILE_CHUNK_BYTES = 2 ** 26;

/**
 * the median of each pixel over the frames, Float32Arrays of a frame each, as numpy's median of float32 values: the
 * middle value, or the float32 mean of the two middle values
 */
function getMedianFrame(frames) {
    const n = frames.length;
    const values = new Float32Array(n);
    return Float32Array.from({ length: frames[0].length }, (_, p) => {
        frames.forEach((frame, t) => (values[t] = frame[p]));
        values.sort();
        const middle = Math.floor(n / 2);
        return n % 2 === 1 ? values[middle] : Math.fround(Math.fround(values[middle - 1] + values[middle]) / 2);
    });
}

/**
 * the batches of the reads of a movie of nFrames frames without a motion correction, [start, stop] each: the frames of
 * each chunk of chunkFrames frames in batches of at most BATCH_FRAMES frames, so that a batch ends at the end of its
 * chunk
 */
function getReadBatches(nFrames, chunkFrames) {
    const batches = [];
    for (let start = 0; start < nFrames; start += chunkFrames) {
        const end = Math.min(start + chunkFrames, nFrames);
        for (let batch = start; batch < end; batch += BATCH_FRAMES) {
            batches.push([batch, Math.min(batch + BATCH_FRAMES, end)]);
        }
    }
    return batches;
}

/**
 * An async generator of the float32 rows of movie of each batch of batches in order, as movie.getRows gives them: the
 * reads of the next batches are in flight while the caller works on a batch, as many as READ_AHEAD_BYTES hold, none if
 * a batch of BATCH_FRAMES frames needs more
 */
async function* readBatches(movie, batches) {
    const { height, width } = movie;
    const nAhead = Math.floor(READ_AHEAD_BYTES / (4 * BATCH_FRAMES * height * width));
    // the reads in flight, of the batches from the next one to yield on
    const reads = [];
    let nRequested = 0;
    for (let i = 0; i < batches.length; i++) {
        while (nRequested < batches.length && nRequested <= i + nAhead) {
            const [start, stop] = batches[nRequested++];
            reads.push(movie.getRows(start, stop, 0, height));
        }
        yield await reads.shift();
    }
}

/**
 * The result of OutOfCoreCompressor.compress: U [nPixels, rank] and masknmf's u_local_projector as entries in coalesced
 * order ({ rows, cols, values } and the values of the projector), V in a file of float32 [nFrames, vFileColumns] with a
 * frame per row (vFile, a VFile), whose columns vColumns, less vOffsets [rank] if given, are V [nFrames, rank] (readV):
 * the compressor writes the temporal components of all candidates of the blocks, its rank selection keeps some, and
 * the file then keeps only their columns. The mean and noise std images, and with a detrender masknmf's trend:
 * trendCoefficients [rank of the basis, nPixels], float32, and the detrender, whose basis less its mean over the frames
 * is the temporal trend basis; the mean of the trend is in the mean image. A compression in the GPU memory written into
 * a file (fromCompression) holds masknmf's trend bases instead: spatialTrendBasis [nPixels, rank of the basis] and
 * temporalTrendBasis [rank of the basis, nFrames]. streamingChunkFrames is that of the compression, for the steps that
 * read V after it. motionCorrection holds the shifts of the compression, or null. As OutOfCoreCompression of the
 * Python version.
 */
export class OutOfCoreCompression {
    constructor(fields) {
        const trend = { trendCoefficients: null, detrender: null, spatialTrendBasis: null, temporalTrendBasis: null };
        Object.assign(this, { vOffsets: null, ...trend }, fields);
    }

    /**
     * The out-of-core compression of result, a compression in the GPU memory as Compressor.compress gives it, for the
     * steps after it out of core, as the opposite of toCompression: V [rank, nFrames] written into the file name of the
     * folder of the page, in place of a file before, a frame per row, in chunks of streamingChunkFrames frames, which
     * the steps after it read, by default chunks of FILE_CHUNK_BYTES of V. U, its local projector, the images, the
     * trend bases and the motion correction stay those of result. The Python version has no such conversion.
     */
    static async fromCompression(result, name, streamingChunkFrames = null) {
        const [nFrames] = result.shape;
        const { rank, v } = result;
        streamingChunkFrames ??= Math.max(64, Math.floor(FILE_CHUNK_BYTES / (4 * rank) / 4) * 4);
        const vFile = await VFile.create(name, nFrames, rank);
        for (let start = 0; start < nFrames; start += streamingChunkFrames) {
            const last = Math.min(start + streamingChunkFrames, nFrames);
            const rows = new Float32Array((last - start) * rank);
            // the transpose in groups of 16 rows of V, whose values each group reads in order
            for (let first = 0; first < rank; first += 16) {
                const stop = Math.min(first + 16, rank);
                for (let t = start; t < last; t++) {
                    for (let j = first; j < stop; j++) {
                        rows[(t - start) * rank + j] = v[j * nFrames + t];
                    }
                }
            }
            await vFile.write(start, rows);
        }
        await vFile.flush();
        return new OutOfCoreCompression({
            shape: result.shape,
            rank,
            u: result.u,
            uLocalProjector: result.uLocalProjector,
            vFile,
            vFileColumns: rank,
            vColumns: Uint32Array.from({ length: rank }, (_, j) => j),
            meanImage: result.meanImage,
            noiseStdImage: result.noiseStdImage,
            streamingChunkFrames,
            spatialTrendBasis: result.spatialTrendBasis,
            temporalTrendBasis: result.temporalTrendBasis,
            motionCorrection: result.motionCorrection,
        });
    }

    get nFrames() {
        return this.shape[0];
    }

    /** whether the columns of the file are those of V in their order */
    get compact() {
        return this.vFileColumns === this.rank && this.vColumns.every((column, j) => column === j);
    }

    /** the frames first:last of V, [last - first, rank] float32, from vFile */
    async readV(first, last) {
        const columns = this.vFileColumns;
        const values = await this.vFile.read(first, last);
        let v = values;
        if (!this.compact) {
            v = new Float32Array((last - first) * this.rank);
            for (let t = 0; t < last - first; t++) {
                for (let j = 0; j < this.rank; j++) {
                    v[t * this.rank + j] = values[t * columns + this.vColumns[j]];
                }
            }
        }
        if (this.vOffsets !== null) {
            v.forEach((value, i) => (v[i] = value - this.vOffsets[i % this.rank]));
        }
        return v;
    }

    /**
     * the compression in memory, with V [rank, nFrames] read from vFile, as Compressor.compress gives it, for the steps
     * in the GPU memory after it (CompressionBuffers): U, its local projector, V, the images and the trend bases
     */
    async toCompression() {
        const nFrames = this.shape[0];
        const rank = this.rank;
        const v = new Float32Array(rank * nFrames);
        for (let start = 0; start < nFrames; start += this.streamingChunkFrames) {
            const last = Math.min(start + this.streamingChunkFrames, nFrames);
            const rows = await this.readV(start, last);
            for (let t = start; t < last; t++) {
                for (let j = 0; j < rank; j++) {
                    v[j * nFrames + t] = rows[(t - start) * rank + j];
                }
            }
        }
        const [spatialTrendBasis, temporalTrendBasis] = this.getTrendBases();
        return {
            shape: this.shape,
            rank,
            u: this.u,
            uLocalProjector: this.uLocalProjector,
            v,
            meanImage: this.meanImage,
            noiseStdImage: this.noiseStdImage,
            spatialTrendBasis,
            temporalTrendBasis,
            motionCorrection: this.motionCorrection,
        };
    }

    /**
     * V [rank, nFrames] for a chunked dataset of HDF5 of its columns (writeHdf5): { chunkColumns, getChunk },
     * getChunk(i) V of the frames from i chunkColumns on, [rank, chunkColumns], read from vFile, 0 beyond the frames.
     * The chunks have at most 16 MiB.
     */
    getTemporalChunks() {
        const [nFrames] = this.shape;
        const rank = this.rank;
        const chunkColumns = Math.max(1, Math.floor(2 ** 24 / (4 * rank)));
        const getChunk = async (i) => {
            const first = i * chunkColumns;
            const last = Math.min(first + chunkColumns, nFrames);
            const rows = await this.readV(first, last);
            const chunk = new Float32Array(rank * chunkColumns);
            for (let t = 0; t < last - first; t++) {
                for (let j = 0; j < rank; j++) {
                    chunk[j * chunkColumns + t] = rows[t * rank + j];
                }
            }
            return chunk;
        };
        return { chunkColumns, getChunk };
    }

    /**
     * [masknmf's spatial trend basis [nPixels, rank of the basis], its temporal trend basis [rank of the basis,
     * nFrames]], float32: those of fromCompression, else from the coefficients and the basis of the detrender less its
     * mean over the frames; [null, null] without a trend
     */
    getTrendBases() {
        if (this.spatialTrendBasis !== null) {
            return [this.spatialTrendBasis, this.temporalTrendBasis];
        }
        const [nFrames, height, width] = this.shape;
        let spatialTrendBasis = null;
        let temporalTrendBasis = null;
        if (this.trendCoefficients !== null) {
            const basisRank = this.detrender.rank;
            const nPixels = height * width;
            spatialTrendBasis = new Float32Array(nPixels * basisRank);
            for (let r = 0; r < basisRank; r++) {
                for (let p = 0; p < nPixels; p++) {
                    spatialTrendBasis[p * basisRank + r] = this.trendCoefficients[r * nPixels + p];
                }
            }
            const basis = this.detrender.getBasis();
            temporalTrendBasis = new Float32Array(basisRank * nFrames);
            for (let r = 0; r < basisRank; r++) {
                let total = 0;
                for (let t = 0; t < nFrames; t++) {
                    total += basis[t * basisRank + r];
                }
                const mean = total / nFrames;
                for (let t = 0; t < nFrames; t++) {
                    temporalTrendBasis[r * nFrames + t] = basis[t * basisRank + r] - mean;
                }
            }
        }
        return [spatialTrendBasis, temporalTrendBasis];
    }
}

/**
 * masknmf's compression of a motion corrected movie (CompressStrategy, pmd_decomposition) out of core: the movie is
 * read twice in chunks of streamingChunkFrames frames, and the GPU memory does not depend on the number of frames. The
 * first read sums the Gram matrix and the start sketch of each block and the sums of each pixel (FirstRead). masknmf's
 * decomposition of each block then runs from these sums on the GPU (GramDecomposition). The second read computes the
 * temporal components of each block (SecondRead) into the file of V, and their roughness sums. masknmf's rank selection
 * keeps the components below the thresholds of its simulated noise blocks (getRoughnessStatistics, before the first
 * read): the file keeps the temporal components of all candidates, and the compression the columns of the kept ones
 * (OutOfCoreCompression). As OutOfCoreCompressor of the Python version.
 *
 * blockSizes: height and width of the blocks, truncated to the field of view
 * maxComponents: max number of components of a block
 * simConf: percentile of the roughness statistics of simulated noise blocks below which components are kept
 * maxConsecutiveFailures: number of rejected components after which the components of a block are no longer kept
 * pixelWeighting: masknmf's pixel_weighting [height * width], or null
 * streamingChunkFrames: the frames of the movie and of V that the GPU holds at once, null for getStreamingLayout's
 *     default from the free GPU memory; with the motion correction, at least the frames of one of its batches
 */
export class OutOfCoreCompressor {
    constructor({
        blockSizes = [32, 32],
        maxComponents = 20,
        simConf = 5,
        maxConsecutiveFailures = 1,
        pixelWeighting = null,
        streamingChunkFrames = null,
    } = {}) {
        this._blockSizes = blockSizes;
        this._maxComponents = maxComponents;
        this._simConf = simConf;
        this._maxConsecutiveFailures = maxConsecutiveFailures;
        this._pixelWeighting = pixelWeighting;
        this._streamingChunkFrames = streamingChunkFrames;
    }

    /**
     * The default streamingChunkFrames for a field of view and nBlocks blocks of blockHeight rows, or chunkFrames if
     * given, and the gramBufferBytes of FirstRead: all Gram matrices of the first read, gramBytes, stay in the GPU
     * memory (null) if a chunk of at least minFrames frames fits beside them, or chunkFrames if given; else their parts
     * go in turn through one buffer of CYCLED_GRAM_BYTES. A chunk takes the part CHUNK_PART of the free GPU memory less
     * the Gram matrices on the GPU, the other buffers, extraBytes, and extraFrames more frames of the first read, for
     * the float32 frames of the chunk and its temporal components, 28 per block. The free memory is measured up to
     * MAX_MEASURED_BYTES more than these buffers with all Gram matrices. The ring buffer of the first read, the chunk
     * and extraFrames, and the frames of a chunk of the second read are in bands of rows (FrameBands), and a band of
     * blockHeight rows of them fits in one binding. Throws if fewer than minFrames fit, or if chunkFrames does not fit
     * the bindings. Returns [chunkFrames, gramBufferBytes].
     */
    static async getStreamingLayout(
        [height, width],
        blockHeight,
        nBlocks,
        gramBytes,
        { extraFrames = 0, extraBytes = 0, minFrames = 16, chunkFrames = null } = {}
    ) {
        const device = getDevice();
        const pixelBytes = 4 * height * width;
        const frameBytes = pixelBytes + 4 * 28 * nBlocks;
        const fixed = extraBytes + pixelBytes * extraFrames;
        const free = await measureDeviceMemory(device, 2 ** 28, fixed + gramBytes + MAX_MEASURED_BYTES);
        const layouts = [
            [gramBytes, null],
            [Math.min(gramBytes, CYCLED_GRAM_BYTES), CYCLED_GRAM_BYTES],
        ];
        const memoryFrames = layouts.map(([gramOnGpu]) =>
            Math.floor((CHUNK_PART * (free - fixed - gramOnGpu)) / frameBytes)
        );
        const bindingBytes = Math.min(device.limits.maxStorageBufferBindingSize, device.limits.maxBufferSize);
        // the most frames of a chunk: a band of blockHeight rows of the ring buffer of the first read, the chunk and
        // the frames that the detrender needs, in one binding
        const maxFrames = Math.floor(bindingBytes / (4 * blockHeight * width)) - extraFrames;
        const gib = (bytes) => (bytes / 2 ** 30).toFixed(2);
        if (chunkFrames !== null) {
            if (chunkFrames > maxFrames) {
                throw new Error(
                    `a chunk of ${chunkFrames} frames does not fit the bindings of ${gib(bindingBytes)} GiB of this ` +
                        `GPU: at most ${maxFrames} frames`
                );
            }
            return [chunkFrames, chunkFrames <= memoryFrames[0] ? null : CYCLED_GRAM_BYTES];
        }
        if (maxFrames < minFrames) {
            throw new Error(
                `a band of ${blockHeight} rows of the ring buffer of the first read, ${minFrames} frames of a chunk ` +
                    `and ${extraFrames} frames for the detrender, does not fit a binding of ${gib(bindingBytes)} GiB`
            );
        }
        for (let i = 0; i < layouts.length; i++) {
            if (memoryFrames[i] >= minFrames) {
                return [Math.min(memoryFrames[i], maxFrames), layouts[i][1]];
            }
        }
        const needed = fixed + layouts[1][0] + (minFrames * frameBytes) / CHUNK_PART;
        throw new Error(
            `the out-of-core compression needs ${gib(needed)} GiB of GPU memory, ${gib(free)} GiB are free`
        );
    }

    /**
     * The compression of movie, a TiffMovie, ScanImageTiff or ArrayMovie [nFrames, height, width], V written to the
     * file vName of the folder of the page (VFile), which keeps only the columns of the kept components after the rank
     * selection, as compact_v_file of the Python version. thresholds are the spatial
     * and temporal roughness thresholds of the rank selection, by default the simConf percentiles of the statistics of
     * masknmf's simulated noise blocks (getRoughnessStatistics). seed is that of the random matrices and of the noise,
     * as for the Compressor. offset [height * width] is subtracted from the frames before the sums, by default the
     * template of the motion correction, else the median of the first TEMPLATE_FRAMES frames, masknmf's first
     * template. With detrender, an OutOfCoreDetrender, the pixels are detrended.
     *
     * With motionCorrection, the result of motionCorrect, movie is its raw movie, motion corrected on the GPU in both
     * reads, float32 as masknmf corrects it (MotionCorrection.correctFrames). With motionCorrector, a
     * RigidMotionCorrector or PiecewiseRigidMotionCorrector, movie is a raw movie whose shifts motionCorrector
     * estimates, after the template if it has none: piecewise rigid shifts in the first read, batch by batch
     * (OutOfCoreMotionCorrection); rigid shifts in a read of their own before the two reads, since masknmf's rigid
     * window depends on the largest shift of all frames. The pixel weighting is then multiplied by masknmf's shift mask
     * of the shifts. onProgress(step, nSteps, what), if given, is called after each batch of frames.
     */
    async compress(
        movie,
        vName,
        {
            thresholds = null,
            seed = 0,
            offset = null,
            detrender = null,
            motionCorrection = null,
            motionCorrector = null,
            onProgress = null,
        } = {}
    ) {
        const { nFrames, height, width } = movie;
        checkFovSize([height, width]);
        const blockShape = updateBlockSizes(this._blockSizes, [height, width]);
        const [blockHeight, blockWidth] = blockShape;
        const nPixels = blockHeight * blockWidth;
        const rank = Math.min(this._maxComponents, nFrames);
        let weighting = this._pixelWeighting ?? new Float32Array(height * width).fill(1);
        // the steps of onProgress: the simulated noise, the frames of the two reads, the decompositions
        const nSteps = 2 * nFrames + 2;
        const report = (step, what) => onProgress?.(step, nSteps, what);
        // the motion correction of both reads, and the shifts that motionCorrector estimates
        let correction = null;
        let estimated = null;
        if (motionCorrector !== null) {
            if (motionCorrector.template === null) {
                await motionCorrector.computeTemplate(movie);
            }
            motionCorrector.destroy();
            offset ??= motionCorrector.template;
            if (motionCorrector instanceof PiecewiseRigidMotionCorrector) {
                correction = new OutOfCoreMotionCorrection(movie, motionCorrector);
            } else {
                estimated = await motionCorrector.motionCorrect(movie);
                motionCorrector.destroy();
                correction = new MotionCorrection(movie, estimated);
            }
        } else if (motionCorrection !== null) {
            correction = new MotionCorrection(movie, motionCorrection);
            offset ??= motionCorrection.template;
        }
        if (offset === null) {
            offset = getMedianFrame(await movie.getRows(0, Math.min(TEMPLATE_FRAMES, nFrames), 0, height));
        }

        // chunk: streamingChunkFrames, the frames of a chunk of the reads and of V, for which the ring buffer of
        // FirstRead fits too, and whether the parts of the Gram matrices go in turn through one buffer
        // (gramBufferBytes). With the motion correction, its batches go to the first read, at most chunk frames each,
        // and the buffers of the estimation and the corrected frames of a batch take GPU memory too; without it, the
        // UploadPool of the frames of the reads.
        const rowStarts = getBlockStarts(height, blockHeight);
        const columnStarts = getBlockStarts(width, blockWidth);
        const nBlocks = rowStarts.length * columnStarts.length;
        const extraFrames = detrender === null ? 0 : 2 * detrender.reach + detrender.longestPiece;
        let extraBytes = FirstRead.getBufferBytes([height, width], blockShape, nBlocks);
        let minFrames = 16;
        let batchSize = BATCH_FRAMES;
        if (correction === null) {
            extraBytes += FRAME_UPLOAD_BYTES;
        } else {
            batchSize = Math.min(motionCorrector === null ? BATCH_FRAMES : motionCorrector.batchSize, nFrames);
            minFrames = batchSize;
            extraBytes += CORRECTION_BYTES + getTileBytes([nFrames, height, width], batchSize);
            if (correction instanceof OutOfCoreMotionCorrection) {
                extraBytes += motionCorrector.getEstimationBytes(movie) ?? 0;
            }
            if (this._streamingChunkFrames !== null && this._streamingChunkFrames < batchSize) {
                throw new Error(
                    `streamingChunkFrames is ${this._streamingChunkFrames}, less than the ${batchSize} frames of a ` +
                        "batch of the motion correction"
                );
            }
        }
        const [layoutFrames, gramBufferBytes] = await OutOfCoreCompressor.getStreamingLayout(
            [height, width],
            blockHeight,
            nBlocks,
            FirstRead.getGramBytes(blockShape, nBlocks),
            { extraFrames, extraBytes, minFrames, chunkFrames: this._streamingChunkFrames }
        );
        const chunk = Math.min(layoutFrames, nFrames);

        // masknmf's thresholds from its simulated noise blocks, side by side in frames, without reads of the movie, in
        // chunks of at most chunk frames, with their GPU memory freed before the first read
        if (thresholds === null) {
            report(0, "simulated noise");
            const noiseFov = [blockHeight, N_SIMULATIONS * blockWidth];
            const [noiseChunk, noiseGramBufferBytes] = await OutOfCoreCompressor.getStreamingLayout(
                noiseFov,
                blockHeight,
                N_SIMULATIONS,
                FirstRead.getGramBytes(blockShape, N_SIMULATIONS),
                { extraBytes: FirstRead.getBufferBytes(noiseFov, blockShape, N_SIMULATIONS, SIMULATION_COLUMNS) }
            );
            const statistics = await getRoughnessStatistics(
                nFrames,
                blockShape,
                seed,
                Math.min(chunk, noiseChunk),
                noiseGramBufferBytes
            );
            thresholds = statistics.map((values) => percentile(values, this._simConf));
        }

        // the first read, the frames of the movie through an UploadPool without a motion correction
        const tiles = correction === null ? null : createEmptyBuffer(getTileBytes([nFrames, height, width], batchSize));
        const uploads = correction === null ? new UploadPool(FRAME_UPLOAD_BYTES) : null;
        const first = new FirstRead(nFrames, [height, width], blockShape, offset, getSeeds(seed)[0], chunk, {
            detrender,
            gramBufferBytes,
            uploads,
        });
        if (correction === null) {
            await this._readFrames(movie, chunk, 1, report, "first read", (frames) => first.addFrames(frames));
        } else if (correction instanceof OutOfCoreMotionCorrection) {
            await correction.estimate(async (batchTiles, start, n) => {
                report(1 + start + n, `first read, frames ${start + n} of ${nFrames}`);
                await first.addTiles(batchTiles, n);
            });
            estimated = correction.motionCorrection;
        } else {
            for (let start = 0; start < nFrames; start += batchSize) {
                const stop = Math.min(start + batchSize, nFrames);
                await correction.correctFrames(tiles, [start, stop]);
                await first.addTiles(tiles, stop - start);
                report(1 + stop, `first read, frames ${stop} of ${nFrames}`);
            }
        }
        if (estimated !== null) {
            const shiftMask = constructMocoTemplate({ shifts: estimated.shifts, height, width });
            weighting = weighting.map((value, i) => value * shiftMask[i]);
        }
        // the sums of each pixel, of the detrended values with a detrender
        const rawSums = await first.readPixelSums();
        let [sums, firstFrame, lastFrame] = [rawSums, first.firstFrame, first.lastFrame];
        if (detrender !== null) {
            [sums, firstFrame, lastFrame] = first.trendSums.getDetrendedSums(rawSums, firstFrame, lastFrame);
        }
        const [mean, noiseStd] = getMeanAndNoiseStd(sums, firstFrame, lastFrame, nFrames);

        // the decompositions of the blocks on the GPU, from the values of the pixels of each block
        report(1 + nFrames, "decompositions of the blocks");
        const origins = first.origins;
        const getBlockValues = (image) => {
            const values = new Float64Array(nBlocks * nPixels);
            for (let b = 0; b < nBlocks; b++) {
                for (let p = 0; p < nPixels; p++) {
                    const row = origins[2 * b] + Math.floor(p / blockWidth);
                    values[b * nPixels + p] = image[row * width + origins[2 * b + 1] + (p % blockWidth)];
                }
            }
            return values;
        };
        const decompositions = await new GramDecomposition().decompose(
            first,
            await first.readSketches(),
            await first.readOmegaSums(),
            getBlockValues(sums.subarray(0, height * width)),
            getBlockValues(mean),
            getBlockValues(noiseStd),
            getBlockValues(weighting),
            nFrames,
            rank
        );
        first.destroy();
        // the means of the temporal components over the frames, 0 for the blocks of a movie up to rounding
        const rowOffsets = Float32Array.from(decompositions.flatMap(({ c }) => Array.from(c)));

        // the second read: the temporal components of all candidates into the file of V, and their roughness sums
        const coefficients = detrender === null ? null : first.trendSums.coefficients;
        const second = new SecondRead(
            [height, width],
            blockShape,
            origins,
            offset,
            mean,
            noiseStd,
            decompositions.map(({ e }) => e),
            { detrender, coefficients, uploads }
        );
        if (second.nRows === 0) {
            throw new Error("no block has components");
        }
        const temporalSums = new TemporalSums(second.nRows);
        const nRows = second.nRows;
        const vFile = await VFile.create(vName, nFrames, nRows);
        // without a motion correction, the rows of the batches of getReadBatches, read ahead also across the chunks
        const reads = correction === null ? readBatches(movie, getReadBatches(nFrames, chunk)) : null;
        for (let start = 0; start < nFrames; start += chunk) {
            const n = Math.min(chunk, nFrames - start);
            if (correction === null) {
                for (let batch = start; batch < start + n; batch += BATCH_FRAMES) {
                    const stop = Math.min(batch + BATCH_FRAMES, start + n);
                    const { value: frames } = await reads.next();
                    await second.writeFrames(frames, batch - start, chunk);
                    report(2 + nFrames + stop, `second read, frames ${stop} of ${nFrames}`);
                }
            } else {
                for (let batch = start; batch < start + n; batch += batchSize) {
                    const stop = Math.min(batch + batchSize, start + n);
                    await correction.correctFrames(tiles, [batch, stop]);
                    await second.writeTiles(tiles, batch - start, stop - batch, chunk);
                    report(2 + nFrames + stop, `second read, frames ${stop} of ${nFrames}`);
                }
            }
            const v = await second.project(n, start);
            for (let i = 0; i < v.length; i++) {
                v[i] -= rowOffsets[i % nRows];
            }
            // the sums before the write, which can transfer the buffer of v
            temporalSums.addChunk(v);
            await vFile.write(start, v);
        }
        await vFile.flush();
        second.destroy();
        correction?.destroy();
        tiles?.destroy();
        uploads?.destroy();

        // masknmf's rank selection of each block
        const roughness = temporalSums.getRoughness();
        const temporalStd = temporalSums.getStd();
        const kept = decompositions.map(({ spatial }, b) => {
            const k = spatial.length / nPixels;
            if (k === 0) {
                return [];
            }
            const firstRow = second.rowPtr[b];
            const spatialRoughness = getSpatialRoughness(spatial, k, blockShape);
            const decisions = Array.from(
                { length: k },
                (_, j) => spatialRoughness[j] < thresholds[0] && roughness[firstRow + j] < thresholds[1]
            );
            const filtered = filterByFailures(decisions, this._maxConsecutiveFailures);
            const spatialStd = getColumnStds(spatial, k);
            return filtered.flatMap((keep, j) =>
                keep && temporalStd[firstRow + j] > 1e-6 && spatialStd[j] > 1e-6 ? [j] : []
            );
        });

        // U and u_local_projector as masknmf assembles them, in coalesced order, and the columns of the file of V of
        // the kept components
        const blockWeights = constructWeightingScheme(blockHeight, blockWidth);
        const cumulativeWeights = new Float64Array(height * width);
        const blockPixel = (b, p) =>
            (origins[2 * b] + Math.floor(p / blockWidth)) * width + origins[2 * b + 1] + (p % blockWidth);
        let nColumns = 0;
        kept.forEach((columns, b) => {
            if (columns.length > 0) {
                for (let p = 0; p < nPixels; p++) {
                    cumulativeWeights[blockPixel(b, p)] += blockWeights[p];
                }
                nColumns += columns.length;
            }
        });
        if (nColumns === 0) {
            throw new Error("no block has components");
        }
        const rowPtr = new Uint32Array(height * width + 1);
        kept.forEach((columns, b) => {
            for (let p = 0; columns.length > 0 && p < nPixels; p++) {
                rowPtr[blockPixel(b, p) + 1] += columns.length;
            }
        });
        for (let pixel = 0; pixel < height * width; pixel++) {
            rowPtr[pixel + 1] += rowPtr[pixel];
        }
        const nEntries = rowPtr.at(-1);
        const next = rowPtr.slice(0, -1);
        const rows = new Int32Array(nEntries);
        const cols = new Int32Array(nEntries);
        const weighted = new Float32Array(nEntries);
        const unweighted = new Float32Array(nEntries);
        const vColumns = new Uint32Array(nColumns);
        let firstColumn = 0;
        kept.forEach((columns, b) => {
            if (columns.length === 0) {
                return;
            }
            const { spatial } = decompositions[b];
            const k = spatial.length / nPixels;
            for (let p = 0; p < nPixels; p++) {
                const pixel = blockPixel(b, p);
                columns.forEach((j, c) => {
                    const entry = next[pixel]++;
                    const value = Math.fround(spatial[p * k + j]);
                    rows[entry] = pixel;
                    cols[entry] = firstColumn + c;
                    unweighted[entry] = value;
                    weighted[entry] = Math.fround(value * blockWeights[p]) / cumulativeWeights[pixel];
                });
            }
            columns.forEach((j, c) => (vColumns[firstColumn + c] = second.rowPtr[b] + j));
            firstColumn += columns.length;
        });

        // the file of V keeps only the columns of the kept components
        if (nColumns < nRows) {
            report(nSteps, "keeping the columns of the kept components in the V file");
            await vFile.compact(vColumns, chunk);
        }

        // masknmf's coefficients of the trend of the values, those of the values less offset plus offset, since the
        // functions of the basis sum to 1 at each frame
        let trendCoefficients = null;
        if (detrender !== null) {
            trendCoefficients = coefficients.map((value, i) => value + offset[i % (height * width)]);
        }
        report(nSteps, "assembling U");
        return new OutOfCoreCompression({
            shape: [nFrames, height, width],
            rank: nColumns,
            u: { rows, cols, values: weighted },
            uLocalProjector: unweighted,
            vFile,
            vFileColumns: vFile.nColumns,
            vColumns: nColumns < nRows ? Uint32Array.from({ length: nColumns }, (_, j) => j) : vColumns,
            meanImage: Float32Array.from(rawSums.subarray(0, height * width), (sum, i) => sum / nFrames + offset[i]),
            noiseStdImage: Float32Array.from(noiseStd),
            streamingChunkFrames: chunk,
            trendCoefficients,
            detrender,
            motionCorrection: estimated ?? motionCorrection,
        });
    }

    /**
     * the frames of movie as it is, read in chunks of chunk frames and in batches of at most BATCH_FRAMES frames in
     * each chunk, so that the sums of the reads run on the chunks of the Python version, with the next batches read
     * ahead (readBatches); await addFrames(frames) of each batch, Float32Arrays of a frame each, with
     * report(firstStep + its last frame, ...)
     */
    async _readFrames(movie, chunk, firstStep, report, what, addFrames) {
        const { nFrames } = movie;
        const batches = getReadBatches(nFrames, chunk);
        let index = 0;
        for await (const frames of readBatches(movie, batches)) {
            await addFrames(frames);
            const stop = batches[index++][1];
            report(firstStep + stop, `${what}, frames ${stop} of ${nFrames}`);
        }
    }
}

/**
 * the std of each column of spatial [nPixels, k] (float32 values), ddof 1, as numpy computes it for float32: the sums
 * over the pixels in order, in float32
 */
function getColumnStds(spatial, k) {
    const nPixels = spatial.length / k;
    return Float32Array.from({ length: k }, (_, j) => {
        let total = 0;
        for (let p = 0; p < nPixels; p++) {
            total = Math.fround(total + spatial[p * k + j]);
        }
        const mean = Math.fround(total / nPixels);
        let squares = 0;
        for (let p = 0; p < nPixels; p++) {
            const difference = Math.fround(spatial[p * k + j] - mean);
            squares = Math.fround(squares + Math.fround(difference * difference));
        }
        return Math.fround(Math.sqrt(Math.fround(squares / (nPixels - 1))));
    });
}
