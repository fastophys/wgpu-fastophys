// masknmf's compression of a motion corrected movie (CompressStrategy, pmd_decomposition) on the GPU, see Compressor, as
// python/w_fastophys/compress/_compressor.py, the factorizations of the blocks included (block_qr.wgsl, block_pca.wgsl,
// block_svd.wgsl).

import {
    GPUComputation,
    MAX_WRITE_BYTES,
    createBuffer,
    createUploadBuffer,
    dispatchGrid,
    getComputationBytes,
    getDevice,
    getFittingConstant,
    getMemoryLimit,
    getSubmissionUnits,
    getTiledWidth,
    loadShader,
    pollUntil,
    readBuffers,
    roundUp,
    setConstantsAndResources,
} from "../core/gpu.js";
import { getKernelConfig } from "../core/kernel_config.js";
import {
    MAX_CORRECTION_BYTES,
    MOTION_CORRECTION_SHADERS,
    MotionCorrection,
    MotionCorrectionWithEstimation,
    constructMocoTemplate,
} from "../motion_correct/motion_correction.js";

// the WGSL files of the Compressor, with those of its MotionCorrection, for preloadShaders
export const COMPRESSOR_SHADERS = [
    "block_pca.wgsl",
    "block_products.wgsl",
    "block_qr.wgsl",
    "block_svd.wgsl",
    "cell_gram.wgsl",
    "normal.wgsl",
    "pixel_statistics.wgsl",
    "random.wgsl",
    "reductions.wgsl",
    "row_roughness.wgsl",
    "row_sums.wgsl",
    "rows_combination.wgsl",
    ...MOTION_CORRECTION_SHADERS,
];

// masknmf's num_oversamples and num_power_iters of truncated_random_svd and iters of threshold_heuristic
export const N_OVERSAMPLES = 5;
export const N_POWER_ITERATIONS = 4;
export const N_SIMULATIONS = 250;
// the rows of a matrix of block_qr.wgsl, 4 per invocation of its workgroups of 256: the most pixels of a block
export const QR_MAX_ROWS = 1024;
// the most components of a block: block_products.wgsl takes at most 7 vec4s of columns, the components and the
// oversamples of the sketch
export const MAX_COMPONENTS = 4 * 7 - N_OVERSAMPLES;
// the bindings of the parts of a row group that block_products.wgsl reads
const MAX_MOVIE_PARTS = 8;
// the most bytes of the sums of block_sketch (block_products.wgsl) over its splits of 1,024 frames: a dispatch has as
// many chunks as fit, at least one, see getSketchDispatches
const MAX_SKETCH_SPLIT_BYTES = 64 * 2 ** 20;
// the blocks of a row group decomposed at once (_submitBlockDecompositions): the buffers over the frames of a block are
// the most of a stage, so that a stage and two row groups of a motion correction read fit on a GPU of 6 GB (concat_1p
// on the RTX A1000)
const DECOMPOSITION_BLOCKS = 16;
// masknmf's GB of device_memory_gb
const GIGABYTE = 2 ** 30;
// the bytes of a row group of more than one row of blocks: the first read and the last stage of a movie do not overlap
// other work, and their time increases with this size (2 GB gave the best time for a movie of 12 GB on the 780M)
const MAX_ROW_GROUP_BYTES = 2 * GIGABYTE;
// the GPU memory left free of the movie and the stages, for the readbacks, the uploads and the display, and the smallest
// buffer of measureDeviceMemory
const RESERVE_BYTES = GIGABYTE / 2;
const MIN_MEASURED_BYTES = 64 * 2 ** 20;
// the GPU memory of MotionCorrection.correct: the buffers of the raw frames, of the rows of the window, of the spectra
// with one line and of the corrected rows of a chunk, and its uploads, MAX_CORRECTION_BYTES each at most
export const CORRECTION_BYTES = 5 * MAX_CORRECTION_BYTES;
// the most bytes of a chunk of frames that _writeTiledMovie reads and uploads at once, the bytes of the buffers that it
// uploads through without a measurement of the adapter (see _decomposeMovie), and the time between the empty submits
// while it waits for such a buffer
const CHUNK_BYTES = 2 ** 23;
const DEFAULT_UPLOAD_BYTES = 2 ** 26;
const UPLOAD_POLL_MS = 2;

/** the error of a compression whose row of blocks does not fit in the GPU memory or in its bindings (getMovieLayout) */
export class GpuMemoryError extends Error {
    constructor(message) {
        super(message);
        this.name = "GpuMemoryError";
    }
}

/** numpy's SeedSequence(seed).generate_state(nWords), as numpy/random/bit_generator.pyx mixes its entropy */
function generateState(seed, nWords) {
    const [INIT_A, MULT_A, INIT_B, MULT_B] = [0x43b0d7e5, 0x931e8875, 0x8b51f9dd, 0x58f38ded];
    const [MIX_MULT_L, MIX_MULT_R, XSHIFT, POOL_SIZE] = [0xca01f9dd, 0x4973f715, 16, 4];
    let hashConst = INIT_A;
    const hashmix = (value) => {
        value = (value ^ hashConst) >>> 0;
        hashConst = Math.imul(hashConst, MULT_A) >>> 0;
        value = Math.imul(value, hashConst) >>> 0;
        return (value ^ (value >>> XSHIFT)) >>> 0;
    };
    const mix = (x, y) => {
        const result = (Math.imul(MIX_MULT_L, x) - Math.imul(MIX_MULT_R, y)) >>> 0;
        return (result ^ (result >>> XSHIFT)) >>> 0;
    };

    // the entropy of an integer seed: its 32 bit words, the least significant first, one word for 0
    const entropy = [];
    for (let value = BigInt(seed); entropy.length === 0 || value > 0n; value >>= 32n) {
        entropy.push(Number(value & 0xffffffffn));
    }
    const pool = new Uint32Array(POOL_SIZE);
    for (let i = 0; i < POOL_SIZE; i++) {
        pool[i] = hashmix(i < entropy.length ? entropy[i] : 0);
    }
    for (let source = 0; source < POOL_SIZE; source++) {
        for (let destination = 0; destination < POOL_SIZE; destination++) {
            if (source !== destination) {
                pool[destination] = mix(pool[destination], hashmix(pool[source]));
            }
        }
    }
    for (let source = POOL_SIZE; source < entropy.length; source++) {
        for (let destination = 0; destination < POOL_SIZE; destination++) {
            pool[destination] = mix(pool[destination], hashmix(entropy[source]));
        }
    }

    let hash = INIT_B;
    const state = new Uint32Array(nWords);
    for (let i = 0; i < nWords; i++) {
        let value = (pool[i % POOL_SIZE] ^ hash) >>> 0;
        hash = Math.imul(hash, MULT_B) >>> 0;
        value = Math.imul(value, hash) >>> 0;
        state[i] = (value ^ (value >>> XSHIFT)) >>> 0;
    }
    return state;
}

/**
 * The seeds of the random matrices of the blocks of the movie and of the simulated blocks of threshold_heuristic, and
 * the seeds of the noise of each simulated block, from seed
 */
export function getSeeds(seed) {
    const seeds = generateState(seed, N_SIMULATIONS + 2);
    return [seeds[0], seeds[1], seeds.slice(2)];
}

/**
 * masknmf's first pixels of the blocks along a dimension of the field of view: the blocks overlap by
 * ceil(block_size / 2) pixels, and a last block ends at the edge
 */
export function getBlockStarts(fovSize, blockSize) {
    const overlap = Math.ceil(blockSize / 2);
    const starts = [];
    for (let start = 0; start <= fovSize - blockSize; start += blockSize - overlap) {
        starts.push(start);
    }
    if (starts.at(-1) !== fovSize - blockSize && fovSize - blockSize !== 0) {
        starts.push(fovSize - blockSize);
    }
    return starts;
}

/**
 * The bytes of GPU memory that device can allocate, at most maxBytes: buffers of bufferBytes until one cannot be
 * allocated, then of half that size down to MIN_MEASURED_BYTES, freed again. The device reports a buffer that it cannot
 * allocate as an out-of-memory error in an error scope. As measure_device_memory of
 * python/w_fastophys/compress/_compressor.py. With the GPU memory limit of the user (setMemoryLimit), which the Python
 * version does not have, that limit less the buffers of the computations (getComputationBytes), at most maxBytes, with
 * nothing allocated.
 */
export async function measureDeviceMemory(device, bufferBytes, maxBytes) {
    const limit = getMemoryLimit();
    if (limit !== null) {
        return Math.min(maxBytes, Math.max(0, limit - getComputationBytes()));
    }
    const buffers = [];
    let total = 0;
    let size = bufferBytes;
    while (total < maxBytes && size >= MIN_MEASURED_BYTES) {
        const nbytes = Math.min(size, roundUp(maxBytes - total, 4));
        device.pushErrorScope("out-of-memory");
        const buffer = device.createBuffer({ size: nbytes, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST });
        if ((await device.popErrorScope()) === null) {
            buffers.push(buffer);
            total += nbytes;
        } else {
            buffer.destroy();
            size = Math.floor(size / 8) * 4;
        }
    }
    buffers.forEach((buffer) => buffer.destroy());
    // the memory of destroyed buffers is released when the device is maintained, as for a submit
    device.queue.submit([]);
    return total;
}

/**
 * The entries per block of each level of the tree of block_qr.wgsl's TSQR of B^T [nFrames, nColumns]: the leaves of at
 * most QR_MAX_ROWS frames, then the parents of QR_MAX_ROWS / nColumns children each, up to the root. As
 * get_tsqr_levels of python/w_fastophys/compress/_compressor.py.
 */
export function getTsqrLevels(nFrames, nColumns) {
    const fanIn = Math.floor(QR_MAX_ROWS / nColumns);
    const levels = [Math.ceil(nFrames / QR_MAX_ROWS)];
    while (levels.at(-1) > 1) {
        levels.push(Math.ceil(levels.at(-1) / fanIn));
    }
    return levels;
}

/**
 * the bytes of the GPU buffers of Compressor._encodeDecomposition for nBlocks blocks of nPixels pixels and rank, with
 * the split sums of a dispatch of block_sketch (getSketchDispatches)
 */
export function getDecompositionBytes(nBlocks, nPixels, rank, nFramesPadded) {
    const nSketch = rank + N_OVERSAMPLES;
    const kp = 4 * Math.ceil(nSketch / 4);
    const rp = 4 * Math.ceil(rank / 4);
    const nEntries = getTsqrLevels(nFramesPadded, nSketch).reduce((sum, count) => sum + count, 0);
    // omega, b, tb and temporal over the frames, z, w_q, s and spatial over the pixels, then gram_b, sums_b, values_tb,
    // values_temporal, roughness, rows_tb, n_components and the R of the leaves and nodes of the TSQR; and the row of
    // ones of b
    const perBlock =
        (2 * kp + 2 * rp) * (nFramesPadded + nPixels) +
        kp * kp +
        kp +
        rp * (kp + 1) +
        rp * rp +
        4 * rp +
        2 +
        nSketch * kp * nEntries;
    const nChunks = nBlocks * Math.ceil(nPixels / 512);
    const splitBytes = Math.min(nChunks, getDispatchChunks(nFramesPadded)) * getChunkSplitBytes(nFramesPadded);
    return 4 * (nBlocks * perBlock + nFramesPadded) + splitBytes;
}

/**
 * the bytes of the GPU buffers of Compressor._submitBlockDecompositions for nBlocks blocks: those of
 * _encodeDecomposition for a batch of DECOMPOSITION_BLOCKS blocks at most, and with more blocks the buffers of all
 * blocks that the batches copy their results into: the temporal and spatial components, their number and their
 * roughness sums
 */
export function getBatchedDecompositionBytes(nBlocks, nPixels, rank, nFramesPadded) {
    const batch = Math.min(nBlocks, DECOMPOSITION_BLOCKS);
    const rp = 4 * Math.ceil(rank / 4);
    const results = nBlocks > batch ? nBlocks * (rp * nFramesPadded + nPixels * rp + 1 + 4 * rp) : 0;
    return getDecompositionBytes(batch, nPixels, rank, nFramesPadded) + 4 * results;
}

/**
 * The row groups of a movie in tiles of valueBytes values and their parts, as [rows of blocks of a row group, columns
 * of blocks of a part, width of a part, bytes]. A row group holds as many consecutive rows of blocks as fit in
 * maxGroupBytes, at least one, and residentGroups of them with the other buffers of a stage, getStageBytes(blocks,
 * rows, parts, width of a part), in budgetBytes: two for a row group and the next one. It has as few parts as fit in
 * one binding of bindingBytes each, at most maxParts, the same number of consecutive columns of blocks in each, the
 * last one at most. The bytes are those of the residentGroups row groups and of the other buffers of a stage. As
 * get_movie_layout of python/w_fastophys/compress/_compressor.py. Throws a GpuMemoryError if one row of blocks does
 * not fit.
 */
export function getMovieLayout(
    rowStarts,
    colStarts,
    [blockHeight, blockWidth],
    nFrames,
    valueBytes,
    bindingBytes,
    maxParts,
    maxGroupBytes,
    budgetBytes,
    getStageBytes,
    residentGroups = 2
) {
    // the rows of the largest row group of nBlockRows rows of blocks
    const getRows = (nBlockRows) => {
        let nRows = 0;
        for (let k = 0; k < rowStarts.length; k += nBlockRows) {
            const lastStart = rowStarts[Math.min(k + nBlockRows, rowStarts.length) - 1];
            nRows = Math.max(nRows, lastStart + blockHeight - rowStarts[k]);
        }
        return nRows;
    };
    // the columns of blocks of a part and its width for a row group of nRows rows in as few parts as fit, null if a
    // block does not fit
    const getParts = (nRows) => {
        for (let nParts = 1; nParts <= colStarts.length; nParts++) {
            const nBlockCols = Math.ceil(colStarts.length / nParts);
            let partWidth = 0;
            for (let j = 0; j < colStarts.length; j += nBlockCols) {
                const lastStart = colStarts[Math.min(j + nBlockCols, colStarts.length) - 1];
                partWidth = Math.max(partWidth, lastStart + blockWidth - colStarts[j]);
            }
            if (valueBytes * nRows * getTiledWidth(partWidth) * nFrames <= bindingBytes) {
                return [nBlockCols, partWidth];
            }
        }
        return null;
    };
    // the bytes of residentGroups of the largest row groups of nBlockRows rows of blocks and of the other buffers of a
    // stage, and of one row group, null if a block does not fit in one binding or a row group in maxParts parts
    const getLayoutBytes = (nBlockRows) => {
        const nRows = getRows(nBlockRows);
        const parts = getParts(nRows);
        if (parts === null) {
            return null;
        }
        const [nBlockCols, partWidth] = parts;
        const nParts = Math.ceil(colStarts.length / nBlockCols);
        if (nParts > maxParts) {
            return null;
        }
        const groupBytes = nParts * valueBytes * nRows * getTiledWidth(partWidth) * nFrames;
        const stageBytes = getStageBytes(nBlockRows * colStarts.length, nRows, nParts, partWidth);
        return [residentGroups * groupBytes + stageBytes, groupBytes];
    };

    const smallest = getLayoutBytes(1);
    if (smallest === null) {
        throw new GpuMemoryError(
            `a row of blocks of all frames needs more than ${maxParts} bindings of ${bindingBytes} bytes`
        );
    }
    if (smallest[0] > budgetBytes) {
        throw new GpuMemoryError(
            `${residentGroups} row group(s) of one row of blocks and a stage need ${smallest[0]} bytes of GPU ` +
                `memory, ${Math.round(budgetBytes)} are available`
        );
    }
    let nBlockRows = 1;
    while (nBlockRows < rowStarts.length) {
        const layoutBytes = getLayoutBytes(nBlockRows + 1);
        if (layoutBytes === null || layoutBytes[0] > budgetBytes || layoutBytes[1] > maxGroupBytes) {
            break;
        }
        nBlockRows++;
    }
    return [nBlockRows, ...getParts(getRows(nBlockRows)), getLayoutBytes(nBlockRows)[0]];
}

/**
 * The row groups of each motion correction read, the indices of each: as many consecutive row groups as fit in
 * budgetBytes with the largest of their stages, groupBytes and stageBytes of each row group, at least one. One
 * MotionCorrection.correct fills the row groups of a read (see Compressor._decomposeMovie). As
 * get_motion_correction_reads of python/w_fastophys/compress/_compressor.py.
 */
export function getMotionCorrectionReads(groupBytes, stageBytes, budgetBytes) {
    const reads = [];
    groupBytes.forEach((_, i) => {
        if (reads.length > 0) {
            const candidate = [...reads.at(-1), i];
            const readBytes =
                candidate.reduce((total, j) => total + groupBytes[j], 0) +
                Math.max(...candidate.map((j) => stageBytes[j]));
            if (readBytes <= budgetBytes) {
                reads[reads.length - 1] = candidate;
                return;
            }
        }
        reads.push([i]);
    });
    return reads;
}

/**
 * masknmf's spatial_roughness_statistic of the components [n_pixels, k] (row-major) of a block, pixels row-major, as
 * masknmf computes it: the differences from the top left to the bottom right neighbor are counted twice, those from
 * the bottom left to the top right not at all. NaN for a component of zeros.
 */
export function getSpatialRoughness(spatial, k, [height, width]) {
    const totalTerms = (height - 1) * width + height * (width - 1) + 2 * (height - 1) * (width - 1);
    // the pixels in order, the components of each together (Firefox runs a loop over the pixels per component nine
    // times slower), the sums of each component in the same order
    const vertical = new Float64Array(k);
    const horizontal = new Float64Array(k);
    const diagonal = new Float64Array(k);
    const magnitude = new Float64Array(k);
    for (let y = 0; y < height; y++) {
        for (let x = 0; x < width; x++) {
            const pixel = (y * width + x) * k;
            const below = pixel + width * k;
            const hasBelow = y + 1 < height;
            const hasRight = x + 1 < width;
            for (let c = 0; c < k; c++) {
                const value = spatial[pixel + c];
                magnitude[c] += Math.abs(value);
                if (hasBelow) {
                    vertical[c] += Math.abs(value - spatial[below + c]);
                }
                if (hasRight) {
                    horizontal[c] += Math.abs(value - spatial[pixel + k + c]);
                }
                if (hasBelow && hasRight) {
                    diagonal[c] += Math.abs(value - spatial[below + k + c]);
                }
            }
        }
    }
    return Float64Array.from(
        { length: k },
        (_, c) => (vertical[c] + horizontal[c] + 2 * diagonal[c]) / totalTerms / (magnitude[c] / (height * width))
    );
}

/** masknmf's temporal_roughness_statistic of n traces from their sums of row_roughness.wgsl, [n, 4] */
export function getTemporalRoughness(sums, n, nFrames) {
    return Float64Array.from({ length: n }, (_, i) => {
        const denominator = sums[4 * i + 1] / nFrames;
        return sums[4 * i] / (nFrames - 2) / (denominator === 0 ? 1 : denominator);
    });
}

/**
 * The chunks of 512 pixels of the blocks of block_products.wgsl's block_sketch, one per workgroup of 256 invocations
 * with two pixels each: the block and the first pixel in it, [n_chunks, 2] uint32. Ordered by the row of their first
 * pixel in the movie and then by column, blockOffsets the offset of each block's first pixel in a frame, so that the
 * workgroups that read the same pixels run together; with noise in the order of the blocks.
 */
export function getSketchChunks(blockOffsets, frameWidth, [blockHeight, blockWidth], noise) {
    const chunks = [];
    for (let block = 0; block < blockOffsets.length; block++) {
        for (let pixel = 0; pixel < blockHeight * blockWidth; pixel += 512) {
            chunks.push([block, pixel]);
        }
    }
    if (!noise) {
        const row = ([block, pixel]) => Math.floor(blockOffsets[block] / frameWidth) + Math.floor(pixel / blockWidth);
        const col = ([block]) => blockOffsets[block] % frameWidth;
        chunks.sort((a, b) => row(a) - row(b) || col(a) - col(b));
    }
    return Uint32Array.from(chunks.flat());
}

/**
 * the bytes of the split sums of one chunk of 512 pixels of block_sketch (block_products.wgsl): its splits of 1,024
 * frames, with the most columns, 7 vec4s
 */
function getChunkSplitBytes(nFramesPadded) {
    return Math.ceil(nFramesPadded / 1024) * 512 * 7 * 16;
}

/**
 * the chunks of a dispatch of block_sketch at most: as many as their split sums fit in MAX_SKETCH_SPLIT_BYTES, at least
 * one
 */
function getDispatchChunks(nFramesPadded) {
    return Math.max(1, Math.floor(MAX_SKETCH_SPLIT_BYTES / getChunkSplitBytes(nFramesPadded)));
}

/** the chunks of getSketchChunks in the dispatches of block_sketch, getDispatchChunks of them in each */
function getSketchDispatches(chunks, nFramesPadded) {
    const n = 2 * getDispatchChunks(nFramesPadded);
    const dispatches = [];
    for (let first = 0; first < chunks.length; first += n) {
        dispatches.push(chunks.subarray(first, first + n));
    }
    return dispatches;
}

/** masknmf's check_fov_size */
export function checkFovSize(fovShape, minAllowedValue = 10) {
    if (fovShape.some((size) => size < minAllowedValue)) {
        throw new Error(`At least one FOV dimension is lower than ${minAllowedValue}, too small to process`);
    }
}

/** masknmf's update_block_sizes: the block sizes truncated to the field of view */
export function updateBlockSizes(blocks, fovShape, minBlockValue = 4) {
    if (blocks[0] < minBlockValue || blocks[1] < minBlockValue) {
        throw new Error(
            `One of the block dimensions was less than min allowed value of ${minBlockValue}, set to a larger value`
        );
    }
    return [Math.min(blocks[0], fovShape[0]), Math.min(blocks[1], fovShape[1])];
}

/**
 * masknmf's construct_weighting_scheme, [height * width] float32: 1 plus the distance to the nearest edge along the
 * nearer axis. Even sizes only, masknmf's flips fail for odd ones.
 */
export function constructWeightingScheme(height, width) {
    if (height % 2 !== 0 || width % 2 !== 0) {
        throw new Error(`masknmf's construct_weighting_scheme takes even block sizes, not ${height} x ${width}`);
    }
    return Float32Array.from({ length: height * width }, (_, i) => {
        const y = Math.floor(i / width);
        const x = i % width;
        return 1 + Math.min(Math.min(y, height - 1 - y), Math.min(x, width - 1 - x));
    });
}

/**
 * masknmf's filter_by_failures: true up to and including the component that completes the first run of
 * maxConsecutiveFailures rejected ones, whether these components were rejected or not, false after it
 */
export function filterByFailures(decisions, maxConsecutiveFailures) {
    let run = 0;
    let done = false;
    return decisions.map((decision) => {
        if (done) {
            return false;
        }
        run = decision ? 0 : run + 1;
        done = run >= maxConsecutiveFailures;
        return true;
    });
}

/** numpy's percentile with linear interpolation, NaN if a value is NaN */
export function percentile(values, q) {
    if (values.some(Number.isNaN)) {
        return NaN;
    }
    const sorted = Float64Array.from(values).sort();
    const index = (sorted.length - 1) * (q / 100);
    const lower = Math.floor(index);
    const a = sorted[lower];
    const b = sorted[Math.min(lower + 1, sorted.length - 1)];
    const t = index - lower;
    return t >= 0.5 ? b - (b - a) * (1 - t) : a + (b - a) * t;
}

/**
 * masknmf's compression of a motion corrected movie into U and V (CompressStrategy, pmd_decomposition) on the GPU,
 * with the parameters of CompressStrategy without spatial or temporal averaging, frame weighting or denoisers, of all
 * frames. The random matrices are drawn on the GPU (see getSeeds).
 *
 * blockSizes: height and width of the blocks, truncated to the field of view
 * maxComponents: max number of components of a block
 * simConf: percentile of the roughness statistics of simulated noise blocks below which components are kept
 * maxConsecutiveFailures: number of rejected components after which the components of a block are no longer kept
 * computeNormalizer: whether the pixels are normalized by their noise std
 * pixelWeighting: masknmf's pixel_weighting, the weight of each pixel [height, width] row-major: the spatial basis of
 *     each block is that of its weighted pixels, the final projection that of its pixels (see _encodeDecomposition).
 *     With the motionCorrector of compress, it is multiplied by masknmf's shift mask of the shifts
 *     (constructMocoTemplate), as masknmf's pipelines weight the compression after their motion correction
 * detrender: masknmf's detrender (SplineDetrender): the traces of the pixels are detrended before the decompositions of
 *     the blocks, the trend is spatialTrendBasis and temporalTrendBasis, its mean is in the mean image
 * deviceMemoryGb: GPU memory in GB of 2^30 bytes for a row group of the movie, the next one and the other buffers of a
 *     stage, as masknmf's device_memory_gb (see getMovieLayout). By default the memory that the device can allocate
 *     less RESERVE_BYTES, measured by compress up to what the largest layout needs (measureDeviceMemory)
 */
export class Compressor extends GPUComputation {
    constructor({
        blockSizes = [32, 32],
        maxComponents = 20,
        simConf = 5,
        maxConsecutiveFailures = 1,
        computeNormalizer = true,
        pixelWeighting = null,
        detrender = null,
        deviceMemoryGb = null,
    } = {}) {
        super();
        this._blockSizes = blockSizes;
        this._maxComponents = maxComponents;
        this._simConf = simConf;
        this._maxConsecutiveFailures = maxConsecutiveFailures;
        this._computeNormalizer = computeNormalizer;
        this._pixelWeighting = pixelWeighting === null ? null : Float32Array.from(pixelWeighting);
        this._detrender = detrender;
        this._deviceMemoryGb = deviceMemoryGb;

        // the frames of the movie and the shape of its blocks, see _setMovieShape
        this._nFrames = null;
        this._nFramesPadded = null;
        this._blockShape = null;
        // the structure of cell_gram.wgsl for the Gram matrices of blocks of rows, per n_blocks and rows per block
        this._gramStructures = new Map();
        // the (row_ptr, cols) of rows_combination.wgsl for blocks of rows, see _getBlockCsr
        this._blockCsrs = new Map();
        // seconds waiting for the rows of the movie and for the GPU to finish stages, and waiting for the reads of the
        // movie and uploading and tiling it, which overlap both, see getTimings
        this._timings = { movie: 0, gpu: 0, reads: 0, uploads: 0 };
        // the buffers that _writeTiledMovie uploads the movie through, { buffer, mapped, mapping }, during
        // _decomposeMovie, and the most of them, see _decomposeMovie
        this._uploads = [];
        this._maxUploads = Infinity;
        // the layout of the last compress, see getLayout
        this._layout = null;
    }

    /** the frames of a movie and the shape of its blocks, masknmf's block sizes truncated to the field of view */
    _setMovieShape(nFrames, fovShape) {
        this._nFrames = nFrames;
        this._nFramesPadded = roundUp(nFrames, 4);
        this._blockShape = updateBlockSizes(this._blockSizes, fovShape);
    }

    get _nPixels() {
        return this._blockShape[0] * this._blockShape[1];
    }

    /**
     * The bytes of the GPU buffers of a stage of nBlocks blocks of the movie in nParts parts of nRows rows and partWidth
     * columns, besides the movie: those of _submitBlockDecompositions and of the pixel statistics, and with a detrender
     * the trend coefficients and those of its encode for the rows of one submission (see getMovieLayout)
     */
    _getStageBytes(nBlocks, nRows, nParts, partWidth) {
        const nPartPixels = nParts * nRows * partWidth;
        const rank = Math.min(this._maxComponents, this._nFrames);
        let stageBytes =
            getBatchedDecompositionBytes(nBlocks, this._nPixels, rank, this._nFramesPadded) + 8 * nPartPixels;
        if (this._detrender !== null) {
            stageBytes += 4 * nPartPixels * roundUp(this._detrender.splineRank, 4);
            const submissionRows = Math.min(nRows, this._getDetrenderSubmissionRows(partWidth));
            stageBytes += this._detrender.getEncodeBytes(submissionRows * partWidth, partWidth);
        }
        return stageBytes;
    }

    /** the rows of a part of partWidth columns in one submission of the detrender, see getSubmissionTraces */
    _getDetrenderSubmissionRows(partWidth) {
        return Math.max(1, Math.floor(this._detrender.getSubmissionTraces() / partWidth));
    }

    /**
     * the rows of a part of partWidth columns in the next submission of the detrender: those of the traces of the
     * measured time (SplineDetrender.nextSubmissionTraces), at least one
     */
    _nextDetrenderSubmissionRows(partWidth) {
        return Math.max(1, Math.floor(this._detrender.nextSubmissionTraces() / partWidth));
    }

    /** frees the GPU buffers of the compression now, see GPUComputation.destroy */
    destroy() {
        for (const buffers of [...this._blockCsrs.values(), ...this._gramStructures.values()]) {
            buffers.forEach((buffer) => buffer.destroy());
        }
        this._blockCsrs.clear();
        this._gramStructures.clear();
        super.destroy();
    }

    /**
     * seconds of the last compress: waiting for the rows of the movie (movie) and for the GPU to finish stages (gpu),
     * the rest is the CPU's; and waiting for the reads of the movie (reads) and uploading and tiling it (uploads), which
     * overlap both
     */
    getTimings() {
        return { ...this._timings };
    }

    /**
     * the layout of the last compress: the GPU memory measured (availableBytes), the rows of blocks of a row group, its
     * parts and their width, the bytes of the row groups that a stage holds and of its other buffers (see
     * getMovieLayout), with motionCorrection or motionCorrector the number of motion correction reads (see
     * getMotionCorrectionReads), else null, and with motionCorrector estimationInRead, whether the shifts were
     * estimated in the motion correction read (see compress), else null
     */
    getLayout() {
        return { ...this._layout };
    }

    /**
     * masknmf's pmd_decomposition of a TiffMovie, with the random matrices drawn from seed (see getSeeds). The movie is
     * read in groups of rows of blocks (see _decomposeMovie), in float32 (getRows): a raw movie, of 8-bit or 16-bit
     * integers, without motionCorrection or motionCorrector is compressed as it is, as the Python version reads it.
     * With motionCorrection, the result of motionCorrect or loadMotionCorrection, movie is its raw movie, motion
     * corrected on the GPU into int16 values (MotionCorrection).
     * With motionCorrector, a RigidMotionCorrector or PiecewiseRigidMotionCorrector, movie is a raw movie whose shifts
     * motionCorrector estimates: first its template if it has none, then the shifts in the motion correction read if
     * the movie has one read and the buffers of the estimation fit beside it (MotionCorrectionWithEstimation), else
     * before the reads. The pixel weighting is then multiplied by masknmf's shift mask of these shifts.
     * onProgress(step, nSteps, what), if given, is called at the start of each step: one per row group, then the
     * assembly of U and V.
     *
     * Returns the compression as masknmf's CompressionArray holds it: U [n_pixels, rank] in coalesced order (by row,
     * then column) and u_local_projector (spatial_compressed_local_projector) with the same entries, V [rank, n_frames],
     * the mean image and the noise std image (noise_variance_image), and with a detrender spatialTrendBasis
     * [n_pixels, spline_rank] and temporalTrendBasis [spline_rank, n_frames]; and motionCorrection: the result of
     * motionCorrect with motionCorrector, the given motionCorrection, or null
     */
    async compress(movie, seed = 0, { onProgress = null, motionCorrection = null, motionCorrector = null } = {}) {
        if (motionCorrection !== null && motionCorrector !== null) {
            throw new Error("compress takes motionCorrection or motionCorrector, not both");
        }
        const { nFrames, height, width } = movie;
        if (this._detrender !== null && this._detrender.nFrames !== nFrames) {
            throw new Error(`the detrender is for ${this._detrender.nFrames} frames, not ${nFrames}`);
        }
        checkFovSize([height, width]);
        const weighting = this._pixelWeighting;
        if (weighting !== null && weighting.length !== height * width) {
            throw new Error(`the pixel weighting has ${weighting.length} pixels, the frames ${height * width}`);
        }
        this._setMovieShape(nFrames, [height, width]);
        this._timings = { movie: 0, gpu: 0, reads: 0, uploads: 0 };
        const [blockHeight, blockWidth] = this._blockShape;
        if (blockWidth > 64) {
            throw new Error(`block_products.wgsl reads rows of at most 64 pixels of a block, not ${blockWidth}`);
        }
        if (Math.min(this._maxComponents, nFrames) > MAX_COMPONENTS) {
            const maxComponents = this._maxComponents;
            throw new Error(`block_products.wgsl takes at most ${MAX_COMPONENTS} components, not ${maxComponents}`);
        }
        const rowStarts = getBlockStarts(height, blockHeight);
        const colStarts = getBlockStarts(width, blockWidth);
        // the template of motionCorrector, with reads of its own; its GPU buffers are freed before the GPU memory of
        // the compression is measured
        if (motionCorrector !== null) {
            if (motionCorrector.template === null) {
                await motionCorrector.computeTemplate(movie);
            }
            motionCorrector.destroy();
        }

        // masknmf's roughness thresholds from the simulated blocks, whose stage is submitted first, so that the GPU runs
        // it while the first rows of the movie are read, and the components kept in each block of the movie, blocks in
        // masknmf's order
        const thresholds = this._getRoughnessStatistics(seed).then(([spatialStatistics, temporalStatistics]) => [
            percentile(spatialStatistics, this._simConf),
            percentile(temporalStatistics, this._simConf),
        ]);
        const decomposition = await this._decomposeMovie(
            movie,
            rowStarts,
            colStarts,
            seed,
            thresholds,
            onProgress,
            motionCorrection,
            motionCorrector
        );
        const { components, meanImage, noiseStdImage, trendCoefficients } = decomposition;
        // the GPU work is done
        this.destroy();
        if (onProgress !== null) {
            const nSteps = Math.ceil(rowStarts.length / this._layout.rowsOfBlocks) + 1;
            onProgress(nSteps, nSteps, "assembling U and V");
        }

        // U, u_local_projector and V as masknmf assembles them: the spatial components weighted by the block weights
        // over their sum over the blocks with components at each pixel, the temporal components stacked
        const blockWeights = constructWeightingScheme(blockHeight, blockWidth);
        const cumulativeWeights = new Float32Array(height * width);
        const blockPositions = rowStarts.flatMap((k) => colStarts.map((j) => [k, j]));
        let nColumns = 0;
        let nEntries = 0;
        components.forEach(({ nKept }, i) => {
            if (nKept === 0) {
                return;
            }
            const [k, j] = blockPositions[i];
            for (let p = 0; p < blockHeight * blockWidth; p++) {
                const pixel = (k + Math.floor(p / blockWidth)) * width + j + (p % blockWidth);
                cumulativeWeights[pixel] = Math.fround(cumulativeWeights[pixel] + blockWeights[p]);
            }
            nColumns += nKept;
            nEntries += nKept * blockHeight * blockWidth;
        });
        if (nColumns === 0) {
            throw new Error("no block has components");
        }

        // the entries in coalesced order: counted per row, then placed block by block, whose columns increase
        const rowPtr = new Uint32Array(height * width + 1);
        components.forEach(({ nKept }, i) => {
            const [k, j] = blockPositions[i];
            for (let p = 0; nKept > 0 && p < blockHeight * blockWidth; p++) {
                rowPtr[(k + Math.floor(p / blockWidth)) * width + j + (p % blockWidth) + 1] += nKept;
            }
        });
        for (let pixel = 0; pixel < height * width; pixel++) {
            rowPtr[pixel + 1] += rowPtr[pixel];
        }
        const next = rowPtr.slice(0, -1);
        const rows = new Int32Array(nEntries);
        const cols = new Int32Array(nEntries);
        const weighted = new Float32Array(nEntries);
        const unweighted = new Float32Array(nEntries);
        const v = new Float32Array(nColumns * nFrames);
        let firstColumn = 0;
        components.forEach(({ nKept, spatial, temporal }, i) => {
            if (nKept === 0) {
                return;
            }
            const [k, j] = blockPositions[i];
            for (let p = 0; p < blockHeight * blockWidth; p++) {
                const pixel = (k + Math.floor(p / blockWidth)) * width + j + (p % blockWidth);
                const reciprocal = Math.fround(1 / cumulativeWeights[pixel]);
                for (let c = 0; c < nKept; c++) {
                    const entry = next[pixel]++;
                    const value = spatial[p * nKept + c];
                    rows[entry] = pixel;
                    cols[entry] = firstColumn + c;
                    unweighted[entry] = value;
                    weighted[entry] = Math.fround(Math.fround(value * blockWeights[p]) * reciprocal);
                }
            }
            v.set(temporal, firstColumn * nFrames);
            firstColumn += nKept;
        });

        // masknmf's trend: the coefficients of the pixels and the basis centered over the frames, its mean in the mean
        // image
        let spatialTrendBasis = null;
        let temporalTrendBasis = null;
        if (this._detrender !== null) {
            const rank = this._detrender.splineRank;
            const basis = this._detrender.getBasis();
            const basisMean = Float64Array.from({ length: rank }, (_, r) => {
                let total = 0;
                for (let t = 0; t < nFrames; t++) {
                    total += basis[t * rank + r];
                }
                return total / nFrames;
            });
            for (let pixel = 0; pixel < height * width; pixel++) {
                let trendMean = 0;
                for (let r = 0; r < rank; r++) {
                    trendMean += trendCoefficients[pixel * rank + r] * basisMean[r];
                }
                meanImage[pixel] = meanImage[pixel] + trendMean;
            }
            spatialTrendBasis = trendCoefficients;
            temporalTrendBasis = new Float32Array(rank * nFrames);
            for (let r = 0; r < rank; r++) {
                for (let t = 0; t < nFrames; t++) {
                    temporalTrendBasis[r * nFrames + t] = basis[t * rank + r] - basisMean[r];
                }
            }
        }
        return {
            shape: [nFrames, height, width],
            rank: nColumns,
            u: { rows, cols, values: weighted },
            uLocalProjector: unweighted,
            v,
            meanImage,
            noiseStdImage,
            spatialTrendBasis,
            temporalTrendBasis,
            motionCorrection: decomposition.motionCorrection,
        };
    }

    /**
     * Whether compress holds movie in the GPU memory: one row group of one row of blocks of all frames and the buffers
     * of a stage, in their bindings and in deviceMemoryGb or in the GPU memory that the device can allocate less
     * RESERVE_BYTES, as compress measures it (_measureLayout). corrected: the movie is a raw movie that compress motion
     * corrects, with motionCorrection or motionCorrector; weighted: its blocks are weighted, with a pixel weighting or
     * with the shift mask of a motionCorrector. compress stops with a GpuMemoryError when they do not fit.
     */
    async fitsGpuMemory(movie, { corrected = false, weighted = this._pixelWeighting !== null } = {}) {
        const { nFrames, height, width } = movie;
        checkFovSize([height, width]);
        this._setMovieShape(nFrames, [height, width]);
        const [blockHeight, blockWidth] = this._blockShape;
        const rowStarts = getBlockStarts(height, blockHeight);
        const colStarts = getBlockStarts(width, blockWidth);
        try {
            await this._measureLayout(nFrames, width, rowStarts, colStarts, corrected, weighted);
            return true;
        } catch (error) {
            if (error instanceof GpuMemoryError) {
                return false;
            }
            throw error;
        }
    }

    /**
     * The row groups of a movie of nFrames frames and of rows of width pixels, and their parts, the first column of
     * blocks of each part (getMovieLayout): in deviceMemoryGb, or in the GPU memory that the device can allocate less
     * RESERVE_BYTES, measured up to what the largest layout needs. The float32 path holds a row group and the next one,
     * with the uploads and the chunks of rows that wait for them, which hold up to the rows of a row group when its
     * uploads wait for the stage before. The motion corrected path (corrected) holds the row groups of a motion
     * correction read, at least one, and the buffers of the motion correction, see getMotionCorrectionReads. weighted:
     * the blocks are weighted. Returns { budgetBytes, availableBytes, nBlockRows, nBlockCols, partWidth, layoutBytes,
     * rowGroups }, rowGroups the rows of blocks and the rows of each row group of the layout and the bytes of each and
     * of its stage. Throws a GpuMemoryError if one row of blocks does not fit.
     */
    async _measureLayout(nFrames, width, rowStarts, colStarts, corrected, weighted) {
        const device = getDevice();
        const blockHeight = this._blockShape[0];
        const valueBytes = corrected ? 2 : 4;
        const bindingBytes = Math.min(device.limits.maxStorageBufferBindingSize, device.limits.maxBufferSize);
        const residentGroups = corrected ? 1 : 2;
        const getStageBytes = (nBlocks, nRows, nParts, partWidth) =>
            this._getStageBytes(nBlocks, nRows, nParts, partWidth) +
            (weighted ? 4 * nBlocks * this._nPixels : 0) +
            (corrected ? CORRECTION_BYTES : 4 * nRows * width * nFrames);
        const getLayout = (budgetBytes) =>
            getMovieLayout(
                rowStarts,
                colStarts,
                this._blockShape,
                nFrames,
                valueBytes,
                bindingBytes,
                MAX_MOVIE_PARTS,
                MAX_ROW_GROUP_BYTES,
                budgetBytes,
                getStageBytes,
                residentGroups
            );
        // the rows of blocks and the rows of each row group of a layout, and the bytes of each and of its stage
        const getRowGroups = (nBlockRows, nBlockCols, partWidth) => {
            const groups = [];
            for (let k = 0; k < rowStarts.length; k += nBlockRows) {
                groups.push(Array.from({ length: Math.min(nBlockRows, rowStarts.length - k) }, (_, i) => k + i));
            }
            const ranges = groups.map((rows) => [rowStarts[rows[0]], rowStarts[rows.at(-1)] + blockHeight]);
            const nParts = Math.ceil(colStarts.length / nBlockCols);
            const rowBytes = valueBytes * getTiledWidth(partWidth) * nFrames;
            const groupBytes = ranges.map(([first, last]) => nParts * (last - first) * rowBytes);
            const stageBytes = groups.map((rows, g) =>
                getStageBytes(rows.length * colStarts.length, ranges[g][1] - ranges[g][0], nParts, partWidth)
            );
            return [groups, ranges, groupBytes, stageBytes];
        };
        let budgetBytes = this._deviceMemoryGb === null ? Infinity : this._deviceMemoryGb * GIGABYTE;
        const largestLayout = getLayout(budgetBytes);
        // the largest layout, with the motion correction all row groups in one read
        let largestBytes = largestLayout[3];
        if (corrected) {
            const [, , groupBytes, stageBytes] = getRowGroups(...largestLayout.slice(0, 3));
            largestBytes = groupBytes.reduce((total, bytes) => total + bytes, 0) + Math.max(...stageBytes);
        }
        const availableBytes = await measureDeviceMemory(device, bindingBytes, largestBytes + RESERVE_BYTES);
        budgetBytes = Math.min(budgetBytes, availableBytes - RESERVE_BYTES);
        const [nBlockRows, nBlockCols, partWidth, layoutBytes] = getLayout(budgetBytes);
        const rowGroups = getRowGroups(nBlockRows, nBlockCols, partWidth);
        return { budgetBytes, availableBytes, nBlockRows, nBlockCols, partWidth, layoutBytes, rowGroups };
    }

    /**
     * The decompositions of the blocks of movie (see compress), in row groups of consecutive rows of blocks, each in
     * parts of consecutive columns of blocks in one buffer binding each (see getMovieLayout), the rows of each part in
     * tiles (see TILE_WIDTH): read with movie.getRows in float32, tiled on the GPU (_writeTiledMovie) one row group at
     * a time; or with motionCorrection or motionCorrector motion corrected on the GPU (MotionCorrection) into int16
     * values, in motion correction reads of the raw movie (see getMotionCorrectionReads). With a detrender,
     * detrended in place. One GPU stage per row group, submitted without waiting for the stages before. Returns the
     * components that each block keeps, blocks in masknmf's order (see _getKeptComponents), selected with thresholds,
     * a promise of masknmf's spatial and temporal roughness thresholds, as the results of each row group arrive, so
     * that only the kept ones are held; the mean and noise std images, with a detrender the coefficients of the trend
     * of each pixel [n_pixels, spline_rank], and motionCorrection as compress returns it.
     * Reports each row group to onProgress if given, see compress.
     */
    async _decomposeMovie(
        movie,
        rowStarts,
        colStarts,
        seed,
        thresholds,
        onProgress,
        motionCorrection = null,
        motionCorrector = null
    ) {
        const device = getDevice();
        const { nFrames, height, width } = movie;
        const [blockHeight, blockWidth] = this._blockShape;
        // masknmf limits the components of a block to the number of frames
        const maxComponents = Math.min(this._maxComponents, nFrames);
        const [blocksSeed] = getSeeds(seed);
        // the motion correction, with motionCorrector created once the layout is known
        const corrected = motionCorrection !== null || motionCorrector !== null;
        let correction = motionCorrection === null ? null : new MotionCorrection(movie, motionCorrection);
        const valueBytes = corrected ? 2 : 4;

        // the blocks are weighted with a pixel weighting or with the shift mask of motionCorrector
        const weighted = this._pixelWeighting !== null || motionCorrector !== null;
        const bindingBytes = Math.min(device.limits.maxStorageBufferBindingSize, device.limits.maxBufferSize);
        const { budgetBytes, availableBytes, nBlockRows, nBlockCols, partWidth, layoutBytes, rowGroups } =
            await this._measureLayout(nFrames, width, rowStarts, colStarts, corrected, weighted);
        const [blockRowGroups, rowRanges, groupBytes, stageBytes] = rowGroups;
        // with the motion correction, the row groups of each motion correction read, and the position of each row group
        // in its read
        const reads = corrected ? getMotionCorrectionReads(groupBytes, stageBytes, budgetBytes) : null;
        const readPositions = new Map(reads?.flatMap((readGroups) => readGroups.map((g, k) => [g, k])) ?? []);
        this._layout = {
            availableBytes,
            rowsOfBlocks: nBlockRows,
            parts: Math.ceil(colStarts.length / nBlockCols),
            partWidth,
            bytes: layoutBytes,
            reads: reads === null ? null : reads.length,
            estimationInRead: null,
        };
        // With motionCorrector, the shifts are estimated in the motion correction read if the movie has one and the
        // buffers of the estimation fit beside it, measured up to what they need; else first, with the buffers of the
        // estimation freed before the reads. The layout does not depend on it.
        let estimated = motionCorrection;
        if (motionCorrector !== null) {
            const estimationBytes = reads.length === 1 ? motionCorrector.getEstimationBytes(movie) : null;
            let inRead = false;
            if (estimationBytes !== null) {
                const readBytes = groupBytes.reduce((total, bytes) => total + bytes, 0) + Math.max(...stageBytes);
                const neededBytes = readBytes + estimationBytes + RESERVE_BYTES;
                inRead =
                    (this._deviceMemoryGb === null || readBytes + estimationBytes <= this._deviceMemoryGb * GIGABYTE) &&
                    (await measureDeviceMemory(device, bindingBytes, neededBytes)) >= neededBytes;
            }
            if (inRead) {
                correction = new MotionCorrectionWithEstimation(movie, motionCorrector);
            } else {
                estimated = await motionCorrector.motionCorrect(movie);
                motionCorrector.destroy();
                correction = new MotionCorrection(movie, estimated);
            }
            this._layout.estimationInRead = inRead;
        }
        const partBlockCols = Array.from({ length: Math.ceil(colStarts.length / nBlockCols) }, (_, p) => p * nBlockCols);
        // the bytes of a row of all frames of a part in tiles, the first column of each part in the field of view and its
        // columns in it
        const partRowBytes = valueBytes * getTiledWidth(partWidth) * nFrames;
        const partColumns = partBlockCols.map((j) => [colStarts[j], Math.min(partWidth, width - colStarts[j])]);

        const meanImage = new Float32Array(height * width);
        const noiseStdImage = new Float32Array(height * width);
        let trendCoefficients = null;
        let rank = 0;
        let rank4 = 0;
        if (this._detrender !== null) {
            rank = this._detrender.splineRank;
            rank4 = roundUp(rank, 4);
            trendCoefficients = new Float32Array(height * width * rank);
        }
        // the results of the stage of each group, read back after it
        const groups = [];
        // In the float32 path, the rows of the next row group are read and uploaded into the other of two sets of parts
        // while the GPU works on the stage of this one, once the stage before, the last one to use that set, has
        // finished. The rows that it shares with this row group are copied there on the GPU once detrended, so that
        // only its other rows are read and detrended. In the motion corrected path, each row group of a motion
        // correction read has the parts of its position in the read, and the read fills them; a row group detrends all
        // its rows.
        const getSharedRows = (g) =>
            g === 0 || correction !== null ? 0 : Math.max(0, rowRanges[g - 1][1] - rowRanges[g][0]);
        const getMovieParts = (g) =>
            partBlockCols.map((_, p) =>
                this._buffer(
                    `movie ${correction === null ? g % 2 : readPositions.get(g)} part ${p}`,
                    (rowRanges[g][1] - rowRanges[g][0]) * partRowBytes
                )
            );
        const writeRows = async (g) => {
            const parts = getMovieParts(g);
            if (correction !== null) {
                // the motion correction read of the row groups that start with row group g
                const readGroups = reads.find((groups) => groups[0] === g);
                if (readGroups !== undefined) {
                    await correction.correct(
                        readGroups.map((j) => [rowRanges[j][0], rowRanges[j][1] - rowRanges[j][0], getMovieParts(j)]),
                        partColumns.map(([firstColumn]) => firstColumn),
                        partWidth
                    );
                }
                return parts;
            }
            const sharedRows = getSharedRows(g);
            return this._writeTiledMovie(movie, rowRanges[g][0] + sharedRows, rowRanges[g][1], parts, {
                bufferRow: sharedRows,
                partFirstColumns: partColumns.map(([firstColumn]) => firstColumn),
                partWidth,
            }).then(() => parts);
        };
        // the buffers that _writeTiledMovie uploads through: in the MAP_WRITE memory that the tuner measured on the
        // adapter (uploadBytes of the hardware values of the kernel config, see measureUploadBytes in tuning.js), or in
        // DEFAULT_UPLOAD_BYTES, less a write of createBuffer. Firefox puts MAP_WRITE buffers and the staging memory of
        // writes into a small memory heap on some GPUs, 96 MiB on an RTX 3080, and loses the device when they do not
        // fit
        const frameBytes = Math.max(...rowRanges.map(([first, last]) => 4 * (last - first) * width));
        const uploadBytes = (getKernelConfig().hardware.uploadBytes ?? DEFAULT_UPLOAD_BYTES) - MAX_WRITE_BYTES;
        this._maxUploads = Math.max(1, Math.floor(uploadBytes / Math.max(CHUNK_BYTES, frameBytes)));
        // the weight of each pixel, see _getPixelWeighting
        let pixelWeighting = null;
        let writing = writeRows(0);
        for (const [g, blockRows] of blockRowGroups.entries()) {
            const [firstRow, lastRow] = rowRanges[g];
            const nRows = lastRow - firstRow;
            if (onProgress !== null) {
                try {
                    onProgress(g + 1, blockRowGroups.length + 1, `rows ${firstRow} to ${lastRow - 1} of ${height}`);
                } catch (error) {
                    // an onProgress that stops the compression (the abort of a run in main.js): the write of this
                    // row group and the stages that run end first, so that a new run does not destroy their buffers
                    // while they use them
                    await pollUntil(Promise.allSettled([writing, ...groups]));
                    throw error;
                }
            }
            const waiting = performance.now();
            const parts = await writing;
            this._timings.movie += (performance.now() - waiting) / 1000;
            if (g === 0) {
                // with motionCorrector from its shifts, which the first read gives
                if (correction instanceof MotionCorrectionWithEstimation) {
                    estimated = correction.motionCorrection;
                }
                pixelWeighting = this._getPixelWeighting(motionCorrector === null ? null : estimated);
            }
            const nPartPixels = parts.length * nRows * partWidth;
            const pixelMean = this._buffer("pixel_mean", 4 * nPartPixels);
            const pixelNoiseStd = this._buffer("pixel_noise_std", 4 * nPartPixels);
            // the first pixel of each block in a frame of the rows of the parts, one after the other, and the weights
            // of the pixels of each block
            const offsets = Uint32Array.from(
                blockRows.flatMap((k) =>
                    colStarts.map((col, j) => {
                        const p = Math.floor(j / nBlockCols);
                        return (p * nRows + rowStarts[k] - firstRow) * partWidth + col - colStarts[p * nBlockCols];
                    })
                )
            );
            let blockWeights = null;
            let weights = null;
            if (pixelWeighting !== null) {
                blockWeights = new Float32Array(offsets.length * blockHeight * blockWidth);
                let first = 0;
                for (const k of blockRows) {
                    for (const col of colStarts) {
                        for (let row = rowStarts[k]; row < rowStarts[k] + blockHeight; row++) {
                            const pixel = row * width + col;
                            blockWeights.set(pixelWeighting.subarray(pixel, pixel + blockWidth), first);
                            first += blockWidth;
                        }
                    }
                }
                weights = createBuffer(blockWeights);
            }
            const data = {
                nBlocks: offsets.length,
                noise: false,
                blockOffsets: createBuffer(offsets),
                chunks: this._createSketchDispatches(getSketchChunks(offsets, partWidth, this._blockShape, false)),
                movie: parts,
                pixelMean,
                pixelNoiseStd,
                frameWidth: partWidth,
                nRows,
                int16Values: correction !== null,
                // the detrended int16 values have no offset
                offset: correction === null || this._detrender !== null ? 0 : correction.offset,
                weights,
            };
            // the detrending of the rows that the group does not share with the one before (whose stage detrended those),
            // the rows shared with the next group, the pixel statistics and the decompositions of the group's blocks in
            // one stage and all its results read in one round: a round trip to the GPU takes about 100 ms in Firefox.
            // The detrending in submissions of whole rows of its own (getSubmissionTraces): the driver resets the GPU
            // when a submission runs for seconds (the Radeon 780M after 10 s)
            let encoder = this._newEncoder();
            const sharedRows = getSharedRows(g);
            let coefficients = null;
            if (this._detrender !== null) {
                coefficients = this._buffer("trend_coefficients", 4 * nPartPixels * rank4);
                for (const [p, part] of parts.entries()) {
                    for (let row = sharedRows; row < nRows; ) {
                        // the rows of the measured time of the detrender, waiting in Safari while two submissions
                        // are in flight (MAX_SUBMISSIONS_IN_FLIGHT), not polled: there the waits end without polls
                        const chunkEnd = Math.min(row + this._nextDetrenderSubmissionRows(partWidth), nRows);
                        this._detrender.encode(encoder, part, chunkEnd * partWidth, {
                            tiledWidth: partWidth,
                            coefficients,
                            firstTrace: row * partWidth,
                            coefficientsOffset: p * nRows * partWidth,
                            int16Values: correction !== null,
                            offset: correction === null ? 0 : correction.offset,
                        });
                        const measure = this._detrender.getSubmissionMeasure((chunkEnd - row) * partWidth);
                        await this._submitAndWait(encoder, measure, { poll: false });
                        encoder = this._newEncoder();
                        row = chunkEnd;
                    }
                }
            }
            if (g + 1 < blockRowGroups.length && getSharedRows(g + 1) > 0) {
                const nextSharedRows = getSharedRows(g + 1);
                const first = (lastRow - nextSharedRows - firstRow) * partRowBytes;
                const nextParts = getMovieParts(g + 1);
                parts.forEach((part, p) =>
                    encoder.copyBufferToBuffer(part, first, nextParts[p], 0, nextSharedRows * partRowBytes)
                );
            }
            this._encodePixelStatistics(encoder, data);
            const decomposition = await this._submitBlockDecompositions(
                encoder,
                data,
                offsets,
                blockWeights,
                maxComponents,
                blocksSeed,
                blockRows[0] * colStarts.length
            );
            const rp = decomposition.rowsPerBlock;
            const reads = [
                ...decomposition.reads,
                [pixelMean, Float32Array, nPartPixels],
                [pixelNoiseStd, Float32Array, nPartPixels],
                [decomposition.temporal, Float32Array, data.nBlocks * rp * this._nFramesPadded],
            ];
            if (coefficients !== null) {
                reads.push([coefficients, Float32Array, nPartPixels * rank4]);
            }
            const nDecompositionReads = decomposition.reads.length;
            // not polled: the rows of the next group are read meanwhile, and their uploads submit
            groups.push(
                Promise.all([readBuffers(reads, { poll: false }), thresholds]).then(([contents, blockThresholds]) => {
                    const { spatial, roughnessSums } = decomposition.finish(contents.slice(0, nDecompositionReads));
                    const [mean, noiseStd, temporal, trend] = contents.slice(nDecompositionReads);
                    const components = spatial.map(({ values, k }, block) =>
                        this._getKeptComponents(
                            values,
                            k,
                            temporal.subarray(block * rp * this._nFramesPadded, (block + 1) * rp * this._nFramesPadded),
                            roughnessSums.subarray(4 * block * rp, 4 * (block + 1) * rp),
                            blockThresholds
                        )
                    );
                    return { firstRow, nRows, sharedRows, mean, noiseStd, trend, components };
                })
            );
            if (g + 1 < blockRowGroups.length) {
                // the GPU's queue orders the uploads after the stages anyway, but it would hold those of all groups at
                // once
                if (g > 0) {
                    const waitingForStage = performance.now();
                    await pollUntil(groups[g - 1]);
                    this._timings.gpu += (performance.now() - waitingForStage) / 1000;
                }
                writing = writeRows(g + 1);
            }
        }
        const waitingForStages = performance.now();
        const results = await pollUntil(Promise.all(groups));
        this._timings.gpu += (performance.now() - waitingForStages) / 1000;
        // the GPU has copied all uploads
        this._uploads.forEach(({ buffer }) => buffer.destroy());
        this._uploads = [];
        correction?.destroy();

        // the statistics and the trend of each row from the row group that detrended it, the first one with the row, each
        // part in its columns of the field of view
        const components = [];
        for (const { firstRow, nRows, sharedRows, mean, noiseStd, trend, components: groupComponents } of results) {
            partColumns.forEach(([firstColumn, nColumns], p) => {
                for (let row = sharedRows; row < nRows; row++) {
                    const partPixel = (p * nRows + row) * partWidth;
                    const pixel = (firstRow + row) * width + firstColumn;
                    meanImage.set(mean.subarray(partPixel, partPixel + nColumns), pixel);
                    noiseStdImage.set(noiseStd.subarray(partPixel, partPixel + nColumns), pixel);
                    if (trendCoefficients !== null) {
                        for (let col = 0; col < nColumns; col++) {
                            trendCoefficients.set(
                                trend.subarray((partPixel + col) * rank4, (partPixel + col) * rank4 + rank),
                                (pixel + col) * rank
                            );
                        }
                    }
                }
            });
            components.push(...groupComponents);
        }
        return { components, meanImage, noiseStdImage, trendCoefficients, motionCorrection: estimated };
    }

    /**
     * The weight of each pixel [height, width] row-major: the pixel weighting, with motionCorrection, the shifts that
     * the motionCorrector of compress estimated, times masknmf's shift mask of them (constructMocoTemplate), as
     * masknmf's pipelines weight the compression after their motion correction. null without both.
     */
    _getPixelWeighting(motionCorrection) {
        if (motionCorrection === null) {
            return this._pixelWeighting;
        }
        const mask = constructMocoTemplate(motionCorrection);
        if (this._pixelWeighting !== null) {
            mask.forEach((value, i) => {
                mask[i] = value * this._pixelWeighting[i];
            });
        }
        return mask;
    }

    /**
     * masknmf's rank selection of the components of a block (blockwise_decomposition_with_rank_selection): those whose
     * spatial and temporal roughness statistics are below the thresholds, up to the first max_consecutive_failures
     * ones that are not, as filter_by_failures keeps them, whose temporal and spatial std are above 1e-6. spatial: the
     * components [n_pixels, k] row-major, float32 values (see _encodeDecomposition). Returns the indices of the kept
     * components.
     */
    _selectComponents(spatial, k, sums, [spatialThreshold, temporalThreshold]) {
        const spatialRoughness = getSpatialRoughness(spatial, k, this._blockShape);
        const temporalRoughness = getTemporalRoughness(sums, k, this._nFrames);
        const decisions = filterByFailures(
            Array.from(
                { length: k },
                (_, c) => spatialRoughness[c] < spatialThreshold && temporalRoughness[c] < temporalThreshold
            ),
            this._maxConsecutiveFailures
        );
        const kept = [];
        for (let c = 0; c < k; c++) {
            const temporalStd = Math.sqrt(sums[4 * c + 3] / (this._nFrames - 1));
            let mean = 0;
            for (let p = 0; p < this._nPixels; p++) {
                mean += spatial[p * k + c];
            }
            mean /= this._nPixels;
            let variance = 0;
            for (let p = 0; p < this._nPixels; p++) {
                variance += (spatial[p * k + c] - mean) ** 2;
            }
            const spatialStd = Math.sqrt(variance / (this._nPixels - 1));
            if (decisions[c] && temporalStd > 1e-6 && spatialStd > 1e-6) {
                kept.push(c);
            }
        }
        return kept;
    }

    /**
     * The components of a block that masknmf keeps (see _selectComponents) from its spatial components values [n_pixels,
     * k] row-major, its temporal components temporal [rows_per_block, n_frames_padded] and their roughness sums
     * [rows_per_block, 4]: their number nKept, spatial [n_pixels, nKept] row-major and temporal [nKept, n_frames],
     * copies, so that the arrays they come from can be freed.
     */
    _getKeptComponents(values, k, temporal, sums, thresholds) {
        const kept = this._selectComponents(values, k, sums, thresholds);
        const nKept = kept.length;
        const spatial = new Float32Array(this._nPixels * nKept);
        for (let p = 0; p < this._nPixels; p++) {
            for (let i = 0; i < nKept; i++) {
                spatial[p * nKept + i] = values[p * k + kept[i]];
            }
        }
        const traces = new Float32Array(nKept * this._nFrames);
        kept.forEach((c, i) => {
            const first = c * this._nFramesPadded;
            traces.set(temporal.subarray(first, first + this._nFrames), i * this._nFrames);
        });
        return { nKept, spatial, temporal: traces };
    }

    /**
     * masknmf's threshold_heuristic up to its percentiles: the spatial and temporal roughness statistics of the rank 1
     * decompositions of N_SIMULATIONS blocks of standard normal noise of all frames, from the seeds of getSeeds, their
     * GPU stage submitted in the batches of _submitBlockDecompositions, the first one before the first await.
     */
    async _getRoughnessStatistics(seed) {
        const [, omegaSeed, noiseSeeds] = getSeeds(seed);
        const unused = this._buffer("unused", 16);
        const data = {
            nBlocks: N_SIMULATIONS,
            noise: true,
            blockOffsets: createBuffer(noiseSeeds),
            chunks: this._createSketchDispatches(
                getSketchChunks(noiseSeeds, this._blockShape[1], this._blockShape, true)
            ),
            movie: [unused],
            pixelMean: unused,
            pixelNoiseStd: unused,
            frameWidth: this._blockShape[1],
            nRows: this._blockShape[0],
        };
        // in batches of the measured time (_submitBlockDecompositions): 250 blocks took 1.1 s on an Apple M4. Each
        // simulated block has its own seeds, so the batches give the values of one call
        const stage = await this._submitBlockDecompositions(
            this._newEncoder(),
            data,
            noiseSeeds,
            null,
            1,
            omegaSeed,
            0,
            "simulation"
        );
        // not polled: the first rows of the movie are read meanwhile
        const decomposition = {
            ...stage.finish(await readBuffers(stage.reads, { poll: false })),
            rowsPerBlock: stage.rowsPerBlock,
        };
        const nColumns = decomposition.spatial.reduce((total, { k }) => total + k, 0);
        // the components of all blocks side by side, and the sums of their traces
        const spatial = new Float64Array(this._nPixels * nColumns);
        const sums = new Float64Array(4 * nColumns);
        let first = 0;
        decomposition.spatial.forEach(({ values, k }, block) => {
            for (let p = 0; p < this._nPixels; p++) {
                spatial.set(values.subarray(p * k, (p + 1) * k), p * nColumns + first);
            }
            const rp = decomposition.rowsPerBlock;
            sums.set(decomposition.roughnessSums.subarray(4 * block * rp, 4 * (block * rp + k)), 4 * first);
            first += k;
        });
        return [
            getSpatialRoughness(spatial, nColumns, this._blockShape),
            getTemporalRoughness(sums, nColumns, this._nFrames),
        ];
    }

    /**
     * _encodeDecomposition of the blocks of a row group of the movie, or with data.noise of the simulated blocks of the
     * roughness thresholds, data with the block offsets (or seeds) offsets and the weights blockWeights of the pixels
     * of each block (or null), into encoder, which this submits; key names their shaders and buffers. In batches of
     * DECOMPOSITION_BLOCKS blocks that use the same buffers, each batch copying its results into buffers of all blocks
     * and submitted on its own: its kernels take uniforms and a row of ones that queue writes set, which take effect
     * before the submission. The same values as one call, since the decomposition of a block does not use the other
     * blocks, and the random matrix of block i comes from seed and firstBlock + i. A batch has the blocks of the
     * measured time of the decompositions (getSubmissionUnits), at most DECOMPOSITION_BLOCKS, and in Safari each waits
     * while two submissions are in flight (MAX_SUBMISSIONS_IN_FLIGHT), not polled: there the waits end without polls.
     * Resolves to what _encodeDecomposition returns.
     */
    async _submitBlockDecompositions(encoder, data, offsets, blockWeights, rank, seed, firstBlock, key = "movie") {
        const n = data.nBlocks;
        const kind = `decomposition ${this._nPixels} ${this._nFramesPadded} ${rank}`;
        if (n <= getSubmissionUnits(kind, DECOMPOSITION_BLOCKS)) {
            const decomposition = this._encodeDecomposition(encoder, key, data, rank, seed, firstBlock);
            this._submit(encoder, [kind, n]);
            return decomposition;
        }
        const [nPixels, nFramesPadded] = [this._nPixels, this._nFramesPadded];
        const rp = 4 * Math.ceil(rank / 4);
        const temporal = this._buffer(`${key} temporal all`, 4 * n * rp * nFramesPadded);
        const spatial = this._buffer(`${key} spatial all`, 4 * n * nPixels * rp);
        const nComponents = this._buffer(`${key} n_components all`, 4 * n);
        const roughness = this._buffer(`${key} roughness all`, 16 * n * rp);
        let batch = null;
        for (let first = 0; first < n; ) {
            if (first > 0) {
                encoder = this._newEncoder();
            }
            const last = Math.min(first + getSubmissionUnits(kind, DECOMPOSITION_BLOCKS), n);
            const batchOffsets = offsets.subarray(first, last);
            const batchData = {
                ...data,
                nBlocks: last - first,
                blockOffsets: createBuffer(batchOffsets),
                chunks: this._createSketchDispatches(
                    getSketchChunks(batchOffsets, data.frameWidth, this._blockShape, data.noise)
                ),
                weights:
                    blockWeights === null
                        ? null
                        : createBuffer(blockWeights.subarray(first * nPixels, last * nPixels)),
            };
            batch = this._encodeDecomposition(encoder, key, batchData, rank, seed, firstBlock + first);
            const [[batchSpatial], [batchComponents], [batchRoughness]] = batch.reads;
            const copy = (source, destination, blockBytes) =>
                encoder.copyBufferToBuffer(source, 0, destination, first * blockBytes, (last - first) * blockBytes);
            copy(batch.temporal, temporal, 4 * rp * nFramesPadded);
            copy(batchSpatial, spatial, 4 * nPixels * rp);
            copy(batchComponents, nComponents, 4);
            copy(batchRoughness, roughness, 16 * rp);
            await this._submitAndWait(encoder, [kind, last - first], { poll: false });
            first = last;
        }
        const reads = [
            [spatial, Float32Array, n * nPixels * rp],
            [nComponents, Uint32Array, n],
            [roughness, Float32Array, 4 * n * rp],
        ];
        return { temporal, rowsPerBlock: rp, reads, finish: batch.finish };
    }

    /**
     * masknmf's blockwise_decomposition (singlepass, without averaging, frame weighting and denoisers) of the blocks
     * of data, with the random matrices of its truncated_random_svd drawn from seed, those of the blocks firstBlock:
     * of a larger batch, on the GPU in float32 in one stage: the sketch and its QR (block_qr.wgsl) with masknmf's
     * N_POWER_ITERATIONS power iterations, B = Q^T Y and its Gram matrices, through which the SVD of B and the PCA of
     * its temporal projection with masknmf's float32 cutoff give the temporal basis tb (block_pca.wgsl), and the
     * spatial basis S = Y tb^T, whose SVD gives the spatial components and the temporal components (block_svd.wgsl).
     * With data.weights [nBlocks, n_pixels], the diagonal matrix W of the weights of each block: masknmf takes the
     * truncated SVD of W Y, from the QR of the sketch W Z, which block_qr.wgsl writes as W Q, whose products with Y are
     * those of W Y; and the basis of W S with the final projection of Y (block_svd.wgsl).
     *
     * Records the commands into encoder, so that the caller reads the results with others of its own in one round, a
     * round trip to the GPU taking about 100 ms in Firefox. Returns the buffer temporal, the temporal components as
     * rows k of each block [n_blocks rowsPerBlock, n_frames_padded], rowsPerBlock, the buffers to read, as [buffer,
     * arrayType, length], and finish, which takes their contents and returns the spatial components of each block
     * ({ values [n_pixels, k] row-major float64, k }, one component of zeros for a block that masknmf leaves empty) and
     * the sums of row_roughness.wgsl of the temporal components [n_blocks, rowsPerBlock, 4].
     */
    _encodeDecomposition(encoder, key, data, rank, seed, firstBlock = 0) {
        const device = getDevice();
        const n = data.nBlocks;
        const nPixels = this._nPixels;
        const nFrames = this._nFrames;
        const nFramesPadded = this._nFramesPadded;
        const nSketch = rank + N_OVERSAMPLES;
        const k4 = Math.ceil(nSketch / 4);
        const r4 = Math.ceil(rank / 4);
        const kp = 4 * k4;
        const rp = 4 * r4;
        if (nPixels > 1024 || rank > 24) {
            throw new Error(
                `block_qr.wgsl and block_svd.wgsl take blocks of at most 1024 pixels and ranks of at most 24, not ` +
                    `${nPixels} pixels and rank ${rank}`
            );
        }

        // the sketch Z = Y Omega with Omega [n_frames, n_sketch] of each block (masknmf's randn), stored transposed, and
        // the Q of its QR
        const omega = this._buffer(`omega ${key}`, 4 * n * kp * nFramesPadded);
        this._encodeNormal(encoder, key, omega, n * kp, seed, firstBlock * kp);
        const z = this._buffer(`z ${key}`, 4 * n * nPixels * kp);
        this._encodeBlockProducts(encoder, "block_sketch", key, data, omega, k4, z);
        const wQ = this._buffer(`w_q ${key}`, 4 * n * nPixels * kp);
        // the weights of the pixels, none for the simulated blocks
        const weights = data.weights ?? null;
        this._encodeBlockQr(encoder, key, z, wQ, n, nSketch, k4, weights);

        // masknmf's power iterations: Omega replaced by the Q of the QR of B^T = Y^T Q (the TSQR of block_qr.wgsl), then
        // Q by the Q of the QR of Y times it; b holds B, the row after its blocks is ones, for the PCA's offsets in
        // rows_combination
        const b = this._buffer(`b ${key}`, 4 * (n * kp + 1) * nFramesPadded);
        const ones = new Float32Array(nFramesPadded);
        ones.fill(1, 0, nFrames);
        device.queue.writeBuffer(b, 4 * n * kp * nFramesPadded, ones);
        encoder.clearBuffer(b, 0, 4 * n * kp * nFramesPadded);
        for (let i = 0; i < N_POWER_ITERATIONS; i++) {
            this._encodeBlockProducts(encoder, "block_projection", key, data, wQ, k4, b);
            this._encodeTsqr(encoder, key, b, n, nSketch, k4);
            this._encodeBlockProducts(encoder, "block_sketch", key, data, b, k4, z);
            this._encodeBlockQr(encoder, key, z, wQ, n, nSketch, k4, weights);
        }

        // B = Q^T Y, its Gram matrices and the sums of its rows
        const gramB = this._buffer(`gram_b ${key}`, 4 * n * kp * kp);
        const sumsB = this._buffer(`sums_b ${key}`, 4 * n * kp);
        this._encodeBlockProducts(encoder, "block_projection", key, data, wQ, k4, b);
        this._encodeBlockGram(encoder, `b ${key}`, b, n, kp, gramB);
        this._encodeRowSums(encoder, `b ${key}`, b, nFramesPadded, 0, nFrames, sumsB, n * kp);

        // the coefficients of tb and its rows of each block (masknmf's SVD of B and PCA of its temporal projection),
        // then tb and S = Y tb^T
        const valuesTb = this._buffer(`values_tb ${key}`, 4 * n * rp * (kp + 1));
        const rowsTb = this._buffer(`rows_tb ${key}`, 4 * n);
        this._encodeBlockPca(encoder, key, gramB, sumsB, valuesTb, rowsTb, n, rank);
        const tb = this._buffer(`tb ${key}`, 4 * n * rp * nFramesPadded);
        const s = this._buffer(`s ${key}`, 4 * n * nPixels * rp);
        let [rowPtr, cols] = this._getBlockCsr(n, rp, kp, n * kp);
        this._encodeRowsCombination(encoder, `tb ${key}`, rowPtr, cols, valuesTb, b, tb, n * rp);
        this._encodeBlockProducts(encoder, "block_sketch", `tb ${key}`, data, tb, r4, s);

        // the spatial components, the coefficients of the temporal components and their number of each block (masknmf's
        // orthonormal basis of S and final projection onto tb), then the temporal components and the sums of their
        // roughness
        const spatialBuffer = this._buffer(`spatial ${key}`, 4 * n * nPixels * rp);
        const valuesTemporal = this._buffer(`values_temporal ${key}`, 4 * n * rp * rp);
        const nComponentsBuffer = this._buffer(`n_components ${key}`, 4 * n);
        this._encodeBlockSvd(encoder, key, s, rowsTb, spatialBuffer, valuesTemporal, nComponentsBuffer, n, rp, weights);
        const temporal = this._buffer(`temporal ${key}`, 4 * n * rp * nFramesPadded);
        const sums = this._buffer(`roughness ${key}`, 16 * n * rp);
        [rowPtr, cols] = this._getBlockCsr(n, rp, rp);
        this._encodeRowsCombination(encoder, `temporal ${key}`, rowPtr, cols, valuesTemporal, tb, temporal, n * rp);
        this._encodeRowRoughness(encoder, `temporal ${key}`, temporal, n * rp, sums);
        const finish = ([spatialValues, nComponents, roughnessSums]) => {
            // one component of zeros for a block that masknmf leaves empty
            const spatial = Array.from(nComponents, (k, block) => {
                if (k === 0) {
                    return { values: new Float64Array(nPixels), k: 1 };
                }
                const values = new Float64Array(nPixels * k);
                for (let p = 0; p < nPixels; p++) {
                    for (let c = 0; c < k; c++) {
                        values[p * k + c] = spatialValues[(block * nPixels + p) * rp + c];
                    }
                }
                return { values, k };
            });
            return { spatial, roughnessSums: Float64Array.from(roughnessSums) };
        };
        const reads = [
            [spatialBuffer, Float32Array, n * nPixels * rp],
            [nComponentsBuffer, Uint32Array, n],
            [sums, Float32Array, 4 * n * rp],
        ];
        return { temporal, rowsPerBlock: rp, reads, finish };
    }

    /** the chunks of getSketchChunks in a buffer for each dispatch of block_sketch, [buffer, number of chunks] each */
    _createSketchDispatches(chunks) {
        return getSketchDispatches(chunks, this._nFramesPadded).map((dispatch) => [
            createBuffer(dispatch),
            dispatch.length / 2,
        ]);
    }

    /** one shader of block_products.wgsl per entry point and key */
    _blockShader(entryPoint, key) {
        const id = `block_products ${entryPoint}|${key}`;
        if (!this._shaders.has(id)) {
            this._shaders.set(id, loadShader("block_products.wgsl", { entryPoint, random: true }));
        }
        return this._shaders.get(id);
    }

    /**
     * out of block_sketch or block_projection of block_products.wgsl for the blocks of data and w, of noise_projection
     * for the projection of noise. block_sketch runs in the dispatches of data.chunks, each one followed by
     * sketch_split_sums, which adds its split sums into out
     */
    _encodeBlockProducts(encoder, entryPoint, key, data, w, nColumns4, out) {
        if (entryPoint === "block_projection" && data.noise) {
            entryPoint = "noise_projection";
        }
        const shader = this._blockShader(entryPoint, key);
        // the parts of the movie in bindings 0 and 8:, the first part again in those beyond them
        const parts = Array.from({ length: MAX_MOVIE_PARTS }, (_, p) => data.movie[p] ?? data.movie[0]);
        const movie = { 0: parts[0], 1: data.pixelMean, 2: data.pixelNoiseStd };
        parts.slice(1).forEach((part, i) => (movie[8 + i] = part));
        const constants = {
            noise: data.noise,
            int16_values: data.int16Values ?? false,
            offset: data.offset ?? 0,
            block_height: this._blockShape[0],
            block_width: this._blockShape[1],
            frame_width: data.frameWidth,
            n_frames: this._nFrames,
            n_frames_padded: this._nFramesPadded,
            n_columns4: nColumns4,
            n_parts: data.movie.length,
            part_words: (data.nRows * getTiledWidth(data.frameWidth) * this._nFrames) / (data.int16Values ? 2 : 1),
        };
        if (entryPoint === "block_sketch") {
            const sums = this._blockShader("sketch_split_sums", key);
            const chunkBytes = getChunkSplitBytes(this._nFramesPadded);
            const splitSums = this._buffer("split_sums", Math.max(...data.chunks.map(([, n]) => n)) * chunkBytes);
            constants.prefetch_words = getKernelConfig().blockSketchPrefetch;
            for (const [chunks, nChunks] of data.chunks) {
                const resources = { ...movie, 3: data.blockOffsets, 4: w, 7: chunks, 15: splitSums };
                setConstantsAndResources(shader, constants, resources);
                shader.encode(encoder, nChunks, Math.ceil(this._nFramesPadded / 1024));
                setConstantsAndResources(sums, constants, { 5: out, 7: chunks, 15: splitSums });
                sums.encode(encoder, nChunks, 2 * nColumns4);
            }
            return;
        }
        let resources;
        let grid;
        if (entryPoint === "block_projection") {
            resources = { ...movie, 6: out };
            grid = [data.nBlocks, Math.ceil(this._nFrames / 512)];
            constants.prefetch_rows = getKernelConfig().blockProjectionPrefetch;
        } else {
            resources = { 6: out };
            grid = [Math.ceil(this._nFrames / 512), data.nBlocks];
        }
        setConstantsAndResources(shader, constants, { ...resources, 3: data.blockOffsets, 4: w });
        shader.encode(encoder, ...grid);
    }

    /**
     * out [nRows, n_frames_padded] standard normal from seed, the rows firstRow: of a larger matrix, 0 beyond the
     * frames, see normal.wgsl
     */
    _encodeNormal(encoder, key, out, nRows, seed, firstRow) {
        const nFramesPadded = this._nFramesPadded;
        const shader = this._shader("normal", key, { random: true });
        setConstantsAndResources(
            shader,
            { n_rows: nRows, n_cols: nFramesPadded, n_used: nRows, n_cols_used: this._nFrames, first_row: firstRow },
            { 0: out }
        );
        shader.setUniform(1, new Uint32Array([seed]));
        shader.encode(encoder, ...dispatchGrid(Math.ceil((nRows * nFramesPadded) / 256)));
    }

    /**
     * out [nBlocks, nRows, nRows] = X_i X_i^T for the blocks X_i of nRows rows of x [nBlocks nRows, n_frames_padded],
     * see cell_gram.wgsl
     */
    _encodeBlockGram(encoder, key, x, nBlocks, nRows, out) {
        const nFramesPadded = this._nFramesPadded;
        const id = `${nBlocks} ${nRows}`;
        if (!this._gramStructures.has(id)) {
            this._gramStructures.set(id, [
                createBuffer(Uint32Array.from({ length: nBlocks + 1 }, (_, i) => i * nRows)),
                createBuffer(Uint32Array.from({ length: nBlocks * nRows }, (_, i) => i)),
                createBuffer(Uint32Array.from({ length: nBlocks }, (_, i) => i * nRows * nRows)),
            ]);
        }
        const [rowPtr, rows, gramPtr] = this._gramStructures.get(id);
        const shader = this._shader("cell_gram", key);
        setConstantsAndResources(
            shader,
            {
                max_cell_cols: nRows,
                n_k: nFramesPadded,
                k_stride4: nFramesPadded / 4,
                symmetric: true,
                accumulate: false,
                alpha: 1.0,
            },
            { 0: rowPtr, 1: rows, 2: gramPtr, 3: x, 4: x, 5: out }
        );
        const nb = nRows / 4;
        shader.encode(encoder, nBlocks, Math.ceil(Math.floor((nb * (nb + 1)) / 2) / 256));
    }

    /**
     * out [nOutRows, n_frames_padded] = the sparse matrix (rowPtr, cols, values) times the rows, see
     * rows_combination.wgsl
     */
    _encodeRowsCombination(encoder, key, rowPtr, cols, values, rows, out, nOutRows) {
        const n4 = this._nFramesPadded / 4;
        const shader = this._shader("rows_combination", key);
        setConstantsAndResources(
            shader,
            { n4 },
            { 0: rowPtr, 1: cols, 2: values, 3: rows, 4: this._buffer("zeros", 16 * nOutRows * n4), 5: out }
        );
        shader.encode(encoder, Math.ceil(n4 / 256), nOutRows);
    }

    /**
     * (rowPtr, cols) of rows_combination.wgsl for blocks of rows: rowsOut rows per block of out, each with the rowsIn
     * rows of its block of the input, then the row of ones onesRow if given. The values are the coefficients that
     * block_pca.wgsl and block_svd.wgsl write.
     */
    _getBlockCsr(nBlocks, rowsOut, rowsIn, onesRow = null) {
        const id = `${nBlocks} ${rowsOut} ${rowsIn} ${onesRow}`;
        if (!this._blockCsrs.has(id)) {
            const rowLength = rowsIn + (onesRow === null ? 0 : 1);
            const cols = new Uint32Array(nBlocks * rowsOut * rowLength);
            for (let block = 0; block < nBlocks; block++) {
                for (let j = 0; j < rowsOut; j++) {
                    const first = (block * rowsOut + j) * rowLength;
                    for (let l = 0; l < rowsIn; l++) {
                        cols[first + l] = block * rowsIn + l;
                    }
                    if (onesRow !== null) {
                        cols[first + rowsIn] = onesRow;
                    }
                }
            }
            const rowPtr = Uint32Array.from({ length: nBlocks * rowsOut + 1 }, (_, i) => i * rowLength);
            this._blockCsrs.set(id, [createBuffer(rowPtr), createBuffer(cols)]);
        }
        return this._blockCsrs.get(id);
    }

    /**
     * q = Q of the reduced QR of the first nColumns columns of each block of z [nBlocks, n_pixels, 4 nColumns4], with
     * weights [nBlocks, n_pixels] the Q of the weighted rows times the weights, see block_qr.wgsl
     */
    _encodeBlockQr(encoder, key, z, q, nBlocks, nColumns, nColumns4, weights = null) {
        const shader = this._shader("block_qr", key);
        setConstantsAndResources(
            shader,
            { n_pixels: this._nPixels, n_columns: nColumns, n_columns4: nColumns4, weighted: weights !== null },
            { 0: z, 1: q, 4: weights ?? this._buffer("unused", 16) }
        );
        shader.encode(encoder, ...dispatchGrid(nBlocks));
    }

    /**
     * The first nColumns rows of each block of b [nBlocks 4 nColumns4, n_frames_padded], B^T [n_frames, nColumns]
     * transposed, replaced by the Q of the reduced QR of B^T, by a tree of QR decompositions (getTsqrLevels), see
     * block_qr.wgsl
     */
    _encodeTsqr(encoder, key, b, nBlocks, nColumns, nColumns4) {
        const levels = getTsqrLevels(this._nFrames, nColumns);
        // the vec4s of an entry of a level of r, then the first vec4 of each level
        const entry = nColumns * nColumns4;
        const offsets = [0];
        for (const count of levels) {
            offsets.push(offsets.at(-1) + nBlocks * entry * count);
        }
        const r = this._buffer(`r ${key}`, 16 * offsets.at(-1));
        const columns = { n_columns: nColumns, n_columns4: nColumns4, n_blocks: nBlocks };
        const leaves = { n_frames: this._nFrames, n_frames_padded: this._nFramesPadded, n_leaves: levels[0] };
        const fanIn = Math.floor(QR_MAX_ROWS / nColumns);

        let shader = this._shader("block_qr", key, { entryPoint: "tsqr_leaves" });
        setConstantsAndResources(shader, { ...columns, ...leaves }, { 2: b, 3: r });
        shader.encode(encoder, ...dispatchGrid(nBlocks * levels[0]));
        for (let i = 1; i < levels.length; i++) {
            shader = this._shader("block_qr", `${key} ${i}`, { entryPoint: "tsqr_nodes" });
            const nodes = {
                n_children: levels[i - 1],
                n_parents: levels[i],
                children_offset: offsets[i - 1],
                parents_offset: offsets[i],
                fan_in: fanIn,
            };
            setConstantsAndResources(shader, { ...columns, ...nodes }, { 3: r });
            shader.encode(encoder, ...dispatchGrid(nBlocks * levels[i]));
        }
        // the blocks of the Q of the parents from the level below the root down, then the leaves
        for (let i = levels.length - 3; i >= 0; i--) {
            shader = this._shader("block_qr", `${key} ${i}`, { entryPoint: "tsqr_apply_nodes" });
            const nodes = {
                n_children: levels[i],
                n_parents: levels[i + 1],
                children_offset: offsets[i],
                parents_offset: offsets[i + 1],
                fan_in: fanIn,
            };
            setConstantsAndResources(shader, { ...columns, ...nodes }, { 3: r });
            shader.encode(encoder, ...dispatchGrid(Math.ceil((nBlocks * levels[i] * nColumns) / 256)));
        }
        if (levels.length > 1) {
            shader = this._shader("block_qr", key, { entryPoint: "tsqr_apply_leaves" });
            setConstantsAndResources(shader, { ...columns, ...leaves }, { 2: b, 3: r });
            shader.encode(encoder, ...dispatchGrid(nBlocks * levels[0]));
        }
    }

    /**
     * values, the coefficients of tb for _getBlockCsr's (rowPtr, cols), and rowsTb, its rows of each block, from the
     * Gram matrices of each block's rows of B gram [nBlocks, kp, kp] and their sums, see block_pca.wgsl
     */
    _encodeBlockPca(encoder, key, gram, sums, values, rowsTb, nBlocks, rank) {
        const nSketch = rank + N_OVERSAMPLES;
        const shader = this._shader("block_pca", key);
        setConstantsAndResources(
            shader,
            {
                n_sketch: nSketch,
                n_rows_in: 4 * Math.ceil(nSketch / 4),
                rank,
                n_rows_out: 4 * Math.ceil(rank / 4),
                n_frames: this._nFrames,
            },
            { 0: gram, 1: sums, 2: values, 3: rowsTb }
        );
        shader.encode(encoder, ...dispatchGrid(nBlocks));
    }

    /**
     * spatial [nBlocks, n_pixels, nRows], the spatial components of each block, values, the coefficients of its
     * temporal components for _getBlockCsr's (rowPtr, cols), and nComponents, their number, from S [nBlocks, n_pixels,
     * nRows] and the rows of tb of each block, with weights [nBlocks, n_pixels] from the basis of the weighted S, see
     * block_svd.wgsl
     */
    _encodeBlockSvd(encoder, key, s, rowsTb, spatial, values, nComponents, nBlocks, nRows, weights = null) {
        const shader = this._shader("block_svd", key);
        const constants = { n_pixels: this._nPixels, n_rows: nRows };
        // the pairs of columns summed at once, as many as the workgroup memory of the device holds
        const pairBatches = Array.from({ length: 12 }, (_, i) => 12 - i);
        constants.pair_batch = getFittingConstant("block_svd.wgsl", constants, "pair_batch", pairBatches);
        constants.weighted = weights !== null;
        const resources = { 0: s, 1: rowsTb, 2: spatial, 3: values, 4: nComponents };
        setConstantsAndResources(shader, constants, { ...resources, 5: weights ?? this._buffer("unused", 16) });
        shader.encode(encoder, ...dispatchGrid(nBlocks));
    }

    /** out [nRows, 4] the sums of the temporal roughness and std of the rows of x, see row_roughness.wgsl */
    _encodeRowRoughness(encoder, key, x, nRows, out) {
        const shader = this._shader("row_roughness", key, { reductions: true });
        setConstantsAndResources(
            shader,
            { n_rows: nRows, n_frames: this._nFrames, n_frames_padded: this._nFramesPadded },
            { 0: x, 1: out }
        );
        shader.encode(encoder, ...dispatchGrid(nRows));
    }

    /** the mean and the noise std of the pixels of a frame of data's movie, part by part, see pixel_statistics.wgsl */
    _encodePixelStatistics(encoder, data) {
        const nPartPixels = data.nRows * data.frameWidth;
        data.movie.forEach((part, p) => {
            // one shader per part, whose first pixel differs
            const shader = this._shader("pixel_statistics", p);
            setConstantsAndResources(
                shader,
                {
                    width: data.frameWidth,
                    n_rows: data.nRows,
                    n_frames: this._nFrames,
                    compute_normalizer: this._computeNormalizer,
                    int16_values: data.int16Values ?? false,
                    offset: data.offset ?? 0,
                    first_pixel: p * nPartPixels,
                },
                { 0: part, 1: data.pixelMean, 2: data.pixelNoiseStd }
            );
            shader.encode(encoder, ...dispatchGrid(Math.ceil(nPartPixels / 256)));
        });
    }

    /**
     * The rows firstRow:lastRow of movie into parts in tiles (see TILE_WIDTH) from their row bufferRow on, part p the
     * columns partFirstColumns[p]:partFirstColumns[p] + partWidth, without waiting for the GPU: read with movie.getRows
     * in chunks of whole frames of at most chunkBytes, readAhead chunks at once (one read per frame), each read started
     * when the read readAhead chunks before it has arrived. Each chunk is uploaded through a buffer of _uploads and
     * copied into a staging buffer, which is tiled (tile_frames.wgsl) into the parts every uploadChunks chunks, one
     * submit each. A buffer of _uploads is mapped again once the GPU has copied it, and one is added while none is
     * mapped, up to _maxUploads: in Firefox, a buffer mapped at creation per chunk costs the main thread about 1 ms per
     * 2 MB, which slows down the reads of the worker, and writeBuffer is slower. While _maxUploads buffers wait for the
     * GPU, the chunks that arrive wait in memory, and the reads go on.
     */
    async _writeTiledMovie(
        movie,
        firstRow,
        lastRow,
        parts,
        {
            bufferRow = 0,
            partFirstColumns = [0],
            partWidth = movie.width,
            chunkBytes = CHUNK_BYTES,
            readAhead = 2,
            uploadChunks = 4,
        } = {}
    ) {
        const device = getDevice();
        const { nFrames, width } = movie;
        const nRows = lastRow - firstRow;
        const frameBytes = 4 * nRows * width;
        const chunkFrames = Math.max(1, Math.floor(chunkBytes / frameBytes));
        const staging = this._buffer("frames", uploadChunks * chunkFrames * frameBytes);
        const starts = Array.from({ length: Math.ceil(nFrames / chunkFrames) }, (_, i) => i * chunkFrames);
        const reads = [];
        const startRead = () => {
            const i = reads.length;
            if (i < starts.length) {
                const stop = Math.min(starts[i] + chunkFrames, nFrames);
                reads.push(
                    movie.getRows(starts[i], stop, firstRow, lastRow).then((frames) => {
                        startRead();
                        return frames;
                    })
                );
            }
        };
        for (let i = 0; i < readAhead; i++) {
            startRead();
        }
        // the chunks in the staging buffer, their frames and the first one, the commands that copy them there and their
        // uploads
        let nStaged = 0;
        let stagedFrames = 0;
        let firstFrame = 0;
        let encoder = this._newEncoder();
        let uploads = [];

        // tiles the staged chunks into the parts and submits, their uploads mapped again once the GPU has copied them,
        // or never if _decomposeMovie destroys them first
        const flush = () => {
            parts.forEach((part, p) => {
                // one shader per part, whose first column differs
                const shader = this._shader("tile_frames", p);
                setConstantsAndResources(
                    shader,
                    {
                        width: partWidth,
                        source_width: width,
                        first_column: partFirstColumns[p],
                        n_rows: nRows,
                        n_frames: nFrames,
                        first_row: bufferRow,
                    },
                    { 0: staging, 1: part }
                );
                shader.setUniform(2, new Uint32Array([stagedFrames, firstFrame, 0, 0]));
                shader.encode(encoder, ...dispatchGrid(Math.ceil((stagedFrames * nRows * partWidth) / 256)));
            });
            this._submit(encoder);
            for (const entry of uploads) {
                entry.mapping = entry.buffer.mapAsync(GPUMapMode.WRITE).then(
                    () => {
                        entry.mapped = true;
                        entry.mapping = null;
                    },
                    () => {
                        entry.mapping = null;
                    }
                );
            }
            uploads = [];
            encoder = this._newEncoder();
            firstFrame += stagedFrames;
            nStaged = 0;
            stagedFrames = 0;
        };

        // until a buffer of _uploads is mapped again: Firefox resolves a mapAsync when it polls the device, which an
        // empty submit makes it do
        const waitForUpload = async () => {
            const mappings = this._uploads.map((entry) => entry.mapping).filter((mapping) => mapping !== null);
            if (mappings.length === 0) {
                throw new Error("no upload buffer is waiting to be mapped again");
            }
            let mapped = false;
            Promise.race(mappings).then(() => {
                mapped = true;
            });
            while (!mapped) {
                device.queue.submit([]);
                await new Promise((resolve) => setTimeout(resolve, UPLOAD_POLL_MS));
            }
        };

        // a mapped buffer of _uploads for nBytes: one that is mapped, a new one while there are fewer than _maxUploads,
        // or else the first one that the GPU frees, the staged chunks submitted first so that theirs can be freed. A
        // mapped buffer that is too small makes room for a larger one
        const getUpload = async (nBytes) => {
            for (;;) {
                const free = this._uploads.filter((entry) => entry.mapped);
                const upload = free.find((entry) => entry.buffer.size >= nBytes);
                if (upload !== undefined) {
                    return upload;
                }
                if (free.length > 0 && this._uploads.length >= this._maxUploads) {
                    free[0].buffer.destroy();
                    this._uploads.splice(this._uploads.indexOf(free[0]), 1);
                }
                if (this._uploads.length < this._maxUploads) {
                    const created = {
                        buffer: createUploadBuffer(Math.max(chunkBytes, frameBytes)),
                        mapped: true,
                        mapping: null,
                    };
                    this._uploads.push(created);
                    return created;
                }
                if (nStaged > 0) {
                    flush();
                }
                await waitForUpload();
            }
        };

        for (let i = 0; i < starts.length; i++) {
            const waiting = performance.now();
            const frames = await reads[i];
            reads[i] = null;
            this._timings.reads += (performance.now() - waiting) / 1000;
            const uploading = performance.now();
            const nBytes = frames.length * frameBytes;
            const upload = await getUpload(nBytes);
            upload.mapped = false;
            const mapped = new Float32Array(upload.buffer.getMappedRange(0, nBytes));
            frames.forEach((frame, f) => mapped.set(frame, f * nRows * width));
            upload.buffer.unmap();
            encoder.copyBufferToBuffer(upload.buffer, 0, staging, nStaged * chunkFrames * frameBytes, nBytes);
            uploads.push(upload);
            nStaged += 1;
            stagedFrames += frames.length;
            if (nStaged === uploadChunks || i === starts.length - 1) {
                flush();
            }
            this._timings.uploads += (performance.now() - uploading) / 1000;
        }
    }
}
