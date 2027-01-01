// The sums of the first read of the out-of-core compression of a long movie (docs/out_of_core/out_of_core_svd.pdf),
// see FirstRead, as python/w_fastophys/out_of_core/_first_read.py.

import {
    GPUComputation,
    createBuffer,
    createEmptyBuffer,
    createReadbackBuffer,
    dispatchGrid,
    getDevice,
    pollUntil,
    readBuffer,
    readBuffers,
    roundUp,
    setConstantsAndResources,
    writeBuffer,
} from "../core/gpu.js";
import { getBlockStarts } from "../compress/compressor.js";
import { FrameBands } from "./bands.js";
import { TrendSums } from "./trend.js";

// the pixels of a tile of the Gram matrices of block_gram.wgsl and of the sketches of block_sketch.wgsl
export const TILE = 64;
// the most bytes of the products of the pieces of trend_products.wgsl at once
const MAX_PRODUCT_BYTES = 2 ** 26;
// the most floating-point operations of block_gram.wgsl in one submission: a submission that runs for seconds makes the
// driver reset the GPU (the Radeon 780M after 10 s)
const MAX_SUBMISSION_FLOP = 2 ** 39;
// the most bytes of the buffer of a part of the Gram matrices, below the binding size of the GPUs
const MAX_PART_BYTES = 2 ** 30;
// the bytes of the one buffer through which the parts of the Gram matrices go in turn, chunk by chunk, when they do not
// all fit in the GPU memory beside a chunk (see getStreamingLayout)
export const CYCLED_GRAM_BYTES = 2 ** 28;
// the additions of block_gram.wgsl to the Gram matrices on the GPU between their additions to the float64 sums on the
// CPU
const FLUSH_ADDITIONS = 16;

// the WGSL files of FirstRead, for preloadShaders
export const FIRST_READ_SHADERS = [
    "out_of_core/block_gram.wgsl",
    "out_of_core/block_omega.wgsl",
    "out_of_core/block_sketch.wgsl",
    "out_of_core/omega_basis.wgsl",
    "out_of_core/pixel_sums.wgsl",
    "out_of_core/subtract_offset.wgsl",
    "out_of_core/trend_products.wgsl",
    "out_of_core/untile_frames.wgsl",
    "random.wgsl",
];

/** the index of the highest set bit of n >= 1, Python's n.bit_length() - 1 */
function getHighestBit(n) {
    return 31 - Math.clz32(n);
}

/**
 * The sums of the first read of the out-of-core compression of a movie [nFrames, height, width], chunk by chunk in the
 * order of the frames (addFrames, addTiles for the frames of the motion correction, or addRingFrames for frames less
 * offset that a kernel wrote into the ring buffer), of the frames less offset:
 *
 * - the Gram matrix of each block (block_gram.wgsl), in parts of consecutive blocks of at most MAX_PART_BYTES each
 *   (gramParts). The GPU sums them in float32, and after every FLUSH_ADDITIONS additions they are added to float64 sums
 *   on the CPU and cleared. With gramBufferBytes, the parts have at most gramBufferBytes each and go through one buffer
 *   in turn: for each chunk, each part gets the products of the chunk, and is then added to the float64 sums;
 * - the start sketch of the randomized SVD of each block, with the random matrix of the compressor in VRAM of
 *   omegaSeed, and the sums of its random values (block_omega.wgsl, block_sketch.wgsl), with Kahan's compensation;
 * - the sum of each pixel, of its squares and of the squares of its differences from the frame before
 *   (pixel_sums.wgsl), with Kahan's compensation.
 *
 * With a detrender, the sums of masknmf's trend by function of its basis (TrendSums, trend_products.wgsl and
 * omega_basis.wgsl), in pieces of frames once the frames of their envelope are added. The Gram matrices are then those
 * of the detrended values, see TrendSums. The frames less offset are in a ring buffer of ringFrames slots, frame t in
 * slot t % ringFrames: a chunk, and with a detrender also the frames before and after it that the pieces need. Its
 * slots are in bands of rows of at most maxBandBytes each (FrameBands), by default the size of a storage binding, so
 * that only the GPU memory limits it. After the last frame, the ring buffer is freed. The blocks are those of masknmf
 * by default: blockShape, starting at getBlockStarts, overlapping by half, in rows. offset [height * width] is
 * subtracted from the frames as they enter the ring buffer, the template of the motion correction. addFrames uploads
 * the frames through uploads, an UploadPool, if given (FrameBands.write). As FirstRead of the Python version.
 */
export class FirstRead extends GPUComputation {
    constructor(
        nFrames,
        fovShape,
        blockShape,
        offset,
        omegaSeed,
        chunkFrames,
        {
            detrender = null,
            nColumns = 28,
            origins = null,
            gramBufferBytes = null,
            maxBandBytes = null,
            uploads = null,
        } = {}
    ) {
        super();
        const device = getDevice();
        const [height, width] = fovShape;
        const [blockHeight, blockWidth] = blockShape;
        if (blockWidth % 4 !== 0) {
            throw new Error(`block_gram.wgsl reads 4 pixels of a row at once, the block width is ${blockWidth}`);
        }
        if (nColumns > 28) {
            throw new Error(`block_sketch.wgsl sums at most 28 columns, not ${nColumns}`);
        }
        if (detrender !== null && detrender.nFrames !== nFrames) {
            throw new Error(`the detrender is for ${detrender.nFrames} frames, not ${nFrames}`);
        }
        this._nFrames = nFrames;
        this._fovShape = fovShape;
        this._blockShape = blockShape;
        this._seed = omegaSeed;
        this.nColumns = nColumns;
        if (origins === null) {
            const rowStarts = getBlockStarts(height, blockHeight);
            const columnStarts = getBlockStarts(width, blockWidth);
            origins = Uint32Array.from(rowStarts.flatMap((row) => columnStarts.flatMap((column) => [row, column])));
        }
        // [nBlocks, 2], the first row and column of each block
        this.origins = origins;
        this.nBlocks = origins.length / 2;
        this.nPixels = blockHeight * blockWidth;
        this.nTiles = Math.ceil(this.nPixels / TILE);
        this.nPairs = (this.nTiles * (this.nTiles + 1)) / 2;
        const nBlocks = this.nBlocks;
        // the ring buffer of the frames, the largest buffers, first: a chunk, and with a detrender the frames of the
        // pieces whose envelope is not summed yet and their halo before them, at most all frames of the movie; slot
        // t % ringFrames for frame t, in bands of rows
        this.ringFrames = chunkFrames;
        if (detrender !== null) {
            this.ringFrames += 2 * detrender.reach + detrender.longestPiece;
        }
        this.ringFrames = Math.min(this.ringFrames, nFrames);
        this.ring = new FrameBands(this.ringFrames, fovShape, blockHeight, origins, maxBandBytes, uploads);
        this._maxBandBytes = maxBandBytes;
        // the virtual frames of the trend (_writeTrendFrames), in bands as the ring buffer
        this._trendFrames = null;
        const bindingBytes = Math.min(device.limits.maxStorageBufferBindingSize, device.limits.maxBufferSize);
        // the Gram matrices in parts, each in a buffer of its own or all in one buffer in turn, and their float64 sums
        // on the CPU, one array per part
        const blockBytes = 4 * this.nPairs * TILE * TILE;
        this._blockBytes = blockBytes;
        this.cyclesGrams = gramBufferBytes !== null;
        const partBytes = this.cyclesGrams ? gramBufferBytes : Math.min(MAX_PART_BYTES, bindingBytes);
        const blocksPerPart = Math.max(1, Math.floor(Math.min(partBytes, bindingBytes) / blockBytes));
        const cycledGram = this.cyclesGrams ? createEmptyBuffer(Math.min(blocksPerPart, nBlocks) * blockBytes) : null;
        // two buffers that the CPU maps, of at most CYCLED_GRAM_BYTES, into which the GPU copies the Gram matrices in
        // pieces in turn, so that the CPU adds one piece to the float64 sums while the GPU copies or computes the next
        this._stagingBlocks = Math.max(1, Math.min(Math.floor(CYCLED_GRAM_BYTES / blockBytes), blocksPerPart, nBlocks));
        this._gramStaging = [0, 1].map(() => createReadbackBuffer(this._stagingBlocks * blockBytes));
        this._nStaged = 0;
        this.gramParts = [];
        for (let first = 0; first < nBlocks; first += blocksPerPart) {
            const n = Math.min(blocksPerPart, nBlocks - first);
            this.gramParts.push({
                first,
                nBlocks: n,
                origins: createBuffer(origins.slice(2 * first, 2 * (first + n))),
                gram: this.cyclesGrams ? cycledGram : createEmptyBuffer(n * blockBytes),
                sums: new Float64Array(n * this.nPairs * TILE * TILE),
            });
        }
        this._nAdditions = 0;
        // with the parts in turn, the rows u and m of the virtual frames of the trend (_addTrendGrams) that the next
        // turn of the parts adds
        this._trendRows = [];
        const sketchBytes = 4 * nBlocks * this.nTiles * TILE * nColumns;
        this._sketch = createEmptyBuffer(sketchBytes);
        this._sketchCompensation = createEmptyBuffer(sketchBytes);
        this._omegaSums = createEmptyBuffer(8 * nBlocks * nColumns);
        this._pixelSums = createEmptyBuffer(24 * height * width);
        this._previous = createEmptyBuffer(4 * height * width);
        this._origins = createBuffer(origins);
        this._offset = createBuffer(Float32Array.from(offset));
        this._chunkFrames = chunkFrames;
        // the first and the last frame of the movie less the offset, float64, once they are added
        this.firstFrame = null;
        this.lastFrame = null;
        this._detrender = detrender;
        this.trendSums = null;
        if (detrender !== null) {
            const blockPixels = new Int32Array(nBlocks * this.nPixels);
            for (let b = 0; b < nBlocks; b++) {
                const [row, column] = [origins[2 * b], origins[2 * b + 1]];
                for (let p = 0; p < this.nPixels; p++) {
                    blockPixels[b * this.nPixels + p] =
                        (row + Math.floor(p / blockWidth)) * width + column + (p % blockWidth);
                }
            }
            this.trendSums = new TrendSums(detrender, height * width, blockPixels, this.nPixels, nColumns);
            this._weights = createBuffer(detrender.weights);
            this._anchor = createBuffer(detrender.anchor);
            // the next piece whose sums are not added yet
            this._nextPiece = 0;
        }
        // the frames added so far, and the frames in the ring buffer after them whose sums wait (addFrames, addTiles)
        this.nAdded = 0;
        this._waitingFrames = 0;
    }

    /** frees all GPU buffers now, instead of when they are collected; the sums of the trend stay */
    destroy() {
        super.destroy();
        const buffers = [
            this._sketch,
            this._sketchCompensation,
            this._omegaSums,
            this._pixelSums,
            this._previous,
            this._origins,
            this._offset,
            ...this._gramStaging,
        ];
        this.ring.destroy();
        this._trendFrames?.destroy();
        for (const part of this.gramParts) {
            buffers.push(part.origins, part.gram);
        }
        if (this._detrender !== null) {
            buffers.push(this._weights, this._anchor);
        }
        new Set(buffers).forEach((buffer) => buffer.destroy());
    }

    /** the bytes of the Gram matrices of nBlocks blocks on the GPU, their pairs of tiles in float32 */
    static getGramBytes([blockHeight, blockWidth], nBlocks) {
        const nTiles = Math.ceil((blockHeight * blockWidth) / TILE);
        return 4 * nBlocks * ((nTiles * (nTiles + 1)) / 2) * TILE * TILE;
    }

    /**
     * the bytes of the GPU buffers of a FirstRead besides its ring buffer and its Gram matrices (getGramBytes): the
     * sketches and their compensation, the random values of the frames of a submission, the sums of the pixels, and
     * the products of the pieces of the trend
     */
    static getBufferBytes([height, width], [blockHeight, blockWidth], nBlocks, nColumns = 28) {
        const nTiles = Math.ceil((blockHeight * blockWidth) / TILE);
        const nPairs = (nTiles * (nTiles + 1)) / 2;
        const nPixels = height * width;
        return (
            8 * nBlocks * nTiles * TILE * nColumns +
            4 * nColumns * Math.max(16 * nBlocks, Math.floor(MAX_SUBMISSION_FLOP / (nPairs * TILE * TILE * 2))) +
            8 * nBlocks * nColumns +
            28 * nPixels +
            Math.max(MAX_PRODUCT_BYTES, 64 * nPixels)
        );
    }

    /**
     * adds the next frames of the movie, Float32Arrays of a frame each, into the ring buffer less offset: the frames
     * of the Python version's add_chunk in batches, their sums for a chunk at once (addRingFrames), once chunkFrames
     * frames wait, before frames that would make more than chunkFrames frames wait, and after the last frame of the
     * movie
     */
    async addFrames(frames) {
        const n = frames.length;
        if (this._waitingFrames + n > this._chunkFrames) {
            await this._addWaitingFrames();
        }
        this._checkChunk(this._waitingFrames + n);
        const first = this.nAdded + this._waitingFrames;
        // the frames into the ring buffer, in runs of consecutive slots, then the offset subtracted there
        for (let written = 0; written < n; ) {
            const slot = (first + written) % this.ringFrames;
            const count = Math.min(n - written, this.ringFrames - slot);
            await this.ring.write(frames.slice(written, written + count), slot);
            written += count;
        }
        await this.ring.subtractOffset(this._offset, first, n);
        await this._addWhenComplete(n);
    }

    /**
     * adds the next n frames of the movie, float32 in tiles as MotionCorrection.correctFrames writes them, n at most
     * chunkFrames, into the ring buffer less offset. Their sums run for a chunk at once (addRingFrames): for the frames
     * that wait before frames that would make more than chunkFrames frames wait, and after the last frame of the movie.
     */
    async addTiles(tiles, n) {
        if (this._waitingFrames + n > this._chunkFrames) {
            await this._addWaitingFrames();
        }
        this._checkChunk(this._waitingFrames + n);
        await this.ring.writeTiles(tiles, this._offset, this.nAdded + this._waitingFrames, n);
        this._waitingFrames += n;
        if (this.nAdded + this._waitingFrames === this._nFrames) {
            await this._addWaitingFrames();
        }
    }

    /** the n frames of addFrames wait, and their sums run once a chunk waits or at the end of the movie */
    async _addWhenComplete(n) {
        this._waitingFrames += n;
        if (this._waitingFrames === this._chunkFrames || this.nAdded + this._waitingFrames === this._nFrames) {
            await this._addWaitingFrames();
        }
    }

    /** the sums of the frames that wait in the ring buffer */
    async _addWaitingFrames() {
        const n = this._waitingFrames;
        this._waitingFrames = 0;
        if (n > 0) {
            await this.addRingFrames(n);
        }
    }

    _checkChunk(n) {
        if (n > this._chunkFrames) {
            throw new Error(`a chunk has at most ${this._chunkFrames} frames, got ${n}`);
        }
        if (this.nAdded + n > this._nFrames) {
            throw new Error(`${this.nAdded + n} frames added to a movie of ${this._nFrames}`);
        }
    }

    /**
     * adds the next n frames of the movie less offset, n at most chunkFrames, which the ring buffer holds: frame t of
     * the movie in slot t % ringFrames of its bands. The sums go in submissions of at most MAX_SUBMISSION_FLOP of
     * block_gram.wgsl. With the parts of the Gram matrices in turn, their products follow the other sums
     * (_cycleGrams).
     */
    async addRingFrames(n) {
        this._checkChunk(n);
        if (this.nAdded === 0) {
            this.firstFrame = await this._readFrame(0);
        }
        const framesPerSubmission = Math.max(
            16,
            Math.floor(MAX_SUBMISSION_FLOP / (this.nBlocks * this.nPairs * TILE * TILE * 2))
        );
        for (let first = 0; first < n; first += framesPerSubmission) {
            await this._encodeSums(this.nAdded + first, Math.min(framesPerSubmission, n - first));
            if (!this.cyclesGrams) {
                await this._countAdditions(1);
            }
        }
        if (this.cyclesGrams) {
            await this._cycleGrams(this.nAdded, n);
        }
        this.nAdded += n;
        if (this.nAdded === this._nFrames) {
            this.lastFrame = await this._readFrame(this._nFrames - 1);
        }
        if (this._detrender !== null) {
            await this._addTrendPieces();
        }
        if (this.nAdded === this._nFrames) {
            if (this.cyclesGrams) {
                // the virtual frames of the trend of the last pieces
                await this._cycleGrams(this.nAdded, 0);
            } else {
                await this._flushGrams();
            }
            // the frames and the buffers of the pieces and of the virtual frames of the trend are no longer needed
            this.ring.destroy();
            this._trendFrames?.destroy();
            GPUComputation.prototype.destroy.call(this);
        }
    }

    /**
     * counts n additions to the Gram matrices on the GPU, and adds them to the float64 sums after FLUSH_ADDITIONS
     */
    async _countAdditions(n) {
        this._nAdditions += n;
        if (this._nAdditions >= FLUSH_ADDITIONS) {
            await this._flushGrams();
        }
    }

    /**
     * adds the Gram matrices on the GPU to their float64 sums on the CPU, in pieces through the buffers that the CPU
     * maps (_stageGrams), then clears them
     */
    async _flushGrams() {
        let staged = null;
        for (const part of this.gramParts) {
            for (let offset = 0; offset < part.nBlocks; offset += this._stagingBlocks) {
                const n = Math.min(this._stagingBlocks, part.nBlocks - offset);
                staged = await this._stageGrams(this._newEncoder(), part, offset, n, staged);
            }
        }
        await this._addStagedSums(staged);
        const encoder = this._newEncoder();
        for (const part of this.gramParts) {
            encoder.clearBuffer(part.gram);
        }
        this._submit(encoder);
        this._nAdditions = 0;
    }

    /**
     * Submits encoder with a copy of the Gram matrices of the n blocks of part from its block offset on into the next
     * buffer that the CPU maps, and requests its map; then adds staged, the copy before, to the float64 sums
     * (_addStagedSums), while the GPU copies this one. Returns this copy: { part, offset, n, staging, mapping }.
     */
    async _stageGrams(encoder, part, offset, n, staged) {
        const staging = this._gramStaging[this._nStaged % 2];
        this._nStaged++;
        const nbytes = n * this._blockBytes;
        encoder.copyBufferToBuffer(part.gram, offset * this._blockBytes, staging, 0, nbytes);
        this._submit(encoder);
        const copy = { part, offset, n, staging, mapping: staging.mapAsync(GPUMapMode.READ, 0, nbytes) };
        if (staged !== null) {
            await this._addStagedSums(staged);
        }
        return copy;
    }

    /**
     * adds the Gram matrices of a copy of _stageGrams to their float64 sums once its map resolves, then unmaps its
     * buffer
     */
    async _addStagedSums({ part, offset, n, staging, mapping }) {
        await pollUntil(mapping);
        const size = this.nPairs * TILE * TILE;
        const values = new Float32Array(staging.getMappedRange(0, n * this._blockBytes));
        const sums = part.sums.subarray(offset * size, (offset + n) * size);
        for (let i = 0; i < values.length; i++) {
            sums[i] += values[i];
        }
        staging.unmap();
    }

    /**
     * With the parts of the Gram matrices in turn: for each part, its buffer cleared, then the products of the n frames
     * of the movie from frame first on, in the ring buffer, and of the virtual frames of the trend that wait
     * (_addTrendGrams), then the part added to the float64 sums through the buffers that the CPU maps (_stageGrams),
     * while the GPU computes the next part. The products of a part go in submissions of at most MAX_SUBMISSION_FLOP.
     */
    async _cycleGrams(first, n) {
        const trendRows = this._trendRows;
        this._trendRows = [];
        if (n === 0 && trendRows.length === 0) {
            return;
        }
        const [height, width] = this._fovShape;
        const gram = this._shader("out_of_core/block_gram", "cycled");
        setConstantsAndResources(gram, { ...this._getGramSizes(), ring_frames: this.ringFrames }, {});
        let trend = null;
        let trendFrames = null;
        let nSlots = 0;
        let nRows = 0;
        if (trendRows.length > 0) {
            const frameSize = height * width;
            nRows = trendRows.reduce((total, [u]) => total + u.length / frameSize, 0);
            const u = new Float32Array(nRows * frameSize);
            const m = new Float32Array(nRows * frameSize);
            let row = 0;
            for (const [rowsU, rowsM] of trendRows) {
                u.set(rowsU, row * frameSize);
                m.set(rowsM, row * frameSize);
                row += rowsU.length / frameSize;
            }
            [trendFrames, nSlots] = await this._writeTrendFrames(u, m);
            trend = this._shader("out_of_core/block_gram", "cycled trend");
            setConstantsAndResources(trend, { ...this._getGramSizes(), ring_frames: 2 * nSlots }, {});
        }
        // the copy into the buffers that the CPU maps that is submitted and not yet added (_stageGrams)
        let staged = null;
        for (const part of this.gramParts) {
            const framesPerSubmission = Math.max(
                16,
                Math.floor(MAX_SUBMISSION_FLOP / (part.nBlocks * this.nPairs * TILE * TILE * 2))
            );
            const dispatches = this.ring.getBlockDispatches(part.first, part.nBlocks);
            setConstantsAndResources(
                gram,
                {},
                { 0: dispatches.buffersA, 6: dispatches.buffersB, 2: part.origins, 3: part.gram }
            );
            gram.setUniform(7, dispatches.rows);
            let encoder = this._newEncoder();
            encoder.clearBuffer(part.gram);
            for (let start = first; start < first + n; start += framesPerSubmission) {
                const count = Math.min(framesPerSubmission, first + n - start);
                gram.setUniform(5, new Uint32Array([start, count, 0, 0]));
                dispatches.counts.forEach((nBlocks, entry) => gram.encode(encoder, this.nPairs, nBlocks, 1, entry));
                await this._submitAndWait(encoder);
                encoder = this._newEncoder();
            }
            if (trend !== null) {
                this._encodeTrendGrams(encoder, trend, trendFrames, nSlots, nRows, part);
            }
            staged = await this._stageGrams(encoder, part, 0, part.nBlocks, staged);
        }
        await this._addStagedSums(staged);
    }

    /** the constants of the sizes of block_gram.wgsl */
    _getGramSizes() {
        const [blockHeight, blockWidth] = this._blockShape;
        return { width: this._fovShape[1], block_height: blockHeight, block_width: blockWidth };
    }

    /**
     * encodes the products of the virtual frames of the trend (_writeTrendFrames) with block_gram.wgsl for the blocks
     * of part: u u^T added for the n frames u in the slots 0:n, then m m^T subtracted for the n frames m in the slots
     * nSlots:nSlots + n, block by block in this order
     */
    _encodeTrendGrams(encoder, gram, frames, nSlots, n, part) {
        const { rows, buffersA, buffersB, counts } = frames.getBlockDispatches(part.first, part.nBlocks);
        setConstantsAndResources(
            gram,
            {},
            { 0: [...buffersA, ...buffersA], 6: [...buffersB, ...buffersB], 2: part.origins, 3: part.gram }
        );
        gram.setUniform(5, [
            ...counts.map(() => new Uint32Array([0, n, 0, 0])),
            ...counts.map(() => new Uint32Array([nSlots, n, 1, 0])),
        ]);
        gram.setUniform(7, [...rows, ...rows]);
        [...counts, ...counts].forEach((nBlocks, entry) => gram.encode(encoder, this.nPairs, nBlocks, 1, entry));
    }

    /** _submit, then awaits the promise of _submitAndWait if it gives one (Safari's backpressure) */
    async _submitAndWait(encoder) {
        const wait = super._submitAndWait(encoder);
        if (wait !== null) {
            await wait;
        }
    }

    /** frame t of the movie less the offset, from the ring buffer, in float64 */
    async _readFrame(t) {
        return Float64Array.from(await this.ring.readFrame(t % this.ringFrames));
    }

    /**
     * the sums of the n frames of the movie from frame first on, in the ring buffer; the Gram matrices only with all
     * parts in the GPU memory
     */
    async _encodeSums(first, n) {
        const [height, width] = this._fovShape;
        const [blockHeight, blockWidth] = this._blockShape;
        const encoder = this._newEncoder();

        for (const part of this.cyclesGrams ? [] : this.gramParts) {
            const gram = this._shader("out_of_core/block_gram", part.first);
            const dispatches = this.ring.getBlockDispatches(part.first, part.nBlocks);
            setConstantsAndResources(
                gram,
                { ...this._getGramSizes(), ring_frames: this.ringFrames },
                { 0: dispatches.buffersA, 6: dispatches.buffersB, 2: part.origins, 3: part.gram }
            );
            gram.setUniform(5, new Uint32Array([first, n, 0, 0]));
            gram.setUniform(7, dispatches.rows);
            dispatches.counts.forEach((nBlocks, entry) => gram.encode(encoder, this.nPairs, nBlocks, 1, entry));
        }

        // the random values of the frames for each block, once, then the sketches of the tiles of the blocks
        const omega = this._shader("out_of_core/block_omega", null, { random: true });
        const omegaValues = this._buffer("omega_values", 4 * this.nBlocks * n * this.nColumns);
        setConstantsAndResources(
            omega,
            {
                n_frames: n,
                n_frames_padded: roundUp(this._nFrames, 4),
                n_columns: this.nColumns,
                n_blocks: this.nBlocks,
            },
            { 0: omegaValues }
        );
        omega.setUniform(1, new Uint32Array([this._seed, first, 0, 0]));
        // the pairs of frames of the random generator, from the even frame at or before first
        const nPairs = Math.floor((first + n - (first - (first % 2)) + 1) / 2);
        omega.encode(encoder, ...dispatchGrid(Math.ceil((this.nBlocks * this.nColumns * nPairs) / 256)));
        const sketch = this._shader("out_of_core/block_sketch");
        const dispatches = this.ring.getBlockDispatches();
        setConstantsAndResources(
            sketch,
            {
                width,
                n_frames: n,
                ring_frames: this.ringFrames,
                n_columns: this.nColumns,
                block_height: blockHeight,
                block_width: blockWidth,
                n_blocks: this.nBlocks,
            },
            {
                0: dispatches.buffersA,
                7: dispatches.buffersB,
                2: this._origins,
                3: this._sketch,
                4: this._sketchCompensation,
                5: this._omegaSums,
                10: omegaValues,
            }
        );
        sketch.setUniform(6, new Uint32Array([first, 0, 0, 0]));
        sketch.setUniform(8, dispatches.rows);
        dispatches.counts.forEach((nBlocks, entry) => sketch.encode(encoder, this.nTiles, nBlocks, 1, entry));

        const sums = this._shader("out_of_core/pixel_sums");
        setConstantsAndResources(
            sums,
            { n_pixels: height * width, width, n_frames: n, ring_frames: this.ringFrames },
            { 0: this.ring.buffers, 2: this._previous, 3: this._pixelSums }
        );
        sums.setUniform(4, new Uint32Array([first > 0 ? 1 : 0, first, 0, 0]));
        sums.setUniform(5, this.ring.getPixelBands());
        for (let band = 0; band < this.ring.nBands; band++) {
            sums.encode(encoder, ...dispatchGrid(Math.ceil(this.ring.getBandPixels(band) / 256)), 1, band);
        }

        await this._submitAndWait(encoder);
    }

    /**
     * the sums of the pieces whose frames and halo are in the ring buffer, in groups of at most MAX_PRODUCT_BYTES of
     * products, and the Gram matrices of the trend of the functions that they complete; after the last frame, those of
     * all remaining pieces and functions
     */
    async _addTrendPieces() {
        const detrender = this._detrender;
        const pieces = detrender.pieces;
        const [height, width] = this._fovShape;
        const nPixels = height * width;
        const complete = this.nAdded === this._nFrames;
        let last = this._nextPiece;
        while (last < pieces.length && (complete || pieces[last][1] + detrender.reach <= this.nAdded)) {
            last++;
        }
        const group = Math.max(1, Math.floor(MAX_PRODUCT_BYTES / (64 * nPixels)));
        for (let start = this._nextPiece; start < last; start += group) {
            const batch = pieces.slice(start, Math.min(start + group, last));
            const n = batch.length;
            const tableFirst = batch[0][0];
            const table = createBuffer(detrender.getTable(tableFirst, batch[n - 1][1]));
            const ranges = createBuffer(Uint32Array.from(batch.flatMap(([f0, f1]) => [f0, f1])));
            // the segments of the batch, runs of consecutive pieces of at most maxSegment frames that a workgroup takes
            // together: the first piece of each and its number of pieces
            const segments = [];
            batch.forEach(([, f1], i) => {
                if (segments.length > 0 && f1 - batch[segments.at(-1)[0]][0] <= detrender.maxSegment) {
                    segments.at(-1)[1]++;
                } else {
                    segments.push([i, 1]);
                }
            });
            const segmentBuffer = createBuffer(Uint32Array.from(segments.flat()));
            const products = this._buffer("trend_products", 64 * n * nPixels);
            const omegaProducts = this._buffer("omega_products", 16 * n * this.nBlocks * this.nColumns);
            const encoder = this._newEncoder();
            const shader = this._shader("out_of_core/trend_products");
            setConstantsAndResources(
                shader,
                {
                    n_pixels: nPixels,
                    width,
                    n_frames: this._nFrames,
                    ring_frames: this.ringFrames,
                    radius: detrender.radius,
                    half_window: detrender.halfWindow,
                    n_doublings: getHighestBit(detrender.window),
                    line_edges: detrender.edgeMode === "line",
                    padding: detrender.padding,
                    n_anchor: detrender.nAnchor,
                    capacity: detrender.capacity,
                },
                {
                    0: this.ring.buffers,
                    2: this._weights,
                    3: this._anchor,
                    4: table,
                    5: ranges,
                    6: products,
                    11: segmentBuffer,
                }
            );
            shader.setUniform(7, new Uint32Array([tableFirst, 0, 0, 0]));
            shader.setUniform(8, this.ring.getPixelBands());
            for (let band = 0; band < this.ring.nBands; band++) {
                shader.encode(encoder, segments.length, ...dispatchGrid(this.ring.getBandPixels(band)), band);
            }
            const omega = this._shader("out_of_core/omega_basis", null, { random: true });
            setConstantsAndResources(
                omega,
                { n_frames_padded: roundUp(this._nFrames, 4), n_columns: this.nColumns, n_blocks: this.nBlocks },
                { 0: table, 1: ranges, 2: omegaProducts }
            );
            omega.setUniform(3, new Uint32Array([this._seed, tableFirst, 0, 0]));
            omega.encode(encoder, n, this.nBlocks);
            this._submit(encoder);
            const [productValues, omegaValues] = await readBuffers([
                [products, Float32Array, 16 * n * nPixels],
                [omegaProducts, Float32Array, 4 * n * this.nBlocks * this.nColumns],
            ]);
            [table, ranges, segmentBuffer].forEach((buffer) => buffer.destroy());
            await this._addTrendGrams(...this.trendSums.addPieces(batch, productValues, omegaValues));
        }
        this._nextPiece = last;
        if (complete) {
            await this._addTrendGrams(...this.trendSums.finish());
        }
    }

    /**
     * adds u u^T to the Gram matrices and subtracts m m^T, for the rows [n, nPixels] of TrendSums; with the parts of
     * the Gram matrices in turn, the rows wait for the next turn (_cycleGrams)
     */
    async _addTrendGrams(u, m) {
        const [height, width] = this._fovShape;
        const n = u.length / (height * width);
        if (n === 0) {
            return;
        }
        if (this.cyclesGrams) {
            this._trendRows.push([u, m]);
            return;
        }
        const [frames, nSlots] = await this._writeTrendFrames(u, m);
        const encoder = this._newEncoder();
        for (const part of this.gramParts) {
            const gram = this._shader("out_of_core/block_gram", `trend ${part.first}`);
            setConstantsAndResources(gram, { ...this._getGramSizes(), ring_frames: 2 * nSlots }, {});
            this._encodeTrendGrams(encoder, gram, frames, nSlots, n, part);
        }
        this._submit(encoder);
        await this._countAdditions(2);
    }

    /**
     * the rows u and m [n * nPixels] of TrendSums as virtual frames: u in the slots 0:n, m in the slots
     * nSlots:nSlots + n of frames in bands as the ring buffer, of at least 2 n slots. Returns [them, nSlots].
     */
    async _writeTrendFrames(u, m) {
        const [height, width] = this._fovShape;
        const frameSize = height * width;
        const n = u.length / frameSize;
        if (this._trendFrames === null || this._trendFrames.nSlots < 2 * n) {
            this._trendFrames?.destroy();
            this._trendFrames = new FrameBands(
                2 * n,
                this._fovShape,
                this._blockShape[0],
                this.origins,
                this._maxBandBytes
            );
        }
        const nSlots = Math.floor(this._trendFrames.nSlots / 2);
        const splitFrames = (rows) =>
            Array.from({ length: n }, (_, i) => rows.subarray(i * frameSize, (i + 1) * frameSize));
        await this._trendFrames.write(splitFrames(u), 0);
        await this._trendFrames.write(splitFrames(m), nSlots);
        return [this._trendFrames, nSlots];
    }

    /**
     * After the last frame, the float64 sums of the Gram matrices less the products of rootSums [nBlocks, nTiles * 64],
     * the sums of the pixels of each block over the frames divided by sqrt(nFrames), 0 for the pixels that pad the
     * blocks: the Gram matrices of the values less their means over the frames. Yields each part after its Gram
     * matrices are written in float32 into its buffer, for GramDecomposition, which must finish with a part before the
     * next one: with the parts in turn, they share one buffer. The float64 sums of a part are freed after it.
     */
    *finalizeGrams(rootSums) {
        if (this.nAdded !== this._nFrames) {
            throw new Error(`the Gram matrices of ${this.nAdded} of ${this._nFrames} frames are not finished`);
        }
        const size = TILE * TILE;
        const nRows = this.nTiles * TILE;
        for (const part of this.gramParts) {
            const sums = part.sums;
            for (let b = 0; b < part.nBlocks; b++) {
                const root = rootSums.subarray((part.first + b) * nRows, (part.first + b + 1) * nRows);
                let pair = 0;
                for (let tj = 0; tj < this.nTiles; tj++) {
                    for (let ti = 0; ti <= tj; ti++) {
                        const first = (b * this.nPairs + pair) * size;
                        const tile = sums.subarray(first, first + size);
                        for (let i = 0; i < TILE; i++) {
                            const row = root[ti * TILE + i];
                            for (let j = 0; j < TILE; j++) {
                                tile[i * TILE + j] -= row * root[tj * TILE + j];
                            }
                        }
                        pair++;
                    }
                }
            }
            writeBuffer(part.gram, Float32Array.from(sums));
            part.sums = null;
            yield part;
        }
    }

    /**
     * the start sketches [nBlocks, nPixels, nColumns] in float64, the sums less their compensation, with a detrender of
     * the detrended values
     */
    async readSketches() {
        const length = this.nBlocks * this.nTiles * TILE * this.nColumns;
        const [sums, compensation] = await readBuffers([
            [this._sketch, Float32Array, length],
            [this._sketchCompensation, Float32Array, length],
        ]);
        const blockSize = this.nPixels * this.nColumns;
        const sketches = new Float64Array(this.nBlocks * blockSize);
        for (let b = 0; b < this.nBlocks; b++) {
            const source = b * this.nTiles * TILE * this.nColumns;
            for (let i = 0; i < blockSize; i++) {
                sketches[b * blockSize + i] = sums[source + i] - compensation[source + i];
            }
        }
        if (this.trendSums !== null) {
            const corrections = this.trendSums.sketchCorrections;
            for (let i = 0; i < sketches.length; i++) {
                sketches[i] -= corrections[i];
            }
        }
        return sketches;
    }

    /** the sums over the frames of the random values of each block and column [nBlocks, nColumns], float64 */
    async readOmegaSums() {
        const length = this.nBlocks * this.nColumns;
        const sums = await readBuffer(this._omegaSums, Float32Array, 2 * length);
        return Float64Array.from({ length }, (_, i) => sums[i] - sums[length + i]);
    }

    /**
     * [3, height * width] in float64: the sum of the values less offset of each pixel, of their squares and of the
     * squares of their differences from the frame before
     */
    async readPixelSums() {
        const length = 3 * this._fovShape[0] * this._fovShape[1];
        const sums = await readBuffer(this._pixelSums, Float32Array, 2 * length);
        return Float64Array.from({ length }, (_, i) => sums[i] - sums[length + i]);
    }
}
