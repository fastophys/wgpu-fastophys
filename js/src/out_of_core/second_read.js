// The second read of the out-of-core compression of a long movie (docs/out_of_core/out_of_core_svd.pdf): the temporal
// components of the blocks for each chunk of frames (SecondRead), and masknmf's roughness sums of these components over
// the chunks (TemporalSums), as python/w_fastophys/out_of_core/_second_read.py.

import { GPUComputation, createBuffer, createEmptyBuffer, readBuffer, setConstantsAndResources } from "../core/gpu.js";
import { FrameBands } from "./bands.js";

// the pixels of a tile of the rows of block_projection.wgsl
const TILE = 64;

// the WGSL files of SecondRead, for preloadShaders
export const SECOND_READ_SHADERS = [
    "out_of_core/block_projection.wgsl",
    "out_of_core/subtract_offset.wgsl",
    "out_of_core/untile_frames.wgsl",
];

/**
 * The temporal components V_b = E_b Z_b of the blocks for each chunk of frames of a movie (block_projection.wgsl), Z_b
 * the frames less offset, mean and trend, divided by noiseStd, all [height * width]. projections holds the matrix E_b
 * [r_b, p] of each block, in the order of origins, at most 28 rows each, as Float64Arrays. The trend, with a detrender,
 * is that of the coefficients [rank of the basis, height * width] of the values less offset, see TrendSums. The frames
 * of a chunk are in bands of rows of at most maxBandBytes each (FrameBands), by default the size of a storage binding.
 * writeFrames uploads the frames through uploads, an UploadPool, if given (FrameBands.write). As SecondRead of the
 * Python version.
 */
export class SecondRead extends GPUComputation {
    constructor(
        fovShape,
        blockShape,
        origins,
        offset,
        mean,
        noiseStd,
        projections,
        { detrender = null, coefficients = null, maxBandBytes = null, uploads = null } = {}
    ) {
        super();
        this._uploads = uploads;
        this._detrender = detrender;
        this._coefficients = coefficients;
        const nPixels = blockShape[0] * blockShape[1];
        this.nTiles = Math.ceil(nPixels / TILE);
        const counts = projections.map((e) => e.length / nPixels);
        if (Math.max(0, ...counts) > 28) {
            throw new Error("block_projection.wgsl sums at most 28 rows per block");
        }
        this.rowPtr = new Uint32Array(counts.length + 1);
        counts.forEach((count, b) => (this.rowPtr[b + 1] = this.rowPtr[b] + count));
        this.nRows = this.rowPtr.at(-1);
        const rows = new Float32Array(Math.max(this.nRows, 1) * this.nTiles * TILE);
        projections.forEach((e, b) => {
            for (let r = 0; r < counts[b]; r++) {
                rows.set(e.subarray(r * nPixels, (r + 1) * nPixels), (this.rowPtr[b] + r) * this.nTiles * TILE);
            }
        });
        this._fovShape = fovShape;
        this._blockShape = blockShape;
        this._origins = Uint32Array.from(origins);
        this._maxBandBytes = maxBandBytes;
        // the frames of a chunk (getChunkFrames)
        this._frames = null;
        this._offset = createBuffer(Float32Array.from(offset));
        this._buffersIn = {
            2: createBuffer(Float32Array.from(mean)),
            3: createBuffer(Float32Array.from(noiseStd, (std) => 1.0 / std)),
            4: createBuffer(Uint32Array.from(origins)),
            5: createBuffer(this.rowPtr),
            6: createBuffer(rows),
        };
        // without a detrender, the bindings of the trend are not read
        this._noTrend = Object.fromEntries([8, 9, 10].map((index) => [index, createEmptyBuffer(16)]));
    }

    /** frees all GPU buffers now, instead of when they are collected */
    destroy() {
        super.destroy();
        [this._offset, ...Object.values(this._buffersIn), ...Object.values(this._noTrend)].forEach((buffer) =>
            buffer.destroy()
        );
        this._frames?.destroy();
    }

    /** the frames less offset of a chunk of project in bands, at least nFrames slots */
    getChunkFrames(nFrames) {
        if (this._frames === null || this._frames.nSlots < nFrames) {
            this._frames?.destroy();
            this._frames = new FrameBands(
                nFrames,
                this._fovShape,
                this._blockShape[0],
                this._origins,
                this._maxBandBytes,
                this._uploads
            );
        }
        return this._frames;
    }

    /**
     * frames, Float32Arrays of a frame each, of a chunk of at most chunkFrames frames, less offset to its frames
     * slot:slot + frames.length, for project
     */
    async writeFrames(frames, slot, chunkFrames) {
        const chunk = this.getChunkFrames(chunkFrames);
        await chunk.write(frames, slot);
        await chunk.subtractOffset(this._offset, slot, frames.length);
    }

    /**
     * n frames of a chunk of at most chunkFrames frames, float32 in tiles as MotionCorrection.correctFrames writes
     * them, less offset to its frames slot:slot + n, for project
     */
    async writeTiles(tiles, slot, n, chunkFrames) {
        await this.getChunkFrames(chunkFrames).writeTiles(tiles, this._offset, slot, n);
    }

    /**
     * the temporal components E_b Z_b [n, nRows] of the frames in the slots 0:n of getChunkFrames, float32,
     * firstFrame the index of its first frame in the movie
     */
    async project(n, firstFrame) {
        const [height, width] = this._fovShape;
        const nPixels = height * width;
        const dispatches = this._frames.getBlockDispatches();
        const v = this._buffer("v", 4 * n * Math.max(this.nRows, 1));
        let trend = this._noTrend;
        const created = [];
        if (this._detrender !== null) {
            // the basis of the frames, and the coefficients of their functions
            const [first, values] = this._detrender.getFrameBasis(firstFrame, firstFrame + n);
            const start = first[0];
            const end = first.at(-1) + 4;
            trend = {
                8: createBuffer(Float32Array.from(values)),
                9: createBuffer(Uint32Array.from(first, (f) => f - start)),
                10: createBuffer(this._coefficients.slice(start * nPixels, end * nPixels)),
            };
            created.push(...Object.values(trend));
        }
        const shader = this._shader("out_of_core/block_projection");
        setConstantsAndResources(
            shader,
            {
                height,
                width,
                n_frames: n,
                n_rows: this.nRows,
                block_height: this._blockShape[0],
                block_width: this._blockShape[1],
                trend: this._detrender !== null,
            },
            { 0: dispatches.buffersA, 1: dispatches.buffersB, ...this._buffersIn, 7: v, ...trend }
        );
        shader.setUniform(11, dispatches.rows);
        const encoder = this._newEncoder();
        dispatches.counts.forEach((nBlocks, entry) => shader.encode(encoder, Math.ceil(n / TILE), nBlocks, 1, entry));
        this._submit(encoder);
        const values = await readBuffer(v, Float32Array, n * this.nRows);
        created.forEach((buffer) => buffer.destroy());
        return values;
    }
}

/**
 * masknmf's sums of the temporal components over the chunks of frames, in float64, for nRows components: the sum of
 * |v[t - 1] + v[t + 1] - 2 v[t]|, of |v[t]|, of v[t] and of v[t]^2. addChunk takes the chunks in order; the last two
 * frames of a chunk are kept for the second differences across chunks. As TemporalSums of the Python version, each sum
 * over the frames of a chunk in their order, then added.
 */
export class TemporalSums {
    constructor(nRows) {
        this._nRows = nRows;
        // [nRows, 4]
        this.sums = new Float64Array(4 * nRows);
        this.nFrames = 0;
        // the last two frames of the chunks so far, float64 [nRows] each
        this._last = [];
    }

    /** adds the temporal components v [n, nRows] float32 of the next chunk */
    addChunk(v) {
        const nRows = this._nRows;
        const n = v.length / nRows;
        if (nRows === 0) {
            this.nFrames += n;
            return;
        }
        const frames = [...this._last];
        for (let t = 0; t < n; t++) {
            frames.push(Float64Array.from(v.subarray(t * nRows, (t + 1) * nRows)));
        }
        const second = new Float64Array(nRows);
        const absolute = new Float64Array(nRows);
        const total = new Float64Array(nRows);
        const squares = new Float64Array(nRows);
        for (let t = 0; t + 2 < frames.length; t++) {
            const [a, b, c] = [frames[t], frames[t + 1], frames[t + 2]];
            for (let r = 0; r < nRows; r++) {
                second[r] += Math.abs(a[r] + c[r] - 2 * b[r]);
            }
        }
        for (let t = this._last.length; t < frames.length; t++) {
            const frame = frames[t];
            for (let r = 0; r < nRows; r++) {
                absolute[r] += Math.abs(frame[r]);
                total[r] += frame[r];
                squares[r] += frame[r] * frame[r];
            }
        }
        for (let r = 0; r < nRows; r++) {
            if (frames.length >= 3) {
                this.sums[4 * r] += second[r];
            }
            this.sums[4 * r + 1] += absolute[r];
            this.sums[4 * r + 2] += total[r];
            this.sums[4 * r + 3] += squares[r];
        }
        this.nFrames += n;
        this._last = frames.slice(-2);
    }

    /** masknmf's temporal_roughness_statistic of each component */
    getRoughness() {
        return Float64Array.from({ length: this._nRows }, (_, r) => {
            const numerator = this.sums[4 * r] / (this.nFrames - 2);
            const denominator = this.sums[4 * r + 1] / this.nFrames;
            return numerator / (denominator === 0 ? 1.0 : denominator);
        });
    }

    /** the std of each component over the frames, ddof 1 */
    getStd() {
        return Float64Array.from({ length: this._nRows }, (_, r) => {
            const mean = this.sums[4 * r + 2] / this.nFrames;
            const variance = (this.sums[4 * r + 3] - this.nFrames * (mean * mean)) / (this.nFrames - 1);
            return Math.sqrt(Math.max(variance, 0.0));
        });
    }
}
