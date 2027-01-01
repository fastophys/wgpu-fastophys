// The frames of the out-of-core compression on the GPU in bands of rows (FrameBands), so that the frames of the ring
// buffer of the first read and of a chunk of the second read can need more than a storage binding: only the GPU memory
// limits them. As python/w_fastophys/out_of_core/_bands.py.

import {
    GPUComputation,
    createEmptyBuffer,
    dispatchGrid,
    getDevice,
    readBuffer,
    setConstantsAndResources,
    writeBuffer,
} from "../core/gpu.js";

/**
 * nSlots float32 frames [height, width] in bands of rows, each band in a storage buffer of its own: band k holds the
 * rows rows[k]:rows[k + 1] of all slots, [nSlots, rows[k + 1] - rows[k], width]. A band has as many rows as fit in
 * maxBandBytes, by default the size of a storage binding, and all bands but the last have at least blockHeight rows:
 * a block of blockHeight rows then lies in at most 2 bands, the band of its first row and the next one. Frame t of a
 * movie goes to slot t % nSlots: write from the CPU, writeTiles from the tiles of the motion correction, then
 * subtractOffset. write uploads the frames through uploads, an UploadPool, if given, else with writeBuffer.
 *
 * The kernels per pixel (subtract_offset.wgsl, untile_frames.wgsl, noise_frames.wgsl, pixel_sums.wgsl and
 * trend_products.wgsl) run a dispatch per band, with the buffer of the band and its row of getPixelBands. The kernels
 * per block (block_gram.wgsl, block_sketch.wgsl and block_projection.wgsl) run a dispatch per band for the blocks
 * whose first rows are in it, with the buffers of the band and of the next band (getBlockDispatches).
 *
 * origins [nBlocks * 2] holds the first row and column of each block, the first rows in ascending order, so that the
 * blocks of a band are consecutive. As FrameBands of the Python version.
 */
export class FrameBands extends GPUComputation {
    constructor(nSlots, [height, width], blockHeight, origins, maxBandBytes = null, uploads = null) {
        super();
        this._uploads = uploads;
        const { limits } = getDevice();
        const bindingBytes = Math.min(limits.maxStorageBufferBindingSize, limits.maxBufferSize);
        const maxBytes = maxBandBytes === null ? bindingBytes : Math.min(maxBandBytes, bindingBytes);
        const rowBytes = 4 * nSlots * width;
        const maxRows = Math.floor(maxBytes / rowBytes);
        let bandRows = height;
        if (maxRows < height) {
            if (maxRows < blockHeight) {
                throw new Error(
                    `a band of ${blockHeight} rows of ${nSlots} frames of width ${width} needs ` +
                        `${blockHeight * rowBytes} bytes, more than a storage buffer of ${maxBytes} bytes`
                );
            }
            // bands of about equal rows, at least blockHeight
            const nBands = Math.ceil(height / maxRows);
            bandRows = Math.max(Math.ceil(height / nBands), blockHeight);
        }
        this.rows = [];
        for (let row = 0; row < height; row += bandRows) {
            this.rows.push(row);
        }
        this.rows.push(height);
        this.nSlots = nSlots;
        this._fovShape = [height, width];
        this.buffers = this.bandRanges.map(([r0, r1]) => createEmptyBuffer(rowBytes * (r1 - r0)));
        // the first block of each band and the end of the blocks, by the first rows of the blocks
        const nBlocks = origins.length / 2;
        for (let b = 1; b < nBlocks; b++) {
            if (origins[2 * b] < origins[2 * b - 2]) {
                throw new Error("the blocks must be in the order of their first rows");
            }
        }
        this.blockStarts = this.rows.slice(0, -1).map((row) => {
            let b = 0;
            while (b < nBlocks && origins[2 * b] < row) {
                b++;
            }
            return b;
        });
        this.blockStarts.push(nBlocks);
    }

    get nBands() {
        return this.buffers.length;
    }

    /** the first and the end row of each band */
    get bandRanges() {
        return this.rows.slice(0, -1).map((row, k) => [row, this.rows[k + 1]]);
    }

    /**
     * the uniform rows of the kernels per pixel, a Uint32Array per band: the first and the end row of the band, then
     * the end row again and 0, as in getBlockDispatches
     */
    getPixelBands() {
        return this.bandRanges.map(([r0, r1]) => new Uint32Array([r0, r1, r1, 0]));
    }

    /** the pixels of a frame in band */
    getBandPixels(band) {
        const [r0, r1] = this.bandRanges[band];
        return (r1 - r0) * this._fovShape[1];
    }

    /**
     * the dispatches of a kernel per block for the blocks first:first + nBlocks, by default all blocks: for each band
     * with some of these blocks, the uniform row [first row of the band, end row of the band, end row of the next
     * band, first of its blocks counted from first] (rows), the buffers of the band and of the next band, of the band
     * again for the last band (buffersA, buffersB), and its number of blocks (counts)
     */
    getBlockDispatches(first = 0, nBlocks = null) {
        const end = nBlocks === null ? this.blockStarts.at(-1) : first + nBlocks;
        const dispatches = { rows: [], buffersA: [], buffersB: [], counts: [] };
        this.bandRanges.forEach(([r0, r1], band) => {
            const lo = Math.max(first, this.blockStarts[band]);
            const hi = Math.min(end, this.blockStarts[band + 1]);
            if (lo >= hi) {
                return;
            }
            const following = Math.min(band + 1, this.nBands - 1);
            dispatches.rows.push(
                new Uint32Array([r0, r1, following === band ? r1 : this.rows[following + 1], lo - first])
            );
            dispatches.buffersA.push(this.buffers[band]);
            dispatches.buffersB.push(this.buffers[following]);
            dispatches.counts.push(hi - lo);
        });
        return dispatches;
    }

    /**
     * writes the frames, Float32Arrays [height * width] of a frame each, to the slots slot:slot + frames.length: the
     * rows of each band through the UploadPool of the bands with no copy, or with writeBuffer from one array
     */
    async write(frames, slot) {
        const width = this._fovShape[1];
        for (const [band, [r0, r1]] of this.bandRanges.entries()) {
            const bandPixels = this.getBandPixels(band);
            const rows = frames.map((frame) => frame.subarray(r0 * width, r1 * width));
            if (this._uploads !== null) {
                await this._uploads.write(this.buffers[band], rows, 4 * slot * bandPixels);
            } else {
                const values = new Float32Array(frames.length * bandPixels);
                rows.forEach((frameRows, i) => values.set(frameRows, i * bandPixels));
                writeBuffer(this.buffers[band], values, 4 * slot * bandPixels);
            }
        }
    }

    /**
     * writes n frames in tiles as MotionCorrection.correctFrames writes them, less offset [height * width], as the
     * frames first:first + n of a movie (untile_frames.wgsl)
     */
    async writeTiles(tiles, offset, first, n) {
        const shader = this._shader("out_of_core/untile_frames");
        setConstantsAndResources(
            shader,
            { width: this._fovShape[1], ring_frames: this.nSlots },
            { 0: tiles, 6: offset, 1: this.buffers }
        );
        shader.setUniform(2, new Uint32Array([first, n, 0, 0]));
        shader.setUniform(3, this.getPixelBands());
        const encoder = this._newEncoder();
        for (let band = 0; band < this.nBands; band++) {
            shader.encode(encoder, ...dispatchGrid(Math.ceil((n * this.getBandPixels(band)) / 256)), 1, band);
        }
        await this._submitAndAwait(encoder);
    }

    /** subtracts offset [height * width] in place from the frames first:first + n of a movie (subtract_offset.wgsl) */
    async subtractOffset(offset, first, n) {
        const shader = this._shader("out_of_core/subtract_offset");
        setConstantsAndResources(
            shader,
            { width: this._fovShape[1], ring_frames: this.nSlots },
            { 0: this.buffers, 1: offset }
        );
        shader.setUniform(2, new Uint32Array([first, n, 0, 0]));
        shader.setUniform(3, this.getPixelBands());
        const encoder = this._newEncoder();
        for (let band = 0; band < this.nBands; band++) {
            shader.encode(encoder, ...dispatchGrid(Math.ceil(this.getBandPixels(band) / 256)), 1, band);
        }
        await this._submitAndAwait(encoder);
    }

    /** _submitAndWait, its wait awaited when it is not null */
    async _submitAndAwait(encoder) {
        const wait = this._submitAndWait(encoder);
        if (wait !== null) {
            await wait;
        }
    }

    /** the frame in slot, a Float32Array [height * width] */
    async readFrame(slot) {
        const [height, width] = this._fovShape;
        const frame = new Float32Array(height * width);
        for (const [band, [r0]] of this.bandRanges.entries()) {
            const bandPixels = this.getBandPixels(band);
            const values = await readBuffer(this.buffers[band], Float32Array, bandPixels, {
                offset: 4 * slot * bandPixels,
            });
            frame.set(values, r0 * width);
        }
        return frame;
    }

    /** frees the buffers now, instead of when they are collected */
    destroy() {
        super.destroy();
        this.buffers.forEach((buffer) => buffer.destroy());
    }
}
