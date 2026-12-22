// The compressed frames of an out-of-core compression whose V stays in its file, for the compression tab of main.js,
// which has no Python version (the Python version reads V into memory for its views): frame t of masknmf's PMD array
// without rescaling, U V[:, t], from the row of V of frame t read from the file, and the max projection of all frames
// from V read in chunks, with the kernels of DemixingFrames.

import { createTemporalBuffer, CompressionBuffers } from "../compress/compression.js";
import { getDevice, roundUp, writeBuffer } from "../core/gpu.js";
import { DemixingFrames } from "../demix/frames.js";

// the most bytes of V in a chunk of the max projection
const MAX_CHUNK_BYTES = 2 ** 28;

/**
 * Frame t of the PMD array of compression, an OutOfCoreCompression with its vFile, into the r32float texture pmd:
 * show(t) reads the row of V of frame t and computes the frame. buffers is a CompressionBuffers of U with V of one
 * frame, which DemixingFrames reads.
 */
export class OutOfCoreFrames {
    constructor(compression) {
        const [, height, width] = compression.shape;
        this._compression = compression;
        this.buffers = new CompressionBuffers({
            shape: [1, height, width],
            rank: compression.rank,
            u: compression.u,
            uLocalProjector: compression.uLocalProjector,
            v: new Float32Array(compression.rank),
            meanImage: compression.meanImage,
            noiseStdImage: compression.noiseStdImage,
        });
        this._frames = new DemixingFrames(this.buffers);
        this.pmd = this._frames.pmd;
        // the frame that the texture shows, and the last one that show asked for while a row was read
        this.t = null;
        this._requested = null;
        this._showing = null;
    }

    /** frame t into the texture pmd, once the reads of the frames asked for before it end */
    show(t) {
        this._requested = t;
        this._showing ??= this._showRequested();
        return this._showing;
    }

    async _showRequested() {
        // the first wait before the reset of _showing: without a read, the loop ends at once, and the reset in finally
        // would come before show assigns the promise, which then stays assigned
        await null;
        try {
            while (this._requested !== null) {
                const t = this._requested;
                this._requested = null;
                if (t !== this.t) {
                    const row = await this._compression.readV(t, t + 1);
                    // V [rank, 4] of the one frame of the buffers, the frame in the first column
                    const values = new Float32Array(4 * this._compression.rank);
                    row.forEach((value, j) => (values[4 * j] = value));
                    writeBuffer(this.buffers.temporalCompressed, values);
                    this._frames.t = 0;
                    this.t = t;
                }
            }
        } finally {
            this._showing = null;
        }
    }

    /** min and max of the PMD frames over nSamples frames spread across the movie, then frame 0 again */
    async computeVminVmax(nSamples = 10) {
        let vmin = Infinity;
        let vmax = -Infinity;
        const nFrames = this._compression.nFrames;
        for (let i = 0; i < nSamples; i++) {
            await this.show(Math.trunc(i * ((nFrames - 1) / (nSamples - 1))));
            for (const value of await this._frames.getFrame()) {
                vmin = Math.min(vmin, value);
                vmax = Math.max(vmax, value);
            }
        }
        await this.show(0);
        return [vmin, vmax];
    }

    /**
     * The max projection of the PMD frames, the largest value of each pixel over all frames: { pmd }, a Float32Array
     * [height * width], from chunks of V of at most MAX_CHUNK_BYTES read from the file, each through a DemixingFrames
     * of its own (computeMaxImages), whose pipelines a chunk compiles again; onProgress(frames, nFrames) after each
     * chunk
     */
    async computeMaxImages(onProgress = null) {
        const compression = this._compression;
        const { nFrames, rank, meanImage, noiseStdImage } = compression;
        const { limits } = getDevice();
        const bindingBytes = Math.min(limits.maxStorageBufferBindingSize, limits.maxBufferSize, MAX_CHUNK_BYTES);
        const chunk = Math.max(4, Math.floor(bindingBytes / (16 * rank)) * 4);
        let maxima = null;
        for (let start = 0; start < nFrames; start += chunk) {
            const n = Math.min(chunk, nFrames - start);
            const rows = await compression.readV(start, start + n);
            const v = new Float32Array(rank * n);
            for (let t = 0; t < n; t++) {
                for (let j = 0; j < rank; j++) {
                    v[j * n + t] = rows[t * rank + j];
                }
            }
            const buffers = this.buffers.withTemporal(createTemporalBuffer(v, rank, n), meanImage, noiseStdImage);
            buffers.nFrames = n;
            buffers.nFramesPadded = roundUp(n, 4);
            const frames = new DemixingFrames(buffers);
            const { pmd } = await frames.computeMaxImages();
            maxima = maxima === null ? pmd : maxima.map((value, i) => Math.max(value, pmd[i]));
            [frames.pmd, frames.ac, frames.residual, frames.background].forEach((texture) => texture.destroy());
            [buffers.temporalCompressed, buffers.meanImage, buffers.noiseVarianceImage].forEach((buffer) =>
                buffer.destroy()
            );
            onProgress?.(start + n, nFrames);
        }
        return { pmd: maxima };
    }
}
