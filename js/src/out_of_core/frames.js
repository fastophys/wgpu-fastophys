// The frames of an out-of-core compression whose V stays in its file, for the compression and demixing tabs of
// main.js, which have no Python version (the Python version reads V into memory for its views): frame t of masknmf's
// PMD array without rescaling, U V[:, t], and with signals of the out-of-core demixing (OutOfCoreSignalBuffers) of its
// AC, residual and fluctuating background arrays, from the row of V of frame t read from the file and the traces and
// the ring term of the frame from the memory of the page, and their max projections over all frames from V read in
// chunks, with the kernels of DemixingFrames.

import { CompressionBuffers } from "../compress/compression.js";
import { createBuffer, createEmptyBuffer, getDevice, roundUp, writeBuffer } from "../core/gpu.js";
import { DemixingFrames } from "../demix/frames.js";
import { SignalBuffers } from "../demix/hals.js";
import { OutOfCoreVChunks } from "./filters.js";

// the most bytes of V in a chunk of the max projections: OutOfCoreVChunks holds the rows of the file of V of the chunk,
// and for the V of the global signal filter also its V before the filter, beside V
const MAX_CHUNK_BYTES = 2 ** 26;

/**
 * Signals of the out-of-core demixing for the frames, the contours and the plots of the page: a SignalBuffers of their
 * footprints and of the ring term q0 (signalBuffers), with their traces and the q1 of the ring term in the memory of
 * the page, read through getTraceRows(first, last), [last - first, n_signals], and getQ1Rows(first, last), [last -
 * first, ringRankPadded], float32, a frame per row. source is the signals of OutOfCoreDemixer that they are, for its
 * demix and its custom initialization, or null for the signals of a pass, which OutOfCoreDemixer.getSignals gives.
 */
export class OutOfCoreSignalBuffers {
    constructor(signalBuffers, nFrames, getTraceRows, getQ1Rows = null, source = null) {
        this.signalBuffers = signalBuffers;
        this.nFrames = nFrames;
        this.getTraceRows = getTraceRows;
        this.getQ1Rows = getQ1Rows;
        this.source = source;
        // the buffer of the traces of the signals of getTraceBuffer
        this._traceBuffer = null;
    }

    /**
     * the signals of OutOfCoreDemixer, { aPixels, aSignals, aValues, nSignals, c }, without a ring term, on
     * compression, a CompressionBuffers of the field of view
     */
    static fromSignals(compression, signals, frameBatchSize) {
        const [height, width] = compression.fovShape;
        const signalBuffers = SignalBuffers.fromBuffers(
            compression,
            Uint32Array.from(signals.aPixels),
            Uint32Array.from(signals.aSignals),
            signals.nSignals,
            createBuffer(Float32Array.from(signals.aValues)),
            createEmptyBuffer(16 * signals.nSignals),
            createEmptyBuffer(4 * height * width),
            { frameBatchSize }
        );
        const { c, nSignals } = signals;
        const getTraceRows = (first, last) => {
            const rows = new Float32Array((last - first) * nSignals);
            for (let i = 0; i < nSignals; i++) {
                for (let t = first; t < last; t++) {
                    rows[(t - first) * nSignals + i] = c[i][t];
                }
            }
            return rows;
        };
        return new OutOfCoreSignalBuffers(signalBuffers, c[0]?.length ?? 0, getTraceRows, null, signals);
    }

    get nSignals() {
        return this.signalBuffers.nSignals;
    }

    get structures() {
        return this.signalBuffers.structures;
    }

    get buffers() {
        return this.signalBuffers.buffers;
    }

    get ringRank() {
        return this.signalBuffers.ringRank;
    }

    get ringRankPadded() {
        return this.signalBuffers.ringRankPadded;
    }

    getA() {
        return this.signalBuffers.getA();
    }

    getB() {
        return this.signalBuffers.getB();
    }

    /** the traces [n_frames, n_signals], float32 */
    getC() {
        return this.getTraceRows(0, this.nFrames);
    }

    /**
     * [a buffer of the traces of the signals indices [indices.length, n_frames rounded up to 4], the rows of the
     * signals in it], for the lines of the signal plots, until the next call
     */
    getTraceBuffer(indices) {
        const nFramesPadded = roundUp(this.nFrames, 4);
        const values = new Float32Array(Math.max(indices.length, 1) * nFramesPadded);
        const n = this.nSignals;
        const chunk = Math.max(1, Math.floor(2 ** 24 / n));
        for (let first = 0; first < this.nFrames; first += chunk) {
            const last = Math.min(first + chunk, this.nFrames);
            const rows = this.getTraceRows(first, last);
            indices.forEach((signal, i) => {
                for (let t = first; t < last; t++) {
                    values[i * nFramesPadded + t] = rows[(t - first) * n + signal];
                }
            });
        }
        this._traceBuffer?.destroy();
        this._traceBuffer = createBuffer(values);
        return [this._traceBuffer, Array.from(indices, (_, i) => i)];
    }

    /**
     * all traces in a buffer [n_signals, n_frames rounded up to 4], as the traces of SignalBuffers, for the
     * deconvolution; an error if they do not fit in one buffer of the device
     */
    getTracesBuffer() {
        const nFramesPadded = roundUp(this.nFrames, 4);
        const n = this.nSignals;
        const { maxBufferSize, maxStorageBufferBindingSize } = getDevice().limits;
        const bytes = 4 * n * nFramesPadded;
        if (bytes > Math.min(maxBufferSize, maxStorageBufferBindingSize)) {
            const gib = (value) => `${(value / 2 ** 30).toFixed(2)} GiB`;
            throw new Error(
                `the traces of ${n} signals of ${this.nFrames} frames need ${gib(bytes)} in one buffer, this browser ` +
                    `allows ${gib(Math.min(maxBufferSize, maxStorageBufferBindingSize))}`
            );
        }
        return createBuffer(this.getTracesTransposed());
    }

    /** the traces [n_signals, n_frames rounded up to 4], float32 */
    getTracesTransposed() {
        const nFramesPadded = roundUp(this.nFrames, 4);
        const n = this.nSignals;
        const values = new Float32Array(n * nFramesPadded);
        const chunk = Math.max(1, Math.floor(2 ** 24 / n));
        for (let first = 0; first < this.nFrames; first += chunk) {
            const last = Math.min(first + chunk, this.nFrames);
            const rows = this.getTraceRows(first, last);
            for (let t = first; t < last; t++) {
                for (let i = 0; i < n; i++) {
                    values[i * nFramesPadded + t] = rows[(t - first) * n + i];
                }
            }
        }
        return values;
    }
}

/**
 * The frames of compression, an OutOfCoreCompression with its vFile, into the r32float textures pmd, ac, residual and
 * background: show(t) reads the row of V of frame t and computes the frames, with signals (setSignals) from their
 * traces and ring term of the frame. buffers is a CompressionBuffers of U with V of one frame, which DemixingFrames
 * reads.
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
        [this.pmd, this.ac, this.residual, this.background] = [
            this._frames.pmd,
            this._frames.ac,
            this._frames.residual,
            this._frames.background,
        ];
        // the signals (OutOfCoreSignalBuffers or null), and the buffers of their traces [n_signals, 4] and of q1^T
        // [4, ring rank padded] of the frame of the textures, in its first column and row
        this._signals = null;
        this._frameC = null;
        this._frameQ1T = null;
        // the frame that the textures show, and the last one that show asked for while a row was read
        this._t = null;
        this._requested = null;
        this._showing = null;
    }

    /** the frame of the textures */
    get t() {
        return this._t;
    }

    /**
     * The signals of the AC and residual frames, an OutOfCoreSignalBuffers, null for no signals. Set the signals again
     * after their traces changed. Computes the frame again.
     */
    setSignals(signals) {
        this._signals = signals;
        this._frameC?.destroy();
        this._frameQ1T?.destroy();
        this._frameC = this._frameQ1T = null;
        if (signals === null) {
            this._frames.setSignals(null);
        } else {
            this._frameC = createEmptyBuffer(16 * signals.nSignals);
            this._frameQ1T = createEmptyBuffer(16 * Math.max(signals.ringRankPadded, 1));
            this._frames.setSignals(this._getFrameSignals(this._frameC, this._frameQ1T));
        }
        const t = this._t;
        this._t = null;
        return t === null ? Promise.resolve() : this.show(t);
    }

    /** the buffers of the signals with c and q1^T of the buffers c and q1T, as DemixingFrames reads them */
    _getFrameSignals(c, q1T) {
        const signals = this._signals;
        return {
            buffers: { ...signals.buffers, temporalDemixed: c, ringRightT: q1T },
            ringRankPadded: signals.getQ1Rows === null ? 0 : signals.ringRankPadded,
        };
    }

    /** frame t into the textures, once the reads of the frames asked for before it end */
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
                if (t !== this._t) {
                    const row = await this._compression.readV(t, t + 1);
                    // V [rank, 4] of the one frame of the buffers, the frame in the first column
                    const values = new Float32Array(4 * this._compression.rank);
                    row.forEach((value, j) => (values[4 * j] = value));
                    writeBuffer(this.buffers.temporalCompressed, values);
                    const signals = this._signals;
                    if (signals !== null) {
                        const c = new Float32Array(4 * signals.nSignals);
                        signals.getTraceRows(t, t + 1).forEach((value, i) => (c[4 * i] = value));
                        writeBuffer(this._frameC, c);
                        if (signals.getQ1Rows !== null && signals.ringRankPadded > 0) {
                            writeBuffer(this._frameQ1T, signals.getQ1Rows(t, t + 1));
                        }
                    }
                    this._frames.t = 0;
                    this._t = t;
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
     * The max projections, the largest value of each pixel over all frames, as DemixingFrames.computeMaxImages gives
     * them: { pmd } without signals, { ac, residual, background } with signals, Float32Arrays [height * width]. From
     * chunks of V of at most MAX_CHUNK_BYTES from the file, on the GPU (OutOfCoreVChunks), with the traces and q1 of
     * their frames, each through a DemixingFrames of its own, whose pipelines a chunk compiles again;
     * onProgress(frames, nFrames) after each chunk
     */
    async computeMaxImages(onProgress = null) {
        const compression = this._compression;
        const { nFrames, rank, meanImage, noiseStdImage } = compression;
        const signals = this._signals;
        const { limits } = getDevice();
        const bindingBytes = Math.min(limits.maxStorageBufferBindingSize, limits.maxBufferSize, MAX_CHUNK_BYTES);
        const rows = rank + (signals === null ? 0 : signals.nSignals);
        const chunk = Math.max(4, Math.floor(bindingBytes / (16 * rows)) * 4);
        const vChunks = new OutOfCoreVChunks();
        let maxima = null;
        for (let start = 0; start < nFrames; start += chunk) {
            const n = Math.min(chunk, nFrames - start);
            const nPadded = roundUp(n, 4);
            // V [rank, nPadded] of the frames of the chunk, 0 beyond them
            const temporal = createEmptyBuffer(4 * rank * nPadded);
            await vChunks.writeV(compression, start, n, temporal, nPadded);
            const buffers = this.buffers.withTemporal(temporal, meanImage, noiseStdImage, n);
            const frames = new DemixingFrames(buffers);
            const chunkBuffers = [temporal, buffers.meanImage, buffers.noiseVarianceImage];
            if (signals !== null) {
                const nSignals = signals.nSignals;
                const traceRows = signals.getTraceRows(start, start + n);
                const c = new Float32Array(nSignals * nPadded);
                for (let t = 0; t < n; t++) {
                    for (let i = 0; i < nSignals; i++) {
                        c[i * nPadded + t] = traceRows[t * nSignals + i];
                    }
                }
                const cBuffer = createBuffer(c);
                const rrp = Math.max(signals.ringRankPadded, 1);
                const q1T = new Float32Array(nPadded * rrp);
                if (signals.getQ1Rows !== null && signals.ringRankPadded > 0) {
                    q1T.set(signals.getQ1Rows(start, start + n));
                }
                const q1TBuffer = createBuffer(q1T);
                frames.setSignals(this._getFrameSignals(cBuffer, q1TBuffer));
                chunkBuffers.push(cBuffer, q1TBuffer);
            }
            const images = await frames.computeMaxImages();
            maxima =
                maxima === null
                    ? images
                    : Object.fromEntries(
                          Object.entries(images).map(([name, values]) => [
                              name,
                              values.map((value, i) => Math.max(value, maxima[name][i])),
                          ])
                      );
            [frames.pmd, frames.ac, frames.residual, frames.background].forEach((texture) => texture.destroy());
            chunkBuffers.forEach((buffer) => buffer.destroy());
            onProgress?.(start + n, nFrames);
        }
        vChunks.destroy();
        return maxima;
    }

    /** the current PMD frame [height * width], copied back from the GPU */
    getFrame() {
        return this._frames.getFrame();
    }
}
