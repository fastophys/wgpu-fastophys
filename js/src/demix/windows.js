// masknmf's local correlation image of a movie in windows of frames that overlap by half, for the demixers: the largest
// value of each pixel over the local correlation images of the windows, each as the Demixer computes it for a movie of
// the frames of the window, as demix/_windows.py of the Python version.

import { getEntryGroups } from "../core/arrays.js";
import { GPUComputation, createEmptyBuffer, roundUp, setConstantsAndResources } from "../core/gpu.js";
import { CorrelationImages } from "./correlation.js";
import { SignalBuffers } from "./hals.js";

export const WINDOWS_SHADERS = ["out_of_core/subtract_ring.wgsl"];

// the frames of the windows of the local correlation images of the demixers, which overlap by half, and without a given
// window the most frames of a movie whose image is that of all its frames: windows cost 1.5 to 2 times that image, and
// help only for neurons that are active in a small part of a long movie
export const WINDOW_FRAMES = 10000;
export const WINDOW_THRESHOLD_FRAMES = 20000;

/**
 * the frames of the windows of the local correlation images of a movie of nFrames frames: windowFrames if given, else
 * WINDOW_FRAMES for a movie of more than WINDOW_THRESHOLD_FRAMES frames, else all frames; at most nFrames. As
 * get_window_frames of the Python version.
 */
export function getWindowFrames(nFrames, windowFrames = null) {
    windowFrames ??= nFrames > WINDOW_THRESHOLD_FRAMES ? WINDOW_FRAMES : nFrames;
    return Math.min(windowFrames, nFrames);
}

/**
 * the first frames of the windows of windowFrames frames every windowFrames / 2 frames, the last one ending at the last
 * frame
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

/**
 * [report(done, nWindows), stop()] for onProgress(what, done, total) of an initialization, or [null, stop] without it:
 * report gives onProgress the progress of the windows of its local correlation image, "local correlation image, window
 * i of n", until stop(), as the GPU can report a band after the image is read
 */
export function getWindowReport(onProgress) {
    let stopped = false;
    const stop = () => (stopped = true);
    if (onProgress === null) {
        return [null, stop];
    }
    const report = (done, nWindows) => {
        if (!stopped) {
            const window = Math.min(Math.floor(done) + 1, nWindows);
            onProgress(`local correlation image, window ${window} of ${nWindows}`, done, nWindows);
        }
    };
    return [report, stop];
}

/**
 * The largest value of each pixel over masknmf's local correlation images of U V, or of the residual U V - a c^T -
 * U q0 q1 of signals, in windows of windowFrames frames every windowFrames / 2 frames, the last one ending at the last
 * frame (getWindowStarts): each as the Demixer computes it for a movie of the frames of the window, with the robust
 * noise term of these frames (CorrelationImages). The movie of a window, U of spatial with V of its frames, and its
 * local correlation image (LocalClass) are made at the first image and kept, and so is the robust noise term of each
 * window. With a ring term, V - q0 q1 of the window replaces V in its buffer (out_of_core/subtract_ring.wgsl, the sums
 * of subtract_ring.wgsl in the GPU memory), and the local correlation image is that of the signals without the ring
 * term. As WindowedCorrelationImage of the Python version.
 */
export class WindowedCorrelationImage extends GPUComputation {
    /**
     * spatial: the CompressionBuffers of U and its local projector, for the movies of the windows (withTemporal).
     * meanImage, noiseImage: the images [height * width] of these movies, as withTemporal takes them. nFrames: the
     * frames of the movie. windowFrames: the frames of a window, at most nFrames. LocalClass: LocalCorrelationImage, or
     * a subclass of its values. frameBatchSize: masknmf's frame_batch_size, for the signals on the movie of a window
     */
    constructor(spatial, meanImage, noiseImage, nFrames, windowFrames, LocalClass, frameBatchSize) {
        super();
        this._spatial = spatial;
        this._meanImage = meanImage;
        this._noiseImage = noiseImage;
        this.nFrames = nFrames;
        this.windowFrames = windowFrames;
        this._LocalClass = LocalClass;
        this._frameBatchSize = frameBatchSize;
        // the movie of a window and its local correlation image, made at the first image, and the robust noise term of
        // each window by its first frame
        this.movie = null;
        this.local = null;
        this._noise = new Map();
    }

    /**
     * The image [height * width] of the residual of signals, or of U V without signals, with madThreshold and sign, the
     * traces detrended by detrender, a SplineDetrender of windowFrames frames, if given. For the window from frame
     * first, writeV(first, v) writes V of its frames into v [rank, windowFrames rounded up to 4]; with signals,
     * writeC(first, c) writes their c of these frames into c [nSignals, windowFrames rounded up to 4]; with a ring
     * term, writeQ1(first, q1) writes q1 of these frames into q1 [ring rank padded, windowFrames rounded up to 4]; each
     * 0 beyond the frames, and each may return a promise. onProgress(done, nWindows), if given, is called at the start
     * of each window and once the GPU has run each band of its image (LocalCorrelationImage.compute), with done the
     * windows done, the part of the bands of the current window included.
     */
    async compute(
        { writeV, writeC, writeQ1 },
        { madThreshold = 1, sign = "unconstrained", signals = null, detrender = null, onProgress = null } = {}
    ) {
        const spatial = this._spatial;
        const rank = spatial.rank;
        const [height, width] = spatial.fovShape;
        const window = this.windowFrames;
        const nFramesPadded = roundUp(window, 4);
        if (this.local === null) {
            const vBuffer = createEmptyBuffer(4 * rank * nFramesPadded);
            this.movie = spatial.withTemporal(vBuffer, this._meanImage, this._noiseImage, window);
            this.local = new this._LocalClass(this.movie);
        }
        const [movie, local] = [this.movie, this.local];
        const vBuffer = movie.temporalCompressed;
        let windowSignals = null;
        let subtract = null;
        let windowQ1 = null;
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
                const rrp = signals.ringRankPadded;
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
        const starts = getWindowStarts(this.nFrames, window);
        // the windows done so far: a band can report after the start of the next window
        let done = 0;
        const report = (value) => {
            done = Math.max(done, value);
            onProgress?.(done, starts.length);
        };
        for (const [index, first] of starts.entries()) {
            report(index);
            await writeV(first, vBuffer);
            if (!this._noise.has(first)) {
                const correlation = await CorrelationImages.create(movie);
                this._noise.set(first, correlation.robustNoise);
                correlation.destroy();
            }
            if (windowSignals !== null) {
                await writeC(first, windowSignals.buffers.temporalDemixed);
            }
            if (subtract !== null) {
                await writeQ1(first, windowQ1);
                const encoder = this._newEncoder();
                // workgroups of 256 vec4s of frames of 8 rows
                subtract.encode(encoder, Math.ceil(nFramesPadded / 4 / 256), Math.ceil(rank / 8));
                this._submit(encoder);
            }
            await local.compute(this._noise.get(first), {
                madThreshold,
                sign,
                signals: windowSignals,
                detrender,
                onBand: onProgress === null ? null : (band, nBands) => report(index + band / nBands),
            });
            const windowImage = await local.getImage();
            windowImage.forEach((value, p) => (image[p] = Math.max(image[p], value)));
        }
        return image;
    }

    /**
     * frees V and the images of the movie of a window, the buffers of its local correlation image and the buffers by
     * name now
     */
    destroy() {
        if (this.local !== null) {
            this.local.destroy();
            this.movie.temporalCompressed.destroy();
            this.movie.meanImage.destroy();
            this.movie.noiseVarianceImage.destroy();
        }
        this.movie = this.local = null;
        super.destroy();
    }
}
