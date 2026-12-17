// The frames of the compression viewer, as MotionCorrectedFrames of python/w_fastophys/motion_correct/_viz.py: frame t
// of a raw movie motion corrected on the GPU (MotionCorrection of motion_correction.js). Also, for the tab of the
// motion correction, the frames highpassed as the one-photon motion correction highpasses them (HighpassedFrames) and
// the rolling mean of the raw, the motion corrected and the highpassed frames (RollingFrames), which the Python version
// does not have.

import {
    GPUComputation,
    createBuffer,
    createEmptyBuffer,
    createTexture,
    getDevice,
    getTiledWidth,
    loadShader,
    readBuffer,
    setConstantsAndResources,
    writeBuffer,
} from "../core/gpu.js";
import {
    MOTION_CORRECTION_SHADERS,
    MotionCorrection,
    RAW_FORMATS,
    getHighpassTaps,
    getRawBytes,
} from "./motion_correction.js";

// the WGSL files of MotionCorrectedFrames, HighpassedFrames and RollingFrames, with those of their MotionCorrection,
// for preloadShaders
export const MOTION_CORRECTED_FRAMES_SHADERS = [
    ...new Set(["frame_texture.wgsl", "highpass_frames.wgsl", ...MOTION_CORRECTION_SHADERS]),
];

/**
 * Frame t of a raw movie motion corrected on the GPU, as MotionCorrectedFrames of
 * python/w_fastophys/motion_correct/_viz.py: masknmf's motion corrected frame of the shifts of a motion correction
 * (MotionCorrection.correctFrames), computed into the r32float texture frame, which the viewer shows.
 */
export class MotionCorrectedFrames {
    /** movie: a raw movie, motionCorrection: its shifts, the result of motionCorrect or loadMotionCorrection */
    constructor(movie, motionCorrection) {
        const { nFrames, height, width } = movie;
        this._nFrames = nFrames;
        this._fovShape = [height, width];
        this._correction = new MotionCorrection(movie, motionCorrection);
        // the corrected frame in tiles, its rows getTiledWidth(width) values apart
        this._frame = createEmptyBuffer(4 * height * getTiledWidth(width));
        this.frame = createTexture({
            size: [width, height],
            format: "r32float",
            usage: GPUTextureUsage.STORAGE_BINDING | GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.COPY_SRC,
        });
        this._frameTexture = loadShader("frame_texture.wgsl");
        setConstantsAndResources(
            this._frameTexture,
            { stride: getTiledWidth(width) },
            { 0: this._frame, 1: this.frame }
        );
        this._t = 0;
    }

    /** the index of the frame in the texture */
    get t() {
        return this._t;
    }

    /** frame t into the texture, from its raw frame */
    async computeFrame(t) {
        const device = getDevice();
        const [height, width] = this._fovShape;
        this._t = t;
        await this._correction.correctFrames(this._frame, [t, t + 1]);
        const encoder = device.createCommandEncoder();
        this._frameTexture.encode(encoder, Math.ceil(width / 16), Math.ceil(height / 16));
        device.queue.submit([encoder.finish()]);
    }

    /** min and max over nSamples frames spread across the movie, then frame 0 again */
    async computeVminVmax(nSamples = 10) {
        let vmin = Infinity;
        let vmax = -Infinity;
        for (let i = 0; i < nSamples; i++) {
            await this.computeFrame(Math.trunc(i * ((this._nFrames - 1) / (nSamples - 1))));
            for (const value of await this.getFrame()) {
                vmin = Math.min(vmin, value);
                vmax = Math.max(vmax, value);
            }
        }
        await this.computeFrame(0);
        return [vmin, vmax];
    }

    /** the current frame [height * width], copied back from the GPU */
    async getFrame() {
        const [height, width] = this._fovShape;
        const tiledWidth = getTiledWidth(width);
        const tiled = await readBuffer(this._frame, Float32Array, height * tiledWidth);
        const frame = new Float32Array(height * width);
        for (let y = 0; y < height; y++) {
            frame.set(tiled.subarray(y * tiledWidth, y * tiledWidth + width), y * width);
        }
        return frame;
    }
}

/**
 * Frames of a raw movie highpassed as masknmf highpasses the frames of the template and of the shifts of its one-photon
 * motion correction (_highpass_relu): masknmf's highpass kernel of sigma (getHighpassTaps) with reflect padding, the
 * values below 0 set to 0, by highpass_frames.wgsl, the kernel of the motion correction. For the tab of the motion
 * correction: frame t into the r32float texture frame, and the highpassed frames of the rolling mean (RollingFrames).
 */
export class HighpassedFrames {
    /** movie: a raw movie of 8-bit or 16-bit integers, sigma: masknmf's reference_highpass_sigma */
    constructor(movie, sigma) {
        const { height, width, dtype } = movie;
        const { radius, taps } = getHighpassTaps(sigma);
        if (Math.min(height, width) <= radius) {
            throw new Error(`the highpass kernel of sigma ${sigma} needs frames of more than ${radius} pixels`);
        }
        this._movie = movie;
        this.sigma = sigma;
        // the raw frame as the GPU reads it (getRawBytes), the taps of the kernel, and the highpassed values
        const [bits, signed] = RAW_FORMATS[dtype];
        this._raw = createEmptyBuffer((bits / 8) * height * width);
        this._taps = createBuffer(taps);
        this.values = createEmptyBuffer(4 * height * width);
        this._highpass = loadShader("highpass_frames.wgsl");
        setConstantsAndResources(
            this._highpass,
            {
                height,
                width,
                raw_unsigned: !signed,
                raw_bits: bits,
                radius,
                n_taps: taps.length / 4,
            },
            { 0: this._raw, 1: this._taps, 2: this.values }
        );
        this._highpass.setUniform(3, new Uint32Array([1, 0, height, 0]));
        this.frame = createTexture({
            size: [width, height],
            format: "r32float",
            usage: GPUTextureUsage.STORAGE_BINDING | GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.COPY_SRC,
        });
        this._frameTexture = loadShader("frame_texture.wgsl");
        setConstantsAndResources(this._frameTexture, { stride: width }, { 0: this.values, 1: this.frame });
        this._t = -1;
    }

    /** frees the buffers and the texture now */
    destroy() {
        for (const resource of [this._raw, this._taps, this.values, this.frame]) {
            resource.destroy();
        }
    }

    /** the index of the frame in the texture, -1 for none */
    get t() {
        return this._t;
    }

    /**
     * writes rawFrame, the raw values of a frame as readRowsPerFrame gives them, and encodes its highpassed values into
     * the buffer values
     */
    encodeFrame(encoder, rawFrame) {
        const pieces = getRawBytes(rawFrame);
        const bytes = new Uint8Array(pieces.reduce((total, piece) => total + piece.length, 0));
        let offset = 0;
        for (const piece of pieces) {
            bytes.set(piece, offset);
            offset += piece.length;
        }
        writeBuffer(this._raw, bytes);
        const { height, width } = this._movie;
        this._highpass.encode(encoder, Math.ceil(width / 16), Math.ceil(height / 16), 1);
    }

    /** highpassed frame t into the texture, from its raw frame */
    async computeFrame(t) {
        const device = getDevice();
        const { height, width } = this._movie;
        const [rawFrame] = await this._movie.readRowsPerFrame(t, t + 1, 0, height);
        const encoder = device.createCommandEncoder();
        this.encodeFrame(encoder, rawFrame);
        this._frameTexture.encode(encoder, Math.ceil(width / 16), Math.ceil(height / 16));
        device.queue.submit([encoder.finish()]);
        this._t = t;
    }

    /** min and max over nSamples highpassed frames spread across the movie */
    async computeVminVmax(nSamples = 10) {
        const { nFrames, height, width } = this._movie;
        let vmin = Infinity;
        let vmax = -Infinity;
        for (let i = 0; i < nSamples; i++) {
            await this.computeFrame(Math.trunc(i * ((nFrames - 1) / (nSamples - 1))));
            for (const value of await readBuffer(this.values, Float32Array, height * width)) {
                vmin = Math.min(vmin, value);
                vmax = Math.max(vmax, value);
            }
        }
        return [vmin, vmax];
    }
}

/**
 * The rolling mean of the frames of a window around frame t of a raw movie, of their motion corrected frames and of
 * their highpassed frames, for the tab of the motion correction: the window frames around t, an odd number, clipped to
 * the frames of the movie. Caches of window slots on the GPU hold the raw frames as float32 values, their motion
 * corrected frames and their highpassed frames, frame f in slot f % window: a window that moves by one frame reads one
 * raw frame from the file, once, and corrects it (MotionCorrection.correctRawFrame) and highpasses it
 * (HighpassedFrames.encodeFrame) from that read. frame_mean_texture of frame_texture.wgsl writes the mean of the slots
 * of the window into a texture of each.
 */
export class RollingFrames extends GPUComputation {
    /**
     * movie: a raw movie; motionCorrection: its shifts, the result of motionCorrect or loadMotionCorrection, or null;
     * highpassed: the HighpassedFrames of the movie, or null; window: the frames of a mean, odd
     */
    constructor(movie, motionCorrection, highpassed, window) {
        super();
        const { height, width } = movie;
        const tiledWidth = getTiledWidth(width);
        this._movie = movie;
        this.motionCorrection = motionCorrection;
        this.highpassed = highpassed;
        this.window = window;
        // the frame in each slot, -1 for none
        this._slotFrames = new Int32Array(window).fill(-1);
        // the raw frames, row by row, with a motion correction the corrected frames in tiles, rows tiledWidth values
        // apart, and one corrected frame, and the highpassed frames row by row; the mean of each by its texture
        this._buffer("raw", 4 * window * height * width);
        this._buffer("slots", 4 * window);
        this._means = { raw: this._createMean("raw", width, height * width) };
        this._correction = null;
        if (motionCorrection !== null) {
            this._correction = new MotionCorrection(movie, motionCorrection);
            this._buffer("corrected", 4 * window * height * tiledWidth);
            this._buffer("frame", 4 * height * tiledWidth);
            this._means.corrected = this._createMean("corrected", tiledWidth, height * tiledWidth);
        }
        if (highpassed !== null) {
            this._buffer("highpassed", 4 * window * height * width);
            this._means.highpassed = this._createMean("highpassed", width, height * width);
        }
    }

    /** frees the caches and the buffers of the motion correction now */
    destroy() {
        this._correction?.destroy();
        super.destroy();
    }

    /**
     * The means of the frames of the window of frame t into textures { raw, corrected, highpassed }: of the raw frames,
     * with a motion correction of their motion corrected frames, and with HighpassedFrames of their highpassed frames,
     * r32float textures of the size of a frame with STORAGE_BINDING. Reads the frames of the window that no slot holds,
     * in runs of consecutive frames.
     */
    async show(t, textures) {
        const device = getDevice();
        const { nFrames, height, width } = this._movie;
        const half = (this.window - 1) / 2;
        const [first, last] = [Math.max(0, t - half), Math.min(nFrames, t + half + 1)];
        const missing = [];
        for (let f = first; f < last; f++) {
            if (this._slotFrames[f % this.window] !== f) {
                missing.push(f);
            }
        }
        for (let i = 0; i < missing.length; ) {
            let j = i + 1;
            while (j < missing.length && missing[j] === missing[j - 1] + 1) {
                j++;
            }
            const frames = await this._movie.readRowsPerFrame(missing[i], missing[j - 1] + 1, 0, height);
            for (const [k, rawFrame] of frames.entries()) {
                await this._store(missing[i] + k, rawFrame);
            }
            i = j;
        }
        const slots = Uint32Array.from({ length: last - first }, (_, i) => (first + i) % this.window);
        writeBuffer(this._buffers.get("slots"), slots);
        const encoder = device.createCommandEncoder();
        for (const [name, shader] of Object.entries(this._means)) {
            shader.setResource(1, textures[name]);
            shader.setUniform(3, new Uint32Array([last - first, 0, 0, 0]));
            shader.encode(encoder, Math.ceil(width / 16), Math.ceil(height / 16));
        }
        device.queue.submit([encoder.finish()]);
    }

    /** frame_mean_texture of the cache name, its rows stride values apart and its slots slotSize values apart */
    _createMean(name, stride, slotSize) {
        const shader = this._shader("frame_texture", name, { entryPoint: "frame_mean_texture" });
        const resources = { 0: this._buffers.get(name), 2: this._buffers.get("slots") };
        setConstantsAndResources(shader, { stride, slot_size: slotSize }, resources);
        return shader;
    }

    /** frame f into its slots from rawFrame, its raw values: as float32 values, motion corrected and highpassed */
    async _store(f, rawFrame) {
        const device = getDevice();
        const { height, width } = this._movie;
        const slot = f % this.window;
        writeBuffer(this._buffers.get("raw"), Float32Array.from(rawFrame), 4 * slot * height * width);
        if (this._correction !== null) {
            const frame = this._buffers.get("frame");
            await this._correction.correctRawFrame(rawFrame, f, frame);
            const frameBytes = 4 * height * getTiledWidth(width);
            const encoder = device.createCommandEncoder();
            encoder.copyBufferToBuffer(frame, 0, this._buffers.get("corrected"), slot * frameBytes, frameBytes);
            device.queue.submit([encoder.finish()]);
        }
        if (this.highpassed !== null) {
            const frameBytes = 4 * height * width;
            const encoder = device.createCommandEncoder();
            this.highpassed.encodeFrame(encoder, rawFrame);
            const cache = this._buffers.get("highpassed");
            encoder.copyBufferToBuffer(this.highpassed.values, 0, cache, slot * frameBytes, frameBytes);
            device.queue.submit([encoder.finish()]);
        }
        this._slotFrames[slot] = f;
    }
}
