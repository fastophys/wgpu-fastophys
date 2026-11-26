// The frames of the compression viewer, as MotionCorrectedFrames of python/w_uphoria/motion_correct/_viz.py: frame t
// of a raw movie motion corrected on the GPU (MotionCorrection of motion_correction.js).

import {
    createEmptyBuffer,
    createTexture,
    getDevice,
    getTiledWidth,
    loadShader,
    readBuffer,
    setConstantsAndResources,
} from "../core/gpu.js";
import { MOTION_CORRECTION_SHADERS, MotionCorrection } from "./motion_correction.js";

// the WGSL files of MotionCorrectedFrames, with those of its MotionCorrection, for preloadShaders
export const MOTION_CORRECTED_FRAMES_SHADERS = ["frame_texture.wgsl", ...MOTION_CORRECTION_SHADERS];

/**
 * Frame t of a raw movie motion corrected on the GPU, as MotionCorrectedFrames of
 * python/w_uphoria/motion_correct/_viz.py: masknmf's motion corrected frame of the shifts of a motion correction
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
