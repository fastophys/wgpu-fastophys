// The frames of the demixing viewer, as DemixingFrames of python/w_fastophys/demix/_viz.py: frame t of masknmf's PMD,
// AC, residual and fluctuating background arrays without rescaling, computed by demixing_frames_bounds.wgsl into
// textures from the cell tiles of U and from V (CompressionBuffers of compression.js) and from the buffers of the
// signals (SignalBuffers of hals.js). The Python version has no fluctuating background frame.

import {
    createEmptyBuffer,
    createTexture,
    dispatchGrid,
    getDevice,
    getSubmissionUnits,
    loadShader,
    pollUntil,
    readBuffers,
    roundUp,
    setConstantsAndResources,
    submitCommands,
    waitForQueue,
} from "../core/gpu.js";

// the WGSL files of DemixingFrames, for preloadShaders
export const DEMIXING_FRAMES_SHADERS = ["demixing_frames_bounds.wgsl", "ring_frame.wgsl"];
// the frames of a dispatch of computeMaxImages, a multiple of the 16 frames of a group of pmd_frames_max and of the 8
// of demixing_frames_max, and the most dispatches of one of its submissions
const FRAMES_PER_DISPATCH = 64;
const MAX_PROJECTION_DISPATCHES = 16;

/**
 * Frame t of masknmf's PMD, AC, residual and fluctuating background arrays without rescaling, U V[:, t], a c[t],
 * U V[:, t] - U q0 q1[:, t] - a c[t] - b and U q0 q1[:, t], computed into the r32float textures pmd, ac, residual and
 * background, which the viewer shows.
 */
export class DemixingFrames {
    /** compression: CompressionBuffers */
    constructor(compression) {
        const [height, width] = compression.fovShape;
        this._compression = compression;
        [this.pmd, this.ac, this.residual, this.background] = [0, 1, 2, 3].map(() =>
            createTexture({
                size: [width, height],
                format: "r32float",
                usage: GPUTextureUsage.STORAGE_BINDING | GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.COPY_SRC,
            })
        );

        // the ring term of the frame on the columns of U, 0 without a ring term
        this._x = createEmptyBuffer(4 * compression.rank);
        this._ringFrame = loadShader("ring_frame.wgsl");
        setConstantsAndResources(this._ringFrame, { rank: compression.rank }, { 3: this._x });

        const tiles = compression.spatialCompressed;
        const constants = {
            cell_size: compression.cellSize,
            n_cells_x: compression.nCells[1],
            height: compression.fovShape[0],
            width: compression.fovShape[1],
            n_frames_padded: compression.nFramesPadded,
            max_cell_cols: compression.maxCellCols,
        };
        const compressionResources = {
            0: tiles.cellColPtr,
            1: tiles.cellCols,
            2: tiles.tiles,
            3: compression.temporalCompressed,
        };
        this._demixingFrames = loadShader("demixing_frames_bounds.wgsl");
        setConstantsAndResources(this._demixingFrames, constants, {
            ...compressionResources,
            5: this._x,
            12: this.pmd,
            13: this.ac,
            14: this.residual,
            15: this.background,
        });
        // the shaders of computeMaxImages, with their uniforms of a row per dispatch of a submission
        const projectionConstants = { ...constants, rank: compression.rank, frames_per_dispatch: FRAMES_PER_DISPATCH };
        this._pmdMax = loadShader("demixing_frames_bounds.wgsl", { entryPoint: "pmd_frames_max" });
        setConstantsAndResources(this._pmdMax, projectionConstants, compressionResources);
        this._signalsMax = loadShader("demixing_frames_bounds.wgsl", { entryPoint: "demixing_frames_max" });
        setConstantsAndResources(this._signalsMax, projectionConstants, compressionResources);
        this._ringFrames = loadShader("demixing_frames_bounds.wgsl", { entryPoint: "ring_frames" });
        setConstantsAndResources(this._ringFrames, projectionConstants, {});

        // a without entries, b = 0 and no ring term, the buffers for no signals
        this._noSignals = {
            pixelPtr: createEmptyBuffer(4 * (height * width + 1)),
            pixelEntries: createEmptyBuffer(0),
            pixelSignals: createEmptyBuffer(0),
            aValues: createEmptyBuffer(0),
            temporalDemixed: createEmptyBuffer(0),
            b: createEmptyBuffer(4 * height * width),
            ringLeft: createEmptyBuffer(16),
            ringRightT: createEmptyBuffer(16),
        };

        this._t = 0;
        this.setSignals(null);
    }

    /**
     * The signals (SignalBuffers) of the AC and residual frames, null for no signals. Their buffers are read when a
     * frame is computed, set the signals again after they changed. Computes frame t again.
     */
    setSignals(signals) {
        const b = signals === null ? this._noSignals : signals.buffers;
        this._hasSignals = signals !== null;
        for (const shader of [this._demixingFrames, this._signalsMax]) {
            setConstantsAndResources(
                shader,
                {},
                {
                    6: b.pixelPtr,
                    7: b.pixelEntries,
                    8: b.pixelSignals,
                    9: b.aValues,
                    10: b.temporalDemixed,
                    11: b.b,
                }
            );
        }

        this._ringRankPadded = signals === null ? 0 : signals.ringRankPadded;
        const ring = this._ringRankPadded > 0 ? b : this._noSignals;
        setConstantsAndResources(this._ringFrames, {}, { 17: ring.ringLeft, 18: ring.ringRightT });
        if (this._ringRankPadded > 0) {
            setConstantsAndResources(this._ringFrame, {}, { 0: b.ringLeft, 1: b.ringRightT });
        } else {
            const device = getDevice();
            const encoder = device.createCommandEncoder();
            encoder.clearBuffer(this._x);
            device.queue.submit([encoder.finish()]);
        }
        this._computeFrame();
    }

    /** get or set the frame index */
    get t() {
        return this._t;
    }

    set t(value) {
        this._t = value;
        this._computeFrame();
    }

    /** min and max of the PMD frames over nSamples frames spread across the movie, then frame 0 again */
    async computeVminVmax(nSamples = 10) {
        let vmin = Infinity;
        let vmax = -Infinity;
        const nFrames = this._compression.nFrames;
        for (let i = 0; i < nSamples; i++) {
            this.t = Math.trunc(i * ((nFrames - 1) / (nSamples - 1)));
            for (const value of await this.getFrame()) {
                vmin = Math.min(vmin, value);
                vmax = Math.max(vmax, value);
            }
        }
        this.t = 0;
        return [vmin, vmax];
    }

    /**
     * The max projections, the largest value of each pixel over all frames, computed as the frames of the viewer
     * (demixing_frames_bounds.wgsl). Without signals, of the PMD frames (pmd_frames_max): { pmd }. With signals, of the
     * AC, residual and fluctuating background frames (demixing_frames_max, after ring_frames for the ring term of its
     * frames): { ac, residual, background }. Float32Arrays [height * width]. FRAMES_PER_DISPATCH frames per dispatch,
     * in submissions of at most MAX_PROJECTION_DISPATCHES dispatches (getSubmissionUnits), one in flight while the next
     * is recorded; onProgress(frames, nFrames) after each.
     */
    async computeMaxImages(onProgress = null) {
        const device = getDevice();
        const comp = this._compression;
        const [height, width] = comp.fovShape;
        const nPixels = height * width;
        const { nFrames, rank } = comp;
        const [nCellsY, nCellsX] = comp.nCells;
        const names = this._hasSignals ? ["ac", "residual", "background"] : ["pmd"];
        const shader = this._hasSignals ? this._signalsMax : this._pmdMax;
        const maxima = createEmptyBuffer(4 * names.length * nPixels);
        shader.setResource(16, maxima);
        // the ring term of the frames of a dispatch, which stays 0 without a ring term
        const ring = this._hasSignals && this._ringRankPadded > 0;
        const xFrames = this._hasSignals ? createEmptyBuffer(4 * rank * FRAMES_PER_DISPATCH) : null;
        if (xFrames !== null) {
            shader.setResource(20, xFrames);
            this._ringFrames.setResource(20, xFrames);
        }
        const ringGrid = dispatchGrid(Math.ceil((rank * FRAMES_PER_DISPATCH) / 256));
        // the uniforms of dispatch d: its first frame, the last frame of the movie, its groups of 8 or 16 frames,
        // whether it writes maxima, and the ring rank
        const nDispatches = Math.ceil(nFrames / FRAMES_PER_DISPATCH);
        const nGroups = FRAMES_PER_DISPATCH / (this._hasSignals ? 8 : 16);
        const getBatch = (d) =>
            new Uint32Array([
                d * FRAMES_PER_DISPATCH,
                nFrames - 1,
                nGroups,
                d === 0 ? 1 : 0,
                this._ringRankPadded / 4,
                0,
                0,
                0,
            ]);
        const kind = `max projections ${names.join(" ")} ${height} ${width}`;
        // the completion of the submission before, and the frames up to its last one
        let previous = null;
        let previousStop = 0;
        for (let start = 0; start < nDispatches; ) {
            const n = Math.min(getSubmissionUnits(kind, MAX_PROJECTION_DISPATCHES), nDispatches - start);
            // a row of the uniforms per dispatch, MAX_PROJECTION_DISPATCHES rows for each submission so that the bind
            // groups stay
            const rows = Array.from({ length: MAX_PROJECTION_DISPATCHES }, (_, i) =>
                getBatch(start + Math.min(i, n - 1))
            );
            shader.setUniform(19, rows);
            if (ring) {
                this._ringFrames.setUniform(19, rows);
            }
            const encoder = device.createCommandEncoder();
            const pass = encoder.beginComputePass();
            for (let i = 0; i < n; i++) {
                if (ring) {
                    this._ringFrames.encodeInPass(pass, ...ringGrid, 1, i);
                }
                shader.encodeInPass(pass, nCellsX, nCellsY, 1, i);
            }
            pass.end();
            submitCommands([encoder.finish()], [kind, n]);
            const completed = device.queue.onSubmittedWorkDone();
            start += n;
            if (previous !== null) {
                await pollUntil(previous);
                onProgress?.(previousStop, nFrames);
            }
            await waitForQueue();
            [previous, previousStop] = [completed, Math.min(FRAMES_PER_DISPATCH * start, nFrames)];
        }
        const [values] = await readBuffers([[maxima, Float32Array, names.length * nPixels]]);
        maxima.destroy();
        xFrames?.destroy();
        onProgress?.(nFrames, nFrames);
        return Object.fromEntries(names.map((name, j) => [name, values.subarray(j * nPixels, (j + 1) * nPixels)]));
    }

    /** frame t into the textures */
    _computeFrame() {
        const device = getDevice();
        const comp = this._compression;
        const encoder = device.createCommandEncoder();
        if (this._ringRankPadded > 0) {
            this._ringFrame.setUniform(2, new Uint32Array([this._t, this._ringRankPadded / 4]));
            this._ringFrame.encode(encoder, Math.ceil(comp.rank / 256));
        }
        this._demixingFrames.setUniform(4, new Uint32Array([this._t]));
        const [nCellsY, nCellsX] = comp.nCells;
        this._demixingFrames.encode(encoder, nCellsX, nCellsY);
        device.queue.submit([encoder.finish()]);
    }

    /** the current PMD frame [height * width], copied back from the GPU */
    async getFrame() {
        const device = getDevice();
        const [height, width] = this._compression.fovShape;
        // rows of the copy at a multiple of 256 bytes
        const bytesPerRow = roundUp(4 * width, 256);
        const staging = device.createBuffer({
            size: bytesPerRow * height,
            usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST,
        });
        const encoder = device.createCommandEncoder();
        encoder.copyTextureToBuffer({ texture: this.pmd }, { buffer: staging, bytesPerRow }, [width, height]);
        device.queue.submit([encoder.finish()]);
        await pollUntil(staging.mapAsync(GPUMapMode.READ));
        const mapped = new Float32Array(staging.getMappedRange());
        const frame = new Float32Array(height * width);
        for (let y = 0; y < height; y++) {
            frame.set(mapped.subarray((y * bytesPerRow) / 4, (y * bytesPerRow) / 4 + width), y * width);
        }
        staging.destroy();
        return frame;
    }
}
