// The frames of the demixing viewer, as DemixingFrames of python/w_uphoria/demix/_viz.py: frame t of masknmf's PMD, AC,
// residual and fluctuating background arrays without rescaling, computed by demixing_frames_bounds.wgsl into textures
// from the cell tiles of U and from V (CompressionBuffers of compression.js) and from the buffers of the signals
// (SignalBuffers of hals.js). The Python version has no fluctuating background frame.

import {
    createEmptyBuffer,
    createTexture,
    getDevice,
    loadShader,
    pollUntil,
    roundUp,
    setConstantsAndResources,
} from "../core/gpu.js";

// the WGSL files of DemixingFrames, for preloadShaders
export const DEMIXING_FRAMES_SHADERS = ["demixing_frames_bounds.wgsl", "ring_frame.wgsl"];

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
        this._demixingFrames = loadShader("demixing_frames_bounds.wgsl");
        setConstantsAndResources(
            this._demixingFrames,
            {
                cell_size: compression.cellSize,
                n_cells_x: compression.nCells[1],
                height: compression.fovShape[0],
                width: compression.fovShape[1],
                n_frames_padded: compression.nFramesPadded,
                max_cell_cols: compression.maxCellCols,
            },
            {
                0: tiles.cellColPtr,
                1: tiles.cellCols,
                2: tiles.tiles,
                3: compression.temporalCompressed,
                5: this._x,
                12: this.pmd,
                13: this.ac,
                14: this.residual,
                15: this.background,
            }
        );

        // a without entries and b = 0, the buffers for no signals
        this._noSignals = {
            pixelPtr: createEmptyBuffer(4 * (height * width + 1)),
            pixelEntries: createEmptyBuffer(0),
            pixelSignals: createEmptyBuffer(0),
            aValues: createEmptyBuffer(0),
            temporalDemixed: createEmptyBuffer(0),
            b: createEmptyBuffer(4 * height * width),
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
        setConstantsAndResources(
            this._demixingFrames,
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

        this._ringRankPadded = signals === null ? 0 : signals.ringRankPadded;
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
