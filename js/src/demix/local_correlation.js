// masknmf's local correlation image (get_local_correlation_structure) on the GPU, as
// python/w_fastophys/demix/_local_correlation.py: LocalCorrelationImage

import {
    GPUComputation,
    createBuffer,
    createEmptyBuffer,
    dispatchGrid,
    getDevice,
    getFittingConstant,
    nextPowerOfTwo,
    readBuffer,
    roundUp,
    setConstantsAndResources,
} from "../core/gpu.js";

// the WGSL files of LocalCorrelationImage, for preloadShaders
export const LOCAL_CORRELATION_SHADERS = [
    "neighbor_average.wgsl",
    "neighbor_correlations_bounds.wgsl",
    "reductions.wgsl",
    "residual_traces_bounds.wgsl",
    "subtract_ring.wgsl",
    "trace_statistics_workgroup.wgsl",
    "trace_statistics_workgroup_unrolled.wgsl",
];

const SIGNS = { unconstrained: 0, positive: 1, negative: 2 };

/**
 * masknmf's local correlation image (get_local_correlation_structure): the mean correlation of each pixel's residual
 * trace with those of the adjacent pixels, the traces thresholded at their median absolute deviation and normalized
 * with the robust noise term. Superpixel initialization finds its peaks, at the end of a pass it is the global
 * residual correlation image.
 *
 * Band by band, one row of cells at a time: the residual traces of the band (residual_traces_bounds.wgsl, with
 * V - q0 q1 from subtract_ring.wgsl in a buffer of the size of V for the call), detrended by a SplineDetrender if
 * given, the statistics of each trace (trace_statistics_workgroup.wgsl, which needs no subgroups) and the correlations
 * with the pixels to the left and above (neighbor_correlations_bounds.wgsl, the row above from the previous band), then
 * the means (neighbor_average.wgsl). A band is nCells[1] cells wide, its pixels outside the field of view have traces
 * of 0 and no correlations. At most getMaxFrames frames. Each band is a submission of its own, and the detrender of a
 * band several, of the traces of the measured time (SplineDetrender.nextSubmissionTraces), and in Safari each
 * submission waits until at most two are in flight (_submitAndWait): Windows resets the GPU when a submission runs for
 * 2 s, and Safari 27.2 lost the device when a submission waited 3 s behind the bands before it.
 */
export class LocalCorrelationImage extends GPUComputation {
    // the kernels of the residual traces of a band, of the statistics of the traces and of the correlations of adjacent
    // pixels, files of kernels/ without their extension, which a subclass can replace with kernels of the same values
    _residualTracesKernel = "residual_traces_bounds";
    _traceStatisticsKernel = "trace_statistics_workgroup";
    _neighborCorrelationsKernel = "neighbor_correlations_bounds";

    /**
     * the most frames of a trace that trace_statistics_workgroup.wgsl holds on the device: 8 vec4s of frames per
     * invocation of a workgroup
     */
    static getMaxFrames() {
        return 4 * 8 * getDevice().limits.maxComputeInvocationsPerWorkgroup;
    }

    /**
     * compression: CompressionBuffers. nFrameGroups: the frames of the correlations are split into this many groups,
     * summed by separate workgroups
     */
    constructor(compression, nFrameGroups = 8) {
        super();
        this._compression = compression;
        this._nGroups = nFrameGroups;
        const [height, width] = compression.fovShape;
        const nPixels = height * width;
        const maxFrames = LocalCorrelationImage.getMaxFrames();
        if (compression.nFramesPadded > maxFrames) {
            throw new Error(
                `trace_statistics_workgroup.wgsl holds at most ${maxFrames} frames per trace on this device, got ` +
                    `${compression.nFramesPadded}`
            );
        }

        // a band is a row of cells, whose last one can extend past the field of view
        const bandWidth = compression.nCells[1] * compression.cellSize;
        const nBandPixels = compression.cellSize * bandWidth;
        this._traces = createEmptyBuffer(4 * nBandPixels * compression.nFramesPadded);
        this._carryTraces = createEmptyBuffer(4 * bandWidth * compression.nFramesPadded);
        this._stats = createEmptyBuffer(16 * nBandPixels);
        this._carryStats = createEmptyBuffer(16 * bandWidth);
        this._partial = createEmptyBuffer(16 * nFrameGroups * nPixels);
        this._image = createEmptyBuffer(4 * nPixels);
        // the pixel-major view of a without signals
        this._noEntries = createBuffer(new Uint32Array(nPixels + 1));
    }

    /**
     * The local correlation image of the residual U V - a c^T - U q0 q1 of signals (SignalBuffers) with their ring
     * term, or of U V without signals, with masknmf's robust noise term noise (CorrelationImages.robustNoise), the
     * residual traces detrended by detrender (SplineDetrender) if given. A madThreshold of 0 keeps all frames whatever
     * the sign, as masknmf does. Resolves once the last band is submitted. onBand(done, nBands), if given, is called
     * once the GPU has run each band, without a wait for it: an error of onBand is ignored.
     */
    async compute(
        noise,
        { madThreshold = 1, sign = "unconstrained", signals = null, detrender = null, onBand = null } = {}
    ) {
        const comp = this._compression;
        if (!(sign in SIGNS)) {
            throw new Error(`sign must be one of ${Object.keys(SIGNS).join(", ")}, got: ${sign}`);
        }
        if (detrender !== null && detrender.nFrames !== comp.nFrames) {
            throw new Error(`the detrender is for ${detrender.nFrames} frames, not ${comp.nFrames}`);
        }
        const tiles = comp.spatialCompressed;
        const [height, width] = comp.fovShape;
        const cellSize = comp.cellSize;
        const [nCellsY, nCellsX] = comp.nCells;
        const n4 = comp.nFramesPadded / 4;
        const bandWidth = nCellsX * cellSize;
        const nBandPixels = cellSize * bandWidth;
        const signIndex = madThreshold !== 0 ? SIGNS[sign] : 0;

        let encoder = this._newEncoder();
        let v = comp.temporalCompressed;
        // the pixel-major view of a, a and c, those of no signals without signals
        const empty = this._noEntries;
        let [pixelPtr, pixelEntries, pixelSignals, aValues, c] = [empty, empty, empty, empty, empty];
        if (signals !== null) {
            const b = signals.buffers;
            [pixelPtr, pixelEntries, pixelSignals, aValues, c] = [
                b.pixelPtr,
                b.pixelEntries,
                b.pixelSignals,
                b.aValues,
                b.temporalDemixed,
            ];
            const rrp = signals.ringRankPadded;
            // V' = V - q0 q1 for the duration of the call
            if (rrp > 0) {
                v = createEmptyBuffer(16 * comp.rank * n4);
                const shader = this._shader("subtract_ring");
                setConstantsAndResources(
                    shader,
                    { rank: comp.rank, n4, ring_rank_padded: rrp },
                    { 0: comp.temporalCompressed, 1: b.ringLeft, 2: b.ringRight, 3: v }
                );
                shader.encode(encoder, Math.ceil(n4 / 256), Math.ceil(comp.rank / 8));
            }
        }

        // the band of each dispatch, and whether a band is above it
        const bands = Array.from({ length: nCellsY }, (_, band) => new Uint32Array([band, band > 0 ? 1 : 0, 0, 0]));
        const traces = this._shader(this._residualTracesKernel);
        setConstantsAndResources(
            traces,
            { cell_size: cellSize, n_cells_x: nCellsX, height, width, max_cell_cols: comp.maxCellCols, n4 },
            {
                0: tiles.cellColPtr,
                1: tiles.cellCols,
                2: tiles.tiles,
                3: v,
                4: pixelPtr,
                5: pixelEntries,
                6: pixelSignals,
                7: aValues,
                8: c,
                9: this._traces,
            }
        );
        traces.setUniform(10, bands);
        const statistics = this._shader(this._traceStatisticsKernel, null, { reductions: true });
        // invocations per trace, the smallest power of two of at least 64 with at most 8 vec4s of frames each
        const wgSize = Math.max(64, nextPowerOfTwo(Math.ceil(n4 / 8)));
        setConstantsAndResources(
            statistics,
            {
                wg_size: wgSize,
                n_frames: comp.nFrames,
                n4,
                n_slots: Math.ceil(n4 / wgSize),
                mad_threshold: madThreshold,
                sign: signIndex,
            },
            { 0: this._traces, 1: this._stats }
        );
        // T s^2 in float32, as masknmf computes it, passed as its bits
        const noiseTerm = new Float32Array([Math.fround(comp.nFrames) * Math.fround(Math.fround(noise) ** 2)]);
        statistics.setUniform(2, new Uint32Array([nBandPixels, new Uint32Array(noiseTerm.buffer)[0], 0, 0]));
        const correlations = this._shader(this._neighborCorrelationsKernel);
        const constants = {
            cell_size: cellSize,
            n_cells_x: nCellsX,
            height,
            width,
            n4,
            n_frames: comp.nFrames,
            group4: roundUp(Math.ceil(n4 / this._nGroups), 4),
            sign: signIndex,
        };
        // the vec4s of frames staged at once, as many as the workgroup memory of the device holds
        const chunks = Array.from({ length: 8 }, (_, i) => 8 - i);
        constants.chunk4 = getFittingConstant(`${this._neighborCorrelationsKernel}.wgsl`, constants, "chunk4", chunks);
        setConstantsAndResources(correlations, constants, {
            0: this._traces,
            1: this._carryTraces,
            2: this._stats,
            3: this._carryStats,
            4: this._partial,
        });
        correlations.setUniform(5, bands);

        const lastRow = (cellSize - 1) * bandWidth;
        // a submission per band, and the detrender of a band in submissions of its own of the measured time
        // (nextSubmissionTraces), in Safari each waiting until at most two are in flight: the driver resets the GPU
        // when a submission runs for seconds (the Radeon 780M after 10 s), Safari 27.2 when one waits about 3 s
        for (let band = 0; band < nCellsY; band++) {
            traces.encode(encoder, Math.ceil(n4 / 8), nCellsX, 1, band);
            if (detrender !== null) {
                for (let first = 0; first < nBandPixels; ) {
                    const last = Math.min(first + detrender.nextSubmissionTraces(), nBandPixels);
                    detrender.encode(encoder, this._traces, last, { firstTrace: first });
                    const waiting = this._submitAndWait(encoder, detrender.getSubmissionMeasure(last - first));
                    if (waiting !== null) {
                        await waiting;
                    }
                    encoder = this._newEncoder();
                    first = last;
                }
            }
            statistics.encode(encoder, ...dispatchGrid(nBandPixels));
            correlations.encode(encoder, this._nGroups, nCellsX, 1, band);
            // the band's last row for the next band
            encoder.copyBufferToBuffer(this._traces, 16 * lastRow * n4, this._carryTraces, 0, 16 * bandWidth * n4);
            encoder.copyBufferToBuffer(this._stats, 16 * lastRow, this._carryStats, 0, 16 * bandWidth);
            const waiting = this._submitAndWait(encoder);
            if (onBand !== null) {
                const done = band + 1;
                getDevice().queue.onSubmittedWorkDone().then(() => onBand(done, nCellsY)).catch(() => {});
            }
            if (waiting !== null) {
                await waiting;
            }
            encoder = this._newEncoder();
        }
        const average = this._shader("neighbor_average");
        setConstantsAndResources(
            average,
            { height, width, n_groups: this._nGroups },
            { 0: this._partial, 1: this._image }
        );
        average.encode(encoder, ...dispatchGrid(Math.ceil((height * width) / 256)));
        this._submit(encoder);
        // V', freed once the GPU has run the commands that read it
        if (v !== comp.temporalCompressed) {
            v.destroy();
        }
    }

    /** [height * width] the local correlation image of the last compute, copied back from the GPU */
    getImage() {
        const [height, width] = this._compression.fovShape;
        return readBuffer(this._image, Float32Array, height * width);
    }

    /** [n_pixels] the local correlation image of the last compute, pixels in row-major order */
    get image() {
        return this._image;
    }
}
