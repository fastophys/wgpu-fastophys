// masknmf's maximin spline detrending (MaximinSplineDetrend) on the GPU, see SplineDetrender, as
// python/w_fastophys/core/_detrend.py.

import {
    GPUComputation,
    TILE_WIDTH,
    createBuffer,
    createEmptyBuffer,
    dispatchGrid,
    getDevice,
    getSubmissionUnits,
    getTiledWidth,
    roundUp,
    setConstantsAndResources,
} from "./gpu.js";
import { getKernelConfig } from "./kernel_config.js";

// the WGSL files of SplineDetrender, for preloadShaders
export const DETRENDER_SHADERS = [
    "maximin.wgsl",
    "subtract_trend.wgsl",
    "subtract_trend_rows.wgsl",
    "spline_coefficients.wgsl",
    "spline_solve.wgsl",
];

// the floats of each of the two arrays of workgroup memory of maximin.wgsl at most, and at most what the workgroup
// memory of the device holds
export const SEGMENT_CAPACITY = 8000;
// the floats of each of these arrays are a multiple of this, 32 bytes: WebKit 27.2 zeroes each workgroup variable at
// the start of each workgroup with a loop over its bytes, which took up to 12 times as long on an Apple M4 for sizes
// that are not multiples of 32 bytes, and maximin.wgsl up to 7 times as long (164 ms instead of 29 ms)
export const CAPACITY_MULTIPLE = 8;
// the max size of the envelope of a batch of traces
export const MAX_ENVELOPE_BYTES = 2 ** 28;
// the most work of encode in one submission, traces x padded frames (getSubmissionTraces): 707 traces of 23,711 frames
// take 12.5 ms on the RTX A1000 and 18.4 ms on the Radeon 780M in the Python version. A submission that runs for seconds
// makes the driver reset the GPU (the Radeon 780M after 10 s)
const MAX_SUBMISSION_WORK = 2 ** 24;

/**
 * masknmf's B-spline basis (MaximinSplineDetrend._build_basis) at nFrames points from 0 to 1 by the functions that can
 * be nonzero at each frame, as scipy's BSpline evaluates them (its interval search and _deBoor_D) and as
 * get_spline_basis of the Python version: the first of them at each frame (first [nFrames]), their degree + 1 values
 * (values [nFrames, degree + 1], float64), and the number of functions nBasis
 */
export function buildBasis(nFrames, interiorKnots, degree) {
    const k = degree;
    const knots = [...Array(k + 1).fill(0), ...interiorKnots, ...Array(k + 1).fill(1)];
    const nBasis = knots.length - k - 1;
    const first = new Uint32Array(nFrames);
    const values = new Float64Array(nFrames * (k + 1));
    // np.linspace(0, 1, nFrames)
    const step = 1 / (nFrames - 1);
    const h = new Float64Array(k + 1);
    const hh = new Float64Array(k + 1);
    let interval = k;
    for (let j = 0; j < nFrames; j++) {
        const x = j === nFrames - 1 ? 1 : j * step;
        // knots[interval] <= x < knots[interval + 1], the last interval for x = 1
        while (interval < nBasis - 1 && x >= knots[interval + 1]) {
            interval++;
        }
        // the k + 1 B-splines that are nonzero on the interval
        h[0] = 1;
        for (let order = 1; order <= k; order++) {
            hh.set(h.subarray(0, order));
            h[0] = 0;
            for (let n = 1; n <= order; n++) {
                const xb = knots[interval + n];
                const xa = knots[interval + n - order];
                if (xb === xa) {
                    h[n] = 0;
                    continue;
                }
                const w = hh[n - 1] / (xb - xa);
                h[n - 1] += w * (xb - x);
                h[n] = w * (x - xa);
            }
        }
        first[j] = interval - k;
        values.set(h, j * (k + 1));
    }
    return { first, values, nBasis };
}

/**
 * masknmf's window, sigma and smoothing radius of MaximinSplineDetrend for nFrames frames, see get_maximin_sizes of
 * the Python version: the window made odd, and for recordings too short for them a smaller sigma and window, with
 * masknmf's warnings. Returns [window, sigma, radius].
 */
export function getMaximinSizes(nFrames, window, sigma, edgeMode) {
    let radius = Math.max(1, Math.trunc(3 * sigma));
    if (edgeMode === "mirror") {
        window = Math.min(window, nFrames);
        if (window % 2 === 0) {
            window += 1;
        }
        if (radius > nFrames - 1) {
            console.warn(
                `MaximinSplineDetrend: ${nFrames} frames is too short for sigma=${sigma}; using ` +
                    `sigma=${(nFrames - 1) / 3} (smoothing radius ${nFrames - 1} frames) instead.`
            );
            radius = nFrames - 1;
            sigma = radius / 3;
        }
        if (Math.floor(window / 2) > nFrames - 1) {
            window = 2 * (nFrames - 1) - 1;
            console.warn(
                `MaximinSplineDetrend: ${nFrames} frames is too short for the window; using a ${window}-frame ` +
                    "window instead."
            );
        }
        return [window, sigma, radius];
    }
    if (window % 2 === 0) {
        window += 1;
    }
    const maxPadding = nFrames - 1;
    if (radius > maxPadding - 2) {
        radius = maxPadding - 2;
        console.warn(
            `MaximinSplineDetrend: ${nFrames} frames is too short for sigma=${sigma}; using sigma=${radius / 3} ` +
                `(smoothing radius ${radius} frames) instead.`
        );
        sigma = radius / 3;
    }
    const maxWindow = 2 * Math.floor((maxPadding - radius) / 2) + 1;
    if (window > maxWindow) {
        console.warn(
            `MaximinSplineDetrend: ${nFrames} frames is too short for a ${window}-frame window; using a ` +
                `${maxWindow}-frame window instead.`
        );
        window = maxWindow;
    }
    return [window, sigma, radius];
}

/**
 * the weights of the value at frame 0 of the least squares line through frames 0:n of a trace, see get_line_anchor of
 * the Python version: (S2 - s S1) / (n S2 - S1^2), S1 and S2 the sums of s and s^2, in float64 rounded to float32
 */
export function getLineAnchor(n) {
    if (n === 1) {
        return new Float32Array([1]);
    }
    const s1 = (n * (n - 1)) / 2;
    const s2 = ((n - 1) * n * (2 * n - 1)) / 6;
    return Float32Array.from({ length: n }, (_, s) => (s2 - s * s1) / (n * s2 - s1 * s1));
}

/**
 * masknmf's interior knots of its pipelines' spline_detrender with knots dense at the start (geometric_knot_positions):
 * as fractions of the recording, the first firstSeconds in, each gap growth times the one before, at most
 * maxSpacingSeconds and at least 4 frames, none within 4 frames of the end
 */
export function getGeometricKnotPositions(nFrames, frameRate, firstSeconds, growth, maxSpacingSeconds) {
    const minGapSeconds = 4 / frameRate;
    const duration = nFrames / frameRate;
    let gap = Math.max(firstSeconds, minGapSeconds);
    let t = gap;
    const positions = [];
    while (t < duration - minGapSeconds) {
        positions.push(t / duration);
        gap = Math.min(Math.max(gap * growth, minGapSeconds), maxSpacingSeconds);
        t += gap;
    }
    return positions;
}

/**
 * the band of B^T B for spline_solve.wgsl, of the basis by the functions that can be nonzero at each frame (buildBasis,
 * degree 3): row i is (B^T B)[i][i], [i][i - 1], [i][i - 2], [i][i - 3], 0 beyond the matrix, summed in float64 over
 * the frames in order, then rounded to float32, as get_gram_band of the Python version
 */
function getGramBand(first, values, rank) {
    const band = new Float64Array(4 * rank);
    for (let t = 0; t < first.length; t++) {
        for (let a = 0; a < 4; a++) {
            for (let d = 0; d <= a; d++) {
                band[4 * (first[t] + a) + d] += values[4 * t + a] * values[4 * t + a - d];
            }
        }
    }
    return Float32Array.from(band);
}

/**
 * masknmf's MaximinSplineDetrend on the GPU: each trace minus the least squares fit of its lower envelope by a
 * B-spline basis, the envelope the rolling max of the rolling min over window frames of the trace smoothed by a
 * Gaussian of width sigma (maximin.wgsl). The Gaussian and the basis are masknmf's. The coefficients (B^T B)^-1 B^T y
 * of each envelope y are computed in float32 from the basis by its nonzero values: B^T y (spline_coefficients.wgsl),
 * then the two triangular solves with the Cholesky factor of the band of B^T B (spline_solve.wgsl), and one step of
 * iterative refinement, where masknmf multiplies y by the solve matrix (B^T B)^-1 B^T. subtract_trend.wgsl subtracts
 * the trend. The kernel config at its creation sets the segment length of maximin.wgsl, and selects the variant
 * subtract_trend_rows.wgsl (see kernel_config.js).
 */
export class SplineDetrender extends GPUComputation {
    /**
     * nFrames, numKnots, knotPositions, degree, window, sigma, edgeMode: masknmf's parameters of the same names, with
     * its smaller window and sigma for short recordings (see getMaximinSizes). edgeMode "line" pads each trace once by
     * point reflection about lines through its first and its last frames, see maximin.wgsl.
     */
    constructor(
        nFrames,
        { numKnots, knotPositions = null, degree = 3, window = 600, sigma = 10.0, edgeMode = "mirror" }
    ) {
        super();
        if (numKnots < 1) {
            throw new Error(`numKnots must be >= 1, got ${numKnots}`);
        }
        if (window < 3) {
            throw new Error(`window must be >= 3, got ${window}`);
        }
        if (sigma <= 0) {
            throw new Error(`sigma must be > 0, got ${sigma}`);
        }
        if (edgeMode !== "mirror" && edgeMode !== "line") {
            throw new Error(`edgeMode must be "mirror" or "line", got ${edgeMode}`);
        }
        if (nFrames < 4) {
            throw new Error(`MaximinSplineDetrend needs at least 4 frames, got ${nFrames}`);
        }
        if (degree !== 3) {
            throw new Error(`spline_solve.wgsl takes a basis of degree 3, got ${degree}`);
        }
        [window, sigma, this._radius] = getMaximinSizes(nFrames, window, sigma, edgeMode);
        this.window = window;
        this.edgeMode = edgeMode;
        this._halfWindow = Math.floor(window / 2);
        // with "line" edges the pad on each side of the traces, and the intercept weights of their lines
        this._padding = edgeMode === "line" ? 2 * this._halfWindow + this._radius : 0;
        this._nAnchor = edgeMode === "line" ? Math.max(1, Math.min(Math.max(2, this._halfWindow), nFrames)) : 1;
        this._anchor = createBuffer(getLineAnchor(this._nAnchor));
        const capacity = Math.min(SEGMENT_CAPACITY, Math.floor(getDevice().limits.maxComputeWorkgroupStorageSize / 8));
        this._maxCapacity = capacity;
        // the frames of a segment at most, the halos are 4 half windows and 2 Gaussian radii
        this._maxSegmentFrames = capacity - 4 * this._halfWindow - 2 * this._radius;
        if (this._maxSegmentFrames < 1) {
            throw new Error(
                `maximin.wgsl holds 4 half windows and 2 Gaussian radii of at most ${capacity} frames on this ` +
                    `device, got ${window} and ${2 * this._radius + 1} frames`
            );
        }
        this._nFrames = nFrames;
        this._nFramesPadded = roundUp(nFrames, 4);
        const config = getKernelConfig();
        // the segment length of maximin.wgsl and the largest extent of the stages of a segment, in rows and in tiles
        this._segments = new Map([false, true].map((tiled) => [tiled, this._getSegments(config, tiled)]));
        // traces in rows with 4 traces per invocation use subtract_trend_rows.wgsl, see encode
        this._subtractRows = config.subtractTrendTracesPerInvocation === 4;

        // masknmf's Gaussian in float32, computed in float64 (torch: float32), so up to float32 rounding
        const gauss = Float32Array.from(
            { length: 2 * this._radius + 1 },
            (_, i) => Math.exp(-((i - this._radius) ** 2) / (2 * sigma ** 2))
        );
        const total = gauss.reduce((sum, value) => Math.fround(sum + value), 0);
        this._weights = createBuffer(gauss.map((value) => value / total));

        // masknmf's basis by the 4 functions that can be nonzero at each frame (de Boor's algorithm), from first on
        const interiorKnots = knotPositions ?? Array.from({ length: numKnots }, (_, i) => (i + 1) * (1 / (numKnots + 1)));
        const { first, values, nBasis: rank } = buildBasis(nFrames, interiorKnots, degree);
        this._first = first;
        this._values = values;
        this._rank = rank;
        this._rank4 = roundUp(rank, 4);
        // the vec4 groups of the 4 functions of each frame, [first, last), and the basis at each frame in them, the
        // group first and the next one, 0 beyond the 4 functions: [n_frames, 2] vec4s, see subtract_trend.wgsl
        const frameGroups = new Uint32Array(2 * nFrames);
        const basis = new Float32Array(8 * nFrames);
        for (let t = 0; t < nFrames; t++) {
            frameGroups[2 * t] = Math.floor(first[t] / 4);
            frameGroups[2 * t + 1] = Math.floor((first[t] + 3) / 4) + 1;
            for (let a = 0; a < 4; a++) {
                basis[8 * t + (first[t] % 4) + a] = values[4 * t + a];
            }
        }
        this._frameGroups = createBuffer(frameGroups);
        this._basis = createBuffer(basis);
        // the support of each function, its first frame and the frame after its last, see spline_coefficients.wgsl
        const supports = new Uint32Array(2 * rank);
        for (let i = 0, start = 0, end = 0; i < rank; i++) {
            while (start < nFrames && first[start] + 3 < i) {
                start++;
            }
            while (end < nFrames && first[end] <= i) {
                end++;
            }
            supports[2 * i] = start;
            supports[2 * i + 1] = end;
        }
        this._supports = createBuffer(supports);
        // the blocks of 64 frames of spline_coefficients.wgsl, and the functions of a block at most, from the first of
        // the vec4 group of its first frame on
        this._nBlocks = Math.ceil(nFrames / 64);
        this._nSlots = 0;
        for (let b = 0; b < this._nBlocks; b++) {
            const end = Math.min(64 * b + 63, nFrames - 1);
            this._nSlots = Math.max(this._nSlots, first[end] + 4 - 4 * Math.floor(first[64 * b] / 4));
        }
        // the Cholesky factor of the band of B^T B in float32 on the GPU (spline_solve.wgsl), the band in float64
        const gramBand = createBuffer(getGramBand(first, values, rank));
        this._factor = createEmptyBuffer(16 * rank);
        const cholesky = this._shader("spline_solve", null, { entryPoint: "band_cholesky" });
        setConstantsAndResources(cholesky, { rank }, { 0: gramBand, 1: this._factor });
        const encoder = this._newEncoder();
        cholesky.encode(encoder, 1);
        this._submit(encoder);
        // freed once the GPU has run the commands that use it
        gramBand.destroy();
    }

    get splineRank() {
        return this._rank;
    }

    get nFrames() {
        return this._nFrames;
    }

    /**
     * the traces of a submission of encode: at most MAX_SUBMISSION_WORK of work, at least 64. The values of a trace do
     * not depend on the other traces, so the traces in chunks of it give the values of one call, bit for bit
     */
    getSubmissionTraces() {
        return Math.max(64, Math.floor(MAX_SUBMISSION_WORK / this._nFramesPadded));
    }

    /**
     * the traces of the next submission of encode: in Safari as many as take SUBMISSION_BUDGET_MS from submit to
     * completion at the time per unit of work measured for the submissions of the detrender (getSubmissionUnits,
     * getSubmissionMeasure), at least 64, at most getSubmissionTraces, which the other browsers take. Chunks of any
     * size give the values of one call, see getSubmissionTraces
     */
    nextSubmissionTraces() {
        const work = this._nFramesPadded;
        const units = getSubmissionUnits("detrender", this.getSubmissionTraces() * work, 64 * work);
        return Math.max(64, Math.floor(units / work));
    }

    /** the measure of a submission of nTraces traces of encode for submitCommands: traces x padded frames */
    getSubmissionMeasure(nTraces) {
        return ["detrender", nTraces * this._nFramesPadded];
    }

    /** [n_frames, spline_rank] float32 row-major, masknmf's basis, from the values of the functions of each frame */
    getBasis() {
        const basis = new Float32Array(this._nFrames * this._rank);
        for (let t = 0; t < this._nFrames; t++) {
            for (let a = 0; a < 4; a++) {
                basis[t * this._rank + this._first[t] + a] = this._values[4 * t + a];
            }
        }
        return basis;
    }

    /**
     * the envelopes of the last batch of encodeMaximin, [batch, n_frames_padded]; encode replaces them with their
     * residuals from the trend of the first solve
     */
    get envelope() {
        return this._buffers.get("envelope");
    }

    /** the segment length of maximin.wgsl for traces in tiles or in rows */
    getSegmentFrames(tiled) {
        return this._segments.get(tiled)[0];
    }

    /**
     * the segment length of maximin.wgsl in a layout, see KernelConfig.getSegmentFrames, and the floats of its arrays:
     * the largest extent of the stages of a segment (the trace, the smoothed trace and the padded rolling min, in the
     * trace extended by the pads of "line" edges), rounded up to a multiple of CAPACITY_MULTIPLE where the workgroup
     * memory holds it. Larger arrays give the same values
     */
    _getSegments(config, tiled) {
        const segmentFrames = config.getSegmentFrames(tiled, this.window, this._nFrames, this._maxSegmentFrames);
        const nExtended = this._nFrames + 2 * this._padding;
        const extent = Math.max(
            Math.min(nExtended, segmentFrames + 4 * this._halfWindow + 2 * this._radius),
            Math.min(nExtended, segmentFrames + 2 * this._halfWindow) + 2 * this._halfWindow
        );
        return [segmentFrames, Math.max(extent, Math.min(this._maxCapacity, roundUp(extent, CAPACITY_MULTIPLE)))];
    }

    /** the traces of a batch of encode: as many as their envelope fits in MAX_ENVELOPE_BYTES, whole rows when tiled */
    _getBatch(nTraces, tiledWidth) {
        const batch = Math.max(1, Math.min(nTraces, Math.floor(MAX_ENVELOPE_BYTES / (4 * this._nFramesPadded))));
        return tiledWidth === null ? batch : Math.max(1, Math.floor(batch / tiledWidth)) * tiledWidth;
    }

    /**
     * the bytes of the GPU buffers of encode for nTraces traces: the envelope, the coefficients, their corrections and
     * the partial sums of the blocks of a batch
     */
    getEncodeBytes(nTraces, tiledWidth = null) {
        const perTrace = this._nFramesPadded + 2 * this._rank4 + this._nBlocks * this._nSlots;
        return 4 * this._getBatch(nTraces, tiledWidth) * perTrace;
    }

    /** [n, first, 0, 0] for each batch of encode of the traces firstTrace:nTraces, the uniforms of its kernels */
    _getBatches(nTraces, tiledWidth, firstTrace = 0) {
        const batch = this._getBatch(nTraces - firstTrace, tiledWidth);
        const batches = [];
        for (let first = firstTrace; first < nTraces; first += batch) {
            batches.push(new Uint32Array([Math.min(batch, nTraces - first), first, 0, 0]));
        }
        return batches;
    }

    /** the layout constants of maximin.wgsl and subtract_trend.wgsl, for traces in rows or in tiles */
    static _getLayout(tiledWidth) {
        if (tiledWidth === null) {
            return { tiled: false };
        }
        return { tiled: true, width: tiledWidth, n_tiles: getTiledWidth(tiledWidth) / TILE_WIDTH };
    }

    /** maximin.wgsl for the batches of traces, into the buffer envelope */
    _setMaximin(traces, tiledWidth, batches, int16Values = false, offset = 0) {
        const [segmentFrames, capacity] = this._segments.get(tiledWidth !== null);
        const maximin = this._shader("maximin", `${tiledWidth} ${int16Values}`);
        setConstantsAndResources(
            maximin,
            {
                n_frames: this._nFrames,
                n_frames_padded: this._nFramesPadded,
                radius: this._radius,
                half_window: this._halfWindow,
                n_doublings: 31 - Math.clz32(this.window),
                segment_frames: segmentFrames,
                capacity,
                int16_values: int16Values,
                offset,
                line_edges: this.edgeMode === "line",
                padding: this._padding,
                n_anchor: this._nAnchor,
                ...SplineDetrender._getLayout(tiledWidth),
            },
            {
                0: traces,
                1: this._weights,
                2: this._buffer("envelope", 4 * batches[0][0] * this._nFramesPadded),
                4: this._anchor,
            }
        );
        maximin.setUniform(3, batches);
        return maximin;
    }

    /**
     * encodes the envelopes of encode alone (maximin.wgsl), batch after batch into the buffer envelope, so that the
     * tuner (tuning.js) can time them
     */
    encodeMaximin(encoder, traces, nTraces, { tiledWidth = null } = {}) {
        const batches = this._getBatches(nTraces, tiledWidth);
        const maximin = this._setMaximin(traces, tiledWidth, batches);
        const nSegments = Math.ceil(this._nFrames / this.getSegmentFrames(tiledWidth !== null));
        batches.forEach(([n], i) => maximin.encode(encoder, nSegments, ...dispatchGrid(n), i));
    }

    /**
     * Detrends nTraces traces in place, in rows [nTraces, n_frames_padded], or with tiledWidth the pixels in row-major
     * order of the rows of a movie in tiles (see TILE_WIDTH) of this width, nTraces a multiple of it. float32 traces,
     * or with int16Values (tiled only) int16 values two per u32 to which offset is added: the detrended values replace
     * them, rounded to int16, with no offset. Writes masknmf's coeffs transposed, [nTraces, roundUp(splineRank, 4)], to
     * coefficients if given, from its row coefficientsOffset on. In batches of traces whose envelope fits in
     * MAX_ENVELOPE_BYTES, whole rows of a tiled movie. Only the traces firstTrace:nTraces (firstTrace a multiple of
     * tiledWidth), the others and their coefficients left as they are.
     */
    encode(
        encoder,
        traces,
        nTraces,
        {
            tiledWidth = null,
            coefficients = null,
            coefficientsOffset = 0,
            firstTrace = 0,
            int16Values = false,
            offset = 0,
        } = {}
    ) {
        if (int16Values && tiledWidth === null) {
            throw new Error("int16 traces must be in tiles, give tiledWidth");
        }
        const rank4 = this._rank4;
        const nFrames = this._nFrames;
        const nFramesPadded = this._nFramesPadded;
        const batch = this._getBatch(nTraces - firstTrace, tiledWidth);
        const layout = SplineDetrender._getLayout(tiledWidth);
        let nBatchValues = batch * nFramesPadded;
        if (tiledWidth !== null) {
            nBatchValues = (batch / tiledWidth) * layout.n_tiles * TILE_WIDTH * nFrames;
        }
        const batches = this._getBatches(nTraces, tiledWidth, firstTrace);

        const envelope = this._buffer("envelope", 4 * batch * nFramesPadded);
        const batchCoefficients = this._buffer("coefficients", 4 * batch * rank4);
        const maximin = this._setMaximin(traces, tiledWidth, batches, int16Values, offset);
        // the coefficients: B^T y of each envelope by blocks of 64 frames and the solves in place, then one step of
        // iterative refinement: B^T (y - B c) in the same way, and the solutions added to the coefficients
        // (_setRightSides, spline_coefficients.wgsl, spline_solve.wgsl)
        const corrections = this._buffer("corrections", 4 * batch * rank4);
        const partials = this._buffer("partials", 4 * batch * this._nBlocks * this._nSlots);
        const encodeRightSides = this._setRightSides(envelope, partials, batchCoefficients, corrections, batches);
        const solveConstants = { rank: this._rank, rank4 };
        const solve = this._shader("spline_solve", null, { entryPoint: "band_solve_traces" });
        setConstantsAndResources(solve, solveConstants, { 1: this._factor, 2: batchCoefficients });
        const correct = this._shader("spline_solve", null, { entryPoint: "band_solve_corrections" });
        setConstantsAndResources(correct, solveConstants, { 1: this._factor, 2: corrections, 4: batchCoefficients });
        for (const shader of [solve, correct]) {
            shader.setUniform(3, batches);
        }
        const constants = { n_frames: nFrames, n_frames_padded: nFramesPadded, n_vec4: rank4 / 4 };
        const trendResources = { 1: batchCoefficients, 2: this._basis, 4: this._frameGroups };
        const rows = tiledWidth === null && this._subtractRows;
        const subtract = rows
            ? this._shader("subtract_trend_rows")
            : this._shader("subtract_trend", `${tiledWidth} ${int16Values}`);
        setConstantsAndResources(
            subtract,
            rows ? constants : { ...constants, ...layout, int16_values: int16Values, offset },
            { 0: traces, ...trendResources }
        );
        subtract.setUniform(3, batches);

        const nSegments = Math.ceil(nFrames / this.getSegmentFrames(tiledWidth !== null));
        batches.forEach(([n, first], i) => {
            maximin.encode(encoder, nSegments, ...dispatchGrid(n), i);
            encodeRightSides(encoder, i, n, false);
            solve.encode(encoder, ...dispatchGrid(Math.ceil(n / 256)), 1, i);
            encodeRightSides(encoder, i, n, true);
            correct.encode(encoder, ...dispatchGrid(Math.ceil(n / 256)), 1, i);
            // workgroups of 64 frames of 16 traces (subtract_trend_rows.wgsl), or of 256 values, or of 256 pairs of
            // int16 values
            const nGroups = rows
                ? Math.ceil(n / 16) * Math.ceil(nFrames / 64)
                : Math.ceil(nBatchValues / (int16Values ? 512 : 256));
            subtract.encode(encoder, ...dispatchGrid(nGroups), 1, i);
            if (coefficients !== null) {
                encoder.copyBufferToBuffer(
                    batchCoefficients,
                    0,
                    coefficients,
                    4 * (coefficientsOffset + first) * rank4,
                    4 * n * rank4
                );
            }
        });
    }

    /**
     * The kernels of the right-hand sides of the solves of encode for the batches of envelopes, as _set_right_sides of
     * the Python version. Returns a function of (encoder, i, n, refinement) that encodes the right-hand sides of batch
     * i of n envelopes y into coefficients, B^T y, or with refinement into corrections, B^T (y - B c), c the
     * coefficients of the first solve, after y - B c replaces y in the buffer envelope (subtract_trend.wgsl): the
     * partial sums of the blocks into partials (block_products of spline_coefficients.wgsl), then their sums
     * (block_sums)
     */
    _setRightSides(envelope, partials, coefficients, corrections, batches) {
        const nFrames = this._nFrames;
        const nFramesPadded = this._nFramesPadded;
        const rank4 = this._rank4;
        const productConstants = {
            rank: this._rank,
            rank4,
            n_frames: nFrames,
            n_frames_padded: nFramesPadded,
            n_slots: this._nSlots,
        };
        const productResources = { 0: envelope, 1: this._basis, 2: this._frameGroups, 6: partials };
        const products = this._shader("spline_coefficients", null, { entryPoint: "block_products" });
        setConstantsAndResources(products, productConstants, productResources);
        const sumResources = { 2: this._frameGroups, 3: this._supports, 6: partials };
        const sums = this._shader("spline_coefficients", "coefficients", { entryPoint: "block_sums" });
        setConstantsAndResources(sums, productConstants, { ...sumResources, 5: coefficients });
        const correctionSums = this._shader("spline_coefficients", "corrections", { entryPoint: "block_sums" });
        setConstantsAndResources(correctionSums, productConstants, { ...sumResources, 5: corrections });
        for (const shader of [products, sums, correctionSums]) {
            shader.setUniform(4, batches);
        }
        const constants = { n_frames: nFrames, n_frames_padded: nFramesPadded, n_vec4: rank4 / 4 };
        const trendResources = { 1: coefficients, 2: this._basis, 4: this._frameGroups };
        // y - B c of the envelopes, in rows from the first row of the buffer envelope: [n, 0, 0, 0] for each batch
        const residuals = this._shader(this._subtractRows ? "subtract_trend_rows" : "subtract_trend", "envelope");
        const residualConstants = this._subtractRows ? constants : { ...constants, tiled: false };
        setConstantsAndResources(residuals, residualConstants, { 0: envelope, ...trendResources });
        residuals.setUniform(3, batches.map(([n]) => new Uint32Array([n, 0, 0, 0])));

        return (encoder, i, n, refinement) => {
            if (refinement) {
                // workgroups of 64 frames of 16 traces (subtract_trend_rows.wgsl), or of 256 values
                const nResidualGroups = this._subtractRows
                    ? Math.ceil(n / 16) * Math.ceil(nFrames / 64)
                    : Math.ceil((n * nFramesPadded) / 256);
                residuals.encode(encoder, ...dispatchGrid(nResidualGroups), 1, i);
            }
            products.encode(encoder, ...dispatchGrid(Math.ceil((n * this._nBlocks * this._nSlots) / 256)), 1, i);
            const sumGrid = dispatchGrid(Math.ceil((n * rank4) / 256));
            (refinement ? correctionSums : sums).encode(encoder, ...sumGrid, 1, i);
        };
    }
}
