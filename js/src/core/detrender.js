// masknmf's maximin spline detrending (MaximinSplineDetrend) on the GPU, see SplineDetrender, as
// python/w_uphoria/core/_detrend.py.

import {
    GPUComputation,
    TILE_WIDTH,
    computeSplitK,
    createBuffer,
    createEmptyBuffer,
    dispatchGrid,
    getDevice,
    getSubmissionUnits,
    getTiledWidth,
    loadShader,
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
    "transpose.wgsl",
    "gemm_nt.wgsl",
];

// the floats of each of the two arrays of workgroup memory of maximin.wgsl at most, and at most what the workgroup
// memory of the device holds
const SEGMENT_CAPACITY = 8000;
// the floats of each of these arrays are a multiple of this, 32 bytes: WebKit 27.2 zeroes each workgroup variable at
// the start of each workgroup with a loop over its bytes, which took up to 12 times as long on an Apple M4 for sizes
// that are not multiples of 32 bytes, and maximin.wgsl up to 7 times as long (164 ms instead of 29 ms)
const CAPACITY_MULTIPLE = 8;
// the max size of the envelope of a batch of traces
export const MAX_ENVELOPE_BYTES = 2 ** 28;
// the most work of encode in one submission, traces x padded frames x spline rank (getSubmissionTraces): about 0.15 s
// on an RTX A1000. A submission that runs for seconds makes the driver reset the GPU (the Radeon 780M after 10 s)
const MAX_SUBMISSION_WORK = 2 ** 32;

/**
 * masknmf's B-spline basis (MaximinSplineDetrend._build_basis) at nFrames points from 0 to 1, [nFrames, nBasis]
 * row-major, as scipy's BSpline evaluates it (its interval search and _deBoor_D)
 */
export function buildBasis(nFrames, interiorKnots, degree) {
    const k = degree;
    const knots = [...Array(k + 1).fill(0), ...interiorKnots, ...Array(k + 1).fill(1)];
    const nBasis = knots.length - k - 1;
    const basis = new Float64Array(nFrames * nBasis);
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
        for (let n = 0; n <= k; n++) {
            basis[j * nBasis + interval - k + n] = h[n];
        }
    }
    return { basis, nBasis };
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
 * the vec4s of basis4 [nVec4, nFrames, 4] that are not zero at each frame t, [first, last) at 2 t and 2 t + 1, see
 * subtract_trend.wgsl: [0, 0) for a frame without one
 */
function getFrameGroups(basis4, nFrames, nVec4) {
    const groups = new Uint32Array(2 * nFrames);
    for (let t = 0; t < nFrames; t++) {
        let first = nVec4;
        let last = 0;
        for (let k = 0; k < nVec4; k++) {
            const i = 4 * (k * nFrames + t);
            if (basis4[i] !== 0 || basis4[i + 1] !== 0 || basis4[i + 2] !== 0 || basis4[i + 3] !== 0) {
                first = Math.min(first, k);
                last = k + 1;
            }
        }
        groups[2 * t] = Math.min(first, last);
        groups[2 * t + 1] = last;
    }
    return groups;
}

/**
 * the band of B^T B for spline_solve.wgsl, of the basis [nFrames, rank] (row-major, float64, degree 3) whose vec4s that
 * are not zero frameGroups gives (getFrameGroups): row i is (B^T B)[i][i], [i][i - 1], [i][i - 2], [i][i - 3], 0 beyond
 * the matrix, summed in float64 over the frames in order, then rounded to float32. At most 4 consecutive functions of
 * the basis are not zero at a frame
 */
function getGramBand(basis, nFrames, rank, frameGroups) {
    const band = new Float64Array(4 * rank);
    for (let t = 0; t < nFrames; t++) {
        const row = t * rank;
        let first = 4 * frameGroups[2 * t];
        while (first < rank && basis[row + first] === 0) {
            first++;
        }
        for (let i = first; i < Math.min(rank, first + 4); i++) {
            for (let d = 0; d <= i - first; d++) {
                band[4 * i + d] += basis[row + i] * basis[row + i - d];
            }
        }
    }
    return Float32Array.from(band);
}

/**
 * masknmf's MaximinSplineDetrend on the GPU: each trace minus the least squares fit of its lower envelope by a
 * B-spline basis, the envelope the rolling max of the rolling min over window frames of the trace smoothed by a
 * Gaussian of width sigma (maximin.wgsl). The Gaussian and the basis are masknmf's, the solve matrix (B^T B)^-1 B^T
 * is computed in float32 as masknmf computes it, by a Cholesky factorization of the band of B^T B on the GPU
 * (spline_solve.wgsl). The coefficients are a GEMM of the envelope with the solve matrix,
 * subtract_trend.wgsl subtracts the trend. The kernel config at its creation sets the segment length of maximin.wgsl,
 * and selects the variants spline_coefficients.wgsl and subtract_trend_rows.wgsl (see kernel_config.js).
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
        // the coefficients with spline_coefficients.wgsl instead of the GEMM, see encode
        this._coefficientsTwoPasses = config.splineTwoPasses;

        // masknmf's Gaussian in float32, computed in float64 (torch: float32), so up to float32 rounding
        const gauss = Float32Array.from(
            { length: 2 * this._radius + 1 },
            (_, i) => Math.exp(-((i - this._radius) ** 2) / (2 * sigma ** 2))
        );
        const total = gauss.reduce((sum, value) => Math.fround(sum + value), 0);
        this._weights = createBuffer(gauss.map((value) => value / total));

        // masknmf's basis and the solve matrix [rank4, n_frames_padded], zero beyond the basis. The basis as the vec4s
        // of subtract_trend.wgsl [rank4 / 4, n_frames, 4]: those of a vec4 index for consecutive frames next to each
        // other
        const interiorKnots = knotPositions ?? Array.from({ length: numKnots }, (_, i) => (i + 1) * (1 / (numKnots + 1)));
        const { basis, nBasis: rank } = buildBasis(nFrames, interiorKnots, degree);
        this._basis = Float32Array.from(basis);
        this._rank = rank;
        this._rank4 = roundUp(rank, 4);
        const basis4 = new Float32Array(nFrames * this._rank4);
        for (let t = 0; t < nFrames; t++) {
            for (let i = 0; i < rank; i++) {
                basis4[(Math.floor(i / 4) * nFrames + t) * 4 + (i % 4)] = this._basis[t * rank + i];
            }
        }
        this._basis4 = createBuffer(basis4);
        const frameGroups = getFrameGroups(basis4, nFrames, this._rank4 / 4);
        this._frameGroups = createBuffer(frameGroups);
        // the solve matrix from the Cholesky factorization of the band of B^T B in float32 on the GPU, as masknmf
        // computes it in float32 (spline_solve.wgsl), and for spline_coefficients.wgsl transposed, [n_frames_padded,
        // rank4]
        const gramBand = createBuffer(getGramBand(basis, nFrames, rank, frameGroups));
        const factor = createEmptyBuffer(16 * rank);
        const [rank4, nFramesPadded] = [this._rank4, this._nFramesPadded];
        this._solve = createEmptyBuffer(4 * rank4 * nFramesPadded);
        const constants = { rank, n_frames: nFrames, n_frames_padded: nFramesPadded };
        const cholesky = this._shader("spline_solve", null, { entryPoint: "band_cholesky" });
        setConstantsAndResources(cholesky, constants, { 0: gramBand, 1: factor });
        const solve = this._shader("spline_solve", null, { entryPoint: "band_solve" });
        setConstantsAndResources(solve, constants, {
            1: factor,
            2: this._basis4,
            3: this._frameGroups,
            4: this._solve,
        });
        const encoder = this._newEncoder();
        cholesky.encode(encoder, 1);
        solve.encode(encoder, ...dispatchGrid(Math.ceil(nFrames / 256)));
        if (this._coefficientsTwoPasses) {
            this._solveT = createEmptyBuffer(4 * nFramesPadded * rank4);
            this._encodeTranspose(encoder, "solve", this._solve, rank4, nFramesPadded, this._solveT, rank4);
            this._splinePartials = loadShader("spline_coefficients.wgsl", { entryPoint: "spline_partials" });
            this._splineSum = loadShader("spline_coefficients.wgsl", { entryPoint: "spline_sum" });
        }
        this._submit(encoder);
        // freed once the GPU has run the commands that use them
        gramBand.destroy();
        factor.destroy();
    }

    get splineRank() {
        return this._rank;
    }

    /**
     * the traces of a submission of encode: at most MAX_SUBMISSION_WORK of work, at least 64. Its splits of the frames
     * do not depend on the number of traces, so the traces in chunks of it give the values of one call, bit for bit
     */
    getSubmissionTraces() {
        return Math.max(64, Math.floor(MAX_SUBMISSION_WORK / (this._nFramesPadded * this._rank)));
    }

    /**
     * the traces of the next submission of encode: as many as take SUBMISSION_BUDGET_MS from submit to completion at
     * the time per unit of work measured for the submissions of the detrender (getSubmissionUnits,
     * getSubmissionMeasure), at least 64, at most getSubmissionTraces. Chunks of any size give the values of one call,
     * see getSubmissionTraces
     */
    nextSubmissionTraces() {
        const work = this._nFramesPadded * this._rank;
        const units = getSubmissionUnits("detrender", this.getSubmissionTraces() * work, 64 * work);
        return Math.max(64, Math.floor(units / work));
    }

    /** the measure of a submission of nTraces traces of encode for submitCommands: traces x padded frames x rank */
    getSubmissionMeasure(nTraces) {
        return ["detrender", nTraces * this._nFramesPadded * this._rank];
    }

    /** [n_frames, spline_rank] float32, masknmf's basis */
    get basis() {
        return this._basis;
    }

    /** the envelopes of the last batch of encode or encodeMaximin, [batch, n_frames_padded] */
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
     * the bytes of the GPU buffers of encode for nTraces traces: the envelope and the coefficients of a batch, and the
     * partial coefficients of its splits, of spline_coefficients.wgsl or of the GEMM
     */
    getEncodeBytes(nTraces, tiledWidth = null) {
        const batch = this._getBatch(nTraces, tiledWidth);
        const nFramesPadded = this._nFramesPadded;
        const [nSplits] = computeSplitK(batch, this._rank4, nFramesPadded, 512, Math.floor(nFramesPadded / 256));
        return 4 * batch * (nFramesPadded + this._rank4) + 4 * nSplits * batch * this._rank4;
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
        // the shortest splits of the frames that the GEMM takes, sums of 256 frames or more: the solve matrix's rows
        // change sign, the sums cancel
        let gemm = null;
        let nSplits = 0;
        if (this._coefficientsTwoPasses) {
            // spline_coefficients.wgsl with the splits of the GEMM: the partial values of all splits, then their sums
            let kPerSplit;
            [nSplits, kPerSplit] = computeSplitK(batch, rank4, nFramesPadded, 512, Math.floor(nFramesPadded / 256));
            const partial = this._buffer("coefficient_partials", 4 * nSplits * batch * rank4);
            const coefficientConstants = {
                K: nFramesPadded,
                lda: nFramesPadded,
                n4: rank4 / 4,
                k_per_split: kPerSplit,
                n_splits: nSplits,
            };
            setConstantsAndResources(this._splinePartials, coefficientConstants, {
                0: envelope,
                1: this._solveT,
                2: partial,
            });
            setConstantsAndResources(this._splineSum, coefficientConstants, { 2: partial, 3: batchCoefficients });
            this._splinePartials.setUniform(4, batches);
            this._splineSum.setUniform(4, batches);
        } else {
            // all splits in one dispatch and their sums by gemm_nt_reduce, the sums of accumulateSplits in the same
            // order: one dispatch per split had a few workgroups each, 92 dispatches of 12 at 23,712 frames, rank 246
            // and 736 traces
            gemm = this._gemm("coefficients", { nSplits: Math.floor(nFramesPadded / 256) });
            gemm.setArguments(envelope, this._solve, batchCoefficients, batch, rank4, nFramesPadded);
        }
        const constants = { n_frames: nFrames, n_frames_padded: nFramesPadded, n_vec4: rank4 / 4 };
        const rows = tiledWidth === null && this._subtractRows;
        const subtract = rows
            ? this._shader("subtract_trend_rows")
            : this._shader("subtract_trend", `${tiledWidth} ${int16Values}`);
        setConstantsAndResources(
            subtract,
            rows ? constants : { ...constants, ...layout, int16_values: int16Values, offset },
            { 0: traces, 1: batchCoefficients, 2: this._basis4, 4: this._frameGroups }
        );
        subtract.setUniform(3, batches);

        const nSegments = Math.ceil(nFrames / this.getSegmentFrames(tiledWidth !== null));
        batches.forEach(([n, first], i) => {
            maximin.encode(encoder, nSegments, ...dispatchGrid(n), i);
            if (this._coefficientsTwoPasses) {
                const nValues = (n * rank4) / 4;
                this._splinePartials.encode(encoder, ...dispatchGrid(Math.ceil((nSplits * nValues) / 256)), 1, i);
                this._splineSum.encode(encoder, ...dispatchGrid(Math.ceil(nValues / 256)), 1, i);
            } else {
                gemm.encode(encoder);
            }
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
}
