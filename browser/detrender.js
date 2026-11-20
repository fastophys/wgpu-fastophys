// masknmf's maximin spline detrending (MaximinSplineDetrend) on the GPU, see SplineDetrender, as project/_detrend.py.
// The solve matrix is computed with ml-matrix, loaded by index.html as the global mlMatrix.

import {
    GPUComputation,
    TILE_WIDTH,
    createBuffer,
    dispatchGrid,
    getTiledWidth,
    roundUp,
    setConstantsAndResources,
} from "./gpu.js";

// the WGSL files of SplineDetrender, for preloadShaders
export const DETRENDER_SHADERS = ["maximin.wgsl", "subtract_trend.wgsl", "gemm_nt.wgsl"];

// the floats of each of the two arrays of workgroup memory of maximin.wgsl at most
const SEGMENT_CAPACITY = 8000;
// the frames of a segment of maximin.wgsl at most: shorter segments need less workgroup memory, so that more
// workgroups run at once, but recompute more of their halos. 1536 was the fastest on the 780M for windows of 221 and
// 441 frames
const MAX_SEGMENT_FRAMES = 1536;
// the max size of the envelope of a batch of traces
const MAX_ENVELOPE_BYTES = 2 ** 28;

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
 * masknmf's MaximinSplineDetrend on the GPU: each trace minus the least squares fit of its lower envelope by a
 * B-spline basis, the envelope the rolling max of the rolling min over window frames of the trace smoothed by a
 * Gaussian of width sigma (maximin.wgsl). The Gaussian and the basis are masknmf's, the solve matrix (B^T B)^-1 B^T
 * is computed in float64 (masknmf: float32). The coefficients are a GEMM of the envelope with the solve matrix,
 * subtract_trend.wgsl subtracts the trend.
 */
export class SplineDetrender extends GPUComputation {
    /** nFrames, numKnots, knotPositions, degree, window, sigma: masknmf's parameters of the same names */
    constructor(nFrames, { numKnots, knotPositions = null, degree = 3, window = 600, sigma = 10.0 }) {
        super();
        if (numKnots < 1) {
            throw new Error(`numKnots must be >= 1, got ${numKnots}`);
        }
        if (window < 3) {
            throw new Error(`window must be >= 3, got ${window}`);
        }
        // a recording shorter than the window is one window
        window = Math.min(window, nFrames);
        if (window % 2 === 0) {
            window += 1;
        }
        if (sigma <= 0) {
            throw new Error(`sigma must be > 0, got ${sigma}`);
        }
        this.window = window;
        this._halfWindow = Math.floor(window / 2);
        this._radius = Math.max(1, Math.trunc(3 * sigma));
        const maxSegmentFrames = Math.min(MAX_SEGMENT_FRAMES, SEGMENT_CAPACITY - 4 * this._halfWindow - 2 * this._radius);
        if (maxSegmentFrames < 1) {
            throw new Error(
                `maximin.wgsl holds 4 half windows and 2 Gaussian radii of at most ${SEGMENT_CAPACITY} frames, got ` +
                    `${window} and ${2 * this._radius + 1} frames`
            );
        }
        // segments of equal lengths, and the largest extent of their stages: the trace, the smoothed trace and the
        // padded rolling min
        this._segmentFrames = Math.ceil(nFrames / Math.ceil(nFrames / maxSegmentFrames));
        this._capacity = Math.max(
            Math.min(nFrames, this._segmentFrames + 4 * this._halfWindow + 2 * this._radius),
            Math.min(nFrames, this._segmentFrames + 2 * this._halfWindow) + 2 * this._halfWindow
        );
        this._nFrames = nFrames;
        this._nFramesPadded = roundUp(nFrames, 4);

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
        const { Matrix, solve } = globalThis.mlMatrix;
        const b = Matrix.from1DArray(nFrames, rank, basis);
        const bt = b.transpose();
        const solveMatrix = solve(bt.mmul(b), bt);
        const solve4 = new Float32Array(this._rank4 * this._nFramesPadded);
        for (let i = 0; i < rank; i++) {
            solve4.set(solveMatrix.getRow(i), i * this._nFramesPadded);
        }
        this._solve = createBuffer(solve4);
    }

    get splineRank() {
        return this._rank;
    }

    /** [n_frames, spline_rank] float32, masknmf's basis */
    get basis() {
        return this._basis;
    }

    /** the traces of a batch of encode: as many as their envelope fits in MAX_ENVELOPE_BYTES, whole rows when tiled */
    _getBatch(nTraces, tiledWidth) {
        const batch = Math.max(1, Math.min(nTraces, Math.floor(MAX_ENVELOPE_BYTES / (4 * this._nFramesPadded))));
        return tiledWidth === null ? batch : Math.max(1, Math.floor(batch / tiledWidth)) * tiledWidth;
    }

    /** the bytes of the GPU buffers of encode for nTraces traces: the envelope and the coefficients of a batch */
    getEncodeBytes(nTraces, tiledWidth = null) {
        return 4 * this._getBatch(nTraces, tiledWidth) * (this._nFramesPadded + this._rank4);
    }

    /**
     * Detrends nTraces traces in place, in rows [nTraces, n_frames_padded], or with tiledWidth the pixels in row-major
     * order of the rows of a movie in tiles (see TILE_WIDTH) of this width, nTraces a multiple of it. Writes masknmf's
     * coeffs transposed, [nTraces, roundUp(splineRank, 4)], to coefficients if given, from its row coefficientsOffset
     * on. In batches of traces whose envelope fits in MAX_ENVELOPE_BYTES, whole rows of a tiled movie. Only the traces
     * firstTrace:nTraces (firstTrace a multiple of tiledWidth), the others and their coefficients left as they are.
     */
    encode(
        encoder,
        traces,
        nTraces,
        { tiledWidth = null, coefficients = null, coefficientsOffset = 0, firstTrace = 0 } = {}
    ) {
        const rank4 = this._rank4;
        const nFrames = this._nFrames;
        const nFramesPadded = this._nFramesPadded;
        const batch = this._getBatch(nTraces - firstTrace, tiledWidth);
        let layout = { tiled: false };
        let nBatchValues = batch * nFramesPadded;
        if (tiledWidth !== null) {
            const nTiles = getTiledWidth(tiledWidth) / TILE_WIDTH;
            layout = { tiled: true, width: tiledWidth, n_tiles: nTiles };
            nBatchValues = (batch / tiledWidth) * nTiles * TILE_WIDTH * nFrames;
        }
        const batches = [];
        for (let first = firstTrace; first < nTraces; first += batch) {
            batches.push(new Uint32Array([Math.min(batch, nTraces - first), first, 0, 0]));
        }

        const envelope = this._buffer("envelope", 4 * batch * nFramesPadded);
        const batchCoefficients = this._buffer("coefficients", 4 * batch * rank4);
        const maximin = this._shader("maximin", tiledWidth);
        setConstantsAndResources(
            maximin,
            {
                n_frames: nFrames,
                n_frames_padded: nFramesPadded,
                radius: this._radius,
                half_window: this._halfWindow,
                n_doublings: 31 - Math.clz32(this.window),
                segment_frames: this._segmentFrames,
                capacity: this._capacity,
                ...layout,
            },
            { 0: traces, 1: this._weights, 2: envelope }
        );
        maximin.setUniform(3, batches);
        // the shortest splits of the frames that the GEMM takes, sums of 256 frames or more: the solve matrix's rows
        // change sign, the sums cancel
        const gemm = this._gemm("coefficients", { nSplits: Math.floor(nFramesPadded / 256), accumulateSplits: true });
        gemm.setArguments(envelope, this._solve, batchCoefficients, batch, rank4, nFramesPadded);
        const subtract = this._shader("subtract_trend", tiledWidth);
        setConstantsAndResources(
            subtract,
            { n_frames: nFrames, n_frames_padded: nFramesPadded, n_vec4: rank4 / 4, ...layout },
            { 0: traces, 1: batchCoefficients, 2: this._basis4 }
        );
        subtract.setUniform(3, batches);

        const nSegments = Math.ceil(nFrames / this._segmentFrames);
        batches.forEach(([n, first], i) => {
            maximin.encode(encoder, nSegments, ...dispatchGrid(n), i);
            gemm.encode(encoder);
            subtract.encode(encoder, ...dispatchGrid(Math.ceil(nBatchValues / 256)), 1, i);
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
