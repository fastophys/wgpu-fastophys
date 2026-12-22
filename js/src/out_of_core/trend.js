// masknmf's trend (MaximinSplineDetrend) in the out-of-core compression: the detrender's basis and pieces of frames
// (OutOfCoreDetrender), and the sums of the first read by function of the basis (TrendSums), as
// python/w_fastophys/out_of_core/_trend.py.

import { getDevice, roundUp } from "../core/gpu.js";
import { CAPACITY_MULTIPLE, SEGMENT_CAPACITY, buildBasis, getLineAnchor, getMaximinSizes } from "../core/detrender.js";

// the bytes of the workgroup memory of trend_products.wgsl besides its two arrays: the sums of the invocations, the
// two lines and the segment
const REDUCTION_BYTES = 16 * 256 + 8 + 8;
// the most bytes of the workgroup memory of trend_products.wgsl
export const TREND_WORKGROUP_BYTES = 32768;

/**
 * the Cholesky factor of the symmetric positive definite band matrix lower [nBands, rank], lower[d * rank + j] = A[j +
 * d, j], in the same form, as scipy.linalg.cholesky_banded(lower, lower=True) computes it with LAPACK's dpbtf2: the
 * root of the diagonal of each column, the column below it scaled by its reciprocal, then the rank-1 update of the
 * columns after it
 */
export function getBandedCholesky(lower, nBands, rank) {
    const factor = Float64Array.from(lower);
    const kd = nBands - 1;
    for (let j = 0; j < rank; j++) {
        if (!(factor[j] > 0)) {
            throw new Error(`the band matrix is not positive definite at column ${j}`);
        }
        const root = Math.sqrt(factor[j]);
        factor[j] = root;
        const kn = Math.min(kd, rank - 1 - j);
        const scale = 1 / root;
        for (let d = 1; d <= kn; d++) {
            factor[d * rank + j] *= scale;
        }
        // A[j + r, j + c] -= x[r] x[c] for 1 <= c <= r <= kn, x the scaled column, as dsyr with alpha -1
        for (let c = 1; c <= kn; c++) {
            const temp = -factor[c * rank + j];
            for (let r = c; r <= kn; r++) {
                factor[(r - c) * rank + j + c] += factor[r * rank + j] * temp;
            }
        }
    }
    return factor;
}

/** L^-1 b for the Cholesky factor L of getBandedCholesky, factor [nBands, rank], by forward substitution */
export function solveLowerBanded(factor, nBands, rank, b) {
    const x = Float64Array.from(b);
    for (let i = 0; i < rank; i++) {
        let value = x[i];
        for (let d = 1; d < nBands && d <= i; d++) {
            value -= factor[d * rank + i - d] * x[i - d];
        }
        x[i] = value / factor[i];
    }
    return x;
}

/**
 * masknmf's MaximinSplineDetrend for the out-of-core compression, with the parameters of SplineDetrender: the trend of
 * each pixel is the least squares fit of its lower envelope by a B-spline basis B [nFrames, rank], 4 functions nonzero
 * at each frame. Holds masknmf's window, Gaussian and basis, the pieces of frames of trend_products.wgsl (pieces,
 * [f0, f1, first] each) and the most frames of its segments of consecutive pieces (maxSegment), the band of the
 * Cholesky factor of B^T B in float64 (factor, [4, rank]) and the band of D^T D for the differences D[t] = B[t] -
 * B[t - 1] of the frames t >= 1 (differenceBand, [5, rank]). As OutOfCoreDetrender of the Python version, with the
 * Gaussian of SplineDetrender.
 */
export class OutOfCoreDetrender {
    constructor(
        nFrames,
        { numKnots, knotPositions = null, degree = 3, window = 600, sigma = 10.0, edgeMode = "mirror" }
    ) {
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
            throw new Error(`trend_products.wgsl takes a basis of degree 3, got ${degree}`);
        }
        [window, sigma, this.radius] = getMaximinSizes(nFrames, window, sigma, edgeMode);
        this.nFrames = nFrames;
        this.window = window;
        this.edgeMode = edgeMode;
        this.halfWindow = Math.floor(window / 2);
        // the frames of the halo of a piece on each side
        this.reach = 2 * this.halfWindow + this.radius;
        // with "line" edges the pad on each side of the traces, and the intercept weights of their lines
        this.padding = edgeMode === "line" ? this.reach : 0;
        this.nAnchor = edgeMode === "line" ? Math.max(1, Math.min(Math.max(2, this.halfWindow), nFrames)) : 1;
        this.anchor = getLineAnchor(this.nAnchor);
        // masknmf's Gaussian in float32, as SplineDetrender computes it
        const gauss = Float32Array.from(
            { length: 2 * this.radius + 1 },
            (_, i) => Math.exp(-((i - this.radius) ** 2) / (2 * sigma ** 2))
        );
        const total = gauss.reduce((sum, value) => Math.fround(sum + value), 0);
        this.weights = gauss.map((value) => value / total);

        // masknmf's basis by the 4 functions that can be nonzero at each frame, from first on
        const interiorKnots =
            knotPositions ?? Array.from({ length: numKnots }, (_, i) => (i + 1) * (1 / (numKnots + 1)));
        const { first, values, nBasis: rank } = buildBasis(nFrames, interiorKnots, degree);
        for (let t = 1; t < nFrames; t++) {
            if (first[t] - first[t - 1] > 1) {
                throw new Error("the knots of the basis must be more than a frame apart");
            }
        }
        this.first = first;
        this.values = values;
        this.rank = rank;
        // the sum of each function over the frames, and the band of B^T B by diagonals,
        // lower[d, j] = (B^T B)[j + d, j], each sum over the frames in their order, as np.bincount
        this.basisSums = new Float64Array(rank);
        const lower = new Float64Array(4 * rank);
        for (let i = 0; i < 4; i++) {
            const sums = new Float64Array(rank);
            for (let t = 0; t < nFrames; t++) {
                sums[first[t] + i] += values[4 * t + i];
            }
            sums.forEach((sum, k) => (this.basisSums[k] += sum));
            for (let j = 0; j <= i; j++) {
                const products = new Float64Array(rank);
                for (let t = 0; t < nFrames; t++) {
                    products[first[t] + j] += values[4 * t + i] * values[4 * t + j];
                }
                products.forEach((sum, k) => (lower[(i - j) * rank + k] += sum));
            }
        }
        this.factor = getBandedCholesky(lower, 4, rank);
        // D^T D by diagonals, differenceBand[d, k] = entry (k, k + d), from the differences of the frames t >= 1 at the
        // 5 functions first(t) - 1:first(t) + 4 that can be nonzero; function k at index k + 1 of the sums, so that the
        // function -1 of first(t) = 0 has an index
        const frames = Int32Array.from({ length: nFrames - 1 }, (_, i) => i + 1);
        const differences = this._getDifferences(frames);
        const bands = new Float64Array(5 * (rank + 1));
        for (let i = 0; i < 5; i++) {
            for (let j = i; j < 5; j++) {
                const sums = new Float64Array(rank + 1);
                frames.forEach((t, row) => {
                    sums[first[t] + i] += differences[5 * row + i] * differences[5 * row + j];
                });
                sums.forEach((sum, k) => (bands[(j - i) * (rank + 1) + k] += sum));
            }
        }
        this.differenceBand = new Float64Array(5 * rank);
        for (let d = 0; d < 5; d++) {
            this.differenceBand.set(bands.subarray(d * (rank + 1) + 1, (d + 1) * (rank + 1)), d * rank);
        }

        // the pieces: the runs of frames with the same first function, split to the frames that the workgroup memory
        // holds with their halo; a workgroup takes a segment of consecutive pieces of at most as many frames together,
        // so that the pieces share the halo
        const nExtended = nFrames + 2 * this.padding;
        const workgroupBytes = Math.min(getDevice().limits.maxComputeWorkgroupStorageSize, TREND_WORKGROUP_BYTES);
        const maxCapacity = Math.min(SEGMENT_CAPACITY, Math.floor((workgroupBytes - REDUCTION_BYTES) / 8));
        const maxPiece = maxCapacity - 4 * this.halfWindow - 2 * this.radius;
        if (maxPiece < 1) {
            throw new Error(
                `trend_products.wgsl holds 4 half windows and 2 Gaussian radii of at most ${maxCapacity} frames in ` +
                    `${workgroupBytes} bytes of workgroup memory, got ${window} and ${2 * this.radius + 1} frames`
            );
        }
        const starts = [0];
        for (let t = 1; t < nFrames; t++) {
            if (first[t] !== first[t - 1]) {
                starts.push(t);
            }
        }
        const ends = [...starts.slice(1), nFrames];
        this.pieces = [];
        starts.forEach((start, i) => {
            for (let f0 = start; f0 < ends[i]; f0 += maxPiece) {
                this.pieces.push([f0, Math.min(f0 + maxPiece, ends[i]), first[start]]);
            }
        });
        this.longestPiece = Math.max(...this.pieces.map(([f0, f1]) => f1 - f0));
        this.maxSegment = maxPiece;
        // the largest extent of the stages of a segment
        const extent = Math.max(
            Math.min(nExtended, maxPiece + 4 * this.halfWindow + 2 * this.radius),
            Math.min(nExtended, maxPiece + 2 * this.halfWindow) + 2 * this.halfWindow
        );
        this.capacity = Math.max(extent, Math.min(maxCapacity, roundUp(extent, CAPACITY_MULTIPLE)));
        // the frame after the last one of each run of the same first function, the end of the frames of its interval
        this.intervalEnds = new Float64Array(rank - 3);
        starts.forEach((start, i) => (this.intervalEnds[first[start]] = ends[i]));
    }

    /**
     * [frames.length, 5] float64, the values of B[t] - B[t - 1] at the functions first(t) - 1:first(t) + 4, for frames
     * t >= 1
     */
    _getDifferences(frames) {
        const { first, values } = this;
        const differences = new Float64Array(5 * frames.length);
        frames.forEach((t, row) => {
            for (let i = 0; i < 4; i++) {
                differences[5 * row + 1 + i] = values[4 * t + i];
            }
            // function first(t) - 1 + i is function i - 1 + shift from first(t - 1)
            const shift = first[t] - first[t - 1];
            for (let i = 0; i < 5; i++) {
                const index = i - 1 + shift;
                if (index >= 0 && index <= 3) {
                    differences[5 * row + i] -= values[4 * (t - 1) + index];
                }
            }
        });
        return differences;
    }

    /**
     * [lastFrame - firstFrame, 3, 4] float32, the basis of trend_products.wgsl for the frames firstFrame:lastFrame: the
     * values of the functions first(t):first(t) + 4 at frame t, then those of B[t] - B[t - 1] for the functions
     * first(t) - 1:first(t) + 7, 0 at frame 0
     */
    getTable(firstFrame, lastFrame) {
        const n = lastFrame - firstFrame;
        const table = new Float32Array(12 * n);
        const later = Int32Array.from({ length: n }, (_, i) => firstFrame + i).filter((t) => t >= 1);
        const differences = this._getDifferences(later);
        for (let i = 0; i < n; i++) {
            table.set(this.values.subarray(4 * (firstFrame + i), 4 * (firstFrame + i + 1)), 12 * i);
        }
        later.forEach((t, row) => {
            table.set(differences.subarray(5 * row, 5 * row + 5), 12 * (t - firstFrame) + 4);
        });
        return table;
    }

    /** the first nonzero function at each of the frames firstFrame:lastFrame and the values of the 4 from it */
    getFrameBasis(firstFrame, lastFrame) {
        return [this.first.subarray(firstFrame, lastFrame), this.values.subarray(4 * firstFrame, 4 * lastFrame)];
    }

    /** [nFrames, rank] float32, masknmf's basis, as SplineDetrender gives it */
    getBasis() {
        const basis = new Float32Array(this.nFrames * this.rank);
        for (let t = 0; t < this.nFrames; t++) {
            for (let i = 0; i < 4; i++) {
                basis[t * this.rank + this.first[t] + i] = this.values[4 * t + i];
            }
        }
        return basis;
    }
}

/**
 * The sums of the first read for masknmf's trend by function k of the basis B of detrender, in float64, from the
 * products of the pieces (addPieces, see trend_products.wgsl and omega_basis.wgsl): for each pixel the sums a_k of
 * e[t] B[t, k], m_k of y[t] B[t, k] and g_k of (y[t] - y[t - 1]) (B[t, k] - B[t - 1, k]), y the values less the offset
 * and e their envelope, and for each block the sums w_k of omega[t] B[t, k], omega the rows of the random matrix of its
 * start sketch. With the Cholesky factor L of B^T B, the trend coefficients are gamma = L^-T L^-1 a. Each function,
 * once its sums are complete, gives the row k of L^-1 a, L^-1 m, L^-1 g and L^-1 w by forward substitution, in the
 * order of the functions, so that only the functions of the current pieces are held. blockPixels [nBlocks, pixels of a
 * block] holds the pixels of each block. As TrendSums of the Python version.
 */
export class TrendSums {
    constructor(detrender, nPixels, blockPixels, blockSize, nColumns) {
        this._detrender = detrender;
        this._blockPixels = blockPixels;
        this._blockSize = blockSize;
        this._nBlocks = blockPixels.length / blockSize;
        this._nColumns = nColumns;
        this._nPixels = nPixels;
        const rank = detrender.rank;
        this._pending = new Map();
        // the rows of L^-1 a, L^-1 m, L^-1 g, L^-1 w of the last three completed functions, the last one first
        this._previous = [];
        // L^-1 B^T 1
        this.basisSums = solveLowerBanded(detrender.factor, 4, rank, detrender.basisSums);
        // [rank, nPixels]: L^-1 a, then after finish gamma
        this.coefficients = new Float32Array(rank * nPixels);
        // per pixel: the sums of (L^-1 m)_k^2, of u_k^2, of (L^-1 a)_k (L^-1 g)_k and of (L^-1 a)_k (L^-1 B^T 1)_k
        this.squaredM = new Float64Array(nPixels);
        this.squaredU = new Float64Array(nPixels);
        this.aDotG = new Float64Array(nPixels);
        this.aDotSums = new Float64Array(nPixels);
        // [nBlocks, blockSize, nColumns]
        this.sketchCorrections = new Float64Array(this._nBlocks * blockSize * nColumns);
        this.nCompleted = 0;
        // the frames of the pieces added so far, from frame 0 on
        this.nFramesAdded = 0;
        // after finish: the sum of the squared differences of the trend of each pixel over the frames, and the trend at
        // the first and at the last frame
        this.differenceTrend = null;
        this.firstTrend = null;
        this.lastTrend = null;
    }

    /**
     * adds the products of the next pieces, [f0, f1, first] each, in order: products [n, nPixels, 16] of
     * trend_products.wgsl and omegaProducts [n, nBlocks, nColumns, 4] of omega_basis.wgsl. Returns the rows of u and
     * of L^-1 m [completed, nPixels], float32, of the functions completed by them.
     */
    addPieces(pieces, products, omegaProducts) {
        const nPixels = this._nPixels;
        const omegaSize = this._nBlocks * this._nColumns;
        const rank = this._detrender.rank;
        pieces.forEach(([f0, f1, first], i) => {
            if (f0 !== this.nFramesAdded) {
                throw new Error(`the pieces must come in order, got frame ${f0} after ${this.nFramesAdded}`);
            }
            const piece = products.subarray(16 * nPixels * i, 16 * nPixels * (i + 1));
            const omega = omegaProducts.subarray(4 * omegaSize * i, 4 * omegaSize * (i + 1));
            for (let j = 0; j < 4; j++) {
                const sums = this._getPending(first + j);
                for (let p = 0; p < nPixels; p++) {
                    sums.a[p] += piece[16 * p + 12 + j];
                    sums.m[p] += piece[16 * p + j];
                }
                for (let q = 0; q < omegaSize; q++) {
                    sums.w[q] += omega[4 * q + j];
                }
            }
            // B[t] - B[t - 1] is nonzero for the functions first - 1:first + 4 at most
            for (let j = 0; j < 5; j++) {
                const k = first - 1 + j;
                if (k >= 0) {
                    const g = this._getPending(k).g;
                    for (let p = 0; p < nPixels; p++) {
                        g[p] += piece[16 * p + 4 + j];
                    }
                }
            }
            this.nFramesAdded = f1;
        });
        // function k is complete once the frames of the interval of first function k + 1 are added
        const intervals = this._detrender.intervalEnds;
        const completed = [];
        while (this.nCompleted < rank) {
            const interval = Math.min(this.nCompleted + 1, intervals.length - 1);
            if (this.nFramesAdded < intervals[interval]) {
                break;
            }
            completed.push(this._complete(this.nCompleted));
        }
        return this._stackRows(completed);
    }

    /** [u rows, L^-1 m rows] of completed, [u, m] each, as float32 arrays [completed.length, nPixels] */
    _stackRows(completed) {
        const nPixels = this._nPixels;
        const u = new Float32Array(completed.length * nPixels);
        const m = new Float32Array(completed.length * nPixels);
        completed.forEach(([uRow, mRow], i) => {
            u.set(uRow, i * nPixels);
            m.set(mRow, i * nPixels);
        });
        return [u, m];
    }

    _getPending(k) {
        if (!this._pending.has(k)) {
            this._pending.set(k, {
                a: new Float64Array(this._nPixels),
                m: new Float64Array(this._nPixels),
                g: new Float64Array(this._nPixels),
                w: new Float64Array(this._nBlocks * this._nColumns),
            });
        }
        return this._pending.get(k);
    }

    /** the forward substitution of function k, returns its rows of u and of L^-1 m */
    _complete(k) {
        const factor = this._detrender.factor;
        const rank = this._detrender.rank;
        const sums = this._pending.get(k);
        this._pending.delete(k);
        const rows = {};
        for (const name of ["a", "m", "g", "w"]) {
            const row = Float64Array.from(sums[name]);
            this._previous.forEach((previous, index) => {
                const d = index + 1;
                const value = factor[d * rank + k - d];
                const before = previous[name];
                for (let p = 0; p < row.length; p++) {
                    row[p] -= value * before[p];
                }
            });
            const diagonal = factor[k];
            for (let p = 0; p < row.length; p++) {
                row[p] /= diagonal;
            }
            rows[name] = row;
        }
        this._previous = [rows, ...this._previous.slice(0, 2)];
        const { a, m, g, w } = rows;
        const nPixels = this._nPixels;
        const u = new Float64Array(nPixels);
        const basisSum = this.basisSums[k];
        for (let p = 0; p < nPixels; p++) {
            u[p] = a[p] - m[p];
            this.squaredM[p] += m[p] * m[p];
            this.squaredU[p] += u[p] * u[p];
            this.aDotG[p] += a[p] * g[p];
            this.aDotSums[p] += a[p] * basisSum;
        }
        // the start sketch of each block less (L^-1 a)_k (L^-1 w)_k^T of its pixels
        const [blockSize, nColumns] = [this._blockSize, this._nColumns];
        for (let b = 0; b < this._nBlocks; b++) {
            for (let i = 0; i < blockSize; i++) {
                const value = a[this._blockPixels[b * blockSize + i]];
                const offset = (b * blockSize + i) * nColumns;
                for (let c = 0; c < nColumns; c++) {
                    this.sketchCorrections[offset + c] += value * w[b * nColumns + c];
                }
            }
        }
        this.coefficients.set(a, k * nPixels);
        this.nCompleted++;
        return [u, m];
    }

    /**
     * completes the remaining functions, then computes the coefficients gamma by back substitution, the sum of the
     * squared differences of the trend, gamma^T D^T D gamma for the difference band of the detrender, and the trend at
     * the first and at the last frame of each pixel. Returns the rows of u and L^-1 m of the functions completed here,
     * as addPieces.
     */
    finish() {
        const detrender = this._detrender;
        const rank = detrender.rank;
        const nPixels = this._nPixels;
        if (this.nFramesAdded !== detrender.nFrames) {
            throw new Error(`the pieces of ${this.nFramesAdded} of ${detrender.nFrames} frames were added`);
        }
        const completed = [];
        for (let k = this.nCompleted; k < rank; k++) {
            completed.push(this._complete(k));
        }
        const { factor, differenceBand: band } = detrender;
        this.differenceTrend = new Float64Array(nPixels);
        // gamma of the functions k + 1:k + 5
        let later = [];
        const gammas = new Map();
        for (let k = rank - 1; k >= 0; k--) {
            const gamma = Float64Array.from(this.coefficients.subarray(k * nPixels, (k + 1) * nPixels));
            later.slice(0, 3).forEach((value, index) => {
                const coefficient = factor[(index + 1) * rank + k];
                for (let p = 0; p < nPixels; p++) {
                    gamma[p] -= coefficient * value[p];
                }
            });
            const diagonal = factor[k];
            for (let p = 0; p < nPixels; p++) {
                gamma[p] /= diagonal;
                this.differenceTrend[p] += band[k] * gamma[p] * gamma[p];
            }
            later.slice(0, 4).forEach((value, index) => {
                const twice = 2 * band[(index + 1) * rank + k];
                for (let p = 0; p < nPixels; p++) {
                    this.differenceTrend[p] += twice * gamma[p] * value[p];
                }
            });
            later = [gamma, ...later.slice(0, 3)];
            this.coefficients.set(gamma, k * nPixels);
            if (k < 4 || k >= rank - 4) {
                gammas.set(k, gamma);
            }
        }
        const getTrend = (t) => {
            const [first, values] = detrender.getFrameBasis(t, t + 1);
            const trend = new Float64Array(nPixels);
            for (let j = 0; j < 4; j++) {
                const gamma = gammas.get(first[0] + j);
                for (let p = 0; p < nPixels; p++) {
                    trend[p] += values[j] * gamma[p];
                }
            }
            return trend;
        };
        this.firstTrend = getTrend(0);
        this.lastTrend = getTrend(detrender.nFrames - 1);
        return this._stackRows(completed);
    }

    /**
     * after finish, the sums of the detrended values d of each pixel from those of the values y less the offset
     * (pixelSums [3, nPixels]: of y, y^2 and (y[t] - y[t - 1])^2), and the first and the last frame of d: [detrended
     * [3, nPixels], firstFrame, lastFrame], float64
     */
    getDetrendedSums(pixelSums, firstFrame, lastFrame) {
        const n = this._nPixels;
        const detrended = new Float64Array(3 * n);
        const first = new Float64Array(n);
        const last = new Float64Array(n);
        for (let p = 0; p < n; p++) {
            detrended[p] = pixelSums[p] - this.aDotSums[p];
            detrended[n + p] = pixelSums[n + p] - this.squaredM[p] + this.squaredU[p];
            detrended[2 * n + p] = pixelSums[2 * n + p] - 2 * this.aDotG[p] + this.differenceTrend[p];
            first[p] = firstFrame[p] - this.firstTrend[p];
            last[p] = lastFrame[p] - this.lastTrend[p];
        }
        return [detrended, first, last];
    }
}
