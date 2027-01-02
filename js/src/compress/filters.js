// masknmf's filters of a compression (masknmf.demixing.filters) on the GPU, as python/w_fastophys/compress/_filters.py:
// CompressionFilters. The QR and the SVD of the randomized SVD of the global signal filter run on the CPU in float64:
// a Householder QR (getHouseholderQ) and the SVD of ml-matrix, which index.html loads as the global mlMatrix. numpy's
// LAPACK routines of the Python version round in another order, so the filtered compressions of the two versions
// differ by rounding.

import {
    GPUComputation,
    createBuffer,
    createEmptyBuffer,
    dispatchGrid,
    readBuffer,
    readBuffers,
    roundUp,
    setConstantsAndResources,
    writeBuffer,
} from "../core/gpu.js";
import { bincount, countingArgsort, getPointers, pairwiseSum } from "../core/arrays.js";

// the WGSL files of CompressionFilters, for preloadShaders; the kernel config can replace cell_spmm_t_bounds.wgsl with
// its unrolled variant
export const FILTERS_SHADERS = [
    "cell_spmm_bounds.wgsl",
    "cell_spmm_t_bounds.wgsl",
    "cell_spmm_t_unrolled_bounds.wgsl",
    "col_reduce.wgsl",
    "gather_columns.wgsl",
    "gemm_nt.wgsl",
    "highpass.wgsl",
    "normal.wgsl",
    "random.wgsl",
    "reductions.wgsl",
    "row_sums.wgsl",
    "rows_combination.wgsl",
    "transpose.wgsl",
];

// the max size of the frames of a batch of the spatial highpass
const MAX_FRAMES_BYTES = 2 ** 28;

/** the frames of a batch of the spatial highpass of nFrames frames of nPixels pixels: a multiple of 8 */
export function getHighpassBatch(nFrames, nPixels) {
    return Math.max(8, Math.min(roundUp(nFrames, 8), Math.floor(Math.floor(MAX_FRAMES_BYTES / (4 * nPixels)) / 8) * 8));
}

/**
 * Q of the reduced QR of a matrix [m, n] with m >= n, given by its columns, column j from j m in columns, in float64:
 * the Householder reflections of LAPACK's dgeqr2, then Q from them as dorg2r does. Returns the columns of Q [m, n] in
 * the same layout, a Float64Array. numpy's np.linalg.qr computes this Q with blocked reflections.
 */
export function getHouseholderQ(columns, m, n) {
    const a = Float64Array.from(columns.subarray(0, m * n));
    const tau = new Float64Array(n);
    for (let j = 0; j < n; j++) {
        const v = j * m;
        // dlarfg: the reflection H_j = I - tau v v^T that maps a[j:, j] onto beta e_0, v[0] = 1 and v[1:] in a
        const alpha = a[v + j];
        let tailNorm = 0;
        for (let i = j + 1; i < m; i++) {
            tailNorm += a[v + i] * a[v + i];
        }
        if (tailNorm === 0) {
            continue;
        }
        const beta = (alpha < 0 ? 1 : -1) * Math.sqrt(alpha * alpha + tailNorm);
        tau[j] = (beta - alpha) / beta;
        const scale = 1 / (alpha - beta);
        for (let i = j + 1; i < m; i++) {
            a[v + i] *= scale;
        }
        a[v + j] = beta;
        // H_j on the columns after j
        for (let l = j + 1; l < n; l++) {
            const c = l * m;
            let dot = a[c + j];
            for (let i = j + 1; i < m; i++) {
                dot += a[v + i] * a[c + i];
            }
            const f = tau[j] * dot;
            a[c + j] -= f;
            for (let i = j + 1; i < m; i++) {
                a[c + i] -= f * a[v + i];
            }
        }
    }
    // dorg2r: Q = H_0 ... H_{n-1} I[:, :n], the reflections applied from the last one, which leave the rows of a column
    // above its own index 0
    const q = new Float64Array(m * n);
    for (let j = n - 1; j >= 0; j--) {
        const v = j * m;
        for (let l = j + 1; l < n; l++) {
            const c = l * m;
            let dot = q[c + j];
            for (let i = j + 1; i < m; i++) {
                dot += a[v + i] * q[c + i];
            }
            const f = tau[j] * dot;
            q[c + j] -= f;
            for (let i = j + 1; i < m; i++) {
                q[c + i] -= f * a[v + i];
            }
        }
        q[v + j] = 1 - tau[j];
        for (let i = j + 1; i < m; i++) {
            q[v + i] = -tau[j] * a[v + i];
        }
    }
    return q;
}

/**
 * the SVD of B [k, nFrames], row-major float64 values, with ml-matrix: { left, rightT, s }, left [k, k] and R^T
 * [nFrames, k] row-major, and the singular values in descending order
 */
export function getSvd(b, k, nFrames) {
    const { Matrix, SingularValueDecomposition } = globalThis.mlMatrix;
    const svd = new SingularValueDecomposition(Matrix.from1DArray(k, nFrames, b), { autoTranspose: true });
    return { left: svd.leftSingularVectors.to1DArray(), rightT: svd.rightSingularVectors.to1DArray(), s: svd.diagonal };
}

/**
 * (G s)^T [roundUp(rank, 8), nPixels], float32, the zeros past rank, with G = Q L of the first rank columns of L: q the
 * columns of Q [nPixels, k] (getHouseholderQ), left [k, k] row-major and s of getSvd
 */
export function getScaledComponents(q, left, s, k, rank, nPixels) {
    const gsT = new Float32Array(roundUp(rank, 8) * nPixels);
    for (let j = 0; j < rank; j++) {
        for (let p = 0; p < nPixels; p++) {
            let sum = 0;
            for (let i = 0; i < k; i++) {
                sum += q[i * nPixels + p] * left[i * k + j];
            }
            gsT[j * nPixels + p] = sum * s[j];
        }
    }
    return gsT;
}

/**
 * [right, means]: the first rank rows of R [rank, nFrames], float64, from rightT [nFrames, k] of getSvd, and their
 * means over the frames, numpy's pairwise sums
 */
export function getRightRows(rightT, k, rank, nFrames) {
    const right = new Float64Array(rank * nFrames);
    for (let i = 0; i < rank; i++) {
        for (let t = 0; t < nFrames; t++) {
            right[i * nFrames + t] = rightT[t * k + i];
        }
    }
    return [right, Array.from({ length: rank }, (_, i) => pairwiseSum(right, i * nFrames, nFrames) / nFrames)];
}

/**
 * masknmf's filters of a compression on the GPU: filterGlobalSignal (filter_global_signal_compression_array) and
 * filterSpatialHighpass (spatial_filter_compressed_array). Each takes a compression as its CompressionBuffers and its
 * result (Compressor.compress), and returns the filtered compression the same way, [CompressionBuffers, result],
 * which shares U and its local projector.
 */
export class CompressionFilters extends GPUComputation {
    constructor() {
        super();
        // the signal bindings of cell_spmm_bounds.wgsl, which it does not read without signals
        this._unused = createEmptyBuffer(16);
        // the scale of cell_spmm_t_bounds.wgsl, ones, and the tile columns of each column of U for col_reduce.wgsl, by
        // compression
        this._projections = new Map();
    }

    /**
     * An estimate of the GPU memory of the filters of a compression in the GPU memory besides the compression, from its
     * shape and rank, { during, after }: during the filters V of the filtered compression of each filter, and V^T and
     * the new V^T of the spatial highpass [frames, rank rounded up to 4]; after them, which frees their other buffers
     * (destroy), V of the two filtered compressions
     */
    static getMemoryBytes({ shape, rank }) {
        const vBytes = 4 * roundUp(rank, 4) * roundUp(shape[0], 4);
        return { during: 4 * vBytes, after: 2 * vBytes };
    }

    /**
     * masknmf's filter_global_signal_compression_array: the top rank components G s R of a randomized SVD of U V with
     * rank + numOversamples random columns (truncated_random_svd_compressed_array) are subtracted from V after the
     * projection of G s onto the spatial basis with U's local projector, V' = V - U_proj^T (G s) R, then V' is centered
     * over the frames, the mean image is U times its means and the noise image is kept. The random matrix is drawn on
     * the GPU from seed, or given as omega [n_frames, rank + numOversamples] row-major. The QR of Y = U V Omega and the
     * SVD of B = Q^T U V are computed on the CPU in float64.
     */
    async filterGlobalSignal(compression, result, { rank = 3, numOversamples = 5, seed = 0, omega = null } = {}) {
        const { nFrames, nFramesPadded } = compression;
        const [height, width] = compression.fovShape;
        const nPixels = height * width;
        const nColumns = compression.rank;
        const k = rank + numOversamples;
        const k8 = roundUp(k, 8);
        const r8 = roundUp(rank, 8);
        const columns4 = roundUp(nColumns, 4);
        const v = compression.temporalCompressed;

        // Y^T = (U V Omega)^T [k8, n_pixels] and its QR
        let encoder = this._newEncoder();
        const omegaT = this._encodeOmega(encoder, compression, k, k8, omega, seed);
        const vOmega = this._buffer("global_v_omega", 4 * nColumns * k8);
        let g = this._gemm("global_v_omega");
        g.setArguments(v, omegaT, vOmega, nColumns, k8, nFramesPadded);
        g.encode(encoder);
        const yT = this._buffer("global_y_t", 4 * k8 * nPixels);
        this._encodeCellSpmm(encoder, compression, vOmega, yT, k8);
        this._submit(encoder);
        const q = getHouseholderQ(await readBuffer(yT, Float32Array, k * nPixels), nPixels, k);

        // B = (U^T Q)^T V [k, n_frames], a GEMM of (U^T Q)^T and V^T, and its SVD
        const qT = new Float32Array(k8 * nPixels);
        qT.set(q);
        const qTBuffer = this._buffer("global_q_t", qT.byteLength);
        writeBuffer(qTBuffer, qT);
        encoder = this._newEncoder();
        const uQ = this._buffer("global_u_q", 4 * nColumns * k8);
        this._encodeProjection(encoder, compression, compression.spatialCompressed, qTBuffer, k8, k8, uQ);
        const uQT = this._buffer("global_u_q_t", 4 * k8 * columns4);
        encoder.clearBuffer(uQT);
        this._encodeTranspose(encoder, "global_u_q", uQ, nColumns, k8, uQT, columns4);
        const vT = createEmptyBuffer(4 * nFramesPadded * columns4);
        this._encodeTranspose(encoder, "v", v, nColumns, nFramesPadded, vT, columns4);
        const b = this._buffer("global_b", 4 * k8 * nFramesPadded);
        // the shortest splits of the columns of U that the GEMM takes, for accuracy over large ranks
        g = this._gemm("global_b", { nSplits: Math.floor(columns4 / 256), accumulateSplits: true });
        g.setArguments(uQT, vT, b, k8, nFramesPadded, columns4);
        g.encode(encoder);
        this._submit(encoder);
        const bPadded = await readBuffer(b, Float32Array, k * nFramesPadded);
        vT.destroy();
        const bValues = new Float64Array(k * nFrames);
        for (let i = 0; i < k; i++) {
            bValues.set(bPadded.subarray(i * nFramesPadded, i * nFramesPadded + nFrames), i * nFrames);
        }
        const { left, rightT, s } = getSvd(bValues, k, nFrames);

        // P = U_proj^T (G s) [n_columns, rank] with G = Q L, and the means of V - P R from the sums of V
        const gsT = getScaledComponents(q, left, s, k, rank, nPixels);
        const gsTBuffer = this._buffer("global_gs_t", gsT.byteLength);
        writeBuffer(gsTBuffer, gsT);
        encoder = this._newEncoder();
        const p = this._buffer("global_p", 4 * nColumns * r8);
        const projector = compression.spatialCompressedLocalProjector;
        this._encodeProjection(encoder, compression, projector, gsTBuffer, r8, rank, p);
        const vSums = this._buffer("global_v_sums", 4 * nColumns);
        this._encodeRowSums(encoder, "global_v", v, nFramesPadded, 0, nFrames, vSums, nColumns);
        this._submit(encoder);
        const [pValues, sums] = await readBuffers([
            [p, Float32Array, nColumns * r8],
            [vSums, Float32Array, nColumns],
        ]);
        const [right, rightMeans] = getRightRows(rightT, k, rank, nFrames);
        const means = new Float64Array(nColumns);
        for (let c = 0; c < nColumns; c++) {
            let projected = 0;
            for (let i = 0; i < rank; i++) {
                projected += pValues[c * r8 + i] * rightMeans[i];
            }
            means[c] = sums[c] / nFrames - projected;
        }

        // V' = V - P R - means 1^T and the mean image U means
        const rows = new Float32Array((rank + 1) * nFramesPadded);
        for (let i = 0; i < rank; i++) {
            rows.set(right.subarray(i * nFrames, (i + 1) * nFrames), i * nFramesPadded);
        }
        rows.fill(1, rank * nFramesPadded, rank * nFramesPadded + nFrames);
        const coefficients = new Float32Array(nColumns * (rank + 1));
        for (let c = 0; c < nColumns; c++) {
            for (let i = 0; i < rank; i++) {
                coefficients[c * (rank + 1) + i] = -pValues[c * r8 + i];
            }
            coefficients[c * (rank + 1) + rank] = -Math.fround(means[c]);
        }
        const vFiltered = this._encodeRowsSubtraction(compression, v, coefficients, rank + 1, rows);
        return this._getFiltered(compression, result, vFiltered, means, result.noiseStdImage);
    }

    /**
     * masknmf's spatial_filter_compressed_array: each frame of U V rescaled, frame * noise + mean, filtered with
     * masknmf's highpass kernel I - G of a Gaussian of width filterSigma (construct_gaussian_highpass_filter_kernel)
     * with torch's reflect padding (image_filter), clipped at 0 and projected onto the spatial basis with U's local
     * projector gives the new V, which is centered over the frames, the mean image is U times its means and the noise
     * image ones. In batches of frames, with the separable Gaussian of highpass.wgsl; the projections of a batch are
     * written to the rows of the new V^T, which is transposed at the end.
     */
    async filterSpatialHighpass(compression, result, filterSigma = 3) {
        const [height, width] = compression.fovShape;
        const nPixels = height * width;
        const { nFrames, nFramesPadded } = compression;
        const nColumns = compression.rank;
        const columns4 = roundUp(nColumns, 4);
        const [radius, weights] = this._getHighpassWeights(filterSigma);

        const batch = getHighpassBatch(nFrames, nPixels);
        const phi = this._buffer("highpass_phi", 4 * nColumns * batch);
        const projection = this._buffer("highpass_projection", 4 * nColumns * batch);
        const projectionT = this._buffer("highpass_projection_t", 4 * batch * columns4);
        const vNewT = createEmptyBuffer(4 * nFramesPadded * columns4);
        for (let first = 0; first < nFrames; first += batch) {
            const n = Math.min(batch, nFrames - first);
            const encoder = this._newEncoder();
            const gather = this._shader("gather_columns", "highpass");
            setConstantsAndResources(
                gather,
                { n_rows: nColumns, x_stride: nFramesPadded, n_columns: n, n_out_cols: batch },
                {
                    0: compression.temporalCompressed,
                    1: createBuffer(Uint32Array.from({ length: n }, (_, i) => first + i)),
                    2: phi,
                }
            );
            gather.encode(encoder, Math.ceil(batch / 256), ...dispatchGrid(nColumns));
            this._encodeHighpass(encoder, compression, phi, n, batch, radius, weights, projection);
            this._encodeTranspose(encoder, "highpass_projection", projection, nColumns, batch, projectionT, columns4);
            encoder.copyBufferToBuffer(projectionT, 0, vNewT, 4 * first * columns4, 4 * n * columns4);
            this._submit(encoder);
        }

        // V [columns4, n_frames_padded], its means and the centered V
        const vNew = createEmptyBuffer(4 * columns4 * nFramesPadded);
        const sums = this._buffer("highpass_sums", 4 * nColumns);
        const encoder = this._newEncoder();
        this._encodeTranspose(encoder, "highpass_v", vNewT, nFramesPadded, columns4, vNew, nFramesPadded);
        this._encodeRowSums(encoder, "highpass_v", vNew, nFramesPadded, 0, nFrames, sums, nColumns);
        this._submit(encoder);
        const means = Float64Array.from(await readBuffer(sums, Float32Array, nColumns), (sum) => sum / nFrames);
        vNewT.destroy();
        const rows = new Float32Array(nFramesPadded);
        rows.fill(1, 0, nFrames);
        const coefficients = Float32Array.from(means, (mean) => -mean);
        const vFiltered = this._encodeRowsSubtraction(compression, vNew, coefficients, 1, rows);
        return this._getFiltered(compression, result, vFiltered, means, new Float32Array(nPixels).fill(1));
    }

    /**
     * [radius, weights]: the radius of masknmf's Gaussian of width filterSigma, and its weights normalized along each
     * axis in a buffer. The Gaussian is computed in float64 and its normalized weights rounded once to float32:
     * masknmf computes it with torch in float32, whose exp differs between CPUs.
     */
    _getHighpassWeights(filterSigma) {
        const radius = Math.trunc(3 * filterSigma);
        const gauss = Array.from({ length: 2 * radius + 1 }, (_, i) =>
            Math.exp((-0.5 * (i - radius) ** 2) / filterSigma ** 2)
        );
        const total = gauss.reduce((sum, value) => sum + value, 0);
        return [radius, createBuffer(Float32Array.from(gauss, (value) => value / total))];
    }

    /**
     * projection [n_columns, batch] = U_proj^T x^T of the frames x of U phi, phi [n_columns, batch], rescaled
     * (frame * noise + mean), filtered with masknmf's highpass kernel of the Gaussian of radius and weights
     * (_getHighpassWeights) and clipped at 0, see filterSpatialHighpass; its first n columns are those of n frames
     */
    _encodeHighpass(encoder, compression, phi, n, batch, radius, weights, projection) {
        const [height, width] = compression.fovShape;
        const nPixels = height * width;
        const frames = this._buffer("highpass_frames", 4 * batch * nPixels);
        const blurred = this._buffer("highpass_blurred", 4 * batch * nPixels);
        this._encodeCellSpmm(encoder, compression, phi, frames, batch);
        for (const entryPoint of ["blur_rows", "highpass"]) {
            const shader = this._shader("highpass", entryPoint, { entryPoint });
            setConstantsAndResources(
                shader,
                { height, width, radius },
                {
                    0: frames,
                    1: compression.meanImage,
                    2: compression.noiseVarianceImage,
                    3: weights,
                    4: blurred,
                }
            );
            shader.setUniform(5, new Uint32Array([n, 0, 0, 0]));
            shader.encode(encoder, ...dispatchGrid(Math.ceil((n * nPixels) / 256)));
        }
        const projector = compression.spatialCompressedLocalProjector;
        this._encodeProjection(encoder, compression, projector, frames, batch, batch, projection);
    }

    /**
     * the filtered compression of V vFiltered [n_columns, n_frames_padded], the mean image U means and noise, as
     * [CompressionBuffers, result]: the result has V and the images on the CPU and no trend, as masknmf's filtered
     * CompressionArrays
     */
    async _getFiltered(compression, result, vFiltered, means, noise) {
        const [height, width] = compression.fovShape;
        const { nFrames, nFramesPadded } = compression;
        const nColumns = compression.rank;
        const phi = new Float32Array(nColumns * 8);
        means.forEach((mean, c) => {
            phi[c * 8] = mean;
        });
        const meanImageBuffer = this._buffer("mean_image", 4 * 8 * height * width);
        const encoder = this._newEncoder();
        this._encodeCellSpmm(encoder, compression, createBuffer(phi), meanImageBuffer, 8);
        this._submit(encoder);
        const [meanImage, padded] = await readBuffers([
            [meanImageBuffer, Float32Array, height * width],
            [vFiltered, Float32Array, nColumns * nFramesPadded],
        ]);
        const v = new Float32Array(nColumns * nFrames);
        for (let c = 0; c < nColumns; c++) {
            v.set(padded.subarray(c * nFramesPadded, c * nFramesPadded + nFrames), c * nFrames);
        }
        const filtered = {
            ...result,
            v,
            meanImage,
            noiseStdImage: noise,
            spatialTrendBasis: null,
            temporalTrendBasis: null,
        };
        return [compression.withTemporal(vFiltered, meanImage, noise), filtered];
    }

    /**
     * V + coefficients rows, coefficients [n_columns, m] and rows [m, n_frames_padded], row-major Float32Arrays, with
     * rows_combination.wgsl, in a new buffer [n_columns, n_frames_padded]
     */
    _encodeRowsSubtraction(compression, v, coefficients, m, rows) {
        const nColumns = compression.rank;
        const n4 = compression.nFramesPadded / 4;
        const out = createEmptyBuffer(16 * nColumns * n4);
        const shader = this._shader("rows_combination", "subtraction");
        setConstantsAndResources(
            shader,
            { n4, n_rows: nColumns },
            {
                0: createBuffer(Uint32Array.from({ length: nColumns + 1 }, (_, i) => i * m)),
                1: createBuffer(Uint32Array.from({ length: m * nColumns }, (_, e) => e % m)),
                2: createBuffer(coefficients),
                3: createBuffer(rows),
                4: v,
                5: out,
            }
        );
        const encoder = this._newEncoder();
        shader.encode(encoder, Math.ceil(n4 / 256), ...dispatchGrid(nColumns));
        this._submit(encoder);
        return out;
    }

    /**
     * the random matrix Omega^T [k8, n_frames_padded], zero beyond k and the frames: standard normal on the GPU from
     * seed, or omega [n_frames, k] row-major
     */
    _encodeOmega(encoder, compression, k, k8, omega, seed) {
        const { nFrames, nFramesPadded } = compression;
        const omegaT = this._buffer("omega_t", 4 * k8 * nFramesPadded);
        if (omega === null) {
            const shader = this._shader("normal", k8, { random: true });
            setConstantsAndResources(
                shader,
                { n_rows: k8, n_cols: nFramesPadded, n_used: k, n_cols_used: nFrames },
                { 0: omegaT }
            );
            shader.setUniform(1, new Uint32Array([seed, 0, 0, 0]));
            shader.encode(encoder, ...dispatchGrid(Math.ceil((k8 * nFramesPadded) / 256)));
        } else {
            const padded = new Float32Array(k8 * nFramesPadded);
            for (let t = 0; t < nFrames; t++) {
                for (let i = 0; i < k; i++) {
                    padded[i * nFramesPadded + t] = omega[t * k + i];
                }
            }
            writeBuffer(omegaT, padded);
        }
        return omegaT;
    }

    /** out [nJ, n_pixels] = (U phi)^T for phi [n_columns, nJ], nJ a multiple of 8, see cell_spmm_bounds.wgsl */
    _encodeCellSpmm(encoder, compression, phi, out, nJ) {
        const tiles = compression.spatialCompressed;
        const [height, width] = compression.fovShape;
        const shader = this._shader("cell_spmm_bounds", nJ);
        setConstantsAndResources(
            shader,
            {
                cell_size: compression.cellSize,
                n_cells_x: compression.nCells[1],
                height,
                width,
                n_pixels: height * width,
                max_cell_cols: compression.maxCellCols,
                n_j: nJ,
                with_signals: false,
            },
            {
                0: tiles.cellColPtr,
                1: tiles.cellCols,
                2: tiles.tiles,
                3: phi,
                4: this._unused,
                5: this._unused,
                6: this._unused,
                7: this._unused,
                8: this._unused,
                9: out,
            }
        );
        shader.encode(encoder, nJ / 8, compression.nCells[1], compression.nCells[0]);
    }

    /**
     * out [n_columns, nJ] = T^T x^T in columns :nOut, 0 in the others, x [nJ, n_pixels] and T U or its local
     * projector, whose cell tiles are tiles, see cell_spmm_t_bounds.wgsl and col_reduce.wgsl
     */
    _encodeProjection(encoder, compression, tiles, x, nJ, nOut, out) {
        const [height, width] = compression.fovShape;
        const [, cellCols] = compression.getCellStructure();
        if (!this._projections.has(compression.spatialCompressed)) {
            this._projections.set(compression.spatialCompressed, {
                ones: createBuffer(new Float32Array(height * width).fill(1)),
                colTiles: createBuffer(countingArgsort(cellCols, compression.rank)),
                colTilePtr: createBuffer(getPointers(bincount(cellCols, compression.rank))),
            });
        }
        const { ones, colTiles, colTilePtr } = this._projections.get(compression.spatialCompressed);
        const partial = this._buffer("partial", 4 * cellCols.length * nJ);
        let shader = this._shader("cell_spmm_t_bounds", nJ);
        setConstantsAndResources(
            shader,
            {
                cell_size: compression.cellSize,
                n_cells_x: compression.nCells[1],
                height,
                width,
                n_pixels: height * width,
                n_j: nJ,
            },
            { 0: tiles.cellColPtr, 1: tiles.tiles, 2: x, 3: ones, 4: partial }
        );
        shader.encode(encoder, Math.ceil(nJ / 64), compression.nCells[1], compression.nCells[0]);
        shader = this._shader("col_reduce", `${nJ}|${nOut}`);
        setConstantsAndResources(
            shader,
            { rank: compression.rank, n_j: nJ, n_out: nOut, out_stride: nJ },
            { 0: colTilePtr, 1: colTiles, 2: partial, 3: out }
        );
        shader.encode(encoder, ...dispatchGrid(Math.ceil((compression.rank * nJ) / 256)));
    }
}
