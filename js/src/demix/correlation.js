// masknmf's correlation images on the GPU, as python/w_fastophys/demix/_correlation.py: CorrelationImages, and the
// dilated supports of masknmf's merge test and mask expansion

import {
    GPUComputation,
    createBuffer,
    createEmptyBuffer,
    dispatchGrid,
    getFittingConstant,
    readBuffer,
    roundUp,
    setConstantsAndResources,
} from "../core/gpu.js";
import { bincount, countingArgsort, getEntryGroups, getPointers, quantile, sortedUnique } from "../core/arrays.js";
import { SignalBuffers, computeOverlapGraph } from "./hals.js";

// the WGSL files of CorrelationImages, for preloadShaders
export const CORRELATION_SHADERS = [
    "assemble_columns.wgsl",
    "bitmask_overlaps.wgsl",
    "cell_gram_bounds.wgsl",
    "cell_quadratic_form_bounds.wgsl",
    "gather_columns.wgsl",
    "gemm_nt.wgsl",
    "reductions.wgsl",
    "residual_image_values_bounds.wgsl",
    "residual_pixels_bounds.wgsl",
    "residual_support_values.wgsl",
    "row_sums.wgsl",
    "scatter.wgsl",
    "standard_image_bitmasks_bounds.wgsl",
    "standardize.wgsl",
    "trace_products.wgsl",
    "x_sub_y.wgsl",
];

/**
 * masknmf's sparse_dilation_routine: for each signal the pixels within the (2 radius + 1) x (2 radius + 1) box around
 * the pixels of its support, clipped to the fov, as (pixel, signal) coordinates without duplicates, sorted by (signal,
 * pixel), and whether each is a pixel of the support. With separable max filters on the bounding box of each signal
 * plus the radius.
 *
 * Returns [dilated pixels, their signals, whether each is on the support (Uint8Array)]
 */
export function dilateSupports(pixels, signals, nSignals, [height, width], radius = 5) {
    const firstRow = new Int32Array(nSignals).fill(height);
    const firstCol = new Int32Array(nSignals).fill(width);
    const endRow = new Int32Array(nSignals);
    const endCol = new Int32Array(nSignals);
    pixels.forEach((pixel, e) => {
        const [row, col, s] = [Math.floor(pixel / width), pixel % width, signals[e]];
        firstRow[s] = Math.min(firstRow[s], row);
        firstCol[s] = Math.min(firstCol[s], col);
        endRow[s] = Math.max(endRow[s], row + 1);
        endCol[s] = Math.max(endCol[s], col + 1);
    });
    const ptr = getPointers(bincount(signals, nSignals));
    const order = countingArgsort(signals, nSignals);

    const dilatedPixels = [];
    const dilatedSignals = [];
    const onSupport = [];
    for (let s = 0; s < nSignals; s++) {
        if (ptr[s + 1] === ptr[s]) {
            continue;
        }
        const [top, left] = [firstRow[s] - radius, firstCol[s] - radius];
        const boxHeight = endRow[s] - firstRow[s] + 2 * radius;
        const boxWidth = endCol[s] - firstCol[s] + 2 * radius;
        const support = new Uint8Array(boxHeight * boxWidth);
        for (let k = ptr[s]; k < ptr[s + 1]; k++) {
            const pixel = pixels[order[k]];
            support[(Math.floor(pixel / width) - top) * boxWidth + (pixel % width) - left] = 1;
        }
        // the max filters of 2 radius + 1 pixels along the rows, then the columns, zero beyond the box: the count of
        // the pixels of each window, updated as the window moves
        const rowsFiltered = new Uint8Array(boxHeight * boxWidth);
        for (let x = 0; x < boxWidth; x++) {
            let count = 0;
            for (let y = 0; y < Math.min(radius, boxHeight); y++) {
                count += support[y * boxWidth + x];
            }
            for (let y = 0; y < boxHeight; y++) {
                if (y + radius < boxHeight) {
                    count += support[(y + radius) * boxWidth + x];
                }
                if (y - radius - 1 >= 0) {
                    count -= support[(y - radius - 1) * boxWidth + x];
                }
                rowsFiltered[y * boxWidth + x] = count > 0;
            }
        }
        const box = new Uint8Array(boxHeight * boxWidth);
        for (let y = 0; y < boxHeight; y++) {
            const row = y * boxWidth;
            let count = 0;
            for (let x = 0; x < Math.min(radius, boxWidth); x++) {
                count += rowsFiltered[row + x];
            }
            for (let x = 0; x < boxWidth; x++) {
                if (x + radius < boxWidth) {
                    count += rowsFiltered[row + x + radius];
                }
                if (x - radius - 1 >= 0) {
                    count -= rowsFiltered[row + x - radius - 1];
                }
                box[row + x] = count > 0;
            }
        }
        for (let y = 0; y < boxHeight; y++) {
            const row = top + y;
            for (let x = 0; x < boxWidth; x++) {
                const col = left + x;
                if (box[y * boxWidth + x] && row >= 0 && row < height && col >= 0 && col < width) {
                    dilatedPixels.push(row * width + col);
                    dilatedSignals.push(s);
                    onSupport.push(support[y * boxWidth + x]);
                }
            }
        }
    }
    return [Uint32Array.from(dilatedPixels), Uint32Array.from(dilatedSignals), Uint8Array.from(onSupport)];
}

/**
 * [n_pairs, 2] (flat, row-major) the pairs (i, j), i < j, of signals whose supports dilated by the box overlap, the
 * candidates of masknmf's merge test (_compute_indices_to_merge), sorted by (i, j)
 */
export function getCandidatePairs(pixels, signals, nSignals, fovShape, radius = 5) {
    const [dilatedPixels, dilatedSignals] = dilateSupports(pixels, signals, nSignals, fovShape, radius);
    const nPixels = fovShape[0] * fovShape[1];
    const [neighborPtr, neighbors] = computeOverlapGraph(dilatedPixels, dilatedSignals, nSignals, nPixels);
    const pairs = [];
    for (let i = 0; i < nSignals; i++) {
        for (let e = neighborPtr[i]; e < neighborPtr[i + 1]; e++) {
            if (neighbors[e] > i) {
                pairs.push(i, neighbors[e]);
            }
        }
    }
    return Uint32Array.from(pairs);
}

/**
 * For each signal i the signals s != i with an entry of a at a pixel of the dilated support of i, from the (pixel,
 * signal) coordinates of the dilated entries and the pixel-major view of a (see computeSignalStructures). Returns
 * [neighborPtr, neighbors] as computeOverlapGraph does.
 */
export function computeDilatedOverlapGraph(dilatedPixels, dilatedSignals, structures, nSignals) {
    const { pixelPtr, pixelSignals } = structures;
    const keys = [];
    dilatedPixels.forEach((pixel, k) => {
        const i = dilatedSignals[k];
        for (let q = pixelPtr[pixel]; q < pixelPtr[pixel + 1]; q++) {
            if (pixelSignals[q] !== i) {
                keys.push(i * nSignals + pixelSignals[q]);
            }
        }
    });
    const edgeKeys = sortedUnique(Float64Array.from(keys));
    const neighbors = Uint32Array.from(edgeKeys, (key) => key % nSignals);
    const edgeI = Uint32Array.from(edgeKeys, (key, e) => (key - neighbors[e]) / nSignals);
    return [getPointers(bincount(edgeI, nSignals)), neighbors];
}

/**
 * The parts of masknmf's correlation images that depend on the compression and the ring term only.
 *
 * Per dataset: the Gram matrix of the rows of V for the columns of U of each cell (see computeCellTiles), and the row
 * sums of V. diag(U V V^T U^T) and U V 1 are quadratic and linear forms of the rows of U with them. From them the
 * robust noise term (robustNoise) and the mean and normalizer of the standard correlation images, which depend on U V
 * only: masknmf computes them again for each pass (a DemixingState), with the same values.
 *
 * With the ring term of the signals: the norms of the rows of U (V - q0 q1) (setUvNorms), part of the normalizer of the
 * residual correlation images (updateResidual), from which the support updates are computed (getMergePairs,
 * getSignalsToKeep, expandMasks). At the end of a pass: the mean and normalizer of the background movie U q0 q1
 * (setBackgroundImages).
 *
 * Created by create, which reads the std of U V back for the robust noise term.
 */
export class CorrelationImages extends GPUComputation {
    /** compression: CompressionBuffers. The Gram matrices and the row sums of V, without the images, see create */
    constructor(compression) {
        super();
        this._compression = compression;
        // the columns of a chunk of cell_gram_bounds.wgsl: 32 as cell_gram.wgsl, fewer for cells with more columns of U
        // than the blocks of its Chunk or the workgroup memory of the device hold
        const maxCellCols = compression.maxCellCols;
        const chunkColumns = [32, 16, 8].filter((kc) => kc * maxCellCols <= 6144);
        if (chunkColumns.length === 0) {
            throw new Error(`cell_gram_bounds.wgsl stages at most 768 columns of U per cell, got: ${maxCellCols}`);
        }
        const gramConstants = { max_cell_cols: compression.maxCellCols };
        this._gramChunkColumns = getFittingConstant("cell_gram_bounds.wgsl", gramConstants, "kc", chunkColumns);

        // one n_pad x n_pad matrix per cell, n_pad = n_cols rounded up to a multiple of 4
        const [cellColPtr] = compression.getCellStructure();
        const nCells = cellColPtr.length - 1;
        const gramPtr = new Uint32Array(nCells);
        let gramSize = 0;
        for (let cell = 0; cell < nCells; cell++) {
            gramPtr[cell] = gramSize;
            gramSize += roundUp(cellColPtr[cell + 1] - cellColPtr[cell], 4) ** 2;
        }
        this._gramSize = gramSize;
        this._gramPtr = createBuffer(gramPtr);

        const [height, width] = compression.fovShape;
        this._nPixels = height * width;
        this._stdCorrImgMean = createEmptyBuffer(4 * this._nPixels);
        this._stdCorrImgNormalizer = createEmptyBuffer(4 * this._nPixels);
        this._uvNorms = createEmptyBuffer(4 * this._nPixels);
        this._residCorrImgMean = createEmptyBuffer(4 * this._nPixels);
        this._residCorrImgNormalizer = createEmptyBuffer(4 * this._nPixels);
        this._bkgdCorrImgMean = createEmptyBuffer(4 * this._nPixels);
        this._bkgdCorrImgNormalizer = createEmptyBuffer(4 * this._nPixels);
        this._residCorrImgSupportValues = null;
        // (max of the support values, brightness) per signal, see residual_support_values.wgsl
        this._signalMaxima = null;
        this._residualSignals = null;
        // c~ and W' of the last updateResidual, for expandMasks
        this._residualBuffers = null;
        this._mergeCandidates = null;
        // [W, its rows rounded up to 4]: W = V c~ of the signals of the last getMergePairs or updateResidual, in one of
        // two buffers
        this._w = null;
        this._wTurn = 0;
        this._robustNoise = null;
        // bound to the outputs that an epilogue of cell_quadratic_form does not write
        this._unused = createEmptyBuffer(16);

        // the Gram matrices of the rows of V and the row sums, which create computes
        this._gram = createEmptyBuffer(4 * gramSize);
        this._vSums = createEmptyBuffer(4 * compression.rank);
    }

    /**
     * The CorrelationImages of compression (CompressionBuffers), with masknmf's robust noise term
     * (DemixingState._sketch_robust_variance_term), one value for all pixels: the 0.1 quantile over the pixels of the
     * std of U V, read back from the GPU. Then the mean and normalizer of the standard correlation images, which
     * include it (_compute_standard_correlation_image). The arguments after compression go to the constructor of a
     * subclass.
     */
    static async create(compression, ...rest) {
        const images = new this(compression, ...rest);
        const nFrames = images.nFrames;
        const noiseStd = createEmptyBuffer(4 * images._nPixels);
        let encoder = images._newEncoder();
        await images._encodeVGram(encoder);
        images._encodeQuadraticForm(
            encoder,
            "noise_std",
            images._gram,
            images._vSums,
            1,
            nFrames,
            noiseStd,
            images._unused
        );
        images._submit(encoder);
        images._robustNoise = quantile(await readBuffer(noiseStd, Float32Array, images._nPixels), 0.1);
        noiseStd.destroy();

        // T s^2 in float32, as masknmf computes it
        const noise = Math.fround(images._robustNoise);
        const noiseTerm = Math.fround(Math.fround(nFrames) * Math.fround(noise ** 2));
        encoder = images._newEncoder();
        images._encodeQuadraticForm(
            encoder,
            "standard",
            images._gram,
            images._vSums,
            0,
            nFrames,
            images._stdCorrImgNormalizer,
            images._stdCorrImgMean,
            noiseTerm
        );
        images._submit(encoder);
        return images;
    }

    /** the frames over which the correlation images are computed, those of the compression */
    get nFrames() {
        return this._compression.nFrames;
    }

    /**
     * frees the buffers of the images and of the Gram matrices now, and those by name (GPUComputation.destroy): the
     * Python version frees them when the object goes, Firefox only when it collects the objects of the page
     */
    destroy() {
        const images = [
            this._stdCorrImgMean,
            this._stdCorrImgNormalizer,
            this._uvNorms,
            this._residCorrImgMean,
            this._residCorrImgNormalizer,
            this._bkgdCorrImgMean,
            this._bkgdCorrImgNormalizer,
        ];
        [...images, this._gramPtr, this._gram, this._vSums, this._unused].forEach((buffer) => buffer.destroy());
        super.destroy();
    }

    /**
     * the Gram matrices of the rows of V of the columns of U of each cell into _gram, and the row sums of V into
     * _vSums
     */
    async _encodeVGram(encoder) {
        const comp = this._compression;
        const v = comp.temporalCompressed;
        const nFramesPadded = comp.nFramesPadded;
        this._encodeCellGram(encoder, "v", v, v, nFramesPadded, nFramesPadded, this._gram, true);
        this._encodeRowSums(encoder, "v", v, nFramesPadded, 0, comp.nFrames, this._vSums, comp.rank);
    }

    /** per cell out_c (+)= alpha * P_c Q_c^T over the first nK columns of the rows, see cell_gram_bounds.wgsl */
    _encodeCellGram(encoder, key, p, q, nK, kStride, out, symmetric, { accumulate = false, alpha = 1.0 } = {}) {
        const comp = this._compression;
        const tiles = comp.spatialCompressed;
        const shader = this._shader("cell_gram_bounds", key);
        setConstantsAndResources(
            shader,
            {
                max_cell_cols: comp.maxCellCols,
                n_k: nK,
                k_stride4: kStride / 4,
                symmetric,
                accumulate,
                alpha,
                n_cells_x: comp.nCells[1],
                kc: this._gramChunkColumns,
            },
            { 0: tiles.cellColPtr, 1: tiles.cellCols, 2: this._gramPtr, 3: p, 4: q, 5: out }
        );
        // workgroups of 256 blocks per cell, for the cell with the most blocks
        const nb = Math.ceil(comp.maxCellCols / 4);
        const maxBlocks = symmetric ? (nb * (nb + 1)) / 2 : nb * nb;
        shader.encode(encoder, comp.nCells[1], comp.nCells[0], Math.ceil(maxBlocks / 256));
    }

    /**
     * quadratic and linear forms of the rows of U with the matrices of the cells and a vector, see
     * cell_quadratic_form_bounds.wgsl
     */
    _encodeQuadraticForm(encoder, key, gram, sums, epilogue, nSum, out0, out1, noiseTerm = 0) {
        const comp = this._compression;
        const tiles = comp.spatialCompressed;
        const shader = this._shader("cell_quadratic_form_bounds", key);
        setConstantsAndResources(
            shader,
            {
                cell_size: comp.cellSize,
                n_cells_x: comp.nCells[1],
                height: comp.fovShape[0],
                width: comp.fovShape[1],
                max_cell_cols: comp.maxCellCols,
                epilogue,
                n_sum: nSum,
            },
            {
                0: tiles.cellColPtr,
                1: tiles.cellCols,
                2: tiles.tiles,
                3: this._gramPtr,
                4: gram,
                5: sums,
                6: out0,
                7: out1,
            }
        );
        shader.setUniform(8, new Float32Array([noiseTerm, 0, 0, 0]));
        shader.encode(encoder, comp.nCells[1], comp.nCells[0]);
    }

    /**
     * The norms of the rows of U (V - q0 q1) with the ring term of signals, for the residual correlation images of
     * updateResidual with that ring term: masknmf's norms of U V and the terms of the ring term in
     * _compute_residual_correlation_image, which it computes with the current ring term each time. From the Gram
     * matrices of the cells: (V - q0 q1)(V - q0 q1)^T = V V^T + q0 (q0 H)^T - 2 q0 X^T on the rows that the quadratic
     * forms read, with X = V q1^T and H = q1 q1^T.
     */
    setUvNorms(signals) {
        const comp = this._compression;
        const rrp = signals.ringRankPadded;
        const encoder = this._newEncoder();
        let gram = this._gram;
        if (rrp > 0) {
            const q0 = signals.buffers.ringLeft;
            const x = this._encodeVQ1(encoder, signals);
            const h = this._encodeQ1Gram(encoder, signals);
            // q0 H, as q0 H^T: H is exactly symmetric, both entries are the same products in the same order
            const y = this._buffer("y", 4 * comp.rank * rrp);
            const g = this._gemm("y");
            g.setArguments(q0, h, y, comp.rank, rrp, rrp);
            g.encode(encoder);

            gram = this._buffer("ring_gram", 4 * this._gramSize);
            encoder.copyBufferToBuffer(this._gram, 0, gram, 0, 4 * this._gramSize);
            for (const [key, operand, alpha] of [
                ["q0_h", y, 1.0],
                ["x", x, -2.0],
            ]) {
                this._encodeCellGram(encoder, key, q0, operand, rrp, rrp, gram, false, { accumulate: true, alpha });
            }
        }
        this._encodeQuadraticForm(encoder, "uv_norms", gram, this._vSums, 2, 1, this._uvNorms, this._unused);
        this._submit(encoder);
    }

    /** X = V q1^T [rank, ring_rank_padded] with the ring term of signals */
    _encodeVQ1(encoder, signals) {
        const comp = this._compression;
        const rrp = signals.ringRankPadded;
        // X sums all frames and the correction cancels much of V V^T, so more splits and shorter sums in each: for a
        // ring rank of 40 the default target gives 5 splits of 3904 frames, with twice masknmf's error of uvNorms
        // (sanity_check_correlation.py)
        const x = this._buffer("x", 4 * comp.rank * rrp);
        const g = this._gemm("x", { targetWorkgroups: 2048 });
        g.setArguments(comp.temporalCompressed, signals.buffers.ringRight, x, comp.rank, rrp, comp.nFramesPadded);
        g.encode(encoder);
        return x;
    }

    /** H = q1 q1^T [ring_rank_padded, ring_rank_padded] with the ring term of signals */
    _encodeQ1Gram(encoder, signals) {
        const rrp = signals.ringRankPadded;
        const q1 = signals.buffers.ringRight;
        const h = this._buffer("h", 4 * rrp * rrp);
        const g = this._gemm("h");
        g.setArguments(q1, q1, h, rrp, rrp, this._compression.nFramesPadded);
        g.encode(encoder);
        return h;
    }

    /** q1 1 in the first row of a [4, ring_rank_padded] matrix with the ring term of signals */
    _encodeQ1Sums(encoder, signals) {
        const comp = this._compression;
        const rrp = signals.ringRankPadded;
        const q1Sums = this._buffer("q1_sums", 16 * rrp);
        encoder.clearBuffer(q1Sums);
        this._encodeRowSums(encoder, "q1", signals.buffers.ringRight, comp.nFramesPadded, 0, comp.nFrames, q1Sums, rrp);
        return q1Sums;
    }

    /**
     * c~ q1^T [roundUp(n_signals, 4), ring_rank_padded] from the standardized traces c~ of _encodeStandardize and the
     * ring term of signals
     */
    _encodeCQ1(encoder, cTilde, signals) {
        const n4 = roundUp(signals.nSignals, 4);
        const rrp = signals.ringRankPadded;
        const cQ1 = this._buffer("c_q1", 4 * n4 * rrp);
        const g = this._gemm("c_q1");
        g.setArguments(cTilde, signals.buffers.ringRight, cQ1, n4, rrp, this._compression.nFramesPadded);
        g.encode(encoder);
        return cQ1;
    }

    /**
     * masknmf's background-to-signal correlation images at the end of a pass (_compute_standard_correlation_image of
     * U q0 q1 without the noise term) with the ring term of signals: the mean and normalizer of the background movie
     * U q0 q1 at each pixel. From the Gram matrices of the cells: (q0 q1)(q0 q1)^T = q0 (q0 H)^T with H = q1 q1^T.
     * Without a ring term both are 0.
     */
    setBackgroundImages(signals) {
        const comp = this._compression;
        const rrp = signals.ringRankPadded;
        const encoder = this._newEncoder();
        if (rrp === 0) {
            encoder.clearBuffer(this._bkgdCorrImgMean);
            encoder.clearBuffer(this._bkgdCorrImgNormalizer);
            this._submit(encoder);
            return;
        }
        const q0 = signals.buffers.ringLeft;
        const h = this._encodeQ1Gram(encoder, signals);
        // q0 H, as q0 H^T: H is exactly symmetric, both entries are the same products in the same order
        const y = this._buffer("y", 4 * comp.rank * rrp);
        let g = this._gemm("y");
        g.setArguments(q0, h, y, comp.rank, rrp, rrp);
        g.encode(encoder);
        const gram = this._buffer("background_gram", 4 * this._gramSize);
        this._encodeCellGram(encoder, "background", q0, y, rrp, rrp, gram, false);

        // q0 q1 1: q1 1 in the first row of a [4, rrp] matrix, q0 q1 1 in the first column of [rank, 4]
        const q1Sums = this._encodeQ1Sums(encoder, signals);
        const ringV = this._buffer("ring_v", 16 * comp.rank);
        g = this._gemm("ring_v");
        g.setArguments(q0, q1Sums, ringV, comp.rank, 4, rrp);
        g.encode(encoder);
        const backgroundSums = this._buffer("background_sums", 4 * comp.rank);
        const shader = this._shader("gather_columns", "background_sums");
        setConstantsAndResources(
            shader,
            { n_rows: comp.rank, x_stride: 4, n_columns: 1, n_out_cols: 1 },
            { 0: ringV, 1: createBuffer(new Uint32Array(1)), 2: backgroundSums }
        );
        shader.encode(encoder, 1, ...dispatchGrid(comp.rank));

        this._encodeQuadraticForm(
            encoder,
            "background",
            gram,
            backgroundSums,
            0,
            this.nFrames,
            this._bkgdCorrImgNormalizer,
            this._bkgdCorrImgMean
        );
        this._submit(encoder);
    }

    /**
     * [c~ [roundUp(n_signals, 4), n_frames_padded], its rows beyond the signals 0, the stats and max |c| of
     * standardize.wgsl]
     */
    _encodeStandardize(encoder, signals) {
        const comp = this._compression;
        const n = signals.nSignals;
        const cTilde = this._buffer("c_tilde", 4 * roundUp(n, 4) * comp.nFramesPadded);
        encoder.clearBuffer(cTilde);
        const stats = this._buffer("stats", 16 * n);
        const maxAbs = this._buffer("max_abs", 4 * n);
        const shader = this._shader("standardize", null, { reductions: true });
        setConstantsAndResources(
            shader,
            { n_frames: comp.nFrames, n4: comp.nFramesPadded / 4 },
            { 0: signals.buffers.temporalDemixed, 1: cTilde, 2: stats, 3: maxAbs }
        );
        shader.encode(encoder, n);
        return [cTilde, stats, maxAbs];
    }

    /**
     * W = V c~ [rank, roundUp(signalIndices.length, 4)] of the signals signalIndices, all signals or the last ones,
     * from their rows of the standardized traces c~ of _encodeStandardize, into out
     */
    _encodeW(encoder, key, cTilde, signalIndices, out) {
        const comp = this._compression;
        const nFramesPadded = comp.nFramesPadded;
        const n = signalIndices.length;
        const n4 = roundUp(n, 4);
        let source = cTilde;
        if (n > 0 && signalIndices[0] > 0) {
            // the rows of c~ of the last signals, in a buffer of their own
            source = this._buffer(`${key}_c_tilde`, 4 * n4 * nFramesPadded);
            encoder.clearBuffer(source);
            encoder.copyBufferToBuffer(cTilde, 4 * signalIndices[0] * nFramesPadded, source, 0, 4 * n * nFramesPadded);
        }
        // 8 splits of the frames: the residual normalizer cancels much of each pixel's energy, with 1 split its error
        // was 5 times masknmf's (sanity_check_residual.py). The splits add into W, their partial products would be 8
        // times its size
        const g = this._gemm(key, { nSplits: 8, accumulateSplits: true });
        g.setArguments(comp.temporalCompressed, source, out, comp.rank, n4, nFramesPadded);
        g.encode(encoder);
    }

    /**
     * products[e] = c_s . c~_i for each edge e = (i, s) of the graph [neighborPtr, neighbors] of the signals, on the
     * host and in graphBuffers, and selfProducts[i] = c_i . c~_i if selfProducts is given (trace_products.wgsl), from
     * the standardized traces c~ of _encodeStandardize
     */
    _encodeTraceProducts(encoder, key, signals, cTilde, graph, graphBuffers, products, selfProducts) {
        const comp = this._compression;
        const constants = { n4: comp.nFramesPadded / 4 };
        if (selfProducts === null) {
            constants.compute_self_products = false;
        }
        const shader = this._shader("trace_products", key, { reductions: true });
        setConstantsAndResources(shader, constants, {
            0: signals.buffers.temporalDemixed,
            1: cTilde,
            2: graphBuffers[0],
            3: graphBuffers[1],
            4: products,
            5: selfProducts ?? this._unused,
        });
        shader.setUniform(6, new Uint32Array([signals.nSignals, 0, 0, 0]));
        shader.encode(encoder, ...dispatchGrid(signals.nSignals));
    }

    /** the other of the two buffers of W, so that the previous W can be read while the next one is written */
    _nextW(nbytes) {
        this._wTurn = 1 - this._wTurn;
        return this._buffer(`w_${this._wTurn}`, nbytes);
    }

    /**
     * masknmf's merge test (_compute_indices_to_merge): the pairs of signals whose supports dilated by an 11 x 11 box
     * overlap and whose standard correlation images, thresholded at mergeThreshold over the whole field of view,
     * overlap by more than overlapThreshold of each thresholded area (an area of 0 counts as 1). Standardizes the
     * traces and computes W = V c~ for all signals, which the residual correlation images reuse.
     *
     * Returns [n_pairs, 2] (flat, row-major), pairs (i, j) with i < j, sorted.
     */
    async getMergePairs(signals, mergeThreshold = 0.8, overlapThreshold = 0.4) {
        const comp = this._compression;
        const tiles = comp.spatialCompressed;
        const n = signals.nSignals;
        const n4 = roundUp(n, 4);
        const nCells = comp.nCells[0] * comp.nCells[1];
        const nWords = Math.ceil(comp.cellSize ** 2 / 32);
        const rowWords = roundUp(nCells * nWords, 4);

        let encoder = this._newEncoder();
        const [cTilde, stats] = this._encodeStandardize(encoder, signals);
        // which overwrites those of the last updateResidual
        this._residualBuffers = null;
        const w = this._nextW(4 * comp.rank * n4);
        this._encodeW(encoder, "w", cTilde, Uint32Array.from({ length: n }, (_, i) => i), w);
        this._w = [w, n4];
        const bits = this._buffer("bits", 4 * n * rowWords);
        encoder.clearBuffer(bits);
        let shader = this._shader("standard_image_bitmasks_bounds");
        const constants = {
            cell_size: comp.cellSize,
            n_cells_x: comp.nCells[1],
            height: comp.fovShape[0],
            width: comp.fovShape[1],
            threshold: mergeThreshold,
            row_words: rowWords,
        };
        // the columns of U staged at once, as many as the workgroup memory of the device holds: the same sums
        constants.chunk_cols = getFittingConstant("standard_image_bitmasks_bounds.wgsl", constants, "chunk_cols", [
            comp.maxCellCols,
            ...[128, 64, 32, 16].filter((n) => n < comp.maxCellCols),
        ]);
        setConstantsAndResources(
            shader,
            constants,
            {
                0: tiles.cellColPtr,
                1: tiles.cellCols,
                2: tiles.tiles,
                3: w,
                4: this._stdCorrImgMean,
                5: this._stdCorrImgNormalizer,
                6: stats,
                7: bits,
            }
        );
        shader.setUniform(8, new Uint32Array([n, n4, 0, 0]));
        shader.encode(encoder, Math.ceil(n / 64), comp.nCells[1], comp.nCells[0]);
        this._submit(encoder);

        // the candidate pairs on the host while the GPU computes, and each of their signals with itself for the areas
        const s = signals.structures;
        const pairs = getCandidatePairs(s.aPixels, getEntryGroups(s.aPtr), n, comp.fovShape);
        const nPairs = pairs.length / 2;
        if (nPairs === 0) {
            this._mergeCandidates = [pairs, new Uint32Array(0), new Float32Array(n).fill(1)];
            return pairs;
        }
        const paired = sortedUnique(pairs);
        const allPairs = new Uint32Array(2 * (nPairs + paired.length));
        allPairs.set(pairs);
        paired.forEach((signal, k) => {
            allPairs.set([signal, signal], 2 * (nPairs + k));
        });
        const nAllPairs = allPairs.length / 2;

        encoder = this._newEncoder();
        const overlapCounts = this._buffer("overlap_counts", 4 * nAllPairs);
        shader = this._shader("bitmask_overlaps", null, { reductions: true });
        setConstantsAndResources(
            shader,
            { n_row_words: rowWords },
            { 0: bits, 1: createBuffer(allPairs), 2: overlapCounts }
        );
        shader.setUniform(3, new Uint32Array([nAllPairs, 0, 0, 0]));
        shader.encode(encoder, ...dispatchGrid(nAllPairs));
        this._submit(encoder);
        const counts = await readBuffer(overlapCounts, Uint32Array, nAllPairs);

        // masknmf's fractions in float32, areas of 0 as 1
        const areas = new Float32Array(n).fill(1);
        paired.forEach((signal, k) => {
            areas[signal] = Math.max(counts[nPairs + k], 1);
        });
        const threshold = Math.fround(overlapThreshold);
        const merged = [];
        for (let p = 0; p < nPairs; p++) {
            const [i, j] = [pairs[2 * p], pairs[2 * p + 1]];
            if (Math.fround(counts[p] / areas[i]) > threshold && Math.fround(counts[p] / areas[j]) > threshold) {
                merged.push(i, j);
            }
        }
        this._mergeCandidates = [pairs, counts.slice(0, nPairs), areas];
        return Uint32Array.from(merged);
    }

    /**
     * Of the last getMergePairs: [the candidate pairs [n_pairs, 2], the number of pixels where both of their
     * thresholded images are above the threshold, the number of pixels above it for each signal as masknmf divides by
     * it, 0 as 1 (1 for the signals in no pair)]
     */
    getMergeCandidates() {
        return this._mergeCandidates;
    }

    /**
     * masknmf's residual correlation images (_compute_residual_correlation_image) of signals, with their ring term,
     * the robust noise term and the uvNorms of setUvNorms, which must have their ring term: masknmf's mean of U V' and
     * the normalizer of the residual at each pixel and the values of each signal's image on its support, with their
     * max per signal for the support update (getSignalsToKeep).
     *
     * W = V c~ of the signals of the previous getMergePairs or updateResidual is reused: signal j < preserved.length is
     * signal preserved[j] there, W is computed for the signals after them. preserved null: the same signals, an empty
     * preserved: W is computed for all signals, also without a previous one.
     */
    updateResidual(signals, preserved = null) {
        const comp = this._compression;
        const tiles = comp.spatialCompressed;
        const s = signals.structures;
        const b = signals.buffers;
        const n = signals.nSignals;
        const n4 = roundUp(n, 4);
        const rank = comp.rank;
        const kept = preserved ?? Uint32Array.from({ length: n }, (_, i) => i);
        const nAdded = n - kept.length;

        const encoder = this._newEncoder();
        const [cTilde, stats, maxAbs] = this._encodeStandardize(encoder, signals);

        // W: the preserved signals' columns, a GEMM for the others
        const [source, sourceN4] = kept.length === 0 ? [this._unused, 0] : this._w;
        const addedN4 = roundUp(nAdded, 4);
        let wAdded = this._unused;
        if (nAdded > 0) {
            wAdded = this._buffer("w_added", 4 * rank * addedN4);
            // 8 splits as for W in getMergePairs, the default target gives 1 split for 257 or more signals
            const added = Uint32Array.from({ length: nAdded }, (_, i) => kept.length + i);
            this._encodeW(encoder, "w_added", cTilde, added, wAdded);
        }
        const w = this._nextW(4 * rank * n4);
        let shader = this._shader("assemble_columns");
        setConstantsAndResources(
            shader,
            { n_rows: rank },
            { 0: source, 1: createBuffer(Uint32Array.from(kept)), 2: wAdded, 3: w }
        );
        shader.setUniform(4, new Uint32Array([sourceN4, addedN4, n4, kept.length, nAdded, 0, 0, 0]));
        shader.encode(encoder, Math.ceil(n4 / 256), ...dispatchGrid(rank));
        this._w = [w, n4];

        // W' = V' c~ and v' = V' 1 with V' = V - q0 q1
        const rrp = signals.ringRankPadded;
        let wPrime = w;
        let vPrime = this._vSums;
        if (rrp > 0) {
            const q0 = b.ringLeft;
            const cQ1 = this._encodeCQ1(encoder, cTilde, signals);
            const ringW = this._buffer("ring_w", 4 * rank * n4);
            let g = this._gemm("ring_w");
            g.setArguments(q0, cQ1, ringW, rank, n4, rrp);
            g.encode(encoder);
            wPrime = this._buffer("w_prime", 4 * rank * n4);
            this._encodeXSubY(encoder, "w_prime", w, ringW, wPrime, rank * n4, 1);

            // q1 1 in the first row of a [4, rrp] matrix, q0 q1 1 in the first column of [rank, 4]
            const q1Sums = this._encodeQ1Sums(encoder, signals);
            const ringV = this._buffer("ring_v", 16 * rank);
            g = this._gemm("ring_v");
            g.setArguments(q0, q1Sums, ringV, rank, 4, rrp);
            g.encode(encoder);
            vPrime = this._buffer("v_prime", 4 * rank);
            this._encodeXSubY(encoder, "v_prime", this._vSums, ringV, vPrime, rank, 4);
        }

        // c_s . c~_i for the signals that overlap
        const products = this._buffer("products", 4 * s.neighbors.length);
        const selfProducts = this._buffer("self_products", 4 * n);
        this._encodeTraceProducts(
            encoder,
            null,
            signals,
            cTilde,
            [s.neighborPtr, s.neighbors],
            [b.neighborPtr, b.neighbors],
            products,
            selfProducts
        );

        // T s^2 in float32, as masknmf computes it, passed as its bits
        const noise = Math.fround(this._robustNoise);
        const noiseTerm = new Float32Array([Math.fround(this.nFrames) * Math.fround(noise ** 2)]);
        const noiseBits = new Uint32Array(noiseTerm.buffer)[0];
        const norm2 = this._buffer("norm2", 4 * this._nPixels);
        const xEntries = this._buffer("x_entries", 4 * s.aPixels.length);
        const uvSums = this._buffer("uv_sums", 4 * this._nPixels);
        const [height, width] = comp.fovShape;
        const nFrames = this.nFrames;
        const constants = { cell_size: comp.cellSize, n_cells_x: comp.nCells[1], height, width, n_frames: nFrames };
        shader = this._shader("residual_pixels_bounds", null, { entryPoint: "residual_pixels_bounds_x" });
        setConstantsAndResources(shader, constants, {
            0: tiles.cellColPtr,
            1: tiles.cellCols,
            2: tiles.tiles,
            3: wPrime,
            4: vPrime,
            5: b.pixelPtr,
            6: b.pixelEntries,
            7: b.pixelSignals,
            18: xEntries,
            20: uvSums,
        });
        shader.setUniform(19, new Uint32Array([n4, noiseBits]));
        shader.encode(encoder, comp.nCells[1], comp.nCells[0]);
        shader = this._shader("residual_pixels_bounds");
        setConstantsAndResources(shader, constants, {
            5: b.pixelPtr,
            6: b.pixelEntries,
            7: b.pixelSignals,
            8: b.aValues,
            9: stats,
            10: b.neighborPtr,
            11: b.neighbors,
            12: products,
            13: selfProducts,
            14: this._uvNorms,
            15: this._residCorrImgMean,
            16: this._residCorrImgNormalizer,
            17: norm2,
            18: xEntries,
            20: uvSums,
        });
        shader.setUniform(19, new Uint32Array([n4, noiseBits]));
        shader.encode(encoder, comp.nCells[1], comp.nCells[0]);

        this._residCorrImgSupportValues = this._buffer("support_values", 4 * s.aPixels.length);
        this._signalMaxima = this._buffer("signal_maxima", 8 * n);
        shader = this._shader("residual_support_values", null, { reductions: true });
        setConstantsAndResources(
            shader,
            {},
            {
                0: b.aPtr,
                1: b.aPixels,
                2: b.aValues,
                3: b.pixelPtr,
                4: b.pixelEntries,
                5: b.pixelSignals,
                6: stats,
                7: maxAbs,
                8: b.neighborPtr,
                9: b.neighbors,
                10: products,
                11: selfProducts,
                12: norm2,
                13: xEntries,
                14: this._residCorrImgSupportValues,
                15: this._signalMaxima,
            }
        );
        shader.setUniform(16, new Uint32Array([n, noiseBits]));
        shader.encode(encoder, ...dispatchGrid(n));
        this._submit(encoder);
        this._residualSignals = signals;
        this._residualBuffers = { cTilde, wPrime };
    }

    /**
     * masknmf's deletion test (_flag_components_for_deletion) on the signals of the last updateResidual: the signals
     * with a value of their residual correlation image above deletionThreshold on their support and, if minBrightness
     * is not null, a brightness max |a| max |c| of at least minBrightness. Compared in float32 with the thresholds
     * rounded to float32, as torch compares them.
     *
     * Returns the indices of the signals to keep, sorted.
     */
    async getSignalsToKeep(deletionThreshold = 0.2, minBrightness = null) {
        const n = this._residualSignals.nSignals;
        const aPtr = this._residualSignals.structures.aPtr;
        const maxima = await readBuffer(this._signalMaxima, Float32Array, 2 * n);
        // a value above the threshold, as masknmf counts them: the max of the values is above it
        const threshold = Math.fround(deletionThreshold);
        const brightness = minBrightness === null ? null : Math.fround(minBrightness);
        const keep = [];
        let nCorrelated = 0;
        for (let i = 0; i < n; i++) {
            const correlated = aPtr[i + 1] > aPtr[i] && maxima[2 * i] > threshold;
            nCorrelated += correlated;
            if (correlated && (brightness === null || maxima[2 * i + 1] >= brightness)) {
                keep.push(i);
            }
        }
        if (keep.length === 0) {
            if (nCorrelated === 0) {
                throw new Error(
                    `all ${n} remaining signal(s) were deleted: none had a residual correlation above ` +
                        `deletion_threshold=${deletionThreshold}`
                );
            }
            throw new Error(`all ${n} remaining signal(s) were deleted: none met min_brightness=${minBrightness}`);
        }
        return Uint32Array.from(keep);
    }

    /**
     * masknmf's mask expansion (_mask_expansion_routine) of the signals of the last updateResidual, with the threshold
     * supportThreshold times the max of each signal's support values, compared in float32 as torch does: a keeps the
     * entries of the support at or above the threshold and those at the max, with their values, and has zeros at the
     * new pixels, the pixels of the support dilated by an 11 x 11 box where the signal's residual correlation image is
     * at or above the threshold. The new signals share c, b and the ring term buffers with the old ones, their groups
     * are computed from the new a with frameBatchSize, see SignalBuffers.
     */
    async expandMasks(supportThreshold = 0.9, frameBatchSize = null) {
        if (this._residualBuffers === null) {
            throw new Error("expandMasks needs an updateResidual after getMergePairs");
        }
        const comp = this._compression;
        const tiles = comp.spatialCompressed;
        const signals = this._residualSignals;
        const s = signals.structures;
        const b = signals.buffers;
        const n = signals.nSignals;
        const maxima = await readBuffer(this._signalMaxima, Float32Array, 2 * n);
        const supportMaxima = Float32Array.from({ length: n }, (_, i) => maxima[2 * i]);

        // the dilated supports, the entry of a at each of their pixels, and the signals with entries in them
        const [pixels, dilatedSignals, onSupport] = dilateSupports(s.aPixels, getEntryGroups(s.aPtr), n, comp.fovShape);
        const dilatedPtr = getPointers(bincount(dilatedSignals, n));
        const aEntries = new Uint32Array(pixels.length).fill(0xffffffff);
        let entry = 0;
        onSupport.forEach((on, k) => {
            if (on) {
                aEntries[k] = entry++;
            }
        });
        const [neighborPtr, neighbors] = computeDilatedOverlapGraph(pixels, dilatedSignals, s, n);

        // their products with the standardized traces, then the residual correlation images at the dilated pixels
        let encoder = this._newEncoder();
        const neighborPtrBuffer = createBuffer(neighborPtr);
        const neighborsBuffer = createBuffer(neighbors);
        const products = this._buffer("dilated_products", 4 * neighbors.length);
        this._encodeTraceProducts(
            encoder,
            "dilated",
            signals,
            this._residualBuffers.cTilde,
            [neighborPtr, neighbors],
            [neighborPtrBuffer, neighborsBuffer],
            products,
            null
        );
        const values = this._buffer("dilated_values", 4 * pixels.length);
        const dilatedX = this._buffer("dilated_x", 4 * pixels.length);
        const dilatedPtrBuffer = createBuffer(dilatedPtr);
        const pixelsBuffer = createBuffer(pixels);
        const aEntriesBuffer = createBuffer(aEntries);
        const constants = { cell_size: comp.cellSize, n_cells_x: comp.nCells[1], width: comp.fovShape[1] };
        const sizes = new Uint32Array([n, roundUp(n, 4), 0, 0]);
        const entryPoint = "residual_image_values_bounds_x";
        let shader = this._shader("residual_image_values_bounds", null, { entryPoint });
        setConstantsAndResources(shader, constants, {
            0: dilatedPtrBuffer,
            1: pixelsBuffer,
            2: aEntriesBuffer,
            3: tiles.cellColPtr,
            4: tiles.cellCols,
            5: tiles.tiles,
            6: this._residualBuffers.wPrime,
            18: dilatedX,
        });
        shader.setUniform(17, sizes);
        shader.encode(encoder, ...dispatchGrid(n));
        shader = this._shader("residual_image_values_bounds");
        setConstantsAndResources(shader, constants, {
            0: dilatedPtrBuffer,
            1: pixelsBuffer,
            2: aEntriesBuffer,
            7: this._residCorrImgNormalizer,
            8: b.pixelPtr,
            9: b.pixelEntries,
            10: b.pixelSignals,
            11: b.aValues,
            12: neighborPtrBuffer,
            13: neighborsBuffer,
            14: products,
            15: this._residCorrImgSupportValues,
            16: values,
            18: dilatedX,
        });
        shader.setUniform(17, sizes);
        shader.encode(encoder, ...dispatchGrid(n));
        this._submit(encoder);

        // the new supports among the dilated entries, and the place of each old entry among the new ones, no_index (see
        // scatter.wgsl) for the old entries that are dropped
        const dilatedValues = await readBuffer(values, Float32Array, pixels.length);
        const threshold = Math.fround(supportThreshold);
        const thresholds = supportMaxima.map((maximum) => Math.fround(maximum * threshold));
        const inSupport = Uint8Array.from(dilatedValues, (value, k) => {
            const signal = dilatedSignals[k];
            return value >= thresholds[signal] || (onSupport[k] && value === supportMaxima[signal]);
        });
        const places = [];
        let kept = 0;
        inSupport.forEach((isIn, k) => {
            if (onSupport[k]) {
                places.push(isIn ? kept : 0xffffffff);
            }
            kept += isIn;
        });

        // the values of the kept old entries at their places, zeros at the new entries
        const aValues = createEmptyBuffer(4 * kept);
        encoder = this._newEncoder();
        shader = this._shader("scatter");
        setConstantsAndResources(shader, {}, { 0: b.aValues, 1: createBuffer(Uint32Array.from(places)), 2: aValues });
        shader.setUniform(3, new Uint32Array([places.length, 0, 0, 0]));
        shader.encode(encoder, ...dispatchGrid(Math.ceil(places.length / 256)));
        this._submit(encoder);

        const expandedPixels = pixels.filter((_, k) => inSupport[k]);
        const expandedSignals = dilatedSignals.filter((_, k) => inSupport[k]);
        const expanded = SignalBuffers.fromBuffers(
            comp,
            expandedPixels,
            expandedSignals,
            n,
            aValues,
            b.temporalDemixed,
            b.b,
            { frameBatchSize }
        );
        expanded.setRingTermBuffers(b.ringLeft, b.ringRight, b.ringRightT, signals.ringRank);
        return expanded;
    }

    /** the residual correlation image means of the last updateResidual, copied back from the GPU */
    getResidCorrImgMean() {
        return readBuffer(this._residCorrImgMean, Float32Array, this._nPixels);
    }

    /** the residual correlation image normalizers of the last updateResidual, copied back from the GPU */
    getResidCorrImgNormalizer() {
        return readBuffer(this._residCorrImgNormalizer, Float32Array, this._nPixels);
    }

    /**
     * the values on the support of a of the signals of the last updateResidual, in the order of their entries
     * (signal-major, see SignalBuffers.structures), copied back from the GPU
     */
    getResidCorrImgSupportValues() {
        const nEntries = this._residualSignals.structures.aPixels.length;
        return readBuffer(this._residCorrImgSupportValues, Float32Array, nEntries);
    }

    /** the background image means of the last setBackgroundImages, copied back from the GPU */
    getBkgdCorrImgMean() {
        return readBuffer(this._bkgdCorrImgMean, Float32Array, this._nPixels);
    }

    /** the background image normalizers of the last setBackgroundImages, copied back from the GPU */
    getBkgdCorrImgNormalizer() {
        return readBuffer(this._bkgdCorrImgNormalizer, Float32Array, this._nPixels);
    }

    /** [n_pixels] norms of the rows of U (V - q0 q1), see setUvNorms */
    get uvNorms() {
        return this._uvNorms;
    }

    /** uvNorms, copied back from the GPU */
    getUvNorms() {
        return readBuffer(this._uvNorms, Float32Array, this._nPixels);
    }

    /** masknmf's robust noise term: the 0.1 quantile over the pixels of the std of U V */
    get robustNoise() {
        return this._robustNoise;
    }

    /** [n_pixels] mean of U V over the frames */
    get stdCorrImgMean() {
        return this._stdCorrImgMean;
    }

    /** [n_pixels] norm of U V - mean over the frames, with the robust noise term */
    get stdCorrImgNormalizer() {
        return this._stdCorrImgNormalizer;
    }

    /** stdCorrImgMean, copied back from the GPU */
    getStdCorrImgMean() {
        return readBuffer(this._stdCorrImgMean, Float32Array, this._nPixels);
    }

    /** stdCorrImgNormalizer, copied back from the GPU */
    getStdCorrImgNormalizer() {
        return readBuffer(this._stdCorrImgNormalizer, Float32Array, this._nPixels);
    }
}
