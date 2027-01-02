// masknmf's filters of an out-of-core compression (docs/out_of_core/out_of_core_svd.pdf), see OutOfCoreFilters, as
// python/w_fastophys/out_of_core/_filters.py.

import { CompressionBuffers } from "../compress/compression.js";
import {
    CompressionFilters,
    FILTERS_SHADERS,
    getHighpassBatch,
    getHouseholderQ,
    getRightRows,
    getScaledComponents,
    getSvd,
} from "../compress/filters.js";
import {
    GPUComputation,
    createBuffer,
    dispatchGrid,
    readBuffer,
    readBuffers,
    roundUp,
    setConstantsAndResources,
    writeBuffer,
} from "../core/gpu.js";
import { OutOfCoreCompression } from "./compressor.js";
import { addToSums } from "./sums.js";
import { VFile } from "./v_file.js";

// the WGSL files of OutOfCoreFilters, for preloadShaders
export const OUT_OF_CORE_FILTERS_SHADERS = [...FILTERS_SHADERS, "out_of_core/v_columns.wgsl"];

/** U, its local projector and the mean and noise std images of compression on the GPU, without V */
export function getSpatialBuffers(compression) {
    return new CompressionBuffers({
        shape: compression.shape,
        rank: compression.rank,
        u: compression.u,
        uLocalProjector: compression.uLocalProjector,
        v: null,
        meanImage: compression.meanImage,
        noiseStdImage: compression.noiseStdImage,
    });
}

/**
 * frees the GPU buffers of spatial, a CompressionBuffers of getSpatialBuffers, now: U, its local projector, their
 * structures and the images. Its copies of withTemporal share U and its structures, which they then lose
 */
export function destroySpatialBuffers(spatial) {
    const { spatialCompressed, spatialCompressedLocalProjector } = spatial;
    for (const buffer of [
        spatial.blockColPtr,
        spatial.colBlock,
        spatial.blockRects,
        spatialCompressed.cellColPtr,
        spatialCompressed.cellCols,
        spatialCompressed.tiles,
        spatialCompressedLocalProjector.tiles,
        spatial.meanImage,
        spatial.noiseVarianceImage,
    ]) {
        buffer.destroy();
    }
}

/**
 * The rows of V' = V - P R - means 1^T of the global signal filter of compression, an OutOfCoreCompression, computed
 * from the rows of its V where they are read, in float64 and rounded to float32 as the Python version writes them to
 * its file: p [nColumns, rank] and the means [nColumns], float64, right [rank, nFrames], float64. As the files of V
 * (VFile), read(first, last) gives the rows of the frames first:last, [last - first, nColumns] float32.
 */
class GlobalRemovedV {
    constructor(compression, p, right, means, rank) {
        this._compression = compression;
        this._p = p;
        this._right = right;
        this._means = means;
        this._rank = rank;
        this.nFrames = compression.nFrames;
        this.nColumns = compression.rank;
    }

    async read(first, last) {
        const v = await this._compression.readV(first, last);
        return subtractGlobalSignal(v, first, last - first, this);
    }
}

/**
 * The rows v [n, nColumns] of the frames from first less P R and the means of global, a GlobalRemovedV, in place:
 * float64 values rounded to float32. A function apart from the async GlobalRemovedV.read, in which Firefox ran the
 * loop several times slower, with the values of R of a frame loaded once for all columns
 */
function subtractGlobalSignal(v, first, n, { _p: p, _right: right, _means: means, _rank: rank, nColumns, nFrames }) {
    const r = new Float64Array(rank);
    for (let t = 0; t < n; t++) {
        for (let i = 0; i < rank; i++) {
            r[i] = right[i * nFrames + first + t];
        }
        const row = t * nColumns;
        for (let c = 0; c < nColumns; c++) {
            let projected = 0;
            for (let i = 0; i < rank; i++) {
                projected += r[i] * p[c * rank + i];
            }
            v[row + c] = v[row + c] - projected - means[c];
        }
    }
    return v;
}

/**
 * V of chunks of frames of out-of-core compressions on the GPU, for the filters and the max projections of their frames
 * (OutOfCoreFrames.computeMaxImages): encodeV
 */
export class OutOfCoreVChunks extends GPUComputation {
    constructor() {
        super();
        // the columns of the file of V and their offsets on the GPU by compression, for v_columns.wgsl, and the terms
        // of rows_combination.wgsl by GlobalRemovedV: { rowPtr, cols, coefficients }
        this._vColumns = new Map();
        this._globalTerms = new Map();
    }

    /**
     * V of the frames first:first + n of compression, an OutOfCoreCompression, into v [rank, nCols] on the GPU, 0 in
     * its columns n:nCols, encoded into encoder after a write of the rows of the file of V (one call per submission):
     * the rows with the columns and the offsets of compression, as readV selects them (v_columns.wgsl); for the V of
     * the global signal filter (GlobalRemovedV) V of the compression that it filters less P R and the means, in
     * float32 as CompressionFilters subtracts them (rows_combination.wgsl). depth: the GlobalRemovedV before it, for
     * buffers of its own
     */
    async encodeV(encoder, compression, first, n, v, nCols, depth = 0) {
        const global = compression.vFile instanceof GlobalRemovedV ? compression.vFile : null;
        if (global === null) {
            const rows = await compression.vFile.read(first, first + n);
            const rowsBuffer = this._buffer("v_rows", rows.byteLength);
            writeBuffer(rowsBuffer, rows);
            const { columns, offsets } = this._getVColumns(compression);
            const shader = this._shader("out_of_core/v_columns", "chunks");
            setConstantsAndResources(
                shader,
                { rank: compression.rank, n_file_columns: compression.vFileColumns, n_cols: nCols },
                { 0: rowsBuffer, 1: columns, 2: offsets, 3: v }
            );
            shader.setUniform(4, new Uint32Array([n, 0, nCols, 0]));
            // tiles of 32 rows of v and 32 columns
            shader.encode(encoder, Math.ceil(compression.rank / 32), Math.ceil(nCols / 32));
            return;
        }
        const filtered = this._buffer(`v_unfiltered_${depth}`, 4 * global.nColumns * nCols);
        await this.encodeV(encoder, global._compression, first, n, filtered, nCols, depth + 1);
        // [R; 1] of the frames [rank + 1, nCols], 0 beyond them
        const m = global._rank + 1;
        const rows = new Float32Array(m * nCols);
        for (let i = 0; i < global._rank; i++) {
            const row = i * global.nFrames + first;
            rows.set(global._right.subarray(row, row + n), i * nCols);
        }
        rows.fill(1, global._rank * nCols, global._rank * nCols + n);
        const rowsBuffer = this._buffer(`global_rows_${depth}`, rows.byteLength);
        writeBuffer(rowsBuffer, rows);
        const { rowPtr, cols, coefficients } = this._getGlobalTerms(global);
        const shader = this._shader("rows_combination", `global_${depth}`);
        setConstantsAndResources(
            shader,
            { n4: nCols / 4, n_rows: global.nColumns },
            { 0: rowPtr, 1: cols, 2: coefficients, 3: rowsBuffer, 4: filtered, 5: v }
        );
        shader.encode(encoder, Math.ceil(nCols / 4 / 256), ...dispatchGrid(global.nColumns));
    }

    /** encodeV in an encoder of its own, submitted */
    async writeV(compression, first, n, v, nCols) {
        const encoder = this._newEncoder();
        await this.encodeV(encoder, compression, first, n, v, nCols);
        this._submit(encoder);
    }

    /** the columns of the file of V of compression and their offsets on the GPU, for v_columns.wgsl */
    _getVColumns(compression) {
        if (!this._vColumns.has(compression)) {
            this._vColumns.set(compression, {
                columns: createBuffer(Uint32Array.from(compression.vColumns)),
                offsets: createBuffer(Float32Array.from(compression.vOffsets ?? new Float32Array(compression.rank))),
            });
        }
        return this._vColumns.get(compression);
    }

    /**
     * the terms of V - P R - means of global, a GlobalRemovedV, for rows_combination.wgsl: coefficients -P and the
     * means rounded to float32, [n_columns, rank + 1], of the rows [R; 1], as CompressionFilters subtracts them
     */
    _getGlobalTerms(global) {
        if (!this._globalTerms.has(global)) {
            const { _p: p, _means: means, _rank: rank, nColumns } = global;
            const m = rank + 1;
            const coefficients = new Float32Array(nColumns * m);
            for (let c = 0; c < nColumns; c++) {
                for (let i = 0; i < rank; i++) {
                    coefficients[c * m + i] = -p[c * rank + i];
                }
                coefficients[c * m + rank] = -Math.fround(means[c]);
            }
            this._globalTerms.set(global, {
                rowPtr: createBuffer(Uint32Array.from({ length: nColumns + 1 }, (_, i) => i * m)),
                cols: createBuffer(Uint32Array.from({ length: m * nColumns }, (_, e) => e % m)),
                coefficients: createBuffer(coefficients),
            });
        }
        return this._globalTerms.get(global);
    }

    /** frees the buffers by name and the buffers of the columns and of the terms now, see GPUComputation.destroy */
    destroy() {
        for (const buffers of [...this._vColumns.values(), ...this._globalTerms.values()]) {
            Object.values(buffers).forEach((buffer) => buffer.destroy());
        }
        this._vColumns.clear();
        this._globalTerms.clear();
        super.destroy();
    }
}

/**
 * masknmf's filters of an out-of-core compression (OutOfCoreCompression), as CompressionFilters computes them in the
 * GPU memory, with V read from the file of the compression in chunks of its streamingChunkFrames frames:
 * filterGlobalSignal (filter_global_signal_compression_array) and filterSpatialHighpass
 * (spatial_filter_compressed_array). The products with U run on the GPU with the kernels of CompressionFilters, U and
 * its local projector in the GPU memory without V (getSpatialBuffers). Each filter returns the filtered compression,
 * which shares U and its local projector, without a trend. As OutOfCoreFilters of the Python version, except that the
 * V of the global signal filter is computed from V where it is read (GlobalRemovedV, or OutOfCoreVChunks): the
 * Python version writes it to a file of its own, which only the spatial highpass reads; and that the products with V
 * run on the GPU in float32 for each chunk of frames, as CompressionFilters computes them, where the Python version
 * computes them on the CPU in float64.
 */
export class OutOfCoreFilters extends CompressionFilters {
    constructor() {
        super();
        // V of the chunks of frames on the GPU
        this._vChunks = new OutOfCoreVChunks();
    }

    /**
     * masknmf's filter_global_signal_compression_array, see CompressionFilters.filterGlobalSignal: the top rank
     * components G s R of a randomized SVD of U V with rank + numOversamples random columns are subtracted from V after
     * the projection of G s onto the spatial basis with U's local projector, V' = V - U_proj^T (G s) R, and V' is
     * centered over the frames. Two reads of V: V Omega and the sums of V, then B = Q^T U V, each a GEMM for each chunk
     * of frames on the GPU, whose results are added over the chunks in float64. The random matrix is drawn on the GPU
     * from seed, as CompressionFilters draws it.
     */
    async filterGlobalSignal(compression, { rank = 3, numOversamples = 5, seed = 0 } = {}) {
        const spatial = getSpatialBuffers(compression);
        const [nFrames, height, width] = compression.shape;
        const nPixels = height * width;
        const nColumns = compression.rank;
        const columns4 = roundUp(nColumns, 4);
        const chunk = compression.streamingChunkFrames;
        const chunk4 = roundUp(Math.min(chunk, nFrames), 4);
        const k = rank + numOversamples;
        const k8 = roundUp(k, 8);
        const r8 = roundUp(rank, 8);

        // Omega^T [k8, n_frames_padded], then the first read: V [n_columns, chunk4] of each chunk, V Omega [n_columns,
        // k8] and the sums of V
        let encoder = this._newEncoder();
        const omegaT = this._encodeOmega(encoder, spatial, k, k8, null, seed);
        this._submit(encoder);
        const v = this._buffer("global_v", 4 * nColumns * chunk4);
        const omegaChunk = this._buffer("global_omega_chunk", 4 * k8 * chunk4);
        const vOmegaChunk = this._buffer("global_v_omega", 4 * nColumns * k8);
        const vSumsChunk = this._buffer("global_v_sums", 4 * nColumns);
        const vOmega = new Float64Array(nColumns * k8);
        const vSums = new Float64Array(nColumns);
        for (let start = 0; start < nFrames; start += chunk) {
            const n = Math.min(chunk, nFrames - start);
            encoder = this._newEncoder();
            await this._vChunks.encodeV(encoder, compression, start, n, v, chunk4);
            // the columns of Omega^T of the frames of the chunk, 0 beyond them
            encoder.clearBuffer(omegaChunk);
            for (let i = 0; i < k; i++) {
                const offset = 4 * (i * spatial.nFramesPadded + start);
                encoder.copyBufferToBuffer(omegaT, offset, omegaChunk, 4 * i * chunk4, 4 * n);
            }
            const g = this._gemm("global_v_omega");
            g.setArguments(v, omegaChunk, vOmegaChunk, nColumns, k8, chunk4);
            g.encode(encoder);
            this._encodeRowSums(encoder, "global_v", v, chunk4, 0, n, vSumsChunk, nColumns);
            this._submit(encoder);
            const [product, sums] = await readBuffers([
                [vOmegaChunk, Float32Array, nColumns * k8],
                [vSumsChunk, Float32Array, nColumns],
            ]);
            addToSums(vOmega, product);
            addToSums(vSums, sums);
        }

        // Y^T = (U V Omega)^T [k8, n_pixels] and its QR
        const phi = this._buffer("global_phi", 4 * nColumns * k8);
        writeBuffer(phi, Float32Array.from(vOmega));
        const yT = this._buffer("global_y_t", 4 * k8 * nPixels);
        encoder = this._newEncoder();
        this._encodeCellSpmm(encoder, spatial, phi, yT, k8);
        this._submit(encoder);
        const q = getHouseholderQ(await readBuffer(yT, Float32Array, k * nPixels), nPixels, k);

        // U^T Q [n_columns, k8] and its transpose [k8, columns4], then the second read: B = (U^T Q)^T V [k, n_frames],
        // a GEMM of (U^T Q)^T and V^T [chunk4, columns4] for each chunk, as CompressionFilters computes it, and its SVD
        const qT = new Float32Array(k8 * nPixels);
        qT.set(q);
        const qTBuffer = this._buffer("global_q_t", qT.byteLength);
        writeBuffer(qTBuffer, qT);
        const uQ = this._buffer("global_u_q", 4 * nColumns * k8);
        const uQT = this._buffer("global_u_q_t", 4 * k8 * columns4);
        const vT = this._buffer("global_v_t", 4 * chunk4 * columns4);
        encoder = this._newEncoder();
        this._encodeProjection(encoder, spatial, spatial.spatialCompressed, qTBuffer, k8, k8, uQ);
        // the columns n_columns:columns4 of the transposes stay 0
        encoder.clearBuffer(uQT);
        encoder.clearBuffer(vT);
        this._encodeTranspose(encoder, "global_u_q", uQ, nColumns, k8, uQT, columns4);
        this._submit(encoder);
        const bChunk = this._buffer("global_b", 4 * k8 * chunk4);
        const b = new Float64Array(k * nFrames);
        for (let start = 0; start < nFrames; start += chunk) {
            const n = Math.min(chunk, nFrames - start);
            encoder = this._newEncoder();
            await this._vChunks.encodeV(encoder, compression, start, n, v, chunk4);
            this._encodeTranspose(encoder, "global_v", v, nColumns, chunk4, vT, columns4);
            // the shortest splits of the columns of U that the GEMM takes, for accuracy over large ranks
            const g = this._gemm("global_b", { nSplits: Math.floor(columns4 / 256), accumulateSplits: true });
            g.setArguments(uQT, vT, bChunk, k8, chunk4, columns4);
            g.encode(encoder);
            this._submit(encoder);
            const values = await readBuffer(bChunk, Float32Array, k8 * chunk4);
            for (let i = 0; i < k; i++) {
                b.set(values.subarray(i * chunk4, i * chunk4 + n), i * nFrames + start);
            }
        }
        const { left, rightT, s } = getSvd(b, k, nFrames);

        // P = U_proj^T (G s) [n_columns, rank] with G = Q L, and the means of V - P R from the sums of V
        const gsT = getScaledComponents(q, left, s, k, rank, nPixels);
        const pBuffer = this._buffer("global_p", 4 * nColumns * r8);
        encoder = this._newEncoder();
        const projector = spatial.spatialCompressedLocalProjector;
        this._encodeProjection(encoder, spatial, projector, createBuffer(gsT), r8, rank, pBuffer);
        this._submit(encoder);
        const pPadded = await readBuffer(pBuffer, Float32Array, nColumns * r8);
        const p = new Float64Array(nColumns * rank);
        for (let c = 0; c < nColumns; c++) {
            for (let i = 0; i < rank; i++) {
                p[c * rank + i] = pPadded[c * r8 + i];
            }
        }
        const [right, rightMeans] = getRightRows(rightT, k, rank, nFrames);
        const means = Float64Array.from(vSums, (sum, c) => {
            let projected = 0;
            for (let i = 0; i < rank; i++) {
                projected += p[c * rank + i] * rightMeans[i];
            }
            return sum / nFrames - projected;
        });

        // V' = V - P R - means 1^T where it is read
        const vFile = new GlobalRemovedV(compression, p, right, means, rank);
        const { noiseStdImage } = compression;
        const filtered = await this._getFilteredCompression(spatial, compression, vFile, null, means, noiseStdImage);
        destroySpatialBuffers(spatial);
        return filtered;
    }

    /**
     * masknmf's spatial_filter_compressed_array, see CompressionFilters.filterSpatialHighpass: one read of V, in
     * batches of frames whose highpassed frames are projected onto the spatial basis into the file vName [n_frames,
     * rank] of the folder of the page (VFile). V of each chunk of frames is on the GPU (OutOfCoreVChunks), from which
     * the batches are gathered, and the projections of a batch are transposed into the rows of the file on the GPU. The
     * means of the columns of the file over the frames, from the sums of each batch on the GPU added in float64, are
     * subtracted where V is read (vOffsets of the filtered compression), and its noise image is ones.
     */
    async filterSpatialHighpass(compression, vName, filterSigma = 3) {
        const spatial = getSpatialBuffers(compression);
        const [nFrames, height, width] = compression.shape;
        const nColumns = compression.rank;
        const chunk = compression.streamingChunkFrames;
        const chunk4 = roundUp(Math.min(chunk, nFrames), 4);
        const [radius, weights] = this._getHighpassWeights(filterSigma);
        const batch = getHighpassBatch(nFrames, height * width);
        const v = this._buffer("highpass_v", 4 * nColumns * chunk4);
        const frames = this._buffer("highpass_frames", 4 * batch);
        const phi = this._buffer("highpass_phi", 4 * nColumns * batch);
        const projection = this._buffer("highpass_projection", 4 * nColumns * batch);
        const rowsBuffer = this._buffer("highpass_rows", 4 * batch * nColumns);
        const sumsBuffer = this._buffer("highpass_sums", 4 * nColumns);
        const vFile = await VFile.create(vName, nFrames, nColumns);
        const sums = new Float64Array(nColumns);
        for (let start = 0; start < nFrames; start += chunk) {
            const nChunk = Math.min(chunk, nFrames - start);
            let encoder = this._newEncoder();
            await this._vChunks.encodeV(encoder, compression, start, nChunk, v, chunk4);
            this._submit(encoder);
            for (let first = 0; first < nChunk; first += batch) {
                const n = Math.min(batch, nChunk - first);
                // the frames of the batch from V of the chunk, 0 beyond them, as CompressionFilters gathers them
                writeBuffer(frames, Uint32Array.from({ length: n }, (_, i) => first + i));
                encoder = this._newEncoder();
                const gather = this._shader("gather_columns", "highpass_chunk");
                setConstantsAndResources(
                    gather,
                    { n_rows: nColumns, x_stride: chunk4, n_columns: n, n_out_cols: batch },
                    { 0: v, 1: frames, 2: phi }
                );
                gather.encode(encoder, Math.ceil(batch / 256), ...dispatchGrid(nColumns));
                this._encodeHighpass(encoder, spatial, phi, n, batch, radius, weights, projection);
                this._encodeTranspose(encoder, "highpass_rows", projection, nColumns, batch, rowsBuffer, nColumns);
                this._encodeRowSums(encoder, "highpass_sums", projection, batch, 0, n, sumsBuffer, nColumns);
                this._submit(encoder);
                const [rows, batchSums] = await readBuffers([
                    [rowsBuffer, Float32Array, n * nColumns],
                    [sumsBuffer, Float32Array, nColumns],
                ]);
                addToSums(sums, batchSums);
                await vFile.write(start + first, rows);
            }
        }
        await vFile.flush();
        const means = Float64Array.from(sums, (sum) => sum / nFrames);
        const noise = new Float32Array(height * width).fill(1);
        const vOffsets = Float32Array.from(means);
        const filtered = await this._getFilteredCompression(spatial, compression, vFile, vOffsets, means, noise);
        destroySpatialBuffers(spatial);
        return filtered;
    }

    /** frees the buffers by name and those of the chunks of V now, see GPUComputation.destroy */
    destroy() {
        this._vChunks.destroy();
        super.destroy();
    }

    /**
     * the filtered compression of compression with the V of vFile [n_frames, rank] less vOffsets, the mean image
     * U means, as CompressionFilters computes it, and noiseStdImage
     */
    async _getFilteredCompression(spatial, compression, vFile, vOffsets, means, noiseStdImage) {
        const [, height, width] = compression.shape;
        const phi = new Float32Array(compression.rank * 8);
        means.forEach((mean, c) => (phi[c * 8] = mean));
        const meanImage = this._buffer("mean_image", 4 * 8 * height * width);
        const encoder = this._newEncoder();
        this._encodeCellSpmm(encoder, spatial, createBuffer(phi), meanImage, 8);
        this._submit(encoder);
        return new OutOfCoreCompression({
            shape: compression.shape,
            rank: compression.rank,
            u: compression.u,
            uLocalProjector: compression.uLocalProjector,
            vFile,
            vFileColumns: compression.rank,
            vColumns: Uint32Array.from({ length: compression.rank }, (_, j) => j),
            meanImage: await readBuffer(meanImage, Float32Array, height * width),
            noiseStdImage,
            streamingChunkFrames: compression.streamingChunkFrames,
            vOffsets,
        });
    }
}
