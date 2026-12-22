// masknmf's decompositions of the blocks of the out-of-core compression from the sums of the first read, on the GPU in
// float32 (docs/out_of_core/out_of_core_svd.pdf), see GramDecomposition, as
// python/w_fastophys/out_of_core/_gram_decomposition.py.

import {
    GPUComputation,
    createBuffer,
    dispatchGrid,
    getFittingConstant,
    readBuffers,
    setConstantsAndResources,
} from "../core/gpu.js";
import { N_OVERSAMPLES, N_POWER_ITERATIONS } from "../compress/compressor.js";
import { TILE } from "./first_read.js";

// the most columns of the start sketches of gram_qr.wgsl and the most rows of tb of gram_svd.wgsl
const MAX_COLUMNS = 32;
const MAX_RANK = 24;
// the values of each block in the dots of gram_qr.wgsl
const DOTS_PER_BLOCK = 32;

// the WGSL files of GramDecomposition, for preloadShaders
export const GRAM_DECOMPOSITION_SHADERS = [
    "out_of_core/gram_pca.wgsl",
    "out_of_core/gram_product.wgsl",
    "out_of_core/gram_qr.wgsl",
    "out_of_core/gram_svd.wgsl",
    "out_of_core/gram_tail.wgsl",
];

/**
 * masknmf's blockwise_decomposition_singlepass of the blocks of a FirstRead, without averaging, frame weighting and
 * denoisers, on the GPU in float32 from their Gram matrices. With the values Y of a block, its mean, noise std and
 * pixel weights, the weighted normalized values are X = A (Y - mean 1^T), A the diagonal of the weights over the noise
 * std, and C is the Gram matrix of the values less their means over the frames (FirstRead.finalizeGrams): the QR of
 * the start sketch X Omega, then masknmf's power iterations Q = QR(X X^T Q), the SVD of B = Q^T X and the PCA of its
 * temporal projection, the spatial basis and its orthonormal basis, and the rows of the temporal components V_b = E_b
 * Z_b - c_b 1^T. The blocks of each part of the Gram matrices of the FirstRead go through these kernels together. As
 * GramDecomposition of the Python version.
 */
export class GramDecomposition extends GPUComputation {
    /**
     * The decompositions of all blocks of first, after its last frame, from the sums of readSketches, sketches
     * [nBlocks, nPixels, first.nColumns], and of readOmegaSums, omegaSums [nBlocks, first.nColumns], and for the pixels
     * of each block [nBlocks, nPixels]: the sums of the values less the offset, the means less the offset, the noise
     * stds and the pixel weights, float64. Finalizes the Gram matrices of first. Returns for each block { spatial
     * [nPixels, k], e [k, nPixels], c [k] }, float32 values in Float64Arrays, k its components.
     */
    async decompose(first, sketches, omegaSums, blockSums, means, noiseStds, weights, nFrames, rank) {
        const nBlocks = first.nBlocks;
        const nPixels = first.nPixels;
        const nColumns = first.nColumns;
        const nRows = first.nTiles * TILE;
        const nSketch = rank + N_OVERSAMPLES;
        const kp = 4 * Math.ceil(nSketch / 4);
        if (rank > MAX_RANK || kp > Math.min(MAX_COLUMNS, nColumns) || nRows > 1024) {
            throw new Error(
                `the GPU decomposition takes ranks of at most ${MAX_RANK}, ${nColumns} columns of the sketches and ` +
                    `blocks of at most 1024 pixels, not rank ${rank} and ${nPixels} pixels`
            );
        }

        // the vectors of the rows of each block, padded with zeros to nRows rows, and the start sketch X Omega =
        // A (K - mean omega_sum^T)
        const rows = {
            scale: new Float32Array(nBlocks * nRows),
            scaledD: new Float32Array(nBlocks * nRows),
            inverseStd: new Float32Array(nBlocks * nRows),
            weights: new Float32Array(nBlocks * nRows),
        };
        const sketch = new Float32Array(nBlocks * nRows * kp);
        const rootSums = new Float64Array(nBlocks * nRows);
        const root = Math.sqrt(nFrames);
        let weighted = false;
        for (let b = 0; b < nBlocks; b++) {
            for (let p = 0; p < nPixels; p++) {
                const i = b * nPixels + p;
                const inverseStd = 1.0 / noiseStds[i];
                const scale = weights[i] * inverseStd;
                const row = b * nRows + p;
                rows.scale[row] = scale;
                rows.scaledD[row] = scale * (blockSums[i] - nFrames * means[i]);
                rows.inverseStd[row] = inverseStd;
                rows.weights[row] = weights[i];
                weighted ||= weights[i] !== 1;
                for (let c = 0; c < kp; c++) {
                    const value = sketches[i * nColumns + c] - means[i] * omegaSums[b * nColumns + c];
                    sketch[row * kp + c] = scale * value;
                }
                rootSums[row] = blockSums[i] / root;
            }
        }
        const results = [];
        for (const part of first.finalizeGrams(rootSums)) {
            const partRows = Object.fromEntries(
                Object.entries(rows).map(([name, values]) => [
                    name,
                    values.subarray(part.first * nRows, (part.first + part.nBlocks) * nRows),
                ])
            );
            const partSketch = sketch.subarray(part.first * nRows * kp, (part.first + part.nBlocks) * nRows * kp);
            const [counts, spatial, e, c] = await this._decomposePart(
                part.gram,
                part.nBlocks,
                first.nTiles,
                partSketch,
                partRows,
                weighted,
                nFrames,
                rank
            );
            const rp = 4 * Math.ceil(rank / 4);
            counts.forEach((k, block) => {
                const blockSpatial = new Float64Array(nPixels * k);
                const blockE = new Float64Array(k * nPixels);
                for (let p = 0; p < nPixels; p++) {
                    for (let j = 0; j < k; j++) {
                        blockSpatial[p * k + j] = spatial[(block * nRows + p) * rp + j];
                        blockE[j * nPixels + p] = e[(block * rp + j) * nRows + p];
                    }
                }
                results.push({
                    spatial: blockSpatial,
                    e: blockE,
                    c: Float64Array.from(c.subarray(block * rp, block * rp + k)),
                });
            });
        }
        this.destroy();
        return results;
    }

    /**
     * The decompositions of the nBlocks blocks of a part of the Gram matrices, gram, from the start sketch [nBlocks,
     * nRows, kp] and the vectors of the rows of each block [nBlocks, nRows]: the number of components of each block,
     * U [nBlocks, nRows, rp], E [nBlocks, rp, nRows] and c [nBlocks, rp]
     */
    async _decomposePart(gram, nBlocks, nTiles, sketch, rows, weighted, nFrames, rank) {
        const nRows = nTiles * TILE;
        const nSketch = rank + N_OVERSAMPLES;
        const nColumns4 = Math.ceil(nSketch / 4);
        const kp = 4 * nColumns4;
        const rp = 4 * Math.ceil(rank / 4);
        const buffers = Object.fromEntries(Object.entries(rows).map(([name, values]) => [name, createBuffer(values)]));
        const xSketch = createBuffer(sketch);
        const matrixBytes = 4 * nBlocks * nRows * kp;
        const q = this._buffer("q", matrixBytes);
        const products = this._buffer("products", matrixBytes);
        const dots = this._buffer("dots", 4 * nBlocks * DOTS_PER_BLOCK);

        const encoder = this._newEncoder();
        const qrConstants = { n_rows: nRows, n_columns: nSketch, n_columns4: nColumns4, n_frames: nFrames };
        const qrResources = { 2: buffers.scale, 3: buffers.scaledD, 4: dots };
        const sketchQr = this._shader("out_of_core/gram_qr", null, { entryPoint: "sketch_qr" });
        setConstantsAndResources(sketchQr, qrConstants, { 0: xSketch, 1: q, ...qrResources });
        sketchQr.encode(encoder, ...dispatchGrid(nBlocks));
        const product = this._shader("out_of_core/gram_product");
        setConstantsAndResources(
            product,
            { n_tiles: nTiles, n_columns4: nColumns4 },
            { 0: gram, 1: q, 2: buffers.scale, 3: products }
        );
        const productQr = this._shader("out_of_core/gram_qr", null, { entryPoint: "product_qr" });
        setConstantsAndResources(productQr, qrConstants, { 0: products, 1: q, ...qrResources });
        for (let i = 0; i < N_POWER_ITERATIONS; i++) {
            product.encode(encoder, nTiles, nBlocks);
            productQr.encode(encoder, ...dispatchGrid(nBlocks));
        }
        product.encode(encoder, nTiles, nBlocks);

        // B B^T and B 1, masknmf's SVD of B and PCA of its temporal projection
        const gramB = this._buffer("gram_b", 4 * nBlocks * kp * kp);
        const sumsB = this._buffer("sums_b", 4 * nBlocks * kp);
        const projections = this._shader("out_of_core/gram_qr", null, { entryPoint: "projections" });
        setConstantsAndResources(projections, qrConstants, {
            0: products,
            1: q,
            ...qrResources,
            5: gramB,
            6: sumsB,
        });
        projections.encode(encoder, ...dispatchGrid(nBlocks));
        const valuesTb = this._buffer("values_tb", 4 * nBlocks * rp * (kp + 1));
        const rowsTb = this._buffer("rows_tb", 4 * nBlocks);
        const pca = this._shader("out_of_core/gram_pca");
        setConstantsAndResources(
            pca,
            { n_sketch: nSketch, n_rows_in: kp, rank, n_rows_out: rp, n_frames: nFrames },
            { 0: gramB, 1: sumsB, 2: valuesTb, 3: rowsTb }
        );
        pca.encode(encoder, ...dispatchGrid(nBlocks));

        // the spatial basis and its orthonormal basis, then the rows of the temporal components
        const tailConstants = { n_rows: nRows, n_rows_in: kp, n_columns4: nColumns4, n_rows_out: rp };
        const s = this._buffer("s", 4 * nBlocks * nRows * rp);
        const spatialBasis = this._shader("out_of_core/gram_tail", null, { entryPoint: "spatial_basis" });
        const spatialResources = { 0: products, 1: valuesTb, 2: buffers.inverseStd, 3: s };
        setConstantsAndResources(spatialBasis, tailConstants, spatialResources);
        spatialBasis.encode(encoder, Math.ceil(nRows / 256), nBlocks);
        const spatial = this._buffer("spatial", 4 * nBlocks * nRows * rp);
        const valuesSvd = this._buffer("values_svd", 4 * nBlocks * rp * rp);
        const nComponents = this._buffer("n_components", 4 * nBlocks);
        const svd = this._shader("out_of_core/gram_svd");
        const svdConstants = { n_pixels: nRows, n_rows: rp };
        svdConstants.pair_batch = getFittingConstant(
            "out_of_core/gram_svd.wgsl",
            svdConstants,
            "pair_batch",
            Array.from({ length: 12 }, (_, i) => 12 - i)
        );
        svdConstants.weighted = weighted;
        setConstantsAndResources(svd, svdConstants, {
            0: s,
            1: rowsTb,
            2: spatial,
            3: valuesSvd,
            4: nComponents,
            5: buffers.weights,
        });
        svd.encode(encoder, ...dispatchGrid(nBlocks));
        const e = this._buffer("e", 4 * nBlocks * rp * nRows);
        const c = this._buffer("c", 4 * nBlocks * rp);
        const temporalRows = this._shader("out_of_core/gram_tail", null, { entryPoint: "temporal_rows" });
        setConstantsAndResources(temporalRows, tailConstants, {
            0: q,
            1: valuesTb,
            2: buffers.weights,
            4: valuesSvd,
            5: e,
            6: c,
        });
        temporalRows.encode(encoder, Math.ceil(nRows / 256), nBlocks);
        this._submit(encoder);

        const results = await readBuffers([
            [nComponents, Uint32Array, nBlocks],
            [spatial, Float32Array, nBlocks * nRows * rp],
            [e, Float32Array, nBlocks * rp * nRows],
            [c, Float32Array, nBlocks * rp],
        ]);
        [...Object.values(buffers), xSketch].forEach((buffer) => buffer.destroy());
        return results;
    }
}
