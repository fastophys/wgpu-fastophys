// masknmf's DemixingResults from the GPU buffers at the end of a pass (getDemixingResults), as
// python/w_fastophys/demix/_results.py, and its HDF5 file (exportDemixingResults).

import { countingArgsort } from "../core/arrays.js";

/**
 * masknmf's DemixingResults at the end of a pass (the end of signal_demixer.py's demix), read back from the GPU after
 * the outputs of the pass (Demixer.demix), as get_demixing_results of the Python version gives them: the arguments of
 * its constructor by their names, a tensor as { values, shape }, a sparse tensor as { rows, cols, values, shape } with
 * its entries in coalesced order (by row, then column). Without a ring term the factorized ring term is the zeros
 * masknmf's DemixingState starts from. Without a detrender there is no trend basis, as masknmf's constructor then
 * makes zeros.
 *
 * compressionResults: the result of Compressor.compress. signals: SignalBuffers at the end of the pass. correlation:
 * CorrelationImages. localCorrelation: LocalCorrelationImage.
 */
export async function getDemixingResults(compressionResults, signals, correlation, localCorrelation) {
    const { shape, rank, u, uLocalProjector, v, meanImage, noiseStdImage } = compressionResults;
    const [nFrames, height, width] = shape;
    const nPixels = height * width;
    const nSignals = signals.nSignals;
    const [q0, q1] = (await signals.getFactorizedRingTerm()) ?? [new Float32Array(rank), new Float32Array(nFrames)];
    const ringRank = q0.length / rank;

    // a and the residual correlation image on its support, its entries from (signal, pixel) into coalesced order
    const a = await signals.getA();
    const order = countingArgsort(a.pixels, nPixels);
    const rows = Int32Array.from(order, (entry) => a.pixels[entry]);
    const cols = Int32Array.from(order, (entry) => a.signals[entry]);
    const onSupport = (values) => ({
        rows,
        cols,
        values: Float32Array.from(order, (entry) => values[entry]),
        shape: [nPixels, nSignals],
    });
    const tensor = (values, ...dims) => ({ values, shape: dims });

    const results = {
        shape,
        spatial_compressed: { ...u, shape: [nPixels, rank] },
        temporal_compressed: tensor(v, rank, nFrames),
        spatial_demixed: onSupport(a.values),
        temporal_demixed: tensor(await signals.getC(), nFrames, nSignals),
        mean_image: tensor(meanImage, height, width),
        noise_variance_image: tensor(noiseStdImage, height, width),
        spatial_compressed_local_projector: { ...u, values: uLocalProjector, shape: [nPixels, rank] },
        factorized_background_term1: tensor(q0, rank, ringRank),
        factorized_background_term2: tensor(q1, ringRank, nFrames),
        static_baseline: tensor(await signals.getB(), nPixels),
        standard_correlation_image_mean: tensor(await correlation.getStdCorrImgMean(), nPixels),
        standard_correlation_image_normalizer: tensor(await correlation.getStdCorrImgNormalizer(), nPixels),
        residual_correlation_image_support_values: onSupport(await correlation.getResidCorrImgSupportValues()),
        residual_correlation_image_mean: tensor(await correlation.getResidCorrImgMean(), nPixels),
        residual_correlation_image_normalizer: tensor(await correlation.getResidCorrImgNormalizer(), nPixels),
        background_correlation_image_mean: tensor(await correlation.getBkgdCorrImgMean(), nPixels),
        background_correlation_image_normalizer: tensor(await correlation.getBkgdCorrImgNormalizer(), nPixels),
        global_residual_correlation_image: tensor(await localCorrelation.getImage(), height, width),
    };
    if (compressionResults.spatialTrendBasis !== null) {
        const splineRank = compressionResults.spatialTrendBasis.length / nPixels;
        results.spatial_trend_basis = tensor(compressionResults.spatialTrendBasis, nPixels, splineRank);
        results.temporal_trend_basis = tensor(compressionResults.temporalTrendBasis, splineRank, nFrames);
    }
    return results;
}

/**
 * the bytes of masknmf's HDF5 file of results (getDemixingResults), as DemixingResults.export writes it with
 * masknmf's Serializer: the group DemixingResults with shape (int64), a dataset of float32 values for each tensor with
 * the attribute layout "strided" of a torch tensor, and for each sparse tensor a group with the attribute layout
 * "sparse_coo" that holds its indices [2, n_entries] (int64) and values, both "strided", and its size (int64).
 * With deconvolution, the results of Deconvolver.getResults, also the group Deconvolution: oasis's c and s
 * [n_frames, n_signals], g [n_signals] or [n_signals, 2] for AR(2), b, sn and lam [n_signals], float32 datasets with
 * the attribute layout "strided". Written with h5wasm in its memory file system.
 */
export async function exportDemixingResults(results, deconvolution = null) {
    const { default: h5wasm } = await import("h5wasm");
    const { FS } = await h5wasm.ready;
    const name = `demixing_results_${performance.now()}.hdf5`;
    const file = new h5wasm.File(name, "w");
    const int64 = (values) => BigInt64Array.from(values, (value) => BigInt(value));
    try {
        const group = file.create_group("DemixingResults");
        group.create_dataset({ name: "shape", data: int64(results.shape), shape: [3], dtype: "<q" });
        for (const [key, { rows, cols, values, shape }] of Object.entries(results)) {
            if (key === "shape") {
                continue;
            }
            if (rows === undefined) {
                group
                    .create_dataset({ name: key, data: values, shape, dtype: "<f" })
                    .create_attribute("layout", "strided");
                continue;
            }
            const sparse = group.create_group(key);
            sparse.create_attribute("layout", "sparse_coo");
            sparse
                .create_dataset({ name: "indices", data: getIndices(rows, cols), shape: [2, rows.length], dtype: "<q" })
                .create_attribute("layout", "strided");
            sparse
                .create_dataset({ name: "values", data: values, shape: [values.length], dtype: "<f" })
                .create_attribute("layout", "strided");
            sparse.create_dataset({ name: "size", data: int64(shape), shape: [2], dtype: "<q" });
        }
        if (deconvolution !== null) {
            const deconvolved = file.create_group("Deconvolution");
            for (const [key, { values, shape }] of Object.entries(deconvolution)) {
                deconvolved
                    .create_dataset({ name: key, data: values, shape, dtype: "<f" })
                    .create_attribute("layout", "strided");
            }
        }
    } finally {
        file.close();
    }
    const bytes = FS.readFile(name);
    FS.unlink(name);
    return bytes;
}

/** torch's indices [2, n_entries] of a sparse tensor as int64 values: the rows, then the columns */
function getIndices(rows, cols) {
    const nEntries = rows.length;
    const indices = new BigInt64Array(2 * nEntries);
    // the first 32 bits of each little-endian int64 are the index, the second 32 bits are 0
    const words = new Int32Array(indices.buffer);
    for (let i = 0; i < nEntries; i++) {
        words[2 * i] = rows[i];
        words[2 * (nEntries + i)] = cols[i];
    }
    return indices;
}
