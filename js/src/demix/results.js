// masknmf's DemixingResults from the GPU buffers at the end of a pass (getDemixingResults), as
// python/w_fastophys/demix/_results.py, and its HDF5 file (writeDemixingResults).

import { countingArgsort } from "../core/arrays.js";
import { writeHdf5 } from "../io/hdf5_writer.js";

/**
 * masknmf's DemixingResults at the end of a pass (the end of signal_demixer.py's demix), read back from the GPU after
 * the outputs of the pass (Demixer.demix), as get_demixing_results of the Python version gives them: the arguments of
 * its constructor by their names, a tensor as { values, shape }, a sparse tensor as { rows, cols, values, shape } with
 * its entries in coalesced order (by row, then column). Without a ring term the factorized ring term is the zeros
 * masknmf's DemixingState starts from. Without a detrender there is no trend basis, as masknmf's constructor then
 * makes zeros.
 *
 * compressionResults: the result of Compressor.compress. signals: SignalBuffers at the end of the pass. correlation:
 * CorrelationImages. globalResidualCorrelationImage: [height * width] the local correlation image of the residual with
 * a madThreshold of 1 and the signals. c: [n_frames, n_signals] the traces, by default those of signals.
 * factorizedRingTerm: [q0 [rank, ring_rank], q1 [ring_rank, n_frames]], by default that of signals.
 */
export async function getDemixingResults(
    compressionResults,
    signals,
    correlation,
    globalResidualCorrelationImage,
    c = null,
    factorizedRingTerm = null
) {
    const { shape, rank, u, uLocalProjector, v, meanImage, noiseStdImage } = compressionResults;
    const [nFrames, height, width] = shape;
    const nPixels = height * width;
    const nSignals = signals.nSignals;
    const ringTerm = factorizedRingTerm ?? (await signals.getFactorizedRingTerm());
    const [q0, q1] = ringTerm ?? [new Float32Array(rank), new Float32Array(nFrames)];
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
        temporal_demixed: tensor(c ?? (await signals.getC()), nFrames, nSignals),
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
        global_residual_correlation_image: tensor(globalResidualCorrelationImage, height, width),
    };
    if (compressionResults.spatialTrendBasis !== null) {
        const splineRank = compressionResults.spatialTrendBasis.length / nPixels;
        results.spatial_trend_basis = tensor(compressionResults.spatialTrendBasis, nPixels, splineRank);
        results.temporal_trend_basis = tensor(compressionResults.temporalTrendBasis, splineRank, nFrames);
    }
    return results;
}

/**
 * masknmf's HDF5 file of results (getDemixingResults), as DemixingResults.export writes it with masknmf's Serializer,
 * written part by part through await write(bytes) (writeHdf5): the group DemixingResults with shape (int64), a dataset
 * of float32 values for each tensor with the attribute layout "strided" of a torch tensor, and for each sparse tensor
 * a group with the attribute layout "sparse_coo" that holds its indices [2, n_entries] (int64) and values, both
 * "strided", and its size (int64). A tensor whose values are { chunkColumns, getChunk } is a chunked dataset of its
 * columns, as V of an out-of-core compression (OutOfCoreCompression.getTemporalChunks). With deconvolution, the
 * results of Deconvolver.getResults, also the group Deconvolution: oasis's c and s [n_frames, n_signals], g
 * [n_signals] or [n_signals, 2] for AR(2), b, sn and lam [n_signals], float32 datasets with the attribute layout
 * "strided".
 */
export async function writeDemixingResults(results, deconvolution, write) {
    const int64 = (values) => BigInt64Array.from(values, (value) => BigInt(value));
    const strided = (shape, data, dtype = "<f4") => ({
        type: "dataset",
        dtype,
        shape,
        attributes: { layout: "strided" },
        data,
    });
    const children = { shape: { type: "dataset", dtype: "<i8", shape: [3], data: int64(results.shape) } };
    for (const [key, { rows, cols, values, shape }] of Object.entries(results)) {
        if (key === "shape") {
            continue;
        }
        if (rows === undefined) {
            children[key] = strided(shape, values);
            continue;
        }
        children[key] = {
            type: "group",
            attributes: { layout: "sparse_coo" },
            children: {
                indices: strided([2, rows.length], getIndices(rows, cols), "<i8"),
                values: strided([values.length], values),
                size: { type: "dataset", dtype: "<i8", shape: [2], data: int64(shape) },
            },
        };
    }
    const root = { type: "group", children: { DemixingResults: { type: "group", children } } };
    if (deconvolution !== null) {
        root.children.Deconvolution = {
            type: "group",
            children: Object.fromEntries(
                Object.entries(deconvolution).map(([key, { values, shape }]) => [key, strided(shape, values)])
            ),
        };
    }
    await writeHdf5(root, write);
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
