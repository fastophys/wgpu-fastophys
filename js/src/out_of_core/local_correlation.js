// masknmf's local correlation image of the windows of OutOfCoreDemixer, with kernels of its own:
// OutOfCoreLocalCorrelationImage, as python/w_fastophys/out_of_core/_local_correlation.py.

import { LocalCorrelationImage } from "../demix/local_correlation.js";

// the WGSL files of OutOfCoreLocalCorrelationImage, for preloadShaders
export const OUT_OF_CORE_LOCAL_CORRELATION_SHADERS = [
    "out_of_core/neighbor_correlations_bounds.wgsl",
    "out_of_core/residual_traces_bounds.wgsl",
    "out_of_core/trace_statistics_workgroup.wgsl",
];

/**
 * LocalCorrelationImage with kernels of kernels/out_of_core, the same values: the residual traces of
 * residual_traces_bounds.wgsl with their sums in named vec4s, the statistics of trace_statistics_workgroup.wgsl with
 * the medians from histograms, and the correlations of neighbor_correlations_bounds.wgsl with the staged values by vec4
 * of frames. As OutOfCoreLocalCorrelationImage of the Python version, with the browser versions of its kernels: for the
 * cells of 16 x 16 pixels, and without subgroups
 */
export class OutOfCoreLocalCorrelationImage extends LocalCorrelationImage {
    _residualTracesKernel = "out_of_core/residual_traces_bounds";
    _traceStatisticsKernel = "out_of_core/trace_statistics_workgroup";
    _neighborCorrelationsKernel = "out_of_core/neighbor_correlations_bounds";
}
