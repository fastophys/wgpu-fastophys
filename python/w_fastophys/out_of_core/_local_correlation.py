"""
masknmf's local correlation image of the windows of OutOfCoreDemixer, with kernels of its own:
OutOfCoreLocalCorrelationImage
"""

from ..demix._local_correlation import LocalCorrelationImage


class OutOfCoreLocalCorrelationImage(LocalCorrelationImage):
    """LocalCorrelationImage with kernels of kernels/out_of_core, the same values: the residual traces of
    residual_traces.wgsl, one invocation per pixel of a cell, on devices with subgroups the statistics of
    trace_statistics.wgsl, the medians from histograms, and the correlations of neighbor_correlations.wgsl, the staged
    values by vec4 of frames"""

    _residual_traces_kernel = "out_of_core/residual_traces"
    _trace_statistics_kernel = "out_of_core/trace_statistics"
    _neighbor_correlations_kernel = "out_of_core/neighbor_correlations"
