"""
masknmf's DemixingResults from the GPU buffers at the end of a pass, see get_demixing_results
"""

import numpy as np
import torch
from masknmf.demixing.demixing_results import DemixingResults

from ._buffers import SignalBuffers
from ._correlation import CorrelationImages
from ._local_correlation import LocalCorrelationImage


def get_demixing_results(
    compression_results: dict,
    signals: SignalBuffers,
    correlation: CorrelationImages,
    local_correlation: LocalCorrelationImage,
) -> DemixingResults:
    """
    masknmf's DemixingResults at the end of a pass (the end of signal_demixer.py's demix), read back from the GPU
    after ``correlation.update_residual(signals)``, ``correlation.set_background_images(signals)`` and
    ``local_correlation.compute`` with a mad_threshold of 1 and the signals. Without a ring term the factorized ring
    term is the zeros masknmf's DemixingState starts from.

    Parameters
    ----------
    compression_results: dict
        the compression results, see ``load_compression``

    signals: SignalBuffers
        the signals at the end of the pass

    correlation: CorrelationImages

    local_correlation: LocalCorrelationImage
    """
    n_frames, height, width = compression_results["shape"]
    rank = compression_results["v"].shape[0]
    ring_term = signals.get_factorized_ring_term()
    if ring_term is None:
        ring_term = (np.zeros((rank, 1), dtype=np.float32), np.zeros((1, n_frames), dtype=np.float32))

    # the support values in the order of the entries of a
    s = signals.structures
    entry_signals = np.repeat(np.arange(signals.n_signals), np.diff(s["a_ptr"]))
    support_values = torch.sparse_coo_tensor(
        np.stack([s["a_pixels"].astype(np.int64), entry_signals]),
        correlation.get_resid_corr_img_support_values(),
        (height * width, signals.n_signals),
    ).coalesce()

    return DemixingResults(
        (n_frames, height, width),
        compression_results["u"],
        compression_results["v"],
        signals.get_a(),
        torch.from_numpy(signals.get_c()),
        mean_image=compression_results["mean_img"],
        noise_variance_image=compression_results["var_img"],
        spatial_compressed_local_projector=compression_results["u_local_projector"],
        spatial_trend_basis=compression_results["spatial_trend_basis"],
        temporal_trend_basis=compression_results["temporal_trend_basis"],
        factorized_background_term1=torch.from_numpy(ring_term[0]),
        factorized_background_term2=torch.from_numpy(ring_term[1]),
        static_baseline=torch.from_numpy(signals.get_b()),
        standard_correlation_image_mean=torch.from_numpy(correlation.get_std_corr_img_mean()),
        standard_correlation_image_normalizer=torch.from_numpy(correlation.get_std_corr_img_normalizer()),
        residual_correlation_image_support_values=support_values,
        residual_correlation_image_mean=torch.from_numpy(correlation.get_resid_corr_img_mean()),
        residual_correlation_image_normalizer=torch.from_numpy(correlation.get_resid_corr_img_normalizer()),
        background_correlation_image_mean=torch.from_numpy(correlation.get_bkgd_corr_img_mean()),
        background_correlation_image_normalizer=torch.from_numpy(correlation.get_bkgd_corr_img_normalizer()),
        global_residual_correlation_image=torch.from_numpy(local_correlation.get_image()),
        device="cpu",
    )
