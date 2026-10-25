"""
masknmf's one-photon calcium imaging pipeline (OnePhotonCalciumPipeline) on the GPU, see OnePhotonPipeline
"""

import dataclasses
from collections.abc import Iterator
from pathlib import Path

import torch
from masknmf.demixing import NoSignalsDetectedError
from masknmf.pipelines.configs.demixing_configs import CustomInitConfig, NMFConfig, SuperpixelInitConfig
from masknmf.pipelines.onephoton_calcium.onephoton_calcium_population_imaging import OnePhotonCalciumPipeline

from ._compression import CompressionBuffers, get_compression
from ._compressor import Compressor
from ._demixer import Demixer
from ._detrend import SplineDetrender
from ._filters import CompressionFilters


def get_spline_detrender(
    n_frames: int, frame_rate: float, window_seconds: float, knot_seconds: float, sigma_seconds: float
) -> SplineDetrender:
    """masknmf's spline_detrender of its pipelines, the window, the knot spacing and the smoothing in seconds"""
    return SplineDetrender(
        n_frames,
        num_knots=max(4, int(n_frames / frame_rate / knot_seconds)),
        window=int(window_seconds * frame_rate),
        sigma=max(2.0, sigma_seconds * frame_rate),
    )


class OnePhotonPipeline:
    """
    masknmf's OnePhotonCalciumPipeline with its default_configs, after the motion correction: ``compress`` compresses
    the movie with a spline detrender and filters the compression (the global signal filter, then the spatial
    highpass), ``demix_filtered`` runs the demixing passes on the filtered compression, ``demix_unfiltered`` those on
    the compression, the first from the signals of the filtered passes, and ``export`` writes the results of the last
    pass. The detrenders are those of masknmf's run: windows of 40 s and knots every 25 s for the compression, 20 s
    and 20 s for the demixing, smoothing of 0.3 s. Not ported: the motion correction, the denoised compression (the
    Compressor compresses as CompressStrategy does), the raw traces (estimate_temporal_demixed_raw) and the infill of
    bad frames.

    Parameters
    ----------
    movie: array-like
        the motion corrected movie [n_frames, height, width]

    frame_rate: float
        frames per second, for the detrenders

    frame_batch_size: int
        masknmf's frame_batch_size of the pipeline, the max number of signals of a group
    """

    def __init__(self, movie, frame_rate: float, frame_batch_size: int = 300):
        self._movie = movie
        self._frame_batch_size = frame_batch_size
        self._configs = OnePhotonCalciumPipeline.default_configs()
        n_frames = movie.shape[0]
        self._compression_detrender = get_spline_detrender(n_frames, frame_rate, 40, 25, 0.3)
        self._demixing_detrender = get_spline_detrender(n_frames, frame_rate, 20, 20, 0.3)

        # (CompressionBuffers, compression results) of compress, the demixer of the current demixing and the results
        # of demix_unfiltered
        self.compression = None
        self.filtered_compression = None
        self.demixer = None
        self.results = None

    def compress(self, seed: int = 0):
        """masknmf's compression of the movie with the compression detrender, and its filtered compression"""
        config = self._configs["compress_config"]
        compressor = Compressor(
            block_sizes=config.block_sizes,
            max_components=config.max_components,
            sim_conf=config.sim_conf,
            max_consecutive_failures=config.max_consecutive_failures,
            compute_normalizer=config.compute_normalizer,
            detrender=self._compression_detrender,
        )
        results = get_compression(compressor.compress(self._movie, seed))
        self.compression = (CompressionBuffers(results), results)
        filters = CompressionFilters()
        global_config = self._configs["global_filter_config"]
        filtered = filters.filter_global_signal(
            *self.compression, global_config.rank, global_config.num_oversamples, seed=seed
        )
        self.filtered_compression = filters.filter_spatial_highpass(
            *filtered, self._configs["spatial_highpass_config"].filter_sigma
        )

    def demix_filtered(self) -> Iterator[tuple[int, int]]:
        """the passes of masknmf's filtered_demixing_config on the filtered compression, a generator of (pass,
        iteration) after each iteration"""
        self.demixer = Demixer(*self.filtered_compression, self._frame_batch_size)
        yield from self._run_passes(self._configs["filtered_demixing_config"].DemixingConfigs)

    def demix_unfiltered(self) -> Iterator[tuple[int, int]]:
        """
        The passes of masknmf's unfiltered_demixing_config on the compression, the first from the signals of
        demix_filtered (a custom initialization, their footprints without the explicit zeros that masknmf's dense
        export drops), a generator of (pass, iteration) after each iteration. Then the results of the last pass.
        """
        signals = self.demixer.signals
        a = signals.get_a()
        nonzero = a.values() != 0
        a = torch.sparse_coo_tensor(a.indices()[:, nonzero], a.values()[nonzero], a.shape).coalesce()
        passes = self._configs["unfiltered_demixing_config"].DemixingConfigs
        first = dataclasses.replace(passes[0], InitConfig=CustomInitConfig(a, signals.get_c(), c_nonneg=True))
        self.demixer = Demixer(*self.compression, self._frame_batch_size)
        yield from self._run_passes([first, *passes[1:]])
        self.results = self.demixer.get_results()

    def export(self, path: str | Path):
        """masknmf's DemixingResults of demix_unfiltered to the hdf5 file path"""
        self.results.export(path)

    def _run_passes(self, passes: list) -> Iterator[tuple[int, int]]:
        """masknmf's run_multipass: the initialization and demix of each pass, with the demixing detrender, until an
        initialization without signals, which raises for the first pass"""
        for i, singlepass in enumerate(passes):
            init_config, nmf_config = singlepass.InitConfig, singlepass.NMFConfig
            try:
                if isinstance(init_config, CustomInitConfig):
                    signals = self.demixer.initialize_signals_custom(
                        init_config.spatial_footprints, init_config.temporal_footprints, init_config.c_nonneg
                    )
                else:
                    signals = self.demixer.initialize_signals(**self._get_parameters(init_config))
            except NoSignalsDetectedError:
                if i == 0:
                    raise ValueError(
                        "The demixer did not identify any signals. Lower thresholds or inspect the data to resolve "
                        "this issue."
                    )
                break
            for iteration in self.demixer.demix(signals, **self._get_parameters(nmf_config)):
                yield i, iteration

    def _get_parameters(self, config: SuperpixelInitConfig | NMFConfig) -> dict:
        """the parameters of initialize_signals or demix of a config, with the demixing detrender (masknmf's
        with_detrender), without NMFConfig's denoise and plot_en"""
        if config.detrender is not None:
            raise ValueError("the configs' own detrenders are not ported, the pipeline sets the demixing detrender")
        parameters = {
            field.name: getattr(config, field.name)
            for field in dataclasses.fields(config)
            if field.name not in ("denoise", "plot_en")
        }
        parameters["detrender"] = self._demixing_detrender
        return parameters
