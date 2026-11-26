"""
masknmf's calcium imaging pipelines on the GPU: the one-photon pipeline (OnePhotonCalciumPipeline), see
OnePhotonPipeline, and the two-photon pipeline (TwoPhotonCalciumPipeline), see TwoPhotonPipeline
"""

import dataclasses
from abc import ABC, abstractmethod
from collections.abc import Iterator
from pathlib import Path

import torch
from masknmf.demixing import NoSignalsDetectedError
from masknmf.pipelines.configs.demixing_configs import CustomInitConfig, NMFConfig, SuperpixelInitConfig
from masknmf.pipelines.onephoton_calcium.onephoton_calcium_population_imaging import OnePhotonCalciumPipeline
from masknmf.pipelines.twophoton_calcium.twophoton_population_imaging import TwoPhotonCalciumPipeline

from ..core._detrend import SplineDetrender
from ..compress._buffers import CompressionBuffers, get_compression
from ..compress._compressor import Compressor
from ..compress._filters import CompressionFilters
from ..demix._demixer import Demixer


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


def get_parameters(config: SuperpixelInitConfig | NMFConfig, detrender: SplineDetrender) -> dict:
    """
    The parameters of Demixer.initialize_signals or Demixer.demix of a masknmf config with a detrender (masknmf's
    with_detrender), without NMFConfig's denoise and plot_en. Not ported: the configs' own detrenders, and the refit of
    dilated supports after the last iteration (final_refit_radius, final_refit_iters)
    """
    if config.detrender is not None:
        raise ValueError("the configs' own detrenders are not ported, get_parameters sets the demixing detrender")
    if isinstance(config, NMFConfig) and config.final_refit_radius and config.final_refit_iters:
        raise ValueError("the refit of dilated supports after the last iteration is not ported")
    skipped = ("denoise", "plot_en", "final_refit_radius", "final_refit_iters")
    parameters = {
        field.name: getattr(config, field.name) for field in dataclasses.fields(config) if field.name not in skipped
    }
    parameters["detrender"] = detrender
    return parameters


class CalciumPipeline(ABC):
    """
    masknmf's calcium imaging pipelines with their default_configs, after the motion correction: ``compress``
    compresses the movie with a spline detrender and filters the compression, ``demix_filtered`` runs the demixing
    passes on the filtered compression, ``demix_unfiltered`` those on the compression, the first from the signals of
    the filtered passes, and ``export`` writes the results of the last pass. The detrenders are those of masknmf's
    runs: windows of 40 s and knots every 25 s for the compression, 20 s and 20 s for the demixing, smoothing of 0.3 s.
    Not ported: the motion correction, the denoised compression (the Compressor compresses as CompressStrategy does,
    without the pixel weighting by the shifts of the motion correction), the raw traces (estimate_temporal_demixed_raw)
    and the infill of bad frames. A subclass gives the configs of its pipeline and its filters.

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
        self._frame_rate = frame_rate
        self._frame_batch_size = frame_batch_size
        self._configs = self._get_configs()
        # the detrender of the current demixing (_run_passes)
        self._demixing_detrender = None

        # (CompressionBuffers, compression results) of compress, the demixer of the current demixing and the results
        # of demix_unfiltered
        self.compression = None
        self.filtered_compression = None
        self.demixer = None
        self.results = None

    @abstractmethod
    def _get_configs(self) -> dict:
        """the configs of the pipeline, masknmf's default_configs"""

    @abstractmethod
    def _filter(self, compression: CompressionBuffers, results: dict, seed: int) -> tuple[CompressionBuffers, dict]:
        """the filtered compression of a compression and its results, in the same two forms"""

    def compress(self, seed: int = 0):
        """masknmf's compression of the movie with the compression detrender, and its filtered compression"""
        config = self._configs["compress_config"]
        compressor = Compressor(
            block_sizes=config.block_sizes,
            max_components=config.max_components,
            sim_conf=config.sim_conf,
            max_consecutive_failures=config.max_consecutive_failures,
            compute_normalizer=config.compute_normalizer,
            # a detrender of this compression only: its shaders keep the last movie they detrended bound, the
            # Compressor's buffer of a group of rows of all frames
            detrender=get_spline_detrender(self._movie.shape[0], self._frame_rate, 40, 25, 0.3),
        )
        results = get_compression(compressor.compress(self._movie, seed))
        self.compression = (CompressionBuffers(results), results)
        self.filtered_compression = self._filter(*self.compression, seed)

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
        # a detrender of this demixing only: its shaders keep the last traces they detrended bound, those of the
        # local correlation image of the demixer
        self._demixing_detrender = get_spline_detrender(self._movie.shape[0], self._frame_rate, 20, 20, 0.3)
        for i, singlepass in enumerate(passes):
            init_config, nmf_config = singlepass.InitConfig, singlepass.NMFConfig
            try:
                if isinstance(init_config, CustomInitConfig):
                    signals = self.demixer.initialize_signals_custom(
                        init_config.spatial_footprints, init_config.temporal_footprints, init_config.c_nonneg
                    )
                else:
                    signals = self.demixer.initialize_signals(**get_parameters(init_config, self._demixing_detrender))
            except NoSignalsDetectedError:
                if i == 0:
                    raise ValueError(
                        "The demixer did not identify any signals. Lower thresholds or inspect the data to resolve "
                        "this issue."
                    )
                break
            for iteration in self.demixer.demix(signals, **get_parameters(nmf_config, self._demixing_detrender)):
                yield i, iteration


class OnePhotonPipeline(CalciumPipeline):
    """
    masknmf's OnePhotonCalciumPipeline, see CalciumPipeline: the filtered compression is the global signal filter, then
    the spatial highpass
    """

    def _get_configs(self) -> dict:
        return OnePhotonCalciumPipeline.default_configs()

    def _filter(self, compression: CompressionBuffers, results: dict, seed: int) -> tuple[CompressionBuffers, dict]:
        filters = CompressionFilters()
        global_config = self._configs["global_filter_config"]
        filtered = filters.filter_global_signal(
            compression, results, global_config.rank, global_config.num_oversamples, seed=seed
        )
        return filters.filter_spatial_highpass(*filtered, self._configs["spatial_highpass_config"].filter_sigma)


class TwoPhotonPipeline(CalciumPipeline):
    """
    masknmf's TwoPhotonCalciumPipeline, see CalciumPipeline, with blocks of 32 x 32 pixels instead of its 20 x 20: the
    filtered compression is the spatial highpass
    """

    def _get_configs(self) -> dict:
        configs = TwoPhotonCalciumPipeline.default_configs()
        # masknmf's blocks of 20 x 20 pixels start every 10 pixels, so that the side of the cells of U divides 10, and
        # the kernels need a multiple of 4 (see CompressionBuffers)
        configs["compress_config"] = dataclasses.replace(configs["compress_config"], block_sizes=(32, 32))
        return configs

    def _filter(self, compression: CompressionBuffers, results: dict, seed: int) -> tuple[CompressionBuffers, dict]:
        return CompressionFilters().filter_spatial_highpass(
            compression, results, self._configs["spatial_highpass_config"].filter_sigma
        )
