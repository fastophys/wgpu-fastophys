"""
masknmf's calcium imaging pipelines on the GPU: the one-photon pipeline (OnePhotonCalciumPipeline), see
OnePhotonPipeline, and the two-photon pipeline (TwoPhotonCalciumPipeline), see TwoPhotonPipeline
"""

import dataclasses
import gc
from abc import ABC, abstractmethod
from collections.abc import Iterator
from pathlib import Path

import numpy as np
import torch
from masknmf.compression.preprocessing import geometric_knot_positions
from masknmf.demixing import NoSignalsDetectedError
from masknmf.motion_correction.moco_preprocessing import construct_moco_template
from masknmf.pipelines.configs.demixing_configs import CustomInitConfig, NMFConfig, SuperpixelInitConfig
from masknmf.pipelines.configs.motion_correction_configs import (
    PiecewiseRigidMotionCorrectionConfig,
    RigidMotionCorrectionConfig,
    SpatialHighpassMotionCorrectionConfig,
)
from masknmf.pipelines.onephoton_calcium.onephoton_calcium_population_imaging import OnePhotonCalciumPipeline
from masknmf.pipelines.twophoton_calcium.twophoton_population_imaging import TwoPhotonCalciumPipeline

from ..core._detrend import SplineDetrender
from ..compress._buffers import CompressionBuffers, get_compression
from ..compress._compressor import Compressor
from ..compress._filters import CompressionFilters
from ..demix._demixer import Demixer
from ..motion_correct._correctors import PiecewiseRigidMotionCorrector, RigidMotionCorrector
from ..out_of_core import (
    OutOfCoreCompression,
    OutOfCoreCompressor,
    OutOfCoreDemixer,
    OutOfCoreDetrender,
    OutOfCoreFilters,
    OutOfCoreSplineDetrender,
)


def get_spline_detrender(n_frames: int, frame_rate: float, *args, **kwargs) -> SplineDetrender:
    """masknmf's spline_detrender of its pipelines, of the parameters of get_spline_parameters"""
    return SplineDetrender(n_frames, **get_spline_parameters(n_frames, frame_rate, *args, **kwargs))


def get_spline_parameters(
    n_frames: int,
    frame_rate: float,
    window_seconds: float,
    knot_seconds: float,
    sigma_seconds: float,
    geometric_first_seconds: float | None = None,
    geometric_growth: float = 1.5,
    edge_mode: str = "mirror",
) -> dict:
    """
    The parameters of masknmf's spline_detrender of its pipelines after the frames, for SplineDetrender and
    OutOfCoreDetrender, from the window, the knot spacing and the smoothing in seconds: knots every knot_seconds, or
    with geometric_first_seconds dense at the start (geometric_knot_positions), the first one geometric_first_seconds
    in and each gap geometric_growth times the last, at most knot_seconds
    """
    if int(window_seconds * frame_rate) < 3:
        raise ValueError(
            f"at {frame_rate} fps this pipeline's {window_seconds} s detrending window is under 3 frames; it needs at "
            f"least {3 / window_seconds:g} fps"
        )
    knot_positions = None
    num_knots = max(4, int(n_frames / frame_rate / knot_seconds))
    if geometric_first_seconds is not None:
        positions = geometric_knot_positions(
            n_frames,
            frame_rate,
            first_seconds=geometric_first_seconds,
            growth=geometric_growth,
            max_spacing_seconds=knot_seconds,
        )
        # a recording too short for any knot keeps the uniform ones
        if positions:
            knot_positions, num_knots = positions, len(positions)
    return {
        "num_knots": num_knots,
        "knot_positions": knot_positions,
        "window": int(window_seconds * frame_rate),
        "sigma": max(2.0, sigma_seconds * frame_rate),
        "edge_mode": edge_mode,
    }


def get_gpu_compression(compression: OutOfCoreCompression) -> tuple[CompressionBuffers, dict] | None:
    """
    An out-of-core compression in the GPU memory, for the steps after it such as the demixing: its CompressionBuffers
    and its results (get_compression of OutOfCoreCompression.to_compression_array), or None if its V does not fit in
    one binding
    """
    if not compression.fits_gpu_binding():
        return None
    results = get_compression(compression.to_compression_array())
    return CompressionBuffers(results), results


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
    masknmf's calcium imaging pipelines with their default_configs: ``motion_correct`` motion corrects a raw movie,
    ``compress`` compresses the movie, or after motion_correct its registration array weighted by the shift mask, with
    a spline detrender and filters the compression, ``demix_filtered`` runs the demixing passes on the filtered
    compression, ``demix_unfiltered`` those on the compression, the first from the signals of the filtered passes, and
    ``export`` writes the results of the last pass. compress optionally runs out of core, for movies whose frames do
    not fit in the GPU memory: the compression and its filters then write V to files, and the demixing runs on their
    copies in the GPU memory if V fits, or optionally out of core too (OutOfCoreDemixer), its traces in files. Not
    ported: the denoised compression (the Compressor compresses as
    CompressStrategy does), the raw traces (estimate_temporal_demixed_raw), the infill of bad frames and negative
    indicators. A subclass gives the configs of its pipeline, its filters in the GPU memory and out of core, and the
    arguments of get_spline_parameters after the frames and the frame rate of the detrenders of its run,
    compression_detrender and demixing_detrender.

    Parameters
    ----------
    movie: array-like
        the movie [n_frames, height, width]: motion corrected, or for motion_correct a raw movie of 8-bit or 16-bit
        integers

    frame_rate: float
        frames per second, for the detrenders

    frame_batch_size: int
        masknmf's frame_batch_size of the pipeline, the frames of a batch of the motion correction and the max number
        of signals of a group

    window_frames: int or None
        the frames of the windows of the local correlation images of the demixers, which overlap by half; a movie of
        at most these frames has the image of all its frames. None: windows of WINDOW_FRAMES frames for a movie of
        more than WINDOW_THRESHOLD_FRAMES frames, else all frames (get_window_frames)
    """

    # the arguments of get_spline_parameters after the frames and the frame rate, of the compression and the demixing
    compression_detrender: dict
    demixing_detrender: dict

    def __init__(self, movie, frame_rate: float, frame_batch_size: int = 300, window_frames: int | None = None):
        self._movie = movie
        self._frame_rate = frame_rate
        self._frame_batch_size = frame_batch_size
        self._window_frames = window_frames
        self._configs = self._get_configs()
        # the detrender of the current demixing (_run_passes)
        self._demixing_detrender = None

        # masknmf's registration array and shift mask of motion_correct, the metrics of the motion correction
        # (MotionCorrectionMetrics) of motion_correct with metrics or of compute_motion_correction_metrics, the
        # OutOfCoreCompressions of an out-of-core compress, (CompressionBuffers, compression results) of compress in the
        # GPU memory (compression, filtered_compression), the demixer of the current demixing and the results of
        # demix_unfiltered
        self.registration = None
        self.shift_mask = None
        self.motion_correction_metrics = None
        self.out_of_core_compression = None
        self.out_of_core_filtered_compression = None
        self._gpu_compressions = {"compression": None, "filtered_compression": None}
        self.demixer = None
        self.results = None

    @property
    def compression(self) -> tuple[CompressionBuffers, dict] | None:
        """(CompressionBuffers, compression results) of compress in the GPU memory: after an out-of-core compress the
        copy of its compression, made at the first use (get_gpu_compression), None if V does not fit in a binding"""
        return self._get_gpu_compression("compression", self.out_of_core_compression)

    @compression.setter
    def compression(self, value: tuple[CompressionBuffers, dict] | None):
        self._gpu_compressions["compression"] = value

    @property
    def filtered_compression(self) -> tuple[CompressionBuffers, dict] | None:
        """compression for the filtered compression"""
        return self._get_gpu_compression("filtered_compression", self.out_of_core_filtered_compression)

    @filtered_compression.setter
    def filtered_compression(self, value: tuple[CompressionBuffers, dict] | None):
        self._gpu_compressions["filtered_compression"] = value

    def _get_gpu_compression(
        self, name: str, out_of_core: OutOfCoreCompression | None
    ) -> tuple[CompressionBuffers, dict] | None:
        """the compression name in the GPU memory, after an out-of-core compress the copy of out_of_core at the first
        use"""
        if self._gpu_compressions[name] is None and out_of_core is not None:
            self._gpu_compressions[name] = get_gpu_compression(out_of_core)
        return self._gpu_compressions[name]

    @abstractmethod
    def _get_configs(self) -> dict:
        """the configs of the pipeline, masknmf's default_configs"""

    @abstractmethod
    def _filter(self, compression: CompressionBuffers, results: dict, seed: int) -> tuple[CompressionBuffers, dict]:
        """the filtered compression of a compression and its results, in the same two forms"""

    @abstractmethod
    def _filter_out_of_core(
        self, compression: OutOfCoreCompression, v_folder: Path, seed: int
    ) -> OutOfCoreCompression:
        """the filtered compression of an out-of-core compression, the files of its V in v_folder"""

    def motion_correct(self, exclude_border_radius: int = 0, metrics: bool = False):
        """
        masknmf's motion correction of the raw movie (motion_correct of its runs) with the pipeline's
        motion_correct_config, with its motion_correct_filter_config from the highpassed frames: the template, then the
        shifts. Sets registration, masknmf's registration array, which compress compresses, and shift_mask, masknmf's
        shift mask (construct_moco_template): 0 on the rows and columns at the edges into which the shifts move pixels
        from outside the frames and on the exclude_border_radius pixels at the edges, 1 on the others, with which
        compress weights the pixels. With metrics, the metrics of the motion correction of the NoRMCorre paper during
        the shift estimation, into motion_correction_metrics (see compute_motion_correction_metrics).
        """
        corrector = self._create_corrector()
        self.registration = corrector.motion_correct(self._movie, metrics=metrics)
        self.motion_correction_metrics = corrector.metrics
        corrector.destroy()
        shift_mask = construct_moco_template(self.registration.shifts.cpu().numpy(), self._movie.shape[1:])
        if exclude_border_radius > 0:
            shift_mask[:exclude_border_radius, :] = 0
            shift_mask[:, :exclude_border_radius] = 0
            shift_mask[-exclude_border_radius:, :] = 0
            shift_mask[:, -exclude_border_radius:] = 0
        self.shift_mask = shift_mask.astype(np.float32)

    def compute_motion_correction_metrics(self):
        """
        The metrics of the motion correction of motion_correct after it, from the template and the shifts of
        registration: a read of the raw movie. Sets motion_correction_metrics (MotionCorrectionMetrics), the metrics of
        motion_correct with metrics.
        """
        if self.registration is None:
            raise ValueError("compute_motion_correction_metrics needs the shifts of motion_correct")
        corrector = self._create_corrector(self.registration.strategy.template)
        self.motion_correction_metrics = corrector.compute_metrics(self._movie, self.registration.shifts.cpu().numpy())
        corrector.destroy()

    def compress(self, seed: int = 0, v_folder: str | Path | None = None, streaming_chunk_frames: int | None = None):
        """
        masknmf's compression of the movie, or after motion_correct of its registration array weighted by the shift
        mask, with the compression detrender, and its filtered compression. With v_folder, out of core
        (OutOfCoreCompressor, OutOfCoreFilters): the movie is read twice in chunks of streaming_chunk_frames frames, by
        default from the free GPU memory, and the files of V of the compression and of its filtered compression go to
        v_folder, v.bin and v_highpassed.bin. out_of_core_compression and out_of_core_filtered_compression hold them,
        and compression and filtered_compression their copies in the GPU memory for the demixing in the GPU memory,
        made at their first use, or None if V does not fit in a binding (get_gpu_compression).
        """
        config = self._configs["compress_config"]
        dataset = self._movie if self.registration is None else self.registration
        # masknmf multiplies the pixel weighting of the config by the shift mask (compress_strategy of its runs)
        weighting = config.pixel_weighting
        if self.shift_mask is not None:
            weighting = self.shift_mask if weighting is None else weighting * self.shift_mask
        if v_folder is not None:
            self._compress_out_of_core(dataset, weighting, seed, Path(v_folder), streaming_chunk_frames)
            return
        self.out_of_core_compression = self.out_of_core_filtered_compression = None
        compressor = Compressor(
            block_sizes=config.block_sizes,
            max_components=config.max_components,
            sim_conf=config.sim_conf,
            max_consecutive_failures=config.max_consecutive_failures,
            compute_normalizer=config.compute_normalizer,
            pixel_weighting=weighting,
            # a detrender of this compression only: its shaders keep the last movie they detrended bound, the
            # Compressor's buffer of a group of rows of all frames
            detrender=get_spline_detrender(self._movie.shape[0], self._frame_rate, **self.compression_detrender),
        )
        results = get_compression(compressor.compress(dataset, seed))
        self.compression = (CompressionBuffers(results), results)
        self.filtered_compression = self._filter(*self.compression, seed)

    def _compress_out_of_core(
        self, dataset, weighting: np.ndarray | None, seed: int, v_folder: Path, streaming_chunk_frames: int | None
    ):
        """compress out of core, see compress"""
        config = self._configs["compress_config"]
        if not config.compute_normalizer:
            raise ValueError("the out-of-core compression divides each pixel by its noise std, as compute_normalizer")
        compressor = OutOfCoreCompressor(
            block_sizes=config.block_sizes,
            max_components=config.max_components,
            sim_conf=config.sim_conf,
            max_consecutive_failures=config.max_consecutive_failures,
            pixel_weighting=weighting,
            streaming_chunk_frames=streaming_chunk_frames,
        )
        n_frames = self._movie.shape[0]
        detrender = OutOfCoreDetrender(
            n_frames, **get_spline_parameters(n_frames, self._frame_rate, **self.compression_detrender)
        )
        self.out_of_core_compression = compressor.compress(dataset, v_folder / "v.bin", seed=seed, detrender=detrender)
        self.out_of_core_filtered_compression = self._filter_out_of_core(self.out_of_core_compression, v_folder, seed)
        # their copies in the GPU memory are made at the first use
        self.compression = self.filtered_compression = None

    def demix_filtered(self, out_of_core: bool = False) -> Iterator[tuple[int, int]]:
        """the passes of masknmf's filtered_demixing_config on the filtered compression, a generator of (pass,
        iteration) after each iteration. With out_of_core, on the filtered compression of an out-of-core compress
        (OutOfCoreDemixer)."""
        self._release_demixer()
        if not out_of_core:
            self._check_gpu_compression(self.filtered_compression)
            self.demixer = Demixer(*self.filtered_compression, self._frame_batch_size, self._window_frames)
        else:
            self.demixer = self._create_out_of_core_demixer(self.out_of_core_filtered_compression)
        yield from self._run_passes(self._configs["filtered_demixing_config"].DemixingConfigs)

    def demix_unfiltered(self, out_of_core: bool = False) -> Iterator[tuple[int, int]]:
        """
        The passes of masknmf's unfiltered_demixing_config on the compression, the first from the signals of
        demix_filtered (a custom initialization, their footprints without the explicit zeros that masknmf's dense
        export drops), a generator of (pass, iteration) after each iteration. Then the results of the last pass. With
        out_of_core, on the compression of an out-of-core compress after an out-of-core demix_filtered.
        """
        passes = self._configs["unfiltered_demixing_config"].DemixingConfigs
        if not out_of_core:
            signals = self.demixer.signals
            a = signals.get_a()
            nonzero = a.values() != 0
            a = torch.sparse_coo_tensor(a.indices()[:, nonzero], a.values()[nonzero], a.shape).coalesce()
            c = signals.get_c()
            self._check_gpu_compression(self.compression)
            self._release_demixer()
            self.demixer = Demixer(*self.compression, self._frame_batch_size, self._window_frames)
            initial = self.demixer.initialize_signals_custom(a, c, c_nonneg=True)
        else:
            if not isinstance(self.demixer, OutOfCoreDemixer):
                raise ValueError(
                    "the out-of-core demix_unfiltered starts from the signals of an out-of-core demix_filtered"
                )
            signals = self.demixer.get_signals()
            nonzero = signals.a_values != 0
            signals = dataclasses.replace(
                signals,
                a_pixels=signals.a_pixels[nonzero],
                a_signals=signals.a_signals[nonzero],
                a_values=signals.a_values[nonzero],
            )
            self._release_demixer()
            self.demixer = self._create_out_of_core_demixer(self.out_of_core_compression)
            initial = self.demixer.initialize_signals_custom(signals, c_nonneg=True)
        yield from self._run_passes(passes, initial)
        self.results = self.demixer.get_results()

    def _release_demixer(self):
        """frees the GPU memory of the demixer before the next one: its buffers by name and the chunks of V of the
        OutOfCoreDemixer now, the rest by the cycle collector, as the OutOfCoreDemixer is in reference cycles of the
        callbacks of its steps"""
        if self.demixer is not None:
            self.demixer.destroy()
        self.demixer = None
        gc.collect()

    def _create_out_of_core_demixer(self, compression: OutOfCoreCompression | None) -> OutOfCoreDemixer:
        """the OutOfCoreDemixer of compression, the compression of an out-of-core compress"""
        if compression is None:
            raise ValueError("the out-of-core demixing needs the compression of an out-of-core compress (v_folder)")
        return OutOfCoreDemixer(
            compression, window_frames=self._window_frames, frame_batch_size=self._frame_batch_size
        )

    def export(self, path: str | Path):
        """masknmf's DemixingResults of demix_unfiltered to the hdf5 file path"""
        self.results.export(path)

    def _check_gpu_compression(self, compression: tuple[CompressionBuffers, dict] | None):
        """raises if the demixing has no compression in the GPU memory"""
        if compression is not None:
            return
        if self.out_of_core_compression is None:
            raise ValueError("the demixing needs the compression of compress")
        raise ValueError(
            "the demixing runs in the GPU memory, and V of the out-of-core compression does not fit in a binding: "
            f"rank {self.out_of_core_compression.rank} and {self.out_of_core_compression.shape[0]} frames"
        )

    def _create_corrector(self, template: np.ndarray | None = None) -> RigidMotionCorrector:
        """
        the motion corrector of the pipeline's motion_correct_config and motion_correct_filter_config, with template if
        given, else with the template of the config
        """
        config = self._configs["motion_correct_config"]
        filter_config = self._configs.get("motion_correct_filter_config")
        if filter_config is not None and not isinstance(filter_config, SpatialHighpassMotionCorrectionConfig):
            raise ValueError(
                f"only the spatial highpass filter of the motion correction is ported, not {filter_config}"
            )
        sigma = None if filter_config is None else filter_config.reference_highpass_sigma
        parameters = dataclasses.asdict(config) | {
            "batch_size": self._frame_batch_size,
            "reference_highpass_sigma": sigma,
        }
        if template is not None:
            parameters["template"] = template
        if isinstance(config, PiecewiseRigidMotionCorrectionConfig):
            return PiecewiseRigidMotionCorrector(**parameters)
        if isinstance(config, RigidMotionCorrectionConfig):
            return RigidMotionCorrector(**parameters)
        raise ValueError(f"only the rigid and the piecewise rigid motion corrections are ported, not {config}")

    def _run_passes(self, passes: list, signals=None) -> Iterator[tuple[int, int]]:
        """masknmf's run_multipass: the initialization and demix of each pass, the first from signals if given, with
        the demixing detrender, until an initialization without signals, which raises for the first pass"""
        # a detrender of this demixing only: its shaders keep the last traces they detrended bound, those of the
        # local correlation image of the demixer, of the frames of its windows, out of core with the kernels of
        # OutOfCoreSplineDetrender
        n_frames = self.demixer.window_frames
        detrender_class = SplineDetrender
        if isinstance(self.demixer, OutOfCoreDemixer):
            detrender_class = OutOfCoreSplineDetrender
        self._demixing_detrender = detrender_class(
            n_frames, **get_spline_parameters(n_frames, self._frame_rate, **self.demixing_detrender)
        )
        for i, singlepass in enumerate(passes):
            init_config, nmf_config = singlepass.InitConfig, singlepass.NMFConfig
            if i > 0 or signals is None:
                try:
                    if isinstance(init_config, CustomInitConfig):
                        signals = self.demixer.initialize_signals_custom(
                            init_config.spatial_footprints, init_config.temporal_footprints, init_config.c_nonneg
                        )
                    else:
                        signals = self.demixer.initialize_signals(
                            **get_parameters(init_config, self._demixing_detrender)
                        )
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
    masknmf's OnePhotonCalciumPipeline, see CalciumPipeline: the motion correction is piecewise rigid with the shifts of
    the highpassed frames, the filtered compression is the global signal filter, then the spatial highpass. The
    detrenders of its run have windows of 15 s, knots every 10 s, a smoothing of 0.3 s and "line" edges, the knots of
    the demixing dense at the start from 0.5 s on.
    """

    compression_detrender = {"window_seconds": 15, "knot_seconds": 10, "sigma_seconds": 0.3, "edge_mode": "line"}
    demixing_detrender = {
        "window_seconds": 15,
        "knot_seconds": 10,
        "sigma_seconds": 0.3,
        "geometric_first_seconds": 0.5,
        "edge_mode": "line",
    }

    def _get_configs(self) -> dict:
        return OnePhotonCalciumPipeline.default_configs()

    def _filter(self, compression: CompressionBuffers, results: dict, seed: int) -> tuple[CompressionBuffers, dict]:
        filters = CompressionFilters()
        global_config = self._configs["global_filter_config"]
        filtered = filters.filter_global_signal(
            compression, results, global_config.rank, global_config.num_oversamples, seed=seed
        )
        return filters.filter_spatial_highpass(*filtered, self._configs["spatial_highpass_config"].filter_sigma)

    def _filter_out_of_core(
        self, compression: OutOfCoreCompression, v_folder: Path, seed: int
    ) -> OutOfCoreCompression:
        filters = OutOfCoreFilters()
        global_config = self._configs["global_filter_config"]
        global_removed = filters.filter_global_signal(
            compression, v_folder / "v_global_removed.bin", global_config.rank, global_config.num_oversamples, seed=seed
        )
        highpassed = filters.filter_spatial_highpass(
            global_removed, v_folder / "v_highpassed.bin", self._configs["spatial_highpass_config"].filter_sigma
        )
        # the V of the global signal filter is only read by the highpass
        global_removed.v_path.unlink()
        return highpassed


class TwoPhotonPipeline(CalciumPipeline):
    """
    masknmf's TwoPhotonCalciumPipeline, see CalciumPipeline, with blocks of 32 x 32 pixels instead of its 20 x 20: the
    motion correction is rigid, the filtered compression is the spatial highpass. The detrenders of its run have
    windows of 40 s and knots every 25 s for the compression, 20 s and 20 s for the demixing, and a smoothing of 0.3 s.
    """

    compression_detrender = {"window_seconds": 40, "knot_seconds": 25, "sigma_seconds": 0.3}
    demixing_detrender = {"window_seconds": 20, "knot_seconds": 20, "sigma_seconds": 0.3}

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

    def _filter_out_of_core(
        self, compression: OutOfCoreCompression, v_folder: Path, seed: int
    ) -> OutOfCoreCompression:
        return OutOfCoreFilters().filter_spatial_highpass(
            compression, v_folder / "v_highpassed.bin", self._configs["spatial_highpass_config"].filter_sigma
        )
