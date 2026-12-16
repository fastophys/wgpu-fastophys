"""
masknmf's motion correction of a raw movie on the GPU: the template and the shifts (RigidMotionCorrector,
PiecewiseRigidMotionCorrector), and the shifts estimated in the first motion correction read of the compression
(MotionCorrectionWithEstimation)
"""

import math
import random
from collections.abc import Callable
from dataclasses import dataclass

import numpy as np
import pygfx
import torch
import wgpu
from masknmf.motion_correction import piecewise_rigid_strategy, rigid_strategy
from masknmf.motion_correction.piecewise_rigid_strategy import PiecewiseRigidRegistrationArray
from masknmf.motion_correction.rigid_strategy import RigidRegistrationArray, next_fast_len
from masknmf.motion_correction.spatial_filters import compute_highpass_filter_kernel

from ..core._shader import ComputeShader
from ..core._kernel_config import get_kernel_config
from ..core._gpu import (
    create_buffer,
    create_empty_buffer,
    dispatch_grid,
    get_fitting_constant,
    next_power_of_two,
    read_buffer,
    set_constants_and_resources,
)
from ..core._tiles import get_tiled_width
from ._correction import (
    MAX_CORRECTION_BYTES,
    RAW_FORMATS,
    MotionCorrection,
    RawFrameUploader,
    get_phase_ramps,
    get_twiddles,
)
from ._metrics import MotionCorrectionMetrics

# masknmf's limit of the frames of the first template (compute_template)
TEMPLATE_FRAMES = 500
# the frames of the inverse column FFTs at once, see cross_correlation_peaks.wgsl
PEAK_FRAMES = 32
# the most bytes of a buffer of a part of a batch, besides one binding: 3 such buffers exist together (the raw frames,
# the spectra, the inverse column FFTs), up to 1.5 GiB. A batch of 300 frames of 512 x 512 pixels is one part.
MAX_PART_BYTES = 2**29
# the frames of a chunk of the template corrected at once, 8 bytes per pixel and frame in apply_rigid_shifts.wgsl, see
# MAX_CORRECTION_BYTES
PART_FRAMES = 64
# the sums of a column of a frame in subpixel_shifts.wgsl: Q_a of the 13 values of a grid, then C
N_SUMS = 14
# masknmf's sinc_margin of a RigidRegistrationArray, by default
SINC_MARGIN = 12


def get_fft_frequencies(n: int) -> np.ndarray:
    """
    torch.fft.fftfreq(n) as torch computes it, kappa times float32(1 / n) in float32 for kappa = k, or k - n from
    (n + 1) // 2 on, and its difference from kappa / n: [n, 2] float32, see subpixel_shifts.wgsl
    """
    kappa = np.concatenate([np.arange((n + 1) // 2), np.arange(-(n // 2), 0)])
    frequencies = kappa.astype(np.float32) * np.float32(1 / n)
    return np.stack([frequencies, frequencies.astype(np.float64) - kappa / n], axis=1).astype(np.float32)


def get_subpixel_grids() -> list[np.ndarray]:
    """
    masknmf's grids of subpixel_shift_method, torch.arange(-6 p, 6 p, step=p) for the precisions p 0.1, 0.01 and 0.001:
    13, 12 and 12 values, as torch computes them on CUDA, float32 start + step i with one rounding (an FMA). torch on
    the CPU gives other values for some of them.
    """
    grids = []
    for precision in (0.1, 0.01, 0.001):
        offset = 6 * precision
        n = math.ceil((offset + offset) / precision)
        start, step = np.float32(-offset), np.float32(precision)
        grids.append((np.float64(start) + np.float64(step) * np.arange(n)).astype(np.float32))
    return grids


def get_first_invalid(height: int, width: int, max_shifts: tuple[int, int]) -> int:
    """
    the first shift in row-major order that estimate_rigid_shifts treats as invalid, 0xffffffff if all are valid: row r
    is valid if r <= max_shifts[0] or r >= height - 1 - max_shifts[0], a column likewise
    """
    rows = np.arange(height)
    columns = np.arange(width)
    valid_rows = (rows <= max_shifts[0]) | (rows >= height - 1 - max_shifts[0])
    valid_columns = (columns <= max_shifts[1]) | (columns >= width - 1 - max_shifts[1])
    invalid = ~(valid_rows[:, None] & valid_columns[None, :])
    return int(np.argmax(invalid)) if invalid.any() else 0xFFFFFFFF


def get_frame_chunks(n_frames: int, frames_per_split: int) -> list[slice]:
    """masknmf's _compute_frame_chunks: chunks of frames_per_split consecutive frames, the last ending at n_frames"""
    starts = list(range(0, n_frames, frames_per_split))
    if starts[-1] > n_frames - frames_per_split and starts[-1] > 0:
        starts[-1] = n_frames - frames_per_split
    return [slice(start, min(n_frames, start + frames_per_split)) for start in starts]


def get_patch_starts(length: int, minimum_patch_size: int, overlap: int) -> tuple[list[int], int]:
    """
    the first pixel of each patch on an axis of length pixels, and the size of the patches: masknmf's
    compute_stride_routine, the start of patch i floor(i (length - overlap) / n_patches) in exact arithmetic, and the
    size, length minus the last start, rounded up to next_fast_len so that its prime factors are 2, 3, 5 and 7. A patch
    that then crosses the end of the axis starts at length - size. masknmf's float32 linspace gives one pixel less for
    some starts, for 141 of 16,140 sides from 51 to 4096 pixels with 4 sets of parameters.
    """
    if length <= overlap:
        raise ValueError(f"the overlap {overlap} must be smaller than the side of the frames, {length}")
    if length <= minimum_patch_size:
        raise ValueError(
            f"the minimum patch size {minimum_patch_size} must be smaller than the side of the frames, {length}"
        )
    if minimum_patch_size <= 2 * overlap:
        raise ValueError(f"the minimum patch size {minimum_patch_size} must be more than twice the overlap {overlap}")
    n_patches = (length - overlap) // (minimum_patch_size - overlap)
    starts = [i * (length - overlap) // n_patches for i in range(n_patches)]
    size = next_fast_len(length - starts[-1])
    if size > length:
        raise ValueError(
            f"no patch size of at least {length - starts[-1]} pixels with the prime factors 2, 3, 5 and 7 fits the "
            f"side of the frames, {length}"
        )
    return [min(start, length - size) for start in starts], size


def get_pixel_centers(n: int) -> np.ndarray:
    """
    masknmf's normalized pixel centers of an axis of n pixels (subsample_shifts), torch.linspace(-1 + 1 / n, 1 - 1 / n,
    n) as torch computes it on CUDA: float32 start + step i before the middle and end - step (n - 1 - i) from it on,
    each with one rounding (an FMA)
    """
    start, end = np.float32(-1 + 1 / n), np.float32(1 - 1 / n)
    if n == 1:
        return np.array([start], dtype=np.float32)
    step = (end - start) / np.float32(n - 1)
    i = np.arange(n)
    first_half = np.float64(start) + np.float64(step) * i
    second_half = np.float64(end) - np.float64(step) * (n - 1 - i)
    return np.where(i < n // 2, first_half, second_half).astype(np.float32)


@dataclass
class FFTWindows:
    """
    The windows of the frames that real_fft_rows.wgsl and fft_columns.wgsl transform: a whole frame padded to the
    lengths of the FFTs, or the patches of piecewise rigid motion correction. lengths are the height and the width of a
    window, the lengths of the FFTs, with get_twiddles and get_fft_frequencies of each length in twiddles and
    frequencies; origins holds the first row and column of each of the n_windows windows; column_lines is the columns
    of fft_columns.wgsl at once.
    """

    lengths: tuple[int, int]
    twiddles: list[wgpu.GPUBuffer]
    frequencies: list[wgpu.GPUBuffer]
    origins: wgpu.GPUBuffer
    n_windows: int
    column_lines: int


@dataclass
class FrameCorrection:
    """
    The motion correction of the reference frames of a chunk in parts of part_frames frames (see _prepare_correction):
    encode_part(encoder, i, n_part) encodes part i, of n_part frames, into tiles, float32 in tiles of part_frames frames
    (see tile_frames.wgsl). Binding 0 of reads_raw holds the reference frames that it reads, see _submit_chunk_parts.
    """

    part_frames: int
    tiles: wgpu.GPUBuffer
    reads_raw: ComputeShader
    encode_part: Callable


class RigidMotionCorrector(RawFrameUploader):
    """
    masknmf's RigidMotionCorrector on the GPU, in float32: the template of a raw movie (compute_template) and the rigid
    shift of each frame onto the template (motion_correct), with masknmf's algorithm. The raw movie [n_frames, height,
    width] has 8-bit or 16-bit integers. The subpixel rounds sum the differences of the cross-correlation to the center
    of their grid, see subpixel_shifts.wgsl. The FFTs have lengths whose prime factors are 2, 3, 5 and 7: a height or a
    width with another prime factor is padded to masknmf's next_fast_len by repeats of the last row or column, and the
    shifts of such frames differ a little from masknmf's.

    Parameters
    ----------
    max_shifts: tuple[int, int]
        the largest shifts in rows and in columns
    template: np.ndarray | None
        the template [height, width], or None for compute_template to compute it
    batch_size: int
        the frames whose shifts are estimated together: the invalid shifts of a frame are set below the largest
        cross-correlation of its batch. masknmf's TwoPhotonCalciumPipeline uses its frame_batch_size, 300.
    pixel_weighting: np.ndarray | None
        masknmf's pixel_weighting [height, width]: the weight of each pixel in the L2 objective of the template passes
        and of the shift estimation, 2 conj(fft2(w^2 template)) fft2(frames) - conj(fft2(w^2)) fft2(frames^2), see
        fft_columns.wgsl. None for the cross-correlation fft2(frames) conj(fft2(template)).
    reference_highpass_sigma: float | None
        the sigma of masknmf's highpass filter of the frames that the template and the shifts come from, the
        reference_highpass_sigma of its SpatialHighpassMotionCorrectionConfig (5 in its one-photon pipeline): CaImAn's
        kernel, then the values below 0 set to 0, see highpass_frames.wgsl. The shifts apply to the raw frames. None
        for the raw frames.
    """

    def __init__(
        self,
        max_shifts: tuple[int, int] = (15, 15),
        template: np.ndarray | None = None,
        batch_size: int = 300,
        pixel_weighting: np.ndarray | None = None,
        reference_highpass_sigma: float | None = None,
    ):
        # the staging memory of the raw frames of one part of a batch at most, as the UploadPool of the browser version
        super().__init__(MAX_PART_BYTES)
        self._max_shifts = (abs(int(max_shifts[0])), abs(int(max_shifts[1])))
        self._template = None if template is None else np.asarray(template, dtype=np.float32)
        self._batch_size = int(batch_size)
        self._pixel_weighting = None if pixel_weighting is None else np.asarray(pixel_weighting, dtype=np.float32)
        if self._pixel_weighting is not None and self._pixel_weighting.ndim != 2:
            raise ValueError(f"the pixel weighting must be [height, width], not of the shape {pixel_weighting.shape}")
        self._reference_highpass_sigma = None if reference_highpass_sigma is None else float(reference_highpass_sigma)
        # (height, width, bits, signed) of the movie that the buffers and constants are for, see _set_movie_format
        self._movie_format = None
        # the metrics of the last motion_correct with metrics, see MotionCorrectionMetrics
        self.metrics = None

    @property
    def max_shifts(self) -> tuple[int, int]:
        return self._max_shifts

    @property
    def max_pixel_shifts(self) -> tuple[int, int]:
        """the largest shift of a pixel in rows and in columns"""
        return self._max_shifts

    @property
    def pixel_weighting(self) -> np.ndarray | None:
        return self._pixel_weighting

    @property
    def reference_highpass_sigma(self) -> float | None:
        return self._reference_highpass_sigma

    @property
    def template(self) -> np.ndarray | None:
        return self._template

    @property
    def batch_size(self) -> int:
        return self._batch_size

    def compute_template(
        self,
        frames,
        num_splits_per_iteration: int = 10,
        num_frames_per_split: int = 200,
        num_iterations: int = 3,
        seed: int = 0,
    ):
        """
        masknmf's compute_template of the raw frames [n_frames, height, width]: without a template the median of the
        first 500 frames, then num_iterations times the median of the means of num_splits_per_iteration chunks of
        num_frames_per_split frames, each corrected with the template (register_frames_rigid). The chunks are those of
        random.Random(seed).sample, the chunks of masknmf's random.sample after random.seed(seed).
        """
        if num_iterations <= 0:
            raise ValueError(f"num_iterations must be at least 1, not {num_iterations}")
        self._begin_template(frames)
        generator = random.Random(seed)
        self._iterate_template(
            frames, num_splits_per_iteration, num_frames_per_split, num_iterations, generator, self._correct_chunk_mean
        )
        self._template = read_buffer(self._buffers["template"], np.float32, self._shape).copy()

    def motion_correct(
        self, reference_movie, on_batch: Callable | None = None, metrics: bool = False
    ) -> RigidRegistrationArray:
        """
        masknmf's motion_correct of the raw reference_movie [n_frames, height, width]: the shift of each frame onto the
        template (computed first with compute_template if there is none), in batches of batch_size frames. Returns
        masknmf's RigidRegistrationArray of the movie, with masknmf's RigidMotionCorrector of the template as its
        strategy: its export writes masknmf's HDF5 file of the motion correction. on_batch(raw, start, n, shifts), if
        given, is called for each batch once its GPU work is submitted: raw is the buffer of the raw frames of the batch
        (all rows, see _upload), and shifts the shifts of its frames [n, 2], read back first. The browser version calls
        it once the GPU work of the next batch is submitted. on_batch needs the raw frames of a batch in one part, see
        get_estimation_bytes. With metrics, CaImAn's metrics of the motion correction of the reference frames of each
        batch once its shifts are estimated, into metrics (MotionCorrectionMetrics).
        """
        if self._template is None:
            self.compute_template(reference_movie)
        self._set_movie_format(reference_movie)
        pygfx.renderers.wgpu.get_shared().device.queue.write_buffer(
            self._buffer("template", 4 * self._n_pixels), 0, self._template
        )
        encoder = self._new_encoder()
        self._encode_template_spectrum(encoder)
        self._submit(encoder)
        n_frames = reference_movie.shape[0]
        self.metrics = self._create_metrics(n_frames) if metrics else None
        shifts = self._buffer("shifts", 8 * n_frames)
        for start in range(0, n_frames, self._batch_size):

            def read(first: int, last: int, start: int = start) -> np.ndarray:
                return reference_movie[start + first : start + last]

            n = min(self._batch_size, n_frames - start)
            uploaded = self._estimate_shifts(read, n, shifts, start)
            if self.metrics is not None:
                self._encode_metrics(read, n, shifts, start, start, uploaded)
            if on_batch is not None:
                raw = None if uploaded is None else uploaded[0]
                self._call_on_batch(on_batch, raw, start, n, read_buffer(shifts, np.float32, (n, 2), offset=8 * start))
        if self.metrics is not None:
            self.metrics.finish()
        strategy = rigid_strategy.RigidMotionCorrector(
            max_shifts=self._max_shifts,
            template=self._template,
            pixel_weighting=self._pixel_weighting,
            batch_size=self._batch_size,
            device="cpu",
        )
        return RigidRegistrationArray(
            input_movie=reference_movie,
            shifts=torch.from_numpy(read_buffer(shifts, np.float32, (n_frames, 2)).copy()),
            strategy=strategy,
        )

    def compute_metrics(self, reference_movie, shifts: np.ndarray) -> MotionCorrectionMetrics:
        """
        CaImAn's metrics of the motion correction of the raw reference_movie [n_frames, height, width] with its shifts,
        those of motion_correct ([n_frames, 2], or of the patches [n_frames, patch rows, patch columns, 2]), and the
        template, after motion_correct: a read of the movie in batches. The same metrics as motion_correct with
        metrics, into metrics, see MotionCorrectionMetrics.
        """
        if self._template is None:
            raise ValueError("compute_metrics needs the template of the motion correction")
        self._set_movie_format(reference_movie)
        n_frames = reference_movie.shape[0]
        shifts = np.ascontiguousarray(shifts, dtype=np.float32)
        if shifts.shape[0] != n_frames:
            raise ValueError(f"the movie has {n_frames} frames, the shifts {shifts.shape[0]}")
        queue = pygfx.renderers.wgpu.get_shared().device.queue
        # the shifts of one batch
        batch_shifts = self._buffer("metrics_shifts", shifts[: self._batch_size].nbytes)
        self.metrics = self._create_metrics(n_frames)
        for start in range(0, n_frames, self._batch_size):

            def read(first: int, last: int, start: int = start) -> np.ndarray:
                return reference_movie[start + first : start + last]

            n = min(self._batch_size, n_frames - start)
            queue.write_buffer(batch_shifts, 0, shifts[start : start + n])
            self._encode_metrics(read, n, batch_shifts, 0, start, None)
        self.metrics.finish()
        return self.metrics

    def get_estimation_bytes(self, frames) -> int | None:
        """
        The bytes of the GPU buffers of motion_correct of the raw frames [n_frames, height, width] with on_batch: the
        template and its spectrum, the shifts, the raw frames, the spectra, the inverse column FFTs, the peaks, the
        integer shifts and the sums of the subpixel rounds of a batch, and the staging memory of the uploads. None if
        the raw frames of a batch do not fit one part, which on_batch needs. The browser version holds the raw frames of
        two batches.
        """
        batch_bytes = self._get_batch_bytes(frames)
        return None if batch_bytes is None else batch_bytes + 8 * frames.shape[0]

    @property
    def _shape(self) -> tuple[int, int]:
        return self._movie_format[:2]

    def _get_batch_bytes(self, frames) -> int | None:
        """the bytes of get_estimation_bytes but those of the shifts of all frames, or None, see there"""
        self._set_movie_format(frames)
        n = min(self._batch_size, frames.shape[0])
        if n > self._spectrum_frames:
            return None
        height, width = self._shape
        padded_height, padded_width = self._frame_windows.lengths
        spectrum_bytes = 8 * padded_height * (padded_width // 2 + 1)
        weighted = self._pixel_weighting is not None
        # with a pixel weighting: the template spectra of w^2 template and of w^2 and the copy of the second, the
        # spectra of the squared frames, and the weights; with the highpass filter the reference frames
        template_spectra = 3 if weighted else 1
        spectra = 2 if weighted else 1
        weights_bytes = 4 * height * width if weighted else 0
        reference_bytes = 0 if self._highpass is None else 4 * n * height * width
        return (
            4 * height * width
            + template_spectra * spectrum_bytes
            + 4 * -(-n * height * width // 2)
            + reference_bytes
            + spectra * n * spectrum_bytes
            + min(self._peak_frames, n) * spectrum_bytes
            + 16 * n * padded_height
            + 8 * n
            + 8 * N_SUMS * n * padded_width
            + weights_bytes
            + self._upload_bytes
        )

    @staticmethod
    def _call_on_batch(on_batch: Callable, raw: wgpu.GPUBuffer | None, start: int, n: int, shifts: np.ndarray):
        """on_batch of motion_correct for a batch, whose raw frames must be in one part"""
        if raw is None:
            raise ValueError("on_batch needs the raw frames of each batch in one part, see get_estimation_bytes")
        on_batch(raw, start, n, shifts)

    @property
    def _n_pixels(self) -> int:
        return self._movie_format[0] * self._movie_format[1]

    def _set_movie_format(self, frames):
        """the buffers and constants for raw frames [n_frames, height, width] of the dtype of frames"""
        _, height, width = frames.shape
        dtype = np.dtype(frames.dtype)
        if dtype not in RAW_FORMATS:
            raise ValueError(f"the raw movie must have 8-bit or 16-bit integers, not {dtype}")
        if self._template is not None and self._template.shape != (height, width):
            raise ValueError(f"the template has the shape {self._template.shape}, the frames {(height, width)}")
        movie_format = (height, width, *RAW_FORMATS[dtype])
        if movie_format == self._movie_format:
            return
        device = pygfx.renderers.wgpu.get_shared().device
        self._movie_format = movie_format
        # the whole frame padded to the lengths of the FFTs, one window at (0, 0), see real_fft_rows.wgsl; the columns
        # of fft_columns.wgsl and the lines of apply_rigid_shifts.wgsl in workgroup memory at once: 2, or 1 where two do
        # not fit the device, with the same results
        padded = (next_fast_len(height), next_fast_len(width))
        padded_height, padded_width = padded
        n_half = padded_width // 2 + 1
        self._frame_windows = FFTWindows(
            lengths=padded,
            twiddles=[create_buffer(device, get_twiddles(n)) for n in padded],
            frequencies=[create_buffer(device, get_fft_frequencies(n)) for n in padded],
            origins=create_buffer(device, np.zeros(2, dtype=np.uint32)),
            n_windows=1,
            column_lines=get_fitting_constant(
                "fft_columns.wgsl", {"height": padded_height, "n_half": n_half, "wg_size": 256}, "lines", [2, 1]
            ),
        )
        grids = get_subpixel_grids()
        table = np.zeros((len(grids), 16), dtype=np.float32)
        for r, grid in enumerate(grids):
            table[r, : grid.size] = grid
        self._grids = create_buffer(device, table)
        # the values of each grid and the index of its center, masknmf's integer_pixel_indices
        self._rounds = [(grid.size, int(np.argmin(np.abs(grid)))) for grid in grids]
        self._first_invalid = get_first_invalid(padded_height, padded_width, self._max_shifts)
        self._placeholder = create_empty_buffer(device, 16)
        weighting = self._pixel_weighting
        if weighting is not None and weighting.shape != (height, width):
            raise ValueError(f"the pixel weighting has the shape {weighting.shape}, the frames {(height, width)}")
        self._weights = self._placeholder if weighting is None else create_buffer(device, weighting)
        # the nonzero taps of masknmf's highpass kernel, (row offset, column offset, weight, 0) each, its radius and its
        # taps; the frames of the template and the shifts are float32 with the filter, else the raw frames
        self._highpass = None
        self._reference_format = self._movie_format[2:]
        if self._reference_highpass_sigma is not None:
            sigma = self._reference_highpass_sigma
            kernel = compute_highpass_filter_kernel([sigma, sigma]).numpy()
            radius = kernel.shape[0] // 2
            if min(height, width) <= radius:
                raise ValueError(f"the highpass kernel of sigma {sigma} needs frames of more than {radius} pixels")
            rows, columns = np.nonzero(kernel)
            taps = np.stack([rows - radius, columns - radius, kernel[rows, columns], np.zeros(rows.size)], axis=1)
            self._highpass = (create_buffer(device, taps.astype(np.float32)), radius, rows.size)
            self._reference_format = (0, False)
        # the bytes of a buffer of a part: the frames of a batch in parts whose spectra (the spectra of the frames and
        # of their squares with a pixel weighting, half as many frames each) and raw or reference frames fit in it,
        # see _estimate_shifts, and the inverse column FFTs of at most as many frames as fit in it, see _encode_peaks
        binding_bytes = min(device.limits["max-storage-buffer-binding-size"], device.limits["max-buffer-size"])
        self._part_bytes = min(binding_bytes, MAX_PART_BYTES)
        spectra = 1 if weighting is None else 2
        spectrum_frames = self._part_bytes // (8 * spectra * padded_height * n_half)
        reference_bytes = 2 if self._highpass is None else 4
        self._spectrum_frames = max(1, min(spectrum_frames, self._part_bytes // (reference_bytes * height * width)))
        self._peak_frames = max(1, min(PEAK_FRAMES, spectrum_frames))
        self._apply_lines = get_fitting_constant(
            "apply_rigid_shifts.wgsl",
            {"n_window_rows": padded_height, "n_window_cols": padded_width, "wg_size": 256},
            "lines",
            [2, 1],
        )

    def _begin_template(self, frames):
        """
        the template of compute_template into the buffer template, and its spectrum: without a template masknmf's first
        template, the median of the first TEMPLATE_FRAMES frames
        """
        self._set_movie_format(frames)
        template = self._buffer("template", 4 * self._n_pixels)
        if self._template is None:
            self._compute_first_template(frames, template)
        else:
            pygfx.renderers.wgpu.get_shared().device.queue.write_buffer(template, 0, self._template)
        encoder = self._new_encoder()
        self._encode_template_spectrum(encoder)
        self._submit(encoder)

    def _iterate_template(
        self,
        frames,
        num_splits_per_iteration: int,
        num_frames_per_split: int,
        num_iterations: int,
        generator: random.Random,
        correct_chunk_mean,
    ):
        """
        num_iterations iterations of masknmf's compute_template on the template in the buffer template: the median of
        the means of num_splits_per_iteration chunks of num_frames_per_split frames that generator.sample selects, each
        motion corrected with the template by correct_chunk_mean, see _correct_chunk_mean
        """
        template = self._buffers["template"]
        chunks = get_frame_chunks(frames.shape[0], num_frames_per_split)
        n_chunks = min(num_splits_per_iteration, len(chunks))
        for _ in range(num_iterations):
            means = self._buffer("means", 4 * n_chunks * self._n_pixels)
            for index, chunk in enumerate(generator.sample(chunks, n_chunks)):

                def read(start: int, stop: int, first: int = chunk.start) -> np.ndarray:
                    return frames[first + start : first + stop]

                correct_chunk_mean(read, chunk.stop - chunk.start, means, index)
            encoder = self._new_encoder()
            self._encode_median(encoder, "means", means, n_chunks, self._n_pixels, 0, template, True)
            self._encode_template_spectrum(encoder)
            self._submit(encoder)

    def _encode_reference(self, encoder, raw, n: int) -> wgpu.GPUBuffer:
        """
        the frames that the template and the shifts come from, of the n raw frames of raw (all rows): raw itself, or
        with reference_highpass_sigma masknmf's highpassed frames in float32, see highpass_frames.wgsl
        """
        if self._highpass is None:
            return raw
        height, width = self._shape
        reference = self._buffer("reference", 4 * n * height * width)
        self._encode_highpass(encoder, "frames", raw, n, 0, height, 0, height, reference)
        return reference

    def _encode_highpass(
        self, encoder, key: str, raw, n: int, raw_first_row: int, raw_rows: int, first_row: int, n_rows: int, out
    ):
        """
        masknmf's highpassed frames (see highpass_frames.wgsl) of the rows first_row:first_row + n_rows of n raw frames
        into out [n, n_rows, width], float32: raw holds the rows raw_first_row:raw_first_row + raw_rows of each frame,
        which include the rows within the radius of the kernel from the output rows
        """
        height, width = self._shape
        taps, radius, n_taps = self._highpass
        shader = self._shader("highpass_frames", key)
        constants = {
            "height": height,
            "width": width,
            "raw_first_row": raw_first_row,
            "raw_rows": raw_rows,
            "raw_unsigned": not self._movie_format[3],
            "radius": radius,
            "n_taps": n_taps,
        }
        set_constants_and_resources(shader, constants, {0: raw, 1: taps, 2: out})
        shader.set_uniform(3, np.array([n, first_row, n_rows, 0], dtype=np.uint32))
        shader.encode(encoder, -(-width // 16), -(-n_rows // 16), n)

    def _compute_first_template(self, frames, template):
        """
        masknmf's first template, the median of the first TEMPLATE_FRAMES frames, into template: in bands of rows whose
        raw frames fit one binding. With reference_highpass_sigma, the median of their highpassed frames: a band of
        rows is read with the rows within the radius of the kernel around it, and its highpassed rows fit one binding.
        """
        n_frames = min(frames.shape[0], TEMPLATE_FRAMES)
        height, width = self._shape
        radius = 0 if self._highpass is None else self._highpass[1]
        row_bytes = (2 if self._highpass is None else 4) * n_frames * width
        band_rows = max(1, min(height, self._part_bytes // row_bytes))
        for first_row in range(0, height, band_rows):
            last_row = min(first_row + band_rows, height)
            raw_first_row, raw_last_row = max(0, first_row - radius), min(height, last_row + radius)
            raw = self._upload(frames[:n_frames, raw_first_row:raw_last_row])
            encoder = self._new_encoder()
            n_rows = last_row - first_row
            band = raw
            if self._highpass is not None:
                band = self._buffer("first_reference", 4 * n_frames * n_rows * width)
                raw_rows = raw_last_row - raw_first_row
                self._encode_highpass(encoder, "first", raw, n_frames, raw_first_row, raw_rows, first_row, n_rows, band)
            self._encode_median(encoder, "first", band, n_frames, n_rows * width, first_row * width, template, False)
            self._submit(encoder)

    def _encode_median(
        self, encoder, key: str, frames, n_frames: int, n_pixels: int, first_pixel: int, out, numpy_median: bool
    ):
        """
        the median of each of n_pixels pixels over n_frames frames into out from first_pixel on: reference frames (see
        _encode_reference), or float32 with numpy_median
        """
        shader = self._shader("pixel_median", key)
        bits, signed = (0, False) if numpy_median else self._reference_format
        constants = {
            "n_frames": n_frames,
            "n_padded": next_power_of_two(n_frames),
            "raw_bits": bits,
            "raw_signed": signed,
            "numpy_median": numpy_median,
            "wg_size": 256,
        }
        set_constants_and_resources(shader, constants, {0: frames, 1: out})
        shader.set_uniform(2, np.array([n_pixels, first_pixel, 0, 0], dtype=np.uint32))
        shader.encode(encoder, *dispatch_grid(-(-n_pixels // 8)))

    def _encode_template_spectrum(self, encoder):
        """
        the half spectrum of the padded template, masknmf's fft2 of the template, see real_fft_rows.wgsl; with a pixel
        weighting w the spectra of w^2 template and of w^2, see fft_columns.wgsl
        """
        self._encode_template_spectra(encoder, "template", self._frame_windows, "template_spectrum")

    def _encode_template_spectra(self, encoder, key: str, windows: FFTWindows, name: str):
        """
        the half spectra of the windows of the template into the buffer name, see _encode_template_spectrum: with a
        pixel weighting w those of w^2 template, then those of w^2
        """
        height, width = windows.lengths
        n_values = windows.n_windows * height * (width // 2 + 1)
        template = self._buffers["template"]
        if self._pixel_weighting is None:
            spectrum = self._buffer(name, 8 * n_values)
            self._encode_half_spectra(encoder, key, template, (0, False), 1, 0, spectrum, windows)
            return
        spectrum = self._buffer(name, 16 * n_values)
        weights = self._buffer(f"{name}_weights", 8 * n_values)
        self._encode_half_spectra(encoder, key, template, (0, False), 1, 0, spectrum, windows, weighting=2)
        self._encode_half_spectra(encoder, f"{key}_weights", template, (0, False), 1, 0, weights, windows, weighting=3)
        encoder.copy_buffer_to_buffer(weights, 0, spectrum, 8 * n_values, 8 * n_values)

    def _encode_spectra(self, encoder, reference, n: int, spectrum, squared_spectrum):
        """
        the half spectra of the n padded reference frames of reference (see _encode_reference) times the conjugate
        spectrum of the template into spectrum: masknmf's fft_l2_objective, see _encode_objective
        """
        template = self._buffers["template_spectrum"]
        self._encode_objective(
            encoder, "frames", reference, n, 0, spectrum, squared_spectrum, self._frame_windows, template
        )

    def _encode_objective(
        self, encoder, key: str, frames, n: int, first: int, spectrum, squared_spectrum, windows, template_spectrum
    ):
        """
        masknmf's fft_l2_objective of the windows of the reference frames first:first + n of frames into spectrum, see
        fft_columns.wgsl: the half spectra of the frames times the conjugate half spectra of the windows of the
        template in template_spectrum. With a pixel weighting its weighted objective, after the spectra of the squared
        frames in squared_spectrum (which a placeholder replaces without the weighting).
        """
        frame_format = self._reference_format
        if self._pixel_weighting is not None:
            self._encode_half_spectra(
                encoder, f"{key}_squared", frames, frame_format, n, first, squared_spectrum, windows, weighting=1
            )
        self._encode_half_spectra(
            encoder, key, frames, frame_format, n, first, spectrum, windows, template_spectrum, squared_spectrum
        )

    def _encode_half_spectra(
        self,
        encoder,
        key: str,
        frames,
        frame_format: tuple[int, bool],
        n: int,
        first: int,
        spectrum,
        windows: FFTWindows,
        template_spectrum=None,
        squared_spectrum=None,
        weighting: int = 0,
    ):
        """
        the half spectra [n windows.n_windows, height, n_half] of the windows of the frames first:first + n of frames
        into spectrum, see real_fft_rows.wgsl: frames of the raw_bits and raw_signed frame_format, of the values that
        weighting selects; times the conjugate half spectra of the windows of the template in template_spectrum if
        given, masknmf's fft_l2_objective, the weighted one with a pixel weighting (see fft_columns.wgsl)
        """
        height, width = self._shape
        window_height, window_width = windows.lengths
        n_half = window_width // 2 + 1
        bits, signed = frame_format
        config = get_kernel_config()
        rows = self._shader("real_fft_rows", key, fft=True)
        constants = {
            "height": height,
            "width": width,
            "padded_height": window_height,
            "padded_width": window_width,
            "n_windows": windows.n_windows,
            "raw_bits": bits,
            "raw_signed": signed,
            "weighting": weighting,
            "wg_size": config.get_motion_correction_value("real_fft_rows_workgroup", window_width),
        }
        set_constants_and_resources(
            rows, constants, {0: frames, 1: windows.twiddles[1], 2: spectrum, 4: windows.origins, 5: self._weights}
        )
        rows.set_uniform(3, np.array([first, 0, 0, 0], dtype=np.uint32))
        rows.encode(encoder, -(-window_height // 2), n * windows.n_windows)
        columns = self._shader("fft_columns", key, fft=True)
        weighted = template_spectrum is not None and self._pixel_weighting is not None
        constants = {
            "height": window_height,
            "n_half": n_half,
            "multiply_template": template_spectrum is not None,
            "weighted": weighted,
            "n_windows": windows.n_windows,
            "lines": windows.column_lines,
            "wg_size": config.get_motion_correction_value("fft_columns_workgroup", window_height),
        }
        template = self._placeholder if template_spectrum is None else template_spectrum
        squared = squared_spectrum if weighted else self._placeholder
        set_constants_and_resources(columns, constants, {0: spectrum, 1: windows.twiddles[0], 2: template, 5: squared})
        columns.encode(encoder, -(-n_half // windows.column_lines), n * windows.n_windows)

    def _encode_peaks(self, encoder, spectrum, n: int, first_peak: int, peaks):
        """
        the maxima of the cross-correlations of the n frames of spectrum, per row, into the frames first_peak:first_peak
        + n of peaks, self._peak_frames frames at a time, see cross_correlation_peaks.wgsl
        """
        windows = self._frame_windows
        height, width = windows.lengths
        n_half = width // 2 + 1
        step = self._peak_frames
        columns = self._buffer("columns", 8 * min(step, n) * height * n_half)
        starts = range(0, n, step)
        inverse = self._shader("fft_columns", "inverse", entry_point="ifft_columns", fft=True)
        set_constants_and_resources(
            inverse,
            {
                "height": height,
                "n_half": n_half,
                "multiply_template": False,
                "lines": windows.column_lines,
                "wg_size": get_kernel_config().get_motion_correction_value("fft_columns_workgroup", height),
            },
            {0: spectrum, 1: windows.twiddles[0], 3: columns},
        )
        inverse.set_uniform(4, np.array([[min(step, n - s), s, 0, 0] for s in starts], dtype=np.uint32))
        maxima = self._shader("cross_correlation_peaks", fft=True)
        constants = {
            "height": height,
            "width": width,
            "n_half": n_half,
            "max_shift_rows": self._max_shifts[0],
            "max_shift_cols": self._max_shifts[1],
            "wg_size": 128,
        }
        set_constants_and_resources(maxima, constants, {0: columns, 1: windows.twiddles[1], 2: peaks})
        maxima.set_uniform(3, np.array([[min(step, n - s), first_peak + s, 0, 0] for s in starts], np.uint32))
        for i, start in enumerate(starts):
            n_columns = min(step, n - start)
            inverse.encode(encoder, -(-n_half // windows.column_lines), n_columns, uniform_entry=i)
            maxima.encode(encoder, -(-height // 2), n_columns, uniform_entry=i)

    def _encode_subpixel(
        self,
        encoder,
        key: str,
        spectrum,
        n: int,
        first: int,
        shifts,
        out,
        first_out: int,
        windows: FFTWindows,
        max_shifts: tuple[int, int],
    ):
        """
        masknmf's three subpixel rounds of the windows first:first + n of shifts, whose spectra are the n windows of
        spectrum, then their final shifts clipped to max_shifts into out[first_out:first_out + n], see
        subpixel_shifts.wgsl
        """
        height, width = windows.lengths
        sums = self._buffer(f"{key}_subpixel_sums", 8 * N_SUMS * n * width)
        config = get_kernel_config()
        wg_sums = config.get_motion_correction_value("subpixel_sums_workgroup", height)
        constants = {
            "height": height,
            "width": width,
            "inverse_height": float(np.float32(1 / height)),
            "inverse_width": float(np.float32(1 / width)),
            "max_shift_rows": max_shifts[0],
            "max_shift_cols": max_shifts[1],
            "chunk": config.get_motion_correction_value("subpixel_chunk", height),
        }
        # per round: the round, the values of its grid, its center, whether it is the last; the frames, the first of
        # them in out and in shifts
        last = len(self._rounds) - 1
        rounds = np.array(
            [[r, size, center, r == last, n, first_out, first, 0] for r, (size, center) in enumerate(self._rounds)],
            dtype=np.uint32,
        )
        sums_shader = self._shader("subpixel_shifts", key, entry_point="subpixel_sums")
        set_constants_and_resources(
            sums_shader,
            constants | {"wg_sums": wg_sums},
            {0: spectrum, 1: shifts, 2: sums, 3: windows.frequencies[0], 5: self._grids},
        )
        sums_shader.set_uniform(7, rounds)
        step_shader = self._shader("subpixel_shifts", key, entry_point="subpixel_step")
        set_constants_and_resources(
            step_shader, constants, {1: shifts, 2: sums, 4: windows.frequencies[1], 5: self._grids, 6: out}
        )
        step_shader.set_uniform(7, rounds)
        for r in range(len(self._rounds)):
            sums_shader.encode(encoder, -(-(width // 2 + 1) // wg_sums), n, uniform_entry=r)
            step_shader.encode(encoder, n, uniform_entry=r)

    def _estimate_shifts(self, read, n: int, out, first_out: int) -> tuple[wgpu.GPUBuffer, wgpu.GPUBuffer] | None:
        """
        masknmf's estimate_rigid_shifts of n raw frames, one batch, into out[first_out:first_out + n]; read(start,
        stop) gives the raw frames start:stop of the batch. The frames are read and uploaded in parts whose spectra and
        raw or reference frames fit one binding each, and for more than one part read and transformed again for the
        subpixel rounds, after the integer shifts of all frames of the batch. Returns the buffers of the raw frames and
        of their reference frames (see _encode_reference) if one part holds them all, else None.
        """
        height, width = self._frame_windows.lengths
        part_frames = min(n, self._spectrum_frames)
        starts = range(0, n, part_frames)
        spectrum_bytes = 8 * part_frames * height * (width // 2 + 1)
        spectrum = self._buffer("spectrum", spectrum_bytes)
        # the spectra of the squared frames of a pixel weighting
        weighted = self._pixel_weighting is not None
        squared = self._buffer("squared_spectrum", spectrum_bytes) if weighted else self._placeholder
        peaks = self._buffer("peaks", 16 * n * height)
        shifts = self._buffer("batch_shifts", 8 * n)
        uploaded = None
        for start in starts:
            stop = min(start + part_frames, n)
            raw = self._upload(read(start, stop))
            encoder = self._new_encoder()
            reference = self._encode_reference(encoder, raw, stop - start)
            uploaded = (raw, reference)
            self._encode_spectra(encoder, reference, stop - start, spectrum, squared)
            self._encode_peaks(encoder, spectrum, stop - start, start, peaks)
            self._submit(encoder)
        integer_shifts = self._shader("integer_shifts")
        constants = {
            "height": height,
            "width": width,
            "max_shift_rows": self._max_shifts[0],
            "first_invalid": self._first_invalid,
            "wg_size": 256,
        }
        set_constants_and_resources(integer_shifts, constants, {0: peaks, 1: shifts})
        integer_shifts.set_uniform(2, np.array([n, 0, 0, 0], dtype=np.uint32))
        encoder = self._new_encoder()
        integer_shifts.encode(encoder, 1)
        for start in starts:
            stop = min(start + part_frames, n)
            if len(starts) > 1:
                self._submit(encoder)
                raw = self._upload(read(start, stop))
                encoder = self._new_encoder()
                reference = self._encode_reference(encoder, raw, stop - start)
                self._encode_spectra(encoder, reference, stop - start, spectrum, squared)
            self._encode_subpixel(
                encoder,
                "frames",
                spectrum,
                stop - start,
                start,
                shifts,
                out,
                first_out + start,
                self._frame_windows,
                self._max_shifts,
            )
        self._submit(encoder)
        return uploaded if len(starts) == 1 else None

    def _correct_chunk_mean(self, read, n: int, means, index: int):
        """
        the mean of n reference frames (see _encode_reference) motion corrected with the template, into means[index];
        read(start, stop) gives the raw frames start:stop of the chunk. masknmf's register_frames_rigid
        (estimate_rigid_shifts in batches of batch_size frames, apply_rigid_shifts of whole frames and
        interpolate_to_border) and np.mean of the corrected frames, in parts of at most PART_FRAMES frames whose
        buffers fit one binding each. The shifts apply to the padded frames, as masknmf applies them to the windows of
        a RigidRegistrationArray.
        """
        shifts = self._buffer("chunk_shifts", 8 * n)
        uploaded = None
        for start in range(0, n, self._batch_size):

            def read_batch(first: int, last: int, start: int = start) -> np.ndarray:
                return read(start + first, start + last)

            uploaded = self._estimate_shifts(read_batch, min(self._batch_size, n - start), shifts, start)
        # the reference frames of the chunk stay in their buffer if they were one part of one batch
        reference = None if uploaded is None or n > self._batch_size else uploaded[1]
        correction = self._prepare_rigid_correction(n, shifts, 0, reference, self._frame_windows.lengths, (0, 0))
        part_frames = correction.part_frames
        starts = range(0, n, part_frames)
        height, width = self._shape
        sums = self._buffer("chunk_sums", 4 * self._n_pixels)
        mean = self._shader("chunk_mean")
        set_constants_and_resources(
            mean,
            {"height": height, "width": width, "n_chunk": n, "tile_frames": part_frames, "wg_size": 256},
            {0: correction.tiles, 1: shifts, 2: sums, 3: means},
        )
        mean.set_uniform(
            4,
            np.array(
                [[min(part_frames, n - s), s, s + part_frames >= n, index * self._n_pixels] for s in starts],
                dtype=np.uint32,
            ),
        )

        def encode_part(encoder, i: int, n_part: int, frames: wgpu.GPUBuffer):
            correction.encode_part(encoder, i, n_part)
            mean.encode(encoder, *dispatch_grid(-(-self._n_pixels // 256)), uniform_entry=i)

        self._submit_chunk_parts(read, n, reference, part_frames, correction.reads_raw, encode_part)

    def _prepare_correction(self, n: int, shifts: wgpu.GPUBuffer, first_shift: int, reference) -> FrameCorrection:
        """
        the motion correction of n reference frames (see _encode_reference) with the shifts first_shift:first_shift + n
        of the buffer shifts [*, 2], as masknmf's RigidRegistrationArray corrects the frames that compress compresses:
        on masknmf's window of the whole frame (_window_bounds), whose rows and columns beyond the frame copy its edges,
        with the guard band of the largest shift of a pixel (max_pixel_shifts) plus SINC_MARGIN, which the guard band
        of the shifts of a movie does not exceed. reference as in _prepare_rigid_correction.
        """
        height, width = self._shape
        guard = [shift + SINC_MARGIN for shift in self.max_pixel_shifts]
        lengths = (next_fast_len(height + 2 * guard[0]), next_fast_len(width + 2 * guard[1]))
        offsets = ((lengths[0] - height) // 2, (lengths[1] - width) // 2)
        return self._prepare_rigid_correction(n, shifts, first_shift, reference, lengths, offsets)

    def _prepare_rigid_correction(
        self,
        n: int,
        shifts: wgpu.GPUBuffer,
        first_shift: int,
        reference,
        lengths: tuple[int, int],
        offsets: tuple[int, int],
    ) -> FrameCorrection:
        """
        the motion correction of n reference frames (see _encode_reference) with the shifts first_shift:first_shift + n
        of the buffer shifts [*, 2]: masknmf's apply_rigid_shifts of whole frames on windows of lengths (rows,
        columns) pixels from row -offsets[0] and column -offsets[1] of the frames on, in parts of at most PART_FRAMES
        frames whose buffers fit one binding each. The template passes apply the shifts to the padded frames (the frame
        windows from row and column 0), as masknmf's register_frames_rigid. reference holds the reference frames of the
        n frames, or None if each part reads its own, see _submit_chunk_parts.
        """
        height, width = self._shape
        padded_height, padded_width = lengths
        device = pygfx.renderers.wgpu.get_shared().device
        chunk_shifts = torch.from_numpy(read_buffer(shifts, np.float32, (n, 2), offset=8 * first_shift).copy())
        ramps = self._buffer("ramps", 8 * n * (padded_height + padded_width))
        device.queue.write_buffer(ramps, 0, get_phase_ramps(chunk_shifts, [padded_height, padded_width]))
        frame_windows = lengths == self._frame_windows.lengths
        lines = self._apply_lines
        if not frame_windows:
            lines = get_fitting_constant(
                "apply_rigid_shifts.wgsl",
                {"n_window_rows": padded_height, "n_window_cols": padded_width, "wg_size": 256},
                "lines",
                [2, 1],
            )
        # the bytes per frame of the motion corrected rows, of the tiles, and with one line of the spectra
        spectra_bytes = 8 * max(width * padded_height, height * padded_width) if lines == 1 else 0
        frame_bytes = max(8 * height * width, 4 * height * get_tiled_width(width), spectra_bytes)
        part_frames = max(1, min(PART_FRAMES, min(self._part_bytes, MAX_CORRECTION_BYTES) // frame_bytes))
        window_rows = self._buffer("window_rows", 8 * part_frames * height * width)
        tiles = self._buffer("tiles", 4 * part_frames * height * get_tiled_width(width))
        spectra = self._buffer("apply_spectra", part_frames * spectra_bytes) if lines == 1 else self._placeholder
        signed = self._movie_format[3]
        constants = {
            "height": height,
            "width": width,
            "raw_unsigned": not signed,
            "raw_float": self._highpass is not None,
            "n_window_rows": padded_height,
            "n_window_cols": padded_width,
            "window_first_row": -offsets[0],
            "col_offset": offsets[1],
            "first_row": 0,
            "n_rows": height,
            "n_out_frames": part_frames,
            "lines": lines,
        }
        if frame_windows:
            rows_twiddles, columns_twiddles = self._frame_windows.twiddles
        else:
            rows_twiddles, columns_twiddles = (self._get_twiddles(length) for length in lengths)
        rows_wg_size = get_kernel_config().get_motion_correction_value("shift_rows_workgroup", padded_width)
        # the entry points of apply_rigid_shifts.wgsl: invocations, bindings besides raw (0), workgroups per frame
        if lines == 2:
            entries = [
                ("shift_columns", 128, {1: ramps, 2: rows_twiddles, 3: window_rows}, -(-width // 2)),
                (
                    "shift_rows",
                    rows_wg_size,
                    {1: ramps, 2: columns_twiddles, 3: window_rows, 4: tiles},
                    -(-height // 2),
                ),
            ]
        else:
            entries = [
                ("shift_columns_forward", 128, {1: ramps, 2: rows_twiddles, 6: spectra}, -(-width // 2)),
                ("shift_columns_inverse", 128, {2: rows_twiddles, 3: window_rows, 6: spectra}, width),
                ("shift_rows_forward", rows_wg_size, {2: columns_twiddles, 3: window_rows, 6: spectra}, height),
                (
                    "shift_rows_inverse",
                    rows_wg_size,
                    {1: ramps, 2: columns_twiddles, 4: tiles, 6: spectra},
                    -(-height // 2),
                ),
            ]
        starts = range(0, n, part_frames)
        # per part: its frames, its first frame in the ramps, in the tiles and in its reference frames, whose frames are
        # those of the chunk, or those of the part if reference is None
        parts = np.array(
            [[min(part_frames, n - s), s, 0, 0 if reference is None else s] for s in starts], dtype=np.uint32
        )
        shaders = []
        for entry_point, wg_size, resources, n_workgroups in entries:
            shader = self._shader("apply_rigid_shifts", entry_point, entry_point=entry_point, fft=True)
            set_constants_and_resources(shader, constants | {"wg_size": wg_size}, resources)
            shader.set_uniform(5, parts)
            shaders.append((shader, n_workgroups))

        def encode_part(encoder, i: int, n_part: int):
            for shader, n_workgroups in shaders:
                shader.encode(encoder, n_workgroups, n_part, uniform_entry=i)

        # the first entry point reads the reference frames
        return FrameCorrection(part_frames, tiles, shaders[0][0], encode_part)

    def _get_twiddles(self, length: int) -> wgpu.GPUBuffer:
        """get_twiddles(length) on the GPU, kept with the buffers"""
        name = f"twiddles {length}"
        if name not in self._buffers:
            self._buffers[name] = create_buffer(pygfx.renderers.wgpu.get_shared().device, get_twiddles(length))
        return self._buffers[name]

    def _create_metrics(self, n_frames: int) -> MotionCorrectionMetrics:
        """
        the metrics of the motion correction of n_frames reference frames of the movie format (_set_movie_format), on
        the frames without the largest shift of a pixel at each edge
        """
        unsigned = not self._movie_format[3]
        return MotionCorrectionMetrics(
            self._template, self.max_pixel_shifts, n_frames, unsigned, self._highpass is not None
        )

    def _encode_metrics(self, read, n: int, shifts: wgpu.GPUBuffer, first_shift: int, first_frame: int, uploaded):
        """
        the metrics (MotionCorrectionMetrics) of the n frames first_frame:first_frame + n of a batch, whose shifts are
        first_shift:first_shift + n of the buffer shifts: their reference frames, and these frames motion corrected
        with the correction of this corrector (_prepare_correction). read and uploaded as in _estimate_shifts: the
        parts read their raw frames again if the reference frames of the batch were not in one part.
        """
        reference = None if uploaded is None else uploaded[1]
        correction = self._prepare_correction(n, shifts, first_shift, reference)
        self.metrics.prepare_batch(first_frame, n, correction.part_frames, reference is not None)

        def encode_part(encoder, i: int, n_part: int, frames: wgpu.GPUBuffer):
            correction.encode_part(encoder, i, n_part)
            self.metrics.encode_part(encoder, i, frames, correction.tiles)

        self._submit_chunk_parts(read, n, reference, correction.part_frames, correction.reads_raw, encode_part)

    def _submit_chunk_parts(self, read, n: int, reference, part_frames: int, reads_raw: ComputeShader, encode_part):
        """
        encode_part(encoder, i, n_part, frames) for each part i of part_frames frames of a chunk of n raw frames, frames
        the buffer of its reference frames (see _encode_reference), which binding 0 of reads_raw holds: reference, or
        without reference those of the part, of the raw frames read(start, stop). The parts go in one submit if they
        read reference: on NVIDIA, a submit per part makes the next upload of raw frames slower. Else each part reads
        its own raw frames, uploaded after the submit of the parts before it.
        """
        if reference is not None:
            reads_raw.set_resource(0, reference)
        encoder = self._new_encoder()
        for i, start in enumerate(range(0, n, part_frames)):
            n_part = min(part_frames, n - start)
            frames = reference
            if reference is None:
                if i > 0:
                    self._submit(encoder)
                    encoder = self._new_encoder()
                raw = self._upload(read(start, start + n_part))
                frames = self._encode_reference(encoder, raw, n_part)
                reads_raw.set_resource(0, frames)
            encode_part(encoder, i, n_part, frames)
        self._submit(encoder)


class PiecewiseRigidMotionCorrector(RigidMotionCorrector):
    """
    masknmf's PiecewiseRigidMotionCorrector on the GPU, in float32: the template of a raw movie (compute_template) and
    the rigid shift of each patch of each frame onto the template (motion_correct), with masknmf's algorithm. A batch
    gets the rigid shifts of its frames (see RigidMotionCorrector), then each patch the shift of the largest
    cross-correlation within max_deviation_rigid of the rigid shift of its frame (see patch_shifts.wgsl) and masknmf's
    subpixel rounds. The patches are masknmf's patches with sizes whose prime factors are 2, 3, 5 and 7 (see
    get_patch_starts): where masknmf's sizes have other prime factors, the shifts differ a little from masknmf's.

    Parameters
    ----------
    minimum_patch_sizes: tuple[int, int]
        the smallest height and width of a patch
    overlaps: tuple[int, int]
        the rows and the columns that adjacent patches share at least
    max_rigid_shifts: tuple[int, int]
        the largest rigid shifts of the frames in rows and in columns
    max_deviation_rigid: tuple[int, int]
        the largest difference of the shift of a patch from the rigid shift of its frame, in rows and in columns
    template: np.ndarray | None
        the template [height, width], or None for compute_template to compute it
    batch_size: int
        the frames whose shifts are estimated together: the invalid shifts of a frame and of its patches are set below
        the largest cross-correlation of their batch. masknmf's pipelines use their frame_batch_size, 300.
    pixel_weighting: np.ndarray | None
        masknmf's pixel_weighting [height, width] of the frames and, cut into the patches, of the patches, see
        RigidMotionCorrector
    reference_highpass_sigma: float | None
        the sigma of masknmf's highpass filter of the frames that the template and the shifts come from, see
        RigidMotionCorrector
    """

    def __init__(
        self,
        minimum_patch_sizes: tuple[int, int] = (50, 50),
        overlaps: tuple[int, int] = (5, 5),
        max_rigid_shifts: tuple[int, int] = (15, 15),
        max_deviation_rigid: tuple[int, int] = (2, 2),
        template: np.ndarray | None = None,
        batch_size: int = 300,
        pixel_weighting: np.ndarray | None = None,
        reference_highpass_sigma: float | None = None,
    ):
        super().__init__(
            max_shifts=max_rigid_shifts,
            template=template,
            batch_size=batch_size,
            pixel_weighting=pixel_weighting,
            reference_highpass_sigma=reference_highpass_sigma,
        )
        self._minimum_patch_sizes = (int(minimum_patch_sizes[0]), int(minimum_patch_sizes[1]))
        self._overlaps = (int(overlaps[0]), int(overlaps[1]))
        self._max_deviation_rigid = (abs(int(max_deviation_rigid[0])), abs(int(max_deviation_rigid[1])))

    @property
    def minimum_patch_sizes(self) -> tuple[int, int]:
        return self._minimum_patch_sizes

    @property
    def overlaps(self) -> tuple[int, int]:
        return self._overlaps

    @property
    def max_rigid_shifts(self) -> tuple[int, int]:
        return self._max_shifts

    @property
    def max_deviation_rigid(self) -> tuple[int, int]:
        return self._max_deviation_rigid

    @property
    def max_pixel_shifts(self) -> tuple[int, int]:
        """the largest shift of a pixel in rows and in columns: the rigid shift and the deviation of a patch from it"""
        return (
            self._max_shifts[0] + self._max_deviation_rigid[0],
            self._max_shifts[1] + self._max_deviation_rigid[1],
        )

    def compute_template(
        self,
        frames,
        num_splits_per_iteration: int = 10,
        num_frames_per_split: int = 200,
        num_iterations: int = 1,
        seed: int = 0,
    ):
        """
        masknmf's compute_template of a PiecewiseRigidMotionCorrector for the raw frames [n_frames, height, width]: the
        template of masknmf's compute_template of a RigidMotionCorrector with its defaults, then num_iterations times
        the median of the means of num_splits_per_iteration chunks of num_frames_per_split frames, each corrected with
        the template (register_frames_pwrigid). One random.Random(seed) selects the chunks of all iterations, as
        masknmf's random.sample after random.seed(seed).
        """
        if num_iterations <= 0:
            raise ValueError(f"num_iterations must be at least 1, not {num_iterations}")
        self._begin_template(frames)
        generator = random.Random(seed)
        self._iterate_template(frames, 10, 200, 3, generator, super()._correct_chunk_mean)
        # the buffers that only the rigid correction of the chunks uses
        for name in ("window_rows", "apply_spectra"):
            if name in self._buffers:
                self._buffers.pop(name).destroy()
        self._iterate_template(
            frames, num_splits_per_iteration, num_frames_per_split, num_iterations, generator, self._correct_chunk_mean
        )
        self._template = read_buffer(self._buffers["template"], np.float32, self._shape).copy()

    def motion_correct(
        self, reference_movie, on_batch: Callable | None = None, metrics: bool = False
    ) -> PiecewiseRigidRegistrationArray:
        """
        masknmf's motion_correct of a PiecewiseRigidMotionCorrector for the raw reference_movie [n_frames, height,
        width]: the shift of each patch of each frame onto the template (computed first with compute_template if there
        is none), in batches of batch_size frames. Returns masknmf's PiecewiseRigidRegistrationArray of the movie, its
        shifts [n_frames, patch rows, patch columns, 2], with masknmf's PiecewiseRigidMotionCorrector of the template as
        its strategy: its export writes masknmf's HDF5 file of the motion correction. on_batch and metrics as in
        RigidMotionCorrector, on_batch with the shifts of the patches of the frames of each batch.
        """
        if self._template is None:
            self.compute_template(reference_movie)
        self._set_movie_format(reference_movie)
        pygfx.renderers.wgpu.get_shared().device.queue.write_buffer(
            self._buffer("template", 4 * self._n_pixels), 0, self._template
        )
        encoder = self._new_encoder()
        self._encode_template_spectrum(encoder)
        self._submit(encoder)
        n_frames = reference_movie.shape[0]
        self.metrics = self._create_metrics(n_frames) if metrics else None
        n_patches = self._patch_windows.n_windows
        # the shifts of the patches of segments of whole batches whose shifts fit one part buffer
        segment_frames = max(1, self._part_bytes // (8 * n_patches * self._batch_size)) * self._batch_size
        out = self._buffer("patch_shifts", 8 * min(segment_frames, n_frames) * n_patches)
        rigid_shifts = self._buffer("rigid_shifts", 8 * self._batch_size)
        shifts = np.empty((n_frames, *self._patch_grid, 2), dtype=np.float32)
        for segment in range(0, n_frames, segment_frames):
            segment_stop = min(segment + segment_frames, n_frames)
            for start in range(segment, segment_stop, self._batch_size):

                def read(first: int, last: int, start: int = start) -> np.ndarray:
                    return reference_movie[start + first : start + last]

                n = min(self._batch_size, n_frames - start)
                uploaded = self._estimate_shifts(read, n, rigid_shifts, 0)
                self._estimate_patch_shifts(read, uploaded, n, rigid_shifts, out, start - segment)
                if self.metrics is not None:
                    self._encode_metrics(read, n, out, start - segment, start, uploaded)
                if on_batch is not None:
                    offset = 8 * (start - segment) * n_patches
                    batch_shifts = read_buffer(out, np.float32, (n, *self._patch_grid, 2), offset=offset)
                    raw = None if uploaded is None else uploaded[0]
                    self._call_on_batch(on_batch, raw, start, n, batch_shifts)
            shape = (segment_stop - segment, *self._patch_grid, 2)
            shifts[segment:segment_stop] = read_buffer(out, np.float32, shape)
        if self.metrics is not None:
            self.metrics.finish()
        strategy = piecewise_rigid_strategy.PiecewiseRigidMotionCorrector(
            minimum_patch_sizes=self._minimum_patch_sizes,
            overlaps=self._overlaps,
            max_rigid_shifts=self._max_shifts,
            max_deviation_rigid=self._max_deviation_rigid,
            template=self._template,
            pixel_weighting=self._pixel_weighting,
            batch_size=self._batch_size,
            device="cpu",
        )
        return PiecewiseRigidRegistrationArray(
            input_movie=reference_movie, shifts=torch.from_numpy(shifts), strategy=strategy
        )

    def get_patch_grid(self, frames) -> tuple[int, int]:
        """the patch rows and patch columns of the raw frames [n_frames, height, width]"""
        self._set_movie_format(frames)
        return self._patch_grid

    def get_estimation_bytes(self, frames) -> int | None:
        """
        The bytes of the GPU buffers of motion_correct of the raw frames with on_batch, see RigidMotionCorrector, with
        the buffers of the patches: the spectrum of the template, the shifts of the frames of a segment, and the
        spectra, the inverse column FFTs, the peaks, the integer shifts and the sums of the subpixel rounds of a batch.
        None if the raw frames of a batch do not fit one part.
        """
        batch_bytes = self._get_batch_bytes(frames)
        if batch_bytes is None:
            return None
        n = min(self._batch_size, frames.shape[0])
        padded_height, padded_width = self._frame_windows.lengths
        spectrum_bytes = 8 * padded_height * (padded_width // 2 + 1)
        windows = self._patch_windows
        patch_height, patch_width = windows.lengths
        n_patches = windows.n_windows
        # the spectra of the patches of a frame, and the frames of a part of the patches
        patch_spectra_bytes = 8 * n_patches * patch_height * (patch_width // 2 + 1)
        part_frames = min(n, self._patch_frames)
        segment_batches = max(1, self._part_bytes // (8 * n_patches * self._batch_size))
        # the buffers spectrum and columns of a batch hold the patches after the frames: a larger buffer for the
        # patches has 1.5 times their bytes, and replaces the first one, see check_buffer_size
        binding_bytes = pygfx.renderers.wgpu.get_shared().device.limits["max-storage-buffer-binding-size"]

        def get_grown_bytes(first: int, second: int) -> int:
            return max(second, min(3 * second // 2, binding_bytes)) - first if second > first else 0

        # with a pixel weighting: the template spectra of w^2 template and of w^2 and the copy of the second, and the
        # spectra of the squared frames, in a buffer that grows as the one of the spectra
        weighted = self._pixel_weighting is not None
        template_spectra = 3 if weighted else 1
        squared_bytes = get_grown_bytes(n * spectrum_bytes, part_frames * patch_spectra_bytes) if weighted else 0
        return (
            batch_bytes
            + 8 * self._batch_size
            + 8 * min(segment_batches * self._batch_size, frames.shape[0]) * n_patches
            + template_spectra * patch_spectra_bytes
            + get_grown_bytes(n * spectrum_bytes, part_frames * patch_spectra_bytes)
            + squared_bytes
            + get_grown_bytes(min(self._peak_frames, n) * spectrum_bytes, part_frames * patch_spectra_bytes)
            + 16 * n * n_patches
            + 8 * n * n_patches
            + 8 * N_SUMS * part_frames * n_patches * patch_width
        )

    def _set_movie_format(self, frames):
        """the buffers and constants for raw frames [n_frames, height, width] of the dtype of frames, and the patches"""
        movie_format = self._movie_format
        super()._set_movie_format(frames)
        if self._movie_format == movie_format:
            return
        device = pygfx.renderers.wgpu.get_shared().device
        height, width = self._shape
        row_starts, patch_height = get_patch_starts(height, self._minimum_patch_sizes[0], self._overlaps[0])
        column_starts, patch_width = get_patch_starts(width, self._minimum_patch_sizes[1], self._overlaps[1])
        self._patch_grid = (len(row_starts), len(column_starts))
        n_patches = len(row_starts) * len(column_starts)
        max_workgroups = device.limits["max-compute-workgroups-per-dimension"]
        if n_patches > max_workgroups:
            raise ValueError(f"the frames have {n_patches} patches, more than {max_workgroups}: use larger patches")
        n_half = patch_width // 2 + 1
        self._patch_windows = FFTWindows(
            lengths=(patch_height, patch_width),
            twiddles=[create_buffer(device, get_twiddles(n)) for n in (patch_height, patch_width)],
            frequencies=[create_buffer(device, get_fft_frequencies(n)) for n in (patch_height, patch_width)],
            origins=create_buffer(device, np.array([(r, c) for r in row_starts for c in column_starts], np.uint32)),
            n_windows=n_patches,
            column_lines=get_fitting_constant(
                "fft_columns.wgsl", {"height": patch_height, "n_half": n_half, "wg_size": 256}, "lines", [2, 1]
            ),
        )
        # the frames of a part of the patches: their spectra fit one part buffer, and their patches one dispatch
        spectrum_bytes = 8 * n_patches * patch_height * n_half
        spectra = 1 if self._pixel_weighting is None else 2
        self._patch_frames = max(1, min(self._part_bytes // (spectra * spectrum_bytes), max_workgroups // n_patches))
        self._pixel_centers = [create_buffer(device, get_pixel_centers(n)) for n in (height, width)]

    def _encode_template_spectrum(self, encoder):
        """
        the half spectra of the padded template and of its patches, masknmf's fft2 of each, see real_fft_rows.wgsl;
        with a pixel weighting those of the weighted objective, see _encode_template_spectra
        """
        super()._encode_template_spectrum(encoder)
        self._encode_template_spectra(encoder, "template_patches", self._patch_windows, "template_patch_spectrum")

    def _estimate_patch_shifts(self, read, uploaded, n: int, rigid_shifts, out, first_out: int):
        """
        masknmf's _estimate_patchwise_rigid_shifts of n raw frames, one batch, with their rigid shifts in rigid_shifts,
        into the frames first_out:first_out + n of out [frames, patches]: uploaded holds the buffers of the raw frames
        of the batch and of their reference frames (see _encode_reference), or is None and read(start, stop) gives the
        raw frames start:stop of the batch. The patches of parts of the batch whose spectra fit one part buffer go to
        the GPU together, and for more than one part their spectra are computed again for the subpixel rounds, after
        the integer shifts of all patches of the batch.
        """
        windows = self._patch_windows
        patch_height, patch_width = windows.lengths
        n_half = patch_width // 2 + 1
        n_patches = windows.n_windows
        part_frames = min(n, self._patch_frames)
        starts = range(0, n, part_frames)
        # the buffers of the spectra and of the inverse column FFTs of the rigid shifts, which the batch no longer uses
        spectrum_bytes = 8 * part_frames * n_patches * patch_height * n_half
        spectrum = self._buffer("spectrum", spectrum_bytes)
        weighted = self._pixel_weighting is not None
        squared = self._buffer("squared_spectrum", spectrum_bytes) if weighted else self._placeholder
        columns = self._buffer("columns", spectrum_bytes)
        peaks = self._buffer("patch_peaks", 16 * n * n_patches)
        shifts = self._buffer("patch_batch_shifts", 8 * n * n_patches)
        template = self._buffers["template_patch_spectrum"]
        constants = {
            "patch_height": patch_height,
            "patch_width": patch_width,
            "n_patches": n_patches,
            "max_deviation_rows": self._max_deviation_rigid[0],
            "max_deviation_cols": self._max_deviation_rigid[1],
        }
        config = get_kernel_config()
        inverse = self._shader("fft_columns", "patch_inverse", entry_point="ifft_columns", fft=True)
        set_constants_and_resources(
            inverse,
            {
                "height": patch_height,
                "n_half": n_half,
                "multiply_template": False,
                "lines": windows.column_lines,
                "wg_size": config.get_motion_correction_value("fft_columns_workgroup", patch_height),
            },
            {0: spectrum, 1: windows.twiddles[0], 3: columns},
        )
        maxima = self._shader("patch_shifts", entry_point="patch_peaks", fft=True)
        set_constants_and_resources(
            maxima,
            constants | {"wg_size": config.get_motion_correction_value("patch_peaks_workgroup", patch_width)},
            {0: columns, 1: windows.twiddles[1], 2: rigid_shifts, 3: peaks},
        )

        def upload(encoder, start: int, stop: int) -> tuple[wgpu.GPUBuffer, int]:
            """the buffer of the reference frames start:stop of the batch, and the first of them in it"""
            if uploaded is not None:
                return uploaded[1], start
            return self._encode_reference(encoder, self._upload(read(start, stop)), stop - start), 0

        for start in starts:
            stop = min(start + part_frames, n)
            n_spectra = (stop - start) * n_patches
            encoder = self._new_encoder()
            frames, first = upload(encoder, start, stop)
            self._encode_objective(
                encoder, "patches", frames, stop - start, first, spectrum, squared, windows, template
            )
            inverse.set_uniform(4, np.array([n_spectra, 0, 0, 0], dtype=np.uint32))
            inverse.encode(encoder, -(-n_half // windows.column_lines), n_spectra)
            maxima.set_uniform(5, np.array([n_spectra, start * n_patches, 0, 0], dtype=np.uint32))
            maxima.encode(encoder, n_spectra)
            self._submit(encoder)
        integer_shifts = self._shader("patch_shifts", entry_point="patch_integer_shifts", fft=True)
        set_constants_and_resources(
            integer_shifts, constants | {"wg_size": 256}, {2: rigid_shifts, 3: peaks, 4: shifts}
        )
        integer_shifts.set_uniform(5, np.array([n * n_patches, 0, 0, 0], dtype=np.uint32))
        encoder = self._new_encoder()
        integer_shifts.encode(encoder, 1)
        for start in starts:
            stop = min(start + part_frames, n)
            if len(starts) > 1:
                self._submit(encoder)
                encoder = self._new_encoder()
                frames, first = upload(encoder, start, stop)
                self._encode_objective(
                    encoder, "patches", frames, stop - start, first, spectrum, squared, windows, template
                )
            self._encode_subpixel(
                encoder,
                "patches",
                spectrum,
                (stop - start) * n_patches,
                start * n_patches,
                shifts,
                out,
                (first_out + start) * n_patches,
                windows,
                windows.lengths,
            )
        self._submit(encoder)

    def _correct_chunk_mean(self, read, n: int, means, index: int):
        """
        the mean of n reference frames (see _encode_reference) motion corrected with the template, into means[index];
        read(start, stop) gives the raw frames start:stop of the chunk. masknmf's register_frames_pwrigid (the shifts
        of the patches in batches of batch_size frames, apply_pwrigid_shifts of whole frames) and np.mean of the
        corrected frames, in parts of at most PART_FRAMES frames whose tiles fit one part buffer each, see
        apply_pwrigid_shifts.wgsl
        """
        height, width = self._shape
        n_patch_rows, n_patch_cols = self._patch_grid
        shifts = self._buffer("chunk_patch_shifts", 8 * n * n_patch_rows * n_patch_cols)
        rigid_shifts = self._buffer("rigid_shifts", 8 * min(n, self._batch_size))
        uploaded = None
        for start in range(0, n, self._batch_size):

            def read_batch(first: int, last: int, start: int = start) -> np.ndarray:
                return read(start + first, start + last)

            n_batch = min(self._batch_size, n - start)
            uploaded = self._estimate_shifts(read_batch, n_batch, rigid_shifts, 0)
            self._estimate_patch_shifts(read_batch, uploaded, n_batch, rigid_shifts, shifts, start)
        # the reference frames of the chunk stay in their buffer if they were one part of one batch
        reference = None if uploaded is None or n > self._batch_size else uploaded[1]
        correction = self._prepare_correction(n, shifts, 0, reference)
        part_frames = correction.part_frames
        starts = range(0, n, part_frames)
        sums = self._buffer("chunk_sums", 4 * self._n_pixels)
        mean = self._shader("chunk_mean", "pwrigid")
        set_constants_and_resources(
            mean,
            {
                "height": height,
                "width": width,
                "n_chunk": n,
                "tile_frames": part_frames,
                "interpolate_to_border": False,
                "wg_size": 256,
            },
            {0: correction.tiles, 1: self._placeholder, 2: sums, 3: means},
        )
        mean.set_uniform(
            4,
            np.array(
                [[min(part_frames, n - s), s, s + part_frames >= n, index * self._n_pixels] for s in starts],
                dtype=np.uint32,
            ),
        )

        def encode_part(encoder, i: int, n_part: int, frames: wgpu.GPUBuffer):
            correction.encode_part(encoder, i, n_part)
            mean.encode(encoder, *dispatch_grid(-(-self._n_pixels // 256)), uniform_entry=i)

        self._submit_chunk_parts(read, n, reference, part_frames, correction.reads_raw, encode_part)

    def _prepare_correction(self, n: int, shifts: wgpu.GPUBuffer, first_shift: int, reference) -> FrameCorrection:
        """
        the motion correction of n reference frames (see _encode_reference) with the shifts of their patches
        first_shift:first_shift + n of the buffer shifts [*, patch rows, patch columns, 2]: masknmf's
        apply_pwrigid_shifts of whole frames, in parts of at most PART_FRAMES frames whose tiles fit one part buffer
        each, see apply_pwrigid_shifts.wgsl. reference as in RigidMotionCorrector._prepare_correction.
        """
        height, width = self._shape
        n_patch_rows, n_patch_cols = self._patch_grid
        tiled_width = get_tiled_width(width)
        frame_bytes = 4 * height * tiled_width
        part_frames = max(1, min(PART_FRAMES, min(self._part_bytes, MAX_CORRECTION_BYTES) // frame_bytes))
        tiles = self._buffer("tiles", 4 * part_frames * height * tiled_width)
        signed = self._movie_format[3]
        starts = range(0, n, part_frames)
        apply = self._shader("apply_pwrigid_shifts", "chunk")
        constants = {
            "height": height,
            "width": width,
            "n_patch_rows": n_patch_rows,
            "n_patch_cols": n_patch_cols,
            "first_row": 0,
            "n_rows": height,
            "raw_unsigned": not signed,
            "raw_float": self._highpass is not None,
            "n_out_frames": part_frames,
        }
        set_constants_and_resources(
            apply, constants, {1: shifts, 2: self._pixel_centers[0], 3: self._pixel_centers[1], 4: tiles}
        )
        # per part: its frames, its first frame in the shifts, in the tiles and in its reference frames, whose frames
        # are those of the chunk, or those of the part if reference is None
        parts = [[min(part_frames, n - s), first_shift + s, 0, 0 if reference is None else s] for s in starts]
        apply.set_uniform(5, np.array(parts, dtype=np.uint32))

        def encode_part(encoder, i: int, n_part: int):
            apply.encode(encoder, *dispatch_grid(-(-n_part * height * width // 64)), uniform_entry=i)

        return FrameCorrection(part_frames, tiles, apply, encode_part)


class MotionCorrectionWithEstimation(MotionCorrection):
    """
    A MotionCorrection whose shifts motion_corrector, a RigidMotionCorrector or PiecewiseRigidMotionCorrector with its
    template, estimates in the first motion correction read of correct, which must hold all rows: the read corrects the
    raw frames of each batch of motion_correct (its on_batch) in the buffer of the estimation, so that the raw movie is
    read once for both. masknmf's rigid window depends on the largest shift of all frames: each batch is corrected with
    the window of the largest shifts so far, and after the last batch the frames whose window has other lengths than
    the final one are read and corrected again. So the values are those of a MotionCorrection of the registration array
    of motion_correct. After the first read, registration holds that array, and the GPU buffers of motion_corrector are
    freed. As MotionCorrectionWithEstimation of the browser version.

    Parameters
    ----------
    movie
        the raw movie [n_frames, height, width] of 8-bit or 16-bit integers
    motion_corrector: RigidMotionCorrector | PiecewiseRigidMotionCorrector
        the motion corrector, with its template
    """

    def __init__(self, movie, motion_corrector: RigidMotionCorrector | PiecewiseRigidMotionCorrector):
        # a MotionCorrection without a registration array: the shifts estimated so far, 0 for the other frames
        RawFrameUploader.__init__(self, MAX_CORRECTION_BYTES)
        n_frames = movie.shape[0]
        rigid = not isinstance(motion_corrector, PiecewiseRigidMotionCorrector)
        grid = () if rigid else motion_corrector.get_patch_grid(movie)
        self._set_movie(movie, torch.zeros((n_frames, *grid, 2)), rigid, SINC_MARGIN)
        self._motion_corrector = motion_corrector
        # masknmf's registration array of motion_correct, after the first read
        self.registration = None

    def correct(self, groups: list[tuple[int, int, list[wgpu.GPUBuffer]]], part_first_cols: list[int], part_width: int):
        """the motion correction read of MotionCorrection.correct, the first one with the shift estimation"""
        if self.registration is not None:
            super().correct(groups, part_first_cols, part_width)
            return
        n_frames, height, _ = self._shape
        first_row, last_row, encode_tiles = self._prepare_tiles(groups, part_first_cols, part_width)
        # the largest absolute shift of each axis so far, the band for its window (see _prepare_band), the lengths of
        # that window and the first frame that the band corrects
        largest = np.zeros(2)
        band = None
        band_lengths = ()
        band_start = 0

        def on_batch(raw: wgpu.GPUBuffer, start: int, n: int, shifts: np.ndarray):
            nonlocal band, band_lengths, band_start
            self._shifts[start : start + n] = torch.tensor(shifts)
            np.maximum(largest, np.abs(shifts).reshape(-1, 2).max(axis=0), out=largest)
            self._set_largest_shifts(largest.tolist())
            lengths = self._get_window_lengths(last_row - first_row) if self._rigid else ()
            if band is None or lengths != band_lengths:
                band = self._prepare_band(first_row, last_row, slice(0, n_frames), None, encode_tiles)
                band_lengths = lengths
                band_start = start
                if band[0] != (0, height):
                    raise ValueError("MotionCorrectionWithEstimation needs a first motion correction read of all rows")
            _, chunk_frames, correct_chunk = band
            for first in range(start, start + n, chunk_frames):
                correct_chunk(raw, first - start, first, min(first + chunk_frames, start + n))

        self.registration = self._motion_corrector.motion_correct(self._movie, on_batch=on_batch)
        self._motion_corrector.destroy()
        # the frames that a window of other lengths corrected
        if band_start > 0:
            self._correct_band(first_row, last_row, slice(0, band_start), None, encode_tiles)
