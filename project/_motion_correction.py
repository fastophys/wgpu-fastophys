"""
masknmf's motion correction of a raw movie on the GPU: the template and the shifts (RigidMotionCorrector,
PiecewiseRigidMotionCorrector), and the shifts applied to the raw movie (MotionCorrection)
"""

import collections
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

from ._spmv import ComputeShader
from ._kernel_config import get_kernel_config
from ._hals import (
    GPUComputation,
    create_buffer,
    create_empty_buffer,
    dispatch_grid,
    get_fitting_constant,
    load_shader,
    next_power_of_two,
    read_buffer,
    round_up,
    set_constants_and_resources,
)

# The movie in tiles, as MotionCorrection.correct writes it and the Compressor reads it: the rows of each frame in tiles
# of TILE_WIDTH pixels, the frames of each tile of a row contiguous, pixel (r, c) of frame t at ((r n_tiles + c //
# TILE_WIDTH) n_frames + t) TILE_WIDTH + c % TILE_WIDTH, n_tiles the tiles of a row
TILE_WIDTH = 16

# (bits, signed) of the values of the raw movies on the GPU, per dtype of the movie: 8-bit values are uploaded as int16
# (see get_raw_bytes)
RAW_FORMATS = {
    np.dtype(np.uint8): (16, True),
    np.dtype(np.int8): (16, True),
    np.dtype(np.uint16): (16, False),
    np.dtype(np.int16): (16, True),
}
# masknmf's limit of the frames of the first template (compute_template)
TEMPLATE_FRAMES = 500
# the frames of the inverse column FFTs at once, see cross_correlation_peaks.wgsl
PEAK_FRAMES = 32
# the most bytes of a buffer of a part of a batch, besides one binding: 3 such buffers exist together (the raw frames,
# the spectra, the inverse column FFTs), up to 1.5 GiB. A batch of 300 frames of 512 x 512 pixels is one part.
MAX_PART_BYTES = 2**29
# the frames of a chunk of the template corrected at once, 8 bytes per pixel and frame in apply_rigid_shifts.wgsl, and
# the most bytes of each buffer of a part of a chunk of the template or of a chunk of MotionCorrection: the buffers of
# the template exist together with the buffers of the shifts of the batches
PART_FRAMES = 64
MAX_CORRECTION_BYTES = 2**27
# the sums of a column of a frame in subpixel_shifts.wgsl: Q_a of the 13 values of a grid, then C
N_SUMS = 14
# masknmf's sinc_margin of a RigidRegistrationArray, by default
SINC_MARGIN = 12


def get_raw_bytes(frames) -> np.ndarray:
    """
    the bytes of raw frames as the GPU reads them, 16-bit integers (8-bit values as int16) two per u32 from the low bits
    on, padded to a multiple of 4 bytes
    """
    frames = np.asarray(frames)
    if frames.dtype.itemsize == 1:
        frames = frames.astype(np.int16)
    data = np.ascontiguousarray(frames).reshape(-1).view(np.uint8)
    if data.size % 4 != 0:
        data = np.concatenate([data, np.zeros(4 - data.size % 4, dtype=np.uint8)])
    return data


def get_tiled_width(width: int) -> int:
    """the pixels of a row of a movie in tiles, width rounded up to a multiple of TILE_WIDTH"""
    return round_up(width, TILE_WIDTH)


def untile_movie(values: np.ndarray, n_frames: int, width: int) -> np.ndarray:
    """the frames [n_frames, n_rows, width] of the values of a movie in tiles, see TILE_WIDTH"""
    tiled_width = get_tiled_width(width)
    tiles = values.reshape(-1, tiled_width // TILE_WIDTH, n_frames, TILE_WIDTH)
    return tiles.transpose(2, 0, 1, 3).reshape(n_frames, -1, tiled_width)[:, :, :width]


def get_twiddles(n: int) -> np.ndarray:
    """exp(-2 pi i m / n) for m < n, [n, 2] float32 computed in float64"""
    angles = -2 * np.pi * np.arange(n) / n
    return np.stack([np.cos(angles), np.sin(angles)], axis=1).astype(np.float32)


def get_phase_ramps(shifts: torch.Tensor, lengths: list[int]) -> np.ndarray:
    """
    masknmf's phase ramps of apply_rigid_shifts for the shifts [n_frames, 2] and transforms of the lengths of the rows
    and of the columns: exp(-2 pi i s f) for the float32 fftfreq f of each length and the shift s in complex128, divided
    by the length (the 1 / sqrt(length) of each of the two orthonormal transforms), [n_frames, 2 (rows + columns)]
    float32, the pairs of each complex value
    """
    ramps = []
    for axis, length in enumerate(lengths):
        frequency = (-1j * 2 * torch.pi * torch.fft.fftfreq(length, d=1))[None, :].to(torch.complex128)
        ramps.append(torch.exp(shifts[:, [axis]].to(torch.complex128) @ frequency) / length)
    return torch.cat(ramps, dim=1).to(torch.complex64).numpy().view(np.float32)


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


def supports_registration(dataset) -> bool:
    """
    whether MotionCorrection applies the shifts of dataset: a masknmf RigidRegistrationArray or
    PiecewiseRigidRegistrationArray of a movie of 8-bit or 16-bit integers
    """
    return isinstance(dataset, (RigidRegistrationArray, PiecewiseRigidRegistrationArray)) and (
        np.dtype(getattr(dataset.input_movie, "dtype", None)) in RAW_FORMATS
    )


class RawFrameUploader(GPUComputation):
    """the uploads of raw frames, with at most upload_bytes of staging memory in flight, see _upload"""

    def __init__(self, upload_bytes: int):
        super().__init__()
        self._upload_bytes = upload_bytes
        # the uploads in flight: their bytes and a promise of the work submitted after them, see _upload
        self._uploads = collections.deque()

    def _upload(self, frames) -> wgpu.GPUBuffer:
        """
        the buffer of the raw frames, see get_raw_bytes. The staging memory of an upload lasts until the GPU has done
        its copy, in the next submit: so first the GPU finishes the work submitted after the oldest uploads while the
        uploads in flight, with this one, have more than upload_bytes.
        """
        data = get_raw_bytes(frames)
        queue = pygfx.renderers.wgpu.get_shared().device.queue
        # the work submitted since the last upload holds its copy
        if self._uploads and self._uploads[-1][1] is None:
            self._uploads[-1][1] = queue.on_submitted_work_done_async()
        while self._uploads and sum(size for size, _ in self._uploads) + data.size > self._upload_bytes:
            self._uploads.popleft()[1].sync_wait()
        raw = self._buffer("raw", data.size)
        queue.write_buffer(raw, 0, data)
        self._uploads.append([data.size, None])
        return raw


class MotionCorrection(RawFrameUploader):
    """
    The shifts of a masknmf RigidRegistrationArray or PiecewiseRigidRegistrationArray applied on the GPU to its raw
    movie of 8-bit or 16-bit integers, in reads of the raw frames, each for a band of rows. Rigid shifts: the band in
    masknmf's window of it (_window_bounds), masknmf's registration[frames, first_row:last_row, :], see
    apply_rigid_shifts.wgsl; for all rows masknmf's whole frames. Piecewise rigid shifts: the values of whole frames,
    from the rows of the raw frames that the band samples, see apply_pwrigid_shifts.wgsl. correct stores the values
    rounded to int16 minus offset (32768 for a uint16 movie) for the compression, correct_frames float32 frames.

    Parameters
    ----------
    registration: RigidRegistrationArray | PiecewiseRigidRegistrationArray
        the motion corrected movie
    """

    def __init__(self, registration: RigidRegistrationArray | PiecewiseRigidRegistrationArray):
        # the staging memory of one chunk of raw frames, which the compression counts in its GPU memory
        super().__init__(MAX_CORRECTION_BYTES)
        if not supports_registration(registration):
            raise ValueError(
                "MotionCorrection needs a RigidRegistrationArray or PiecewiseRigidRegistrationArray of a movie of "
                "8-bit or 16-bit integers"
            )
        rigid = isinstance(registration, RigidRegistrationArray)
        self._set_movie(registration.input_movie, registration.shifts, rigid, registration.sinc_margin if rigid else 0)

    def _set_movie(self, movie, shifts, rigid: bool, sinc_margin: int):
        """
        the raw movie [n_frames, height, width], its shifts [n_frames, 2] if rigid, else [n_frames, patch rows, patch
        columns, 2], and masknmf's sinc_margin of the rigid windows (see _set_largest_shifts)
        """
        device = pygfx.renderers.wgpu.get_shared().device
        n_frames, height, width = movie.shape
        self._movie = movie
        self._shape = (n_frames, height, width)
        self._unsigned = not RAW_FORMATS[np.dtype(movie.dtype)][1]
        self._rigid = rigid
        self._sinc_margin = sinc_margin
        self._shifts = torch.as_tensor(shifts, dtype=torch.float32).cpu().contiguous()
        # the most bytes of a buffer of a chunk; a binding takes all of a buffer
        binding_bytes = min(device.limits["max-storage-buffer-binding-size"], device.limits["max-buffer-size"])
        self._max_chunk_bytes = min(MAX_CORRECTION_BYTES, binding_bytes)
        if rigid:
            # get_twiddles of each length of the transforms
            self._twiddles = {}
        else:
            # masknmf's normalized pixel centers (subsample_shifts)
            self._grid = [
                create_buffer(device, torch.linspace(-1 + 1 / size, 1 - 1 / size, size).numpy())
                for size in (height, width)
            ]
        # the largest absolute shift of each axis (rows, columns)
        self._set_largest_shifts(self._shifts.reshape(-1, 2).abs().amax(dim=0).tolist())

    @property
    def offset(self) -> float:
        """subtracted from the corrected values before they are rounded to int16"""
        return 32768.0 if self._unsigned else 0.0

    def correct(self, groups: list[tuple[int, int, list[wgpu.GPUBuffer]]], part_first_cols: list[int], part_width: int):
        """
        One motion correction read: the corrected rows of all frames of each row group of groups, (first_row, n_rows,
        parts), into its parts of part_width columns from the columns part_first_cols, as int16 values two per u32 in
        tiles (see TILE_WIDTH and tile_frames.wgsl). The band of the read is the rows of all groups.
        """
        first_row, last_row, encode_tiles = self._prepare_tiles(groups, part_first_cols, part_width)
        self._correct_band(first_row, last_row, slice(0, self._shape[0]), None, encode_tiles)

    def correct_frames(self, out: wgpu.GPUBuffer, frames: slice | None = None):
        """
        masknmf's motion corrected whole frames of frames (all by default) into out, float32 in tiles (see TILE_WIDTH)
        of the len(frames) frames
        """
        n_frames, height, _ = self._shape
        self._correct_band(0, height, slice(0, n_frames) if frames is None else frames, out, None)

    def _set_largest_shifts(self, largest: list[float]):
        """
        The windows of the bands from the largest absolute shift of each axis, (rows, columns): for rigid shifts
        masknmf's guard band (the ceil of the largest shift plus sinc_margin, per axis: masknmf's padding) and the
        window of all columns (_window_bounds: its length and the column of the window at the first column of the
        frame); for piecewise rigid shifts the rows of the raw frames that a band samples beyond its rows, the 4 rows of
        the bicubic interpolation at the largest row shift
        """
        width = self._shape[2]
        if self._rigid:
            self._guard = tuple(math.ceil(value) + self._sinc_margin for value in largest)
            length = next_fast_len(width + 2 * self._guard[1])
            self._column_window = (length, (length - width) // 2)
        else:
            self._margin = math.ceil(largest[0]) + 2

    def _get_window_lengths(self, n_rows: int) -> tuple[int, int]:
        """the lengths of masknmf's window of a band of n_rows rows, (rows, columns), with rigid shifts"""
        return next_fast_len(n_rows + 2 * self._guard[0]), self._column_window[0]

    def _prepare_tiles(
        self, groups: list[tuple[int, int, list[wgpu.GPUBuffer]]], part_first_cols: list[int], part_width: int
    ) -> tuple[int, int, Callable]:
        """
        The rows of the row groups of a read of correct, first_row:last_row, and encode_tiles(encoder, rows, start,
        stop), which stores the corrected rows of the frames start:stop, int16 values in the buffer rows (see
        _prepare_band), into the tiles of the parts of each group
        """
        n_frames, _, width = self._shape
        first_row = min(first for first, _, _ in groups)
        last_row = max(first + n_rows for first, n_rows, _ in groups)
        # the int16 tiles of each part of each group, and their words per frame
        tiles = []
        for g, (group_first, group_rows, parts) in enumerate(groups):
            for p, (part, first_col) in enumerate(zip(parts, part_first_cols)):
                shader = self._entry("tile_frames.wgsl", "tile_frames", (g, p))
                constants = {
                    "width": part_width,
                    "source_width": width,
                    "first_column": first_col,
                    "n_rows": group_rows,
                    "source_rows": last_row - first_row,
                    "source_first_row": group_first - first_row,
                    "n_frames": n_frames,
                    "int16_values": True,
                    "int16_rows": True,
                    "offset": self.offset,
                }
                set_constants_and_resources(shader, constants, {1: part})
                tiles.append((shader, group_rows * ((part_width + 1) // 2)))

        def encode_tiles(encoder: wgpu.GPUCommandEncoder, rows: wgpu.GPUBuffer, start: int, stop: int):
            for shader, words in tiles:
                shader.set_resource(0, rows)
                shader.set_uniform(2, np.array([stop - start, start, 0, 0], dtype=np.uint32))
                shader.encode(encoder, *dispatch_grid(-(-(stop - start) * words // 256)))

        return first_row, last_row, encode_tiles

    def _entry(self, filename: str, entry_point: str, key, fft: bool = False) -> ComputeShader:
        """one shader per entry point and key, with the FFTs of fft.wgsl if fft"""
        if (entry_point, key) not in self._shaders:
            self._shaders[(entry_point, key)] = load_shader(filename, entry_point, fft=fft)
        return self._shaders[(entry_point, key)]

    def _chunk_buffer(self, name: str, frame_bytes: int, chunk_frames: int, n_frames: int) -> wgpu.GPUBuffer:
        """
        the buffer name for the chunks of a read of n_frames frames, frame_bytes per frame: the most bytes of a chunk,
        or fewer bytes for fewer frames, so that the chunks of later reads fit in it too. A new buffer has these bytes
        exactly, since a binding takes all of a buffer.
        """
        nbytes = max(chunk_frames * frame_bytes, min(self._max_chunk_bytes, n_frames * frame_bytes))
        if name not in self._buffers or self._buffers[name].size < nbytes:
            self._buffers[name] = create_empty_buffer(pygfx.renderers.wgpu.get_shared().device, nbytes)
        return self._buffers[name]

    def _get_twiddles(self, length: int) -> wgpu.GPUBuffer:
        """get_twiddles(length) on the GPU"""
        if length not in self._twiddles:
            self._twiddles[length] = create_buffer(pygfx.renderers.wgpu.get_shared().device, get_twiddles(length))
        return self._twiddles[length]

    def _correct_band(
        self, first_row: int, last_row: int, frames: slice, out: wgpu.GPUBuffer | None, encode_output: Callable | None
    ):
        """
        A read of the raw frames of frames for the band first_row:last_row, see _prepare_band: read as
        movie[start:stop, rows, :], uploaded and corrected in chunks, submitted without waiting for the GPU
        """
        (raw_first, raw_last), chunk_frames, correct_chunk = self._prepare_band(
            first_row, last_row, frames, out, encode_output
        )
        # the buffer of the raw frames of _upload
        self._chunk_buffer("raw", 2 * (raw_last - raw_first) * self._shape[2], chunk_frames, frames.stop - frames.start)
        for start in range(frames.start, frames.stop, chunk_frames):
            stop = min(start + chunk_frames, frames.stop)
            correct_chunk(self._upload(self._movie[start:stop, raw_first:raw_last]), 0, start, stop)

    def _prepare_band(
        self, first_row: int, last_row: int, frames: slice, out: wgpu.GPUBuffer | None, encode_output: Callable | None
    ) -> tuple[tuple[int, int], int, Callable]:
        """
        The correction of the band first_row:last_row of the frames of frames in chunks, with at most
        MAX_CORRECTION_BYTES and one binding in each buffer: its shaders and buffers. The corrected rows go into out in
        tiles (see TILE_WIDTH), float32, the frames of frames; or without out into the buffer rows [frames of the chunk,
        rows of the band, ceil(width / 2)] u32, the values rounded to int16 minus offset two per u32 (int16_rows of
        apply_rigid_shifts.wgsl), and encode_output(encoder, rows, start, stop) stores those of the frames start:stop.
        Returns the rows (first, last) of the raw frames that the band reads, the most frames of a chunk, and
        correct_chunk(raw, raw_frame, start, stop), which corrects the frames start:stop, at most the frames of a chunk,
        from the frames raw_frame: of the buffer raw, whose frames hold those rows, and submits the work without waiting
        for the GPU.
        """
        device = pygfx.renderers.wgpu.get_shared().device
        _, height, width = self._shape
        n_rows = last_row - first_row
        n_out = frames.stop - frames.start
        tiled = out is not None
        # the u32 of a row of rows
        words_per_row = (width + 1) // 2
        constants = {
            "height": height,
            "width": width,
            "first_row": first_row,
            "n_rows": n_rows,
            "raw_unsigned": self._unsigned,
            "int16_rows": not tiled,
            "offset": self.offset,
        }
        if self._rigid:
            # masknmf's window of the band (_window_bounds)
            length, column_length = self._get_window_lengths(n_rows)
            window_first_row = first_row - (length - n_rows) // 2
            raw_first, raw_last = max(0, window_first_row), min(height, window_first_row + length)
            col_offset = self._column_window[1]
            lines = get_fitting_constant(
                "apply_rigid_shifts.wgsl",
                {"n_window_rows": length, "n_window_cols": column_length, "wg_size": 256},
                "lines",
                [2, 1],
            )
            # the bytes per frame of the corrected rows, of the spectra with one line and of the ramps
            spectra_bytes = 8 * max(width * length, n_rows * column_length) if lines == 1 else 0
            frame_bytes = max(8 * n_rows * width, spectra_bytes, 8 * (length + column_length))
            constants |= {
                "n_window_rows": length,
                "n_window_cols": column_length,
                "window_first_row": window_first_row,
                "col_offset": col_offset,
                "lines": lines,
            }
        else:
            raw_first, raw_last = max(0, first_row - self._margin), min(height, last_row + self._margin)
            n_patch_rows, n_patch_cols = self._shifts.shape[1:3]
            frame_bytes = 8 * n_patch_rows * n_patch_cols
            constants |= {"n_patch_rows": n_patch_rows, "n_patch_cols": n_patch_cols}
        constants |= {"raw_first_row": raw_first, "raw_rows": raw_last - raw_first}
        frame_bytes = max(frame_bytes, 2 * (raw_last - raw_first) * width, 0 if tiled else 4 * n_rows * words_per_row)
        chunk_frames = max(1, min(n_out, self._max_chunk_bytes // frame_bytes))
        constants["n_out_frames"] = n_out if tiled else chunk_frames
        if not tiled:
            out = self._chunk_buffer("rows", 4 * n_rows * words_per_row, chunk_frames, n_out)
        # the shaders and their workgroups for the n frames of a chunk; the first one reads the raw frames
        if self._rigid:
            ramps = self._buffer("ramps", 8 * chunk_frames * (length + column_length))
            row_twiddles = self._get_twiddles(length)
            column_twiddles = self._get_twiddles(column_length)
            window_rows = self._chunk_buffer("window_rows", 8 * n_rows * width, chunk_frames, n_out)
            # the entry points: invocations, bindings besides raw (0), workgroups per frame; 128 invocations along the
            # columns, the fastest on the Radeon 780M, and the tuned invocations along the rows
            rows_wg_size = get_kernel_config().get_motion_correction_value("shift_rows_workgroup", column_length)
            if lines == 2:
                entries = [
                    ("shift_columns", 128, {1: ramps, 2: row_twiddles, 3: window_rows}, -(-width // 2)),
                    (
                        "shift_rows",
                        rows_wg_size,
                        {1: ramps, 2: column_twiddles, 3: window_rows, 4: out},
                        -(-n_rows // 2),
                    ),
                ]
            else:
                spectra = self._chunk_buffer("spectra", spectra_bytes, chunk_frames, n_out)
                entries = [
                    ("shift_columns_forward", 128, {1: ramps, 2: row_twiddles, 6: spectra}, -(-width // 2)),
                    ("shift_columns_inverse", 128, {2: row_twiddles, 3: window_rows, 6: spectra}, width),
                    ("shift_rows_forward", rows_wg_size, {2: column_twiddles, 3: window_rows, 6: spectra}, n_rows),
                    (
                        "shift_rows_inverse",
                        rows_wg_size,
                        {1: ramps, 2: column_twiddles, 4: out, 6: spectra},
                        -(-n_rows // 2),
                    ),
                ]
            dispatches = []
            for entry_point, wg_size, resources, n_workgroups in entries:
                shader = self._entry("apply_rigid_shifts.wgsl", entry_point, "band", fft=True)
                set_constants_and_resources(shader, constants | {"wg_size": wg_size}, resources)
                dispatches.append((shader, lambda n, n_workgroups=n_workgroups: (n_workgroups, n)))
        else:
            shifts = self._buffer("patch_shifts", 8 * chunk_frames * n_patch_rows * n_patch_cols)
            shader = self._entry("apply_pwrigid_shifts.wgsl", "apply_pwrigid_shifts", "band")
            set_constants_and_resources(shader, constants, {1: shifts, 2: self._grid[0], 3: self._grid[1], 4: out})
            # one invocation per pixel of tiles or per u32 of rows, 64 per workgroup
            row_invocations = width if tiled else words_per_row
            dispatches = [(shader, lambda n: dispatch_grid(-(-n * n_rows * row_invocations // 64)))]

        def correct_chunk(raw: wgpu.GPUBuffer, raw_frame: int, start: int, stop: int):
            n = stop - start
            if self._rigid:
                device.queue.write_buffer(ramps, 0, get_phase_ramps(self._shifts[start:stop], [length, column_length]))
            else:
                device.queue.write_buffer(shifts, 0, self._shifts[start:stop].numpy())
            # frames of the chunk, its first frame in the ramps or shifts, in out and in raw
            chunk = np.array([n, 0, start - frames.start if tiled else 0, raw_frame], dtype=np.uint32)
            encoder = self._new_encoder()
            dispatches[0][0].set_resource(0, raw)
            for shader, get_grid in dispatches:
                shader.set_uniform(5, chunk)
                shader.encode(encoder, *get_grid(n))
            if encode_output is not None:
                encode_output(encoder, out, start, stop)
            self._submit(encoder)

        return (raw_first, raw_last), chunk_frames, correct_chunk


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
    """

    def __init__(
        self, max_shifts: tuple[int, int] = (15, 15), template: np.ndarray | None = None, batch_size: int = 300
    ):
        # the staging memory of the raw frames of one part of a batch at most, as the UploadPool of the browser version
        super().__init__(MAX_PART_BYTES)
        self._max_shifts = (abs(int(max_shifts[0])), abs(int(max_shifts[1])))
        self._template = None if template is None else np.asarray(template, dtype=np.float32)
        self._batch_size = int(batch_size)
        # (height, width, bits, signed) of the movie that the buffers and constants are for, see _set_movie_format
        self._movie_format = None

    @property
    def max_shifts(self) -> tuple[int, int]:
        return self._max_shifts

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

    def motion_correct(self, reference_movie, on_batch: Callable | None = None) -> RigidRegistrationArray:
        """
        masknmf's motion_correct of the raw reference_movie [n_frames, height, width]: the shift of each frame onto the
        template (computed first with compute_template if there is none), in batches of batch_size frames. Returns
        masknmf's RigidRegistrationArray of the movie, with masknmf's RigidMotionCorrector of the template as its
        strategy: its export writes masknmf's HDF5 file of the motion correction. on_batch(raw, start, n, shifts), if
        given, is called for each batch once its GPU work is submitted: raw is the buffer of the raw frames of the batch
        (all rows, see _upload), and shifts the shifts of its frames [n, 2], read back first. The browser version calls
        it once the GPU work of the next batch is submitted. on_batch needs the raw frames of a batch in one part, see
        get_estimation_bytes.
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
        shifts = self._buffer("shifts", 8 * n_frames)
        for start in range(0, n_frames, self._batch_size):

            def read(first: int, last: int, start: int = start) -> np.ndarray:
                return reference_movie[start + first : start + last]

            n = min(self._batch_size, n_frames - start)
            raw = self._estimate_shifts(read, n, shifts, start)
            if on_batch is not None:
                self._call_on_batch(on_batch, raw, start, n, read_buffer(shifts, np.float32, (n, 2), offset=8 * start))
        strategy = rigid_strategy.RigidMotionCorrector(
            max_shifts=self._max_shifts, template=self._template, batch_size=self._batch_size, device="cpu"
        )
        return RigidRegistrationArray(
            input_movie=reference_movie,
            shifts=torch.from_numpy(read_buffer(shifts, np.float32, (n_frames, 2)).copy()),
            strategy=strategy,
        )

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
        return (
            4 * height * width
            + spectrum_bytes
            + 4 * -(-n * height * width // 2)
            + n * spectrum_bytes
            + min(self._peak_frames, n) * spectrum_bytes
            + 16 * n * padded_height
            + 8 * n
            + 8 * N_SUMS * n * padded_width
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
        # the bytes of a buffer of a part: the frames of a batch in parts whose spectra and raw frames fit in it, see
        # _estimate_shifts, and the inverse column FFTs of at most as many frames as fit in it, see _encode_peaks
        binding_bytes = min(device.limits["max-storage-buffer-binding-size"], device.limits["max-buffer-size"])
        self._part_bytes = min(binding_bytes, MAX_PART_BYTES)
        spectrum_frames = self._part_bytes // (8 * padded_height * n_half)
        self._spectrum_frames = max(1, min(spectrum_frames, self._part_bytes // (2 * height * width)))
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

    def _compute_first_template(self, frames, template):
        """
        masknmf's first template, the median of the first TEMPLATE_FRAMES frames, into template: in bands of rows whose
        raw frames fit one binding
        """
        n_frames = min(frames.shape[0], TEMPLATE_FRAMES)
        height, width = self._shape
        row_bytes = 2 * n_frames * width
        band_rows = max(1, min(height, self._part_bytes // row_bytes))
        for first_row in range(0, height, band_rows):
            last_row = min(first_row + band_rows, height)
            raw = self._upload(frames[:n_frames, first_row:last_row])
            encoder = self._new_encoder()
            n_pixels = (last_row - first_row) * width
            self._encode_median(encoder, "first", raw, n_frames, n_pixels, first_row * width, template, False)
            self._submit(encoder)

    def _encode_median(
        self, encoder, key: str, frames, n_frames: int, n_pixels: int, first_pixel: int, out, numpy_median: bool
    ):
        """
        the median of each of n_pixels pixels over n_frames frames into out from first_pixel on: raw frames, or float32
        with numpy_median
        """
        shader = self._shader("pixel_median", key)
        bits, signed = (0, False) if numpy_median else self._movie_format[2:]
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
        """the half spectrum of the padded template, masknmf's fft2 of the template, see real_fft_rows.wgsl"""
        height, width = self._frame_windows.lengths
        spectrum = self._buffer("template_spectrum", 8 * height * (width // 2 + 1))
        self._encode_half_spectra(encoder, "template", self._buffers["template"], 1, 0, spectrum, self._frame_windows)

    def _encode_spectra(self, encoder, raw, n: int, spectrum):
        """
        the half spectra of the n padded raw frames of raw times the conjugate spectrum of the template into spectrum:
        masknmf's fft_l2_objective, see fft_columns.wgsl
        """
        template = self._buffers["template_spectrum"]
        self._encode_half_spectra(encoder, "frames", raw, n, 0, spectrum, self._frame_windows, template)

    def _encode_half_spectra(
        self, encoder, key: str, frames, n: int, first: int, spectrum, windows: FFTWindows, template_spectrum=None
    ):
        """
        the half spectra [n windows.n_windows, height, n_half] of the windows of the frames first:first + n of frames
        into spectrum, see real_fft_rows.wgsl: of raw frames times the conjugate half spectra of the windows of the
        template in template_spectrum, masknmf's fft_l2_objective (see fft_columns.wgsl), or without
        template_spectrum of float32 frames, the template
        """
        height, width = self._shape
        window_height, window_width = windows.lengths
        n_half = window_width // 2 + 1
        bits, signed = (0, False) if template_spectrum is None else self._movie_format[2:]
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
            "wg_size": config.get_motion_correction_value("real_fft_rows_workgroup", window_width),
        }
        set_constants_and_resources(
            rows, constants, {0: frames, 1: windows.twiddles[1], 2: spectrum, 4: windows.origins}
        )
        rows.set_uniform(3, np.array([first, 0, 0, 0], dtype=np.uint32))
        rows.encode(encoder, -(-window_height // 2), n * windows.n_windows)
        columns = self._shader("fft_columns", key, fft=True)
        constants = {
            "height": window_height,
            "n_half": n_half,
            "multiply_template": template_spectrum is not None,
            "n_windows": windows.n_windows,
            "lines": windows.column_lines,
            "wg_size": config.get_motion_correction_value("fft_columns_workgroup", window_height),
        }
        template = self._placeholder if template_spectrum is None else template_spectrum
        set_constants_and_resources(columns, constants, {0: spectrum, 1: windows.twiddles[0], 2: template})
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

    def _estimate_shifts(self, read, n: int, out, first_out: int) -> wgpu.GPUBuffer | None:
        """
        masknmf's estimate_rigid_shifts of n raw frames, one batch, into out[first_out:first_out + n]; read(start,
        stop) gives the raw frames start:stop of the batch. The frames are read and uploaded in parts whose spectra and
        raw frames fit one binding each, and for more than one part read and transformed again for the subpixel rounds,
        after the integer shifts of all frames of the batch. Returns the buffer of the raw frames if one part holds
        them all, else None.
        """
        height, width = self._frame_windows.lengths
        part_frames = min(n, self._spectrum_frames)
        starts = range(0, n, part_frames)
        spectrum = self._buffer("spectrum", 8 * part_frames * height * (width // 2 + 1))
        peaks = self._buffer("peaks", 16 * n * height)
        shifts = self._buffer("batch_shifts", 8 * n)
        raw = None
        for start in starts:
            stop = min(start + part_frames, n)
            raw = self._upload(read(start, stop))
            encoder = self._new_encoder()
            self._encode_spectra(encoder, raw, stop - start, spectrum)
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
                self._encode_spectra(encoder, raw, stop - start, spectrum)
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
        return raw if len(starts) == 1 else None

    def _correct_chunk_mean(self, read, n: int, means, index: int):
        """
        the mean of n raw frames motion corrected with the template, into means[index]; read(start, stop) gives the
        raw frames start:stop of the chunk. masknmf's register_frames_rigid (estimate_rigid_shifts in batches of
        batch_size frames, apply_rigid_shifts of whole frames and interpolate_to_border) and np.mean of the corrected
        frames, in parts of at most PART_FRAMES frames whose buffers fit one binding each. The shifts apply to the
        padded frames, as masknmf applies them to the windows of a RigidRegistrationArray.
        """
        height, width = self._shape
        padded_height, padded_width = self._frame_windows.lengths
        device = pygfx.renderers.wgpu.get_shared().device
        shifts = self._buffer("chunk_shifts", 8 * n)
        raw = None
        for start in range(0, n, self._batch_size):

            def read_batch(first: int, last: int, start: int = start) -> np.ndarray:
                return read(start + first, start + last)

            raw = self._estimate_shifts(read_batch, min(self._batch_size, n - start), shifts, start)
        # the raw frames of the chunk stay in raw if they were one part of one batch
        if n > self._batch_size:
            raw = None
        chunk_shifts = torch.from_numpy(read_buffer(shifts, np.float32, (n, 2)).copy())
        ramps = self._buffer("ramps", 8 * n * (padded_height + padded_width))
        device.queue.write_buffer(ramps, 0, get_phase_ramps(chunk_shifts, [padded_height, padded_width]))
        lines = self._apply_lines
        # the bytes per frame of the motion corrected rows, of the tiles, and with one line of the spectra
        spectra_bytes = 8 * max(width * padded_height, height * padded_width) if lines == 1 else 0
        frame_bytes = max(8 * height * width, 4 * height * get_tiled_width(width), spectra_bytes)
        part_frames = max(1, min(PART_FRAMES, min(self._part_bytes, MAX_CORRECTION_BYTES) // frame_bytes))
        window_rows = self._buffer("window_rows", 8 * part_frames * height * width)
        tiles = self._buffer("tiles", 4 * part_frames * height * get_tiled_width(width))
        spectra = self._buffer("apply_spectra", part_frames * spectra_bytes) if lines == 1 else self._placeholder
        sums = self._buffer("chunk_sums", 4 * self._n_pixels)
        signed = self._movie_format[3]
        constants = {
            "height": height,
            "width": width,
            "raw_unsigned": not signed,
            "n_window_rows": padded_height,
            "n_window_cols": padded_width,
            "window_first_row": 0,
            "col_offset": 0,
            "first_row": 0,
            "n_rows": height,
            "n_out_frames": part_frames,
            "lines": lines,
        }
        rows_twiddles, columns_twiddles = self._frame_windows.twiddles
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
        # per part: its frames, its first frame in the ramps, in the tiles and in raw, whose frames are those of the
        # chunk, or those of the part if raw is None
        parts = np.array([[min(part_frames, n - s), s, 0, 0 if raw is None else s] for s in starts], dtype=np.uint32)
        shaders = []
        for entry_point, wg_size, resources, n_workgroups in entries:
            shader = self._shader("apply_rigid_shifts", entry_point, entry_point=entry_point, fft=True)
            set_constants_and_resources(shader, constants | {"wg_size": wg_size}, resources)
            shader.set_uniform(5, parts)
            shaders.append((shader, n_workgroups))
        # the first entry point reads the raw frames
        reads_raw = shaders[0][0]
        mean = self._shader("chunk_mean")
        set_constants_and_resources(
            mean,
            {"height": height, "width": width, "n_chunk": n, "tile_frames": part_frames, "wg_size": 256},
            {0: tiles, 1: shifts, 2: sums, 3: means},
        )
        mean.set_uniform(
            4,
            np.array(
                [[min(part_frames, n - s), s, s + part_frames >= n, index * self._n_pixels] for s in starts],
                dtype=np.uint32,
            ),
        )

        def encode_part(encoder, i: int, n_part: int):
            for shader, n_workgroups in shaders:
                shader.encode(encoder, n_workgroups, n_part, uniform_entry=i)
            mean.encode(encoder, *dispatch_grid(-(-self._n_pixels // 256)), uniform_entry=i)

        self._submit_chunk_parts(read, n, raw, part_frames, reads_raw, encode_part)

    def _submit_chunk_parts(self, read, n: int, raw, part_frames: int, reads_raw: ComputeShader, encode_part):
        """
        encode_part(encoder, i, n_part) for each part i of part_frames frames of a chunk of n raw frames, whose raw
        frames binding 0 of reads_raw holds: raw, or without raw the frames of the part, read(start, stop). The parts go
        in one submit if they read raw: on NVIDIA, a submit per part makes the next upload of raw frames slower. Else
        each part reads its own raw frames, uploaded after the submit of the parts before it.
        """
        if raw is not None:
            reads_raw.set_resource(0, raw)
        encoder = self._new_encoder()
        for i, start in enumerate(range(0, n, part_frames)):
            n_part = min(part_frames, n - start)
            if raw is None:
                if i > 0:
                    self._submit(encoder)
                    encoder = self._new_encoder()
                reads_raw.set_resource(0, self._upload(read(start, start + n_part)))
            encode_part(encoder, i, n_part)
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
    """

    def __init__(
        self,
        minimum_patch_sizes: tuple[int, int] = (50, 50),
        overlaps: tuple[int, int] = (5, 5),
        max_rigid_shifts: tuple[int, int] = (15, 15),
        max_deviation_rigid: tuple[int, int] = (2, 2),
        template: np.ndarray | None = None,
        batch_size: int = 300,
    ):
        super().__init__(max_shifts=max_rigid_shifts, template=template, batch_size=batch_size)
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

    def motion_correct(self, reference_movie, on_batch: Callable | None = None) -> PiecewiseRigidRegistrationArray:
        """
        masknmf's motion_correct of a PiecewiseRigidMotionCorrector for the raw reference_movie [n_frames, height,
        width]: the shift of each patch of each frame onto the template (computed first with compute_template if there
        is none), in batches of batch_size frames. Returns masknmf's PiecewiseRigidRegistrationArray of the movie, its
        shifts [n_frames, patch rows, patch columns, 2], with masknmf's PiecewiseRigidMotionCorrector of the template as
        its strategy: its export writes masknmf's HDF5 file of the motion correction. on_batch as in
        RigidMotionCorrector, with the shifts of the patches of the frames of each batch.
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
                raw = self._estimate_shifts(read, n, rigid_shifts, 0)
                self._estimate_patch_shifts(read, raw, n, rigid_shifts, out, start - segment)
                if on_batch is not None:
                    offset = 8 * (start - segment) * n_patches
                    batch_shifts = read_buffer(out, np.float32, (n, *self._patch_grid, 2), offset=offset)
                    self._call_on_batch(on_batch, raw, start, n, batch_shifts)
            shape = (segment_stop - segment, *self._patch_grid, 2)
            shifts[segment:segment_stop] = read_buffer(out, np.float32, shape)
        strategy = piecewise_rigid_strategy.PiecewiseRigidMotionCorrector(
            minimum_patch_sizes=self._minimum_patch_sizes,
            overlaps=self._overlaps,
            max_rigid_shifts=self._max_shifts,
            max_deviation_rigid=self._max_deviation_rigid,
            template=self._template,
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

        return (
            batch_bytes
            + 8 * self._batch_size
            + 8 * min(segment_batches * self._batch_size, frames.shape[0]) * n_patches
            + patch_spectra_bytes
            + get_grown_bytes(n * spectrum_bytes, part_frames * patch_spectra_bytes)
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
        self._patch_frames = max(1, min(self._part_bytes // spectrum_bytes, max_workgroups // n_patches))
        self._pixel_centers = [create_buffer(device, get_pixel_centers(n)) for n in (height, width)]

    def _encode_template_spectrum(self, encoder):
        """the half spectra of the padded template and of its patches, masknmf's fft2 of each, see real_fft_rows.wgsl"""
        super()._encode_template_spectrum(encoder)
        windows = self._patch_windows
        patch_height, patch_width = windows.lengths
        n_values = windows.n_windows * patch_height * (patch_width // 2 + 1)
        spectrum = self._buffer("template_patch_spectrum", 8 * n_values)
        self._encode_half_spectra(encoder, "template_patches", self._buffers["template"], 1, 0, spectrum, windows)

    def _estimate_patch_shifts(self, read, raw, n: int, rigid_shifts, out, first_out: int):
        """
        masknmf's _estimate_patchwise_rigid_shifts of n raw frames, one batch, with their rigid shifts in rigid_shifts,
        into the frames first_out:first_out + n of out [frames, patches]: raw holds the raw frames of the batch, or is
        None and read(start, stop) gives the raw frames start:stop of the batch. The patches of parts of the batch
        whose spectra fit one part buffer go to the GPU together, and for more than one part their spectra are
        computed again for the subpixel rounds, after the integer shifts of all patches of the batch.
        """
        windows = self._patch_windows
        patch_height, patch_width = windows.lengths
        n_half = patch_width // 2 + 1
        n_patches = windows.n_windows
        part_frames = min(n, self._patch_frames)
        starts = range(0, n, part_frames)
        # the buffers of the spectra and of the inverse column FFTs of the rigid shifts, which the batch no longer uses
        spectrum = self._buffer("spectrum", 8 * part_frames * n_patches * patch_height * n_half)
        columns = self._buffer("columns", 8 * part_frames * n_patches * patch_height * n_half)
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

        def upload(start: int, stop: int) -> tuple[wgpu.GPUBuffer, int]:
            """the buffer of the raw frames start:stop of the batch, and the first of them in it"""
            return (raw, start) if raw is not None else (self._upload(read(start, stop)), 0)

        for start in starts:
            stop = min(start + part_frames, n)
            frames, first = upload(start, stop)
            n_spectra = (stop - start) * n_patches
            encoder = self._new_encoder()
            self._encode_half_spectra(encoder, "patches", frames, stop - start, first, spectrum, windows, template)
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
                frames, first = upload(start, stop)
                encoder = self._new_encoder()
                self._encode_half_spectra(encoder, "patches", frames, stop - start, first, spectrum, windows, template)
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
        the mean of n raw frames motion corrected with the template, into means[index]; read(start, stop) gives the
        raw frames start:stop of the chunk. masknmf's register_frames_pwrigid (the shifts of the patches in batches of
        batch_size frames, apply_pwrigid_shifts of whole frames) and np.mean of the corrected frames, in parts of at
        most PART_FRAMES frames whose tiles fit one part buffer each, see apply_pwrigid_shifts.wgsl
        """
        height, width = self._shape
        n_patch_rows, n_patch_cols = self._patch_grid
        shifts = self._buffer("chunk_patch_shifts", 8 * n * n_patch_rows * n_patch_cols)
        rigid_shifts = self._buffer("rigid_shifts", 8 * min(n, self._batch_size))
        raw = None
        for start in range(0, n, self._batch_size):

            def read_batch(first: int, last: int, start: int = start) -> np.ndarray:
                return read(start + first, start + last)

            n_batch = min(self._batch_size, n - start)
            raw = self._estimate_shifts(read_batch, n_batch, rigid_shifts, 0)
            self._estimate_patch_shifts(read_batch, raw, n_batch, rigid_shifts, shifts, start)
        # the raw frames of the chunk stay in raw if they were one part of one batch
        if n > self._batch_size:
            raw = None
        tiled_width = get_tiled_width(width)
        frame_bytes = 4 * height * tiled_width
        part_frames = max(1, min(PART_FRAMES, min(self._part_bytes, MAX_CORRECTION_BYTES) // frame_bytes))
        tiles = self._buffer("tiles", 4 * part_frames * height * tiled_width)
        sums = self._buffer("chunk_sums", 4 * self._n_pixels)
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
            "n_out_frames": part_frames,
        }
        set_constants_and_resources(
            apply, constants, {1: shifts, 2: self._pixel_centers[0], 3: self._pixel_centers[1], 4: tiles}
        )
        # per part: its frames, its first frame in the shifts, in the tiles and in raw, whose frames are those of the
        # chunk, or those of the part if raw is None
        apply.set_uniform(
            5, np.array([[min(part_frames, n - s), s, 0, 0 if raw is None else s] for s in starts], dtype=np.uint32)
        )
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
            {0: tiles, 1: self._placeholder, 2: sums, 3: means},
        )
        mean.set_uniform(
            4,
            np.array(
                [[min(part_frames, n - s), s, s + part_frames >= n, index * self._n_pixels] for s in starts],
                dtype=np.uint32,
            ),
        )

        def encode_part(encoder, i: int, n_part: int):
            apply.encode(encoder, *dispatch_grid(-(-n_part * height * width // 64)), uniform_entry=i)
            mean.encode(encoder, *dispatch_grid(-(-self._n_pixels // 256)), uniform_entry=i)

        self._submit_chunk_parts(read, n, raw, part_frames, apply, encode_part)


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
