"""
masknmf's motion correction of a raw movie on the GPU: the shifts applied to the raw movie (MotionCorrection), and the
uploads of the raw frames (RawFrameUploader)
"""

import collections
import math
from collections.abc import Callable

import numpy as np
import pygfx
import torch
import wgpu
from masknmf.motion_correction.piecewise_rigid_strategy import PiecewiseRigidRegistrationArray
from masknmf.motion_correction.rigid_strategy import RigidRegistrationArray, next_fast_len

from ..core._shader import ComputeShader
from ..core._kernel_config import get_kernel_config
from ..core._computation import GPUComputation
from ..core._gpu import (
    create_buffer,
    create_empty_buffer,
    dispatch_grid,
    get_fitting_constant,
    load_shader,
    set_constants_and_resources,
)

# (bits, signed) of the values of the raw movies on the GPU, per dtype of the movie: 8-bit values are uploaded as int16
# (see get_raw_bytes)
RAW_FORMATS = {
    np.dtype(np.uint8): (16, True),
    np.dtype(np.int8): (16, True),
    np.dtype(np.uint16): (16, False),
    np.dtype(np.int16): (16, True),
}
# the most bytes of each buffer of a chunk of MotionCorrection or of a part of a chunk of the template (see
# RigidMotionCorrector): the buffers of the template exist together with the buffers of the shifts of the batches
MAX_CORRECTION_BYTES = 2**27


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
