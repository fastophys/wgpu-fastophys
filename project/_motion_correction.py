"""
masknmf's motion correction of a raw movie on the GPU, see MotionCorrection
"""

import numpy as np
import pygfx
import torch
import wgpu
from masknmf.motion_correction.piecewise_rigid_strategy import PiecewiseRigidRegistrationArray
from masknmf.motion_correction.rigid_strategy import RigidRegistrationArray, next_fast_len

from ._spmv import ComputeShader
from ._hals import GPUComputation, create_buffer, dispatch_grid, load_shader, round_up, set_constants_and_resources

# The movie in tiles, as MotionCorrection.correct writes it and the Compressor reads it: the rows of each frame in tiles
# of TILE_WIDTH pixels, the frames of each tile of a row contiguous, pixel (r, c) of frame t at ((r n_tiles + c //
# TILE_WIDTH) n_frames + t) TILE_WIDTH + c % TILE_WIDTH, n_tiles the tiles of a row
TILE_WIDTH = 16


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


def supports_registration(dataset) -> bool:
    """
    whether MotionCorrection applies the shifts of dataset: a masknmf RigidRegistrationArray or
    PiecewiseRigidRegistrationArray of an int16 or uint16 movie of even width
    """
    return (
        isinstance(dataset, (RigidRegistrationArray, PiecewiseRigidRegistrationArray))
        and np.dtype(getattr(dataset.input_movie, "dtype", None)) in (np.dtype(np.int16), np.dtype(np.uint16))
        and dataset.shape[2] % 2 == 0
    )


class MotionCorrection(GPUComputation):
    """
    The shifts of a masknmf RigidRegistrationArray or PiecewiseRigidRegistrationArray applied to its raw movie on the
    GPU, as its __getitem__ applies them to whole frames (apply_rigid_shifts.wgsl, apply_pwrigid_shifts.wgsl). The raw
    movie is int16 or uint16 with an even width. The corrected values are rounded to int16 minus offset (32768 for a
    uint16 movie) and stored two per u32, see correct.

    Parameters
    ----------
    registration: RigidRegistrationArray | PiecewiseRigidRegistrationArray
        the motion corrected movie
    """

    def __init__(self, registration: RigidRegistrationArray | PiecewiseRigidRegistrationArray):
        super().__init__()
        device = pygfx.renderers.wgpu.get_shared().device
        if not supports_registration(registration):
            raise ValueError(
                "MotionCorrection needs a RigidRegistrationArray or PiecewiseRigidRegistrationArray of an int16 or "
                "uint16 movie of even width"
            )
        n_frames, height, width = registration.shape
        self._registration = registration
        self._shape = (n_frames, height, width)
        self._unsigned = np.dtype(registration.input_movie.dtype) == np.dtype(np.uint16)
        self._rigid = isinstance(registration, RigidRegistrationArray)
        shifts = torch.as_tensor(registration.shifts, dtype=torch.float32).cpu().contiguous()
        if self._rigid:
            # masknmf's _window_bounds of whole frames: the length of the window and the first row or column of the
            # frame in it, per axis
            self._windows = []
            for size, guard in zip((height, width), registration.padding):
                length = next_fast_len(size + 2 * guard)
                self._windows.append((length, (length - size) // 2))
            # masknmf's phase ramps (apply_rigid_shifts), over the length of their transforms
            ramps = []
            for axis, (length, _) in enumerate(self._windows):
                frequency = (-1j * 2 * torch.pi * torch.fft.fftfreq(length, d=1))[None, :].to(torch.complex128)
                ramps.append(torch.exp(shifts[:, [axis]].to(torch.complex128) @ frequency) / length)
            ramps = torch.cat(ramps, dim=1).to(torch.complex64).numpy()
            self._ramps = create_buffer(device, ramps.view(np.float32))
            self._twiddles = [create_buffer(device, get_twiddles(length)) for length, _ in self._windows]
        else:
            # masknmf's normalized pixel centers (subsample_shifts)
            self._grid = [
                create_buffer(device, torch.linspace(-1 + 1 / size, 1 - 1 / size, size).numpy())
                for size in (height, width)
            ]
            self._patch_shifts = create_buffer(device, shifts.numpy())

    @property
    def offset(self) -> float:
        """subtracted from the corrected values before they are rounded to int16"""
        return 32768.0 if self._unsigned else 0.0

    def correct(
        self,
        outputs: list[tuple[wgpu.GPUBuffer, int, int]],
        frames: slice | None = None,
        chunk_frames: int = 64,
        float_output: bool = False,
    ):
        """
        The corrected rows first_row:first_row + n_rows of frames (all frames by default) into each output (buffer,
        first_row, n_rows): the values rounded to int16 minus offset two per u32, or with float_output float32, of the
        len(frames) frames in tiles (see TILE_WIDTH), n_rows get_tiled_width(width) len(frames) values. The raw frames
        are read, uploaded and their correction submitted chunk_frames at a time, without waiting for the GPU.
        """
        device = pygfx.renderers.wgpu.get_shared().device
        frames = slice(0, self._shape[0]) if frames is None else frames
        for start in range(frames.start, frames.stop, chunk_frames):
            stop = min(start + chunk_frames, frames.stop)
            raw_frames = np.ascontiguousarray(self._registration.input_movie[start:stop]).reshape(-1).view(np.uint32)
            raw = self._buffer("raw", raw_frames.nbytes)
            device.queue.write_buffer(raw, 0, raw_frames)
            # frames of the chunk, its first frame in the movie and in the outputs
            chunk = np.array([stop - start, start, start - frames.start, 0], dtype=np.uint32)
            encoder = self._new_encoder()
            self._encode_correction(encoder, raw, chunk, outputs, frames.stop - frames.start, float_output)
            self._submit(encoder)

    def _entry(self, filename: str, entry_point: str, key) -> ComputeShader:
        """one shader per entry point and key"""
        if (entry_point, key) not in self._shaders:
            self._shaders[(entry_point, key)] = load_shader(filename, entry_point)
        return self._shaders[(entry_point, key)]

    def _encode_correction(
        self,
        encoder: wgpu.GPUCommandEncoder,
        raw: wgpu.GPUBuffer,
        chunk: np.ndarray,
        outputs: list[tuple[wgpu.GPUBuffer, int, int]],
        n_out_frames: int,
        float_output: bool,
    ):
        _, height, width = self._shape
        n = int(chunk[0])
        constants = {
            "height": height,
            "width": width,
            "raw_unsigned": self._unsigned,
            "offset": self.offset,
            "float_output": float_output,
        }
        if self._rigid:
            (n_window_rows, row_offset), (n_window_cols, col_offset) = self._windows
            constants |= {
                "n_window_rows": n_window_rows,
                "n_window_cols": n_window_cols,
                "row_offset": row_offset,
                "col_offset": col_offset,
            }
            window_rows = self._buffer("window_rows", 8 * n * height * width)
            # 128 invocations per workgroup of shift_columns and 256 of shift_rows: the fastest on the Radeon 780M
            shader = self._entry("apply_rigid_shifts.wgsl", "shift_columns", float_output)
            set_constants_and_resources(
                shader,
                constants | {"first_row": 0, "n_rows": height, "wg_size": 128},
                {0: raw, 1: self._ramps, 2: self._twiddles[0], 3: window_rows},
            )
            shader.set_uniform(5, chunk)
            shader.encode(encoder, -(-width // 2), n)
        for out, first_row, n_rows in outputs:
            key = (first_row, n_rows, float_output)
            if self._rigid:
                shader = self._entry("apply_rigid_shifts.wgsl", "shift_rows", key)
                set_constants_and_resources(
                    shader,
                    constants
                    | {"first_row": first_row, "n_rows": n_rows, "n_out_frames": n_out_frames, "wg_size": 256},
                    {1: self._ramps, 2: self._twiddles[1], 3: window_rows, 4: out},
                )
                shader.set_uniform(5, chunk)
                shader.encode(encoder, -(-n_rows // 2), n)
            else:
                n_patch_rows, n_patch_cols = self._registration.shifts.shape[1:3]
                shader = self._entry("apply_pwrigid_shifts.wgsl", "apply_pwrigid_shifts", key)
                set_constants_and_resources(
                    shader,
                    constants
                    | {
                        "first_row": first_row,
                        "n_rows": n_rows,
                        "n_out_frames": n_out_frames,
                        "n_patch_rows": n_patch_rows,
                        "n_patch_cols": n_patch_cols,
                    },
                    {0: raw, 1: self._patch_shifts, 2: self._grid[0], 3: self._grid[1], 4: out},
                )
                shader.set_uniform(5, chunk)
                shader.encode(encoder, *dispatch_grid(-(-n * n_rows * width // 2 // 64)))
