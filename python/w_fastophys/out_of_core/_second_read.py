"""
The second read of the out-of-core compression of a long movie (docs/out_of_core/out_of_core_svd.pdf): the temporal
components of the blocks for each chunk of frames (SecondRead), and masknmf's roughness sums of these components over
the chunks (TemporalSums)
"""

import numpy as np
import pygfx
import wgpu

from ..core._computation import GPUComputation
from ..core._gpu import create_buffer, create_empty_buffer, read_buffer, set_constants_and_resources
from ._bands import FrameBands
from ._trend import OutOfCoreDetrender

# the pixels of a tile of the rows of block_projection.wgsl
TILE = 64


class SecondRead(GPUComputation):
    """
    The temporal components V_b = E_b Z_b of the blocks for each chunk of frames of a movie (block_projection.wgsl),
    Z_b the frames less offset, mean and trend, divided by noise_std, all [height, width]. projections holds the matrix
    E_b [r_b, p] of each block, in the order of origins, at most 28 rows each. The trend, with a detrender, is that of
    the coefficients [rank of the basis, height * width] of the values less offset, see TrendSums. The frames of a
    chunk are in bands of rows of at most max_band_bytes each (FrameBands), by default the size of a storage binding.
    """

    def __init__(
        self,
        fov_shape: tuple[int, int],
        block_shape: tuple[int, int],
        origins: np.ndarray,
        offset: np.ndarray,
        mean: np.ndarray,
        noise_std: np.ndarray,
        projections: list[np.ndarray],
        detrender: OutOfCoreDetrender | None = None,
        coefficients: np.ndarray | None = None,
        max_band_bytes: int | None = None,
    ):
        super().__init__()
        device = pygfx.renderers.wgpu.get_shared().device
        self._detrender = detrender
        self._coefficients = coefficients
        n_pixels = block_shape[0] * block_shape[1]
        self.n_tiles = -(-n_pixels // TILE)
        if max(len(e) for e in projections) > 28:
            raise ValueError("block_projection.wgsl sums at most 28 rows per block")
        self.row_ptr = np.concatenate([[0], np.cumsum([len(e) for e in projections])]).astype(np.uint32)
        self.n_rows = int(self.row_ptr[-1])
        rows = np.zeros((max(self.n_rows, 1), self.n_tiles * TILE), dtype=np.float32)
        for e, first in zip(projections, self.row_ptr):
            rows[first : first + len(e), :n_pixels] = e
        self._fov_shape = fov_shape
        self._block_shape = block_shape
        self._origins = np.asarray(origins, dtype=np.uint32)
        self._max_band_bytes = max_band_bytes
        # the frames of a chunk (get_chunk_frames)
        self._frames = None
        self._offset = create_buffer(device, np.ascontiguousarray(offset, dtype=np.float32))
        self._buffers_in = {
            2: create_buffer(device, np.ascontiguousarray(mean, dtype=np.float32)),
            3: create_buffer(device, np.ascontiguousarray(1.0 / noise_std, dtype=np.float32)),
            4: create_buffer(device, np.ascontiguousarray(origins, dtype=np.uint32)),
            5: create_buffer(device, self.row_ptr),
            6: create_buffer(device, rows),
        }
        # without a detrender, the bindings of the trend are not read
        self._no_trend = {i: create_empty_buffer(device, 16) for i in (8, 9, 10)}

    def destroy(self):
        """frees all GPU buffers now, instead of when they are collected"""
        super().destroy()
        for buffer in [self._offset, *self._buffers_in.values(), *self._no_trend.values()]:
            buffer.destroy()
        if self._frames is not None:
            self._frames.destroy()

    def project_chunk(self, frames: np.ndarray, first_frame: int = 0) -> np.ndarray:
        """
        the temporal components [n, n_rows] of the frames [n, height, width] of a chunk, float32, first_frame the index
        of its first frame in the movie
        """
        n = frames.shape[0]
        # the frames into the slots 0:n of get_chunk_frames, then the offset subtracted there
        chunk_frames = self.get_chunk_frames(n)
        chunk_frames.write(frames, 0)
        chunk_frames.subtract_offset(self._offset, 0, n)
        return self.project(n, first_frame)

    def get_chunk_frames(self, n_frames: int) -> FrameBands:
        """the frames less offset of a chunk of project in bands, at least n_frames slots"""
        if self._frames is None or self._frames.n_slots < n_frames:
            if self._frames is not None:
                self._frames.destroy()
            self._frames = FrameBands(
                n_frames, self._fov_shape, self._block_shape[0], self._origins, self._max_band_bytes
            )
        return self._frames

    def write_tiles(self, tiles: wgpu.GPUBuffer, slot: int, n: int, chunk_frames: int):
        """
        n frames of a chunk of at most chunk_frames frames, float32 in tiles as MotionCorrection.correct_frames writes
        them, less offset to its frames slot:slot + n, for project
        """
        self.get_chunk_frames(chunk_frames).write_tiles(tiles, self._offset, slot, n)

    def project(self, n: int, first_frame: int) -> np.ndarray:
        """
        the temporal components E_b Z_b [n, n_rows] of the frames in the slots 0:n of get_chunk_frames, float32,
        first_frame the index of its first frame in the movie
        """
        device = pygfx.renderers.wgpu.get_shared().device
        dispatches = self._frames.get_block_dispatches()
        v = self._buffer("v", 4 * n * max(self.n_rows, 1))
        height, width = self._fov_shape
        trend = self._no_trend
        if self._detrender is not None:
            # the basis of the frames, and the coefficients of their functions
            first, values = self._detrender.get_frame_basis(first_frame, first_frame + n)
            functions = slice(int(first[0]), int(first[-1]) + 4)
            trend = {
                8: create_buffer(device, values.astype(np.float32)),
                9: create_buffer(device, (first - functions.start).astype(np.uint32)),
                10: create_buffer(device, np.ascontiguousarray(self._coefficients[functions], dtype=np.float32)),
            }
        shader = self._shader("out_of_core/block_projection")
        set_constants_and_resources(
            shader,
            {
                "height": height,
                "width": width,
                "n_frames": n,
                "n_rows": self.n_rows,
                "block_height": self._block_shape[0],
                "block_width": self._block_shape[1],
                "trend": self._detrender is not None,
            },
            {0: dispatches.buffers_a, 1: dispatches.buffers_b, **self._buffers_in, 7: v, **trend},
        )
        shader.set_uniform(11, dispatches.rows)
        encoder = self._new_encoder()
        for entry, n_blocks in enumerate(dispatches.counts):
            shader.encode(encoder, -(-n // TILE), n_blocks, uniform_entry=entry)
        self._submit(encoder)
        return read_buffer(v, np.float32, (n, self.n_rows))


class TemporalSums:
    """
    masknmf's sums of the temporal components over the chunks of frames, in float64, for n_rows components: the sum of
    |v[t - 1] + v[t + 1] - 2 v[t]|, of |v[t]|, of v[t] and of v[t]^2. add_chunk takes the chunks in order; the last two
    frames of a chunk are kept for the second differences across chunks.
    """

    def __init__(self, n_rows: int):
        self.sums = np.zeros((n_rows, 4))
        self.n_frames = 0
        self._last = np.zeros((0, n_rows))

    def add_chunk(self, v: np.ndarray):
        """adds the temporal components v [n, n_rows] of the next chunk"""
        v = v.astype(np.float64)
        frames = np.concatenate([self._last, v])
        if len(frames) >= 3:
            second = np.abs(frames[:-2] + frames[2:] - 2 * frames[1:-1])
            self.sums[:, 0] += second.sum(axis=0)
        self.sums[:, 1] += np.abs(v).sum(axis=0)
        self.sums[:, 2] += v.sum(axis=0)
        self.sums[:, 3] += (v * v).sum(axis=0)
        self.n_frames += len(v)
        self._last = frames[-2:]

    def get_roughness(self) -> np.ndarray:
        """masknmf's temporal_roughness_statistic of each component"""
        numerator = self.sums[:, 0] / (self.n_frames - 2)
        denominator = self.sums[:, 1] / self.n_frames
        denominator[denominator == 0] = 1.0
        return numerator / denominator

    def get_std(self) -> np.ndarray:
        """the std of each component over the frames, ddof 1"""
        mean = self.sums[:, 2] / self.n_frames
        variance = (self.sums[:, 3] - self.n_frames * mean**2) / (self.n_frames - 1)
        return np.sqrt(np.maximum(variance, 0.0))
