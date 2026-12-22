"""
The frames of the out-of-core compression on the GPU in bands of rows (FrameBands), so that the frames of the ring
buffer of the first read and of a chunk of the second read can need more than a storage binding: only the GPU memory
limits them
"""

from dataclasses import dataclass

import numpy as np
import pygfx
import wgpu

from ..core._computation import GPUComputation
from ..core._gpu import create_empty_buffer, dispatch_grid, read_buffer, set_constants_and_resources


@dataclass
class BlockDispatches:
    """
    the dispatches of a kernel per block for some consecutive blocks, one per band of their first rows: the uniform
    row of each (the band rows of FrameBands.block_bands, and the first of its blocks in them), the buffers of its two
    bands, and its number of blocks
    """

    rows: np.ndarray
    buffers_a: list[wgpu.GPUBuffer]
    buffers_b: list[wgpu.GPUBuffer]
    counts: list[int]


class FrameBands(GPUComputation):
    """
    n_slots float32 frames [height, width] in bands of rows, each band in a storage buffer of its own: band k holds
    the rows rows[k]:rows[k + 1] of all slots, [n_slots, rows[k + 1] - rows[k], width]. A band has as many rows as fit
    in max_band_bytes, by default the size of a storage binding, and all bands but the last have at least
    block_height rows: a block of block_height rows then lies in at most 2 bands, the band of its first row and the
    next one. Frame t of a movie goes to slot t % n_slots: write from the host, write_tiles from the tiles of the
    motion correction, then subtract_offset.

    The kernels per pixel (subtract_offset.wgsl, untile_frames.wgsl, noise_frames.wgsl, pixel_sums.wgsl and
    trend_products.wgsl) run a dispatch per band, with the buffer of the band and its row of pixel_bands. The kernels
    per block (block_gram.wgsl, block_sketch.wgsl and block_projection.wgsl) run a dispatch per band for the blocks
    whose first rows are in it, with the buffers of the band and of the next band (get_block_dispatches).

    origins [n_blocks, 2] holds the first row and column of each block, the first rows in ascending order, so that the
    blocks of a band are consecutive.
    """

    def __init__(
        self,
        n_slots: int,
        fov_shape: tuple[int, int],
        block_height: int,
        origins: np.ndarray,
        max_band_bytes: int | None = None,
    ):
        super().__init__()
        device = pygfx.renderers.wgpu.get_shared().device
        height, width = fov_shape
        binding_bytes = min(device.limits["max-storage-buffer-binding-size"], device.limits["max-buffer-size"])
        max_band_bytes = binding_bytes if max_band_bytes is None else min(max_band_bytes, binding_bytes)
        row_bytes = 4 * n_slots * width
        max_rows = max_band_bytes // row_bytes
        if max_rows >= height:
            band_rows = height
        elif max_rows < block_height:
            raise ValueError(
                f"a band of {block_height} rows of {n_slots} frames of width {width} needs {block_height * row_bytes} "
                f"bytes, more than a storage buffer of {max_band_bytes} bytes"
            )
        else:
            # bands of about equal rows, at least block_height
            n_bands = -(-height // max_rows)
            band_rows = max(-(-height // n_bands), block_height)
        self.rows = [*range(0, height, band_rows), height]
        self.n_slots = n_slots
        self._fov_shape = fov_shape
        self.buffers = [create_empty_buffer(device, row_bytes * (r1 - r0)) for r0, r1 in self.band_ranges]
        # the first block of each band and the end of the blocks, by the first rows of the blocks
        first_rows = np.asarray(origins, dtype=np.int64).reshape(-1, 2)[:, 0]
        if np.any(np.diff(first_rows) < 0):
            raise ValueError("the blocks must be in the order of their first rows")
        self.block_starts = np.searchsorted(first_rows, self.rows[:-1], side="left").tolist() + [len(first_rows)]

    @property
    def n_bands(self) -> int:
        return len(self.buffers)

    @property
    def band_ranges(self) -> list[tuple[int, int]]:
        """the first and the end row of each band"""
        return list(zip(self.rows[:-1], self.rows[1:]))

    @property
    def pixel_bands(self) -> np.ndarray:
        """
        [n_bands, 4] uint32, the uniform rows of the kernels per pixel: the first and the end row of each band, then
        the end row again and 0, as in block_bands
        """
        return np.array([[r0, r1, r1, 0] for r0, r1 in self.band_ranges], dtype=np.uint32)

    def get_band_pixels(self, band: int) -> int:
        """the pixels of a frame in band"""
        r0, r1 = self.band_ranges[band]
        return (r1 - r0) * self._fov_shape[1]

    def get_block_dispatches(self, first: int = 0, n_blocks: int | None = None) -> BlockDispatches:
        """
        the dispatches of a kernel per block for the blocks first:first + n_blocks, by default all blocks: for each band
        with some of these blocks, the uniform row [first row of the band, end row of the band, end row of the next
        band, first of its blocks counted from first], the buffers of the band and of the next band (of the band again
        for the last band), and its number of blocks
        """
        end = self.block_starts[-1] if n_blocks is None else first + n_blocks
        rows, buffers_a, buffers_b, counts = [], [], [], []
        for band, (r0, r1) in enumerate(self.band_ranges):
            lo = max(first, self.block_starts[band])
            hi = min(end, self.block_starts[band + 1])
            if lo >= hi:
                continue
            following = min(band + 1, self.n_bands - 1)
            rows.append([r0, r1, self.rows[following + 1] if following != band else r1, lo - first])
            buffers_a.append(self.buffers[band])
            buffers_b.append(self.buffers[following])
            counts.append(hi - lo)
        return BlockDispatches(np.array(rows, dtype=np.uint32).reshape(-1, 4), buffers_a, buffers_b, counts)

    def write(self, frames: np.ndarray, slot: int):
        """
        writes the float32 frames [n, height, width] to the slots slot:slot + n, the rows of a band of each frame with
        a write of their own: a copy of the rows of a band of all frames took longer
        """
        device = pygfx.renderers.wgpu.get_shared().device
        frames = np.ascontiguousarray(frames, dtype=np.float32)
        for band, (r0, r1) in enumerate(self.band_ranges):
            band_bytes = 4 * self.get_band_pixels(band)
            for i, frame in enumerate(frames):
                device.queue.write_buffer(self.buffers[band], (slot + i) * band_bytes, frame[r0:r1])

    def write_tiles(self, tiles: wgpu.GPUBuffer, offset: wgpu.GPUBuffer, first: int, n: int):
        """
        writes n frames in tiles as MotionCorrection.correct_frames writes them, less offset [height, width], as the
        frames first:first + n of a movie (untile_frames.wgsl)
        """
        shader = self._shader("out_of_core/untile_frames")
        set_constants_and_resources(
            shader,
            {"width": self._fov_shape[1], "ring_frames": self.n_slots},
            {0: tiles, 6: offset, 1: self.buffers},
        )
        shader.set_uniform(2, np.array([first, n, 0, 0], dtype=np.uint32))
        shader.set_uniform(3, self.pixel_bands)
        encoder = self._new_encoder()
        for band in range(self.n_bands):
            shader.encode(encoder, *dispatch_grid(-(-n * self.get_band_pixels(band) // 256)), uniform_entry=band)
        self._submit(encoder)

    def subtract_offset(self, offset: wgpu.GPUBuffer, first: int, n: int):
        """subtracts offset [height, width] in place from the frames first:first + n of a movie (subtract_offset.wgsl)"""
        shader = self._shader("out_of_core/subtract_offset")
        set_constants_and_resources(
            shader,
            {"width": self._fov_shape[1], "ring_frames": self.n_slots},
            {0: self.buffers, 1: offset},
        )
        shader.set_uniform(2, np.array([first, n, 0, 0], dtype=np.uint32))
        shader.set_uniform(3, self.pixel_bands)
        encoder = self._new_encoder()
        for band in range(self.n_bands):
            shader.encode(encoder, *dispatch_grid(-(-self.get_band_pixels(band) // 256)), uniform_entry=band)
        self._submit(encoder)

    def read_frame(self, slot: int) -> np.ndarray:
        """the frame in slot, float32 [height, width]"""
        width = self._fov_shape[1]
        parts = []
        for band, (r0, r1) in enumerate(self.band_ranges):
            offset = 4 * slot * self.get_band_pixels(band)
            parts.append(read_buffer(self.buffers[band], np.float32, (r1 - r0, width), offset=offset))
        return np.concatenate(parts)

    def destroy(self):
        """frees the buffers now, instead of when they are collected"""
        super().destroy()
        for buffer in self.buffers:
            buffer.destroy()
