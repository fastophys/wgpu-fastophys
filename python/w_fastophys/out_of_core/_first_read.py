"""
The sums of the first read of the out-of-core compression of a long movie (docs/out_of_core/out_of_core_svd.pdf), see
FirstRead
"""

from collections.abc import Iterator
from dataclasses import dataclass

import numpy as np
import pygfx
import wgpu

from ..compress._compressor import get_block_starts
from ..core._computation import GPUComputation
from ..core._gpu import (
    create_buffer,
    create_empty_buffer,
    dispatch_grid,
    read_buffer,
    round_up,
    set_constants_and_resources,
)
from ..core._shader import ComputeShader
from ._bands import FrameBands
from ._trend import OutOfCoreDetrender, TrendSums

# the pixels of a tile of the Gram matrices of block_gram.wgsl and of the sketches of block_sketch.wgsl
TILE = 64
# the most bytes of the products of the pieces of trend_products.wgsl at once
MAX_PRODUCT_BYTES = 1 << 26
# the most floating-point operations of block_gram.wgsl in one submission: a submission that runs for seconds makes the
# driver reset the GPU (the Radeon 780M after 10 s), see MAX_SUBMISSION_WORK in core/_detrend.py
MAX_SUBMISSION_FLOP = 1 << 39
# the most bytes of the buffer of a part of the Gram matrices, below the binding size of the GPUs (2 GiB)
MAX_PART_BYTES = 1 << 30
# the bytes of the one buffer through which the parts of the Gram matrices go in turn, chunk by chunk, when they do not
# all fit in the GPU memory beside a chunk (see OutOfCoreCompressor.get_streaming_layout)
CYCLED_GRAM_BYTES = 1 << 28
# the additions of block_gram.wgsl to the Gram matrices on the GPU between their additions to the float64 sums on the
# host: the rounding stays at that of Kahan's compensation on 10^6 frames of the 2p test crop, 2.1e-7 against 2.0e-7
# of the largest entry, where float32 sums of all frames give 1.8e-6
FLUSH_ADDITIONS = 16


@dataclass
class GramPart:
    """
    the Gram matrices of the blocks first:first + n_blocks in one buffer, the buffer of all parts when they go through
    it in turn, and the origins of these blocks
    """

    first: int
    n_blocks: int
    origins: wgpu.GPUBuffer
    gram: wgpu.GPUBuffer


class FirstRead(GPUComputation):
    """
    The sums of the first read of the out-of-core compression of a movie [n_frames, height, width], chunk by chunk in
    the order of the frames (add_chunk, add_tiles for the frames of the motion correction, or add_ring_frames for
    frames less offset that a kernel wrote into the ring buffer), of the frames less offset:

    - the Gram matrix of each block (block_gram.wgsl), in parts of consecutive blocks of at most MAX_PART_BYTES each
      (gram_parts). The GPU sums them in float32, and after every FLUSH_ADDITIONS additions they are added to float64
      sums on the host and cleared. With gram_buffer_bytes, the parts have at most gram_buffer_bytes each and go
      through one buffer in turn: for each chunk, each part gets the products of the chunk, and is then added to the
      float64 sums;
    - the start sketch of the randomized SVD of each block, with the random matrix of the compressor in VRAM of
      omega_seed, and the sums of its random values (block_omega.wgsl, block_sketch.wgsl), with Kahan's compensation;
    - the sum of each pixel, of its squares and of the squares of its differences from the frame before
      (pixel_sums.wgsl), with Kahan's compensation.

    With a detrender, the sums of masknmf's trend by function of its basis (TrendSums, trend_products.wgsl and
    omega_basis.wgsl), in pieces of frames once the frames of their envelope are added. The Gram matrices are then
    those of the detrended values, see TrendSums. The frames less offset are in a ring buffer of ring_frames slots,
    frame t in slot t % ring_frames: a chunk, and with a detrender also the frames before and after it that the pieces
    need. Its slots are in bands of rows (FrameBands), so that only the GPU memory limits it. After the last frame, the
    ring buffer is freed.

    The blocks are those of masknmf by default: block_shape, starting at get_block_starts, overlapping by half, in rows.

    Parameters
    ----------
    n_frames: int
        frames of the movie

    fov_shape: (int, int)
        height and width of the frames

    block_shape: (int, int)
        height and width of the blocks, the width a multiple of 4

    offset: np.ndarray
        [height, width], subtracted from the frames as they enter the ring buffer, the template of the motion correction

    omega_seed: int
        the seed of the random matrices of the start sketches, that of the compressor in VRAM: get_seeds(seed)[0] for
        the blocks of a movie, get_seeds(seed)[1] for its simulated noise

    chunk_frames: int
        the most frames of a chunk

    detrender: OutOfCoreDetrender, optional
        masknmf's detrender of the movie

    n_columns: int
        columns of the start sketches, at most 28: 28 for the 25 columns of masknmf's 20 components, the columns of
        the compressor in VRAM

    origins: np.ndarray, optional
        [n_blocks, 2], the first row and column of each block, instead of masknmf's blocks

    gram_buffer_bytes: int, optional
        the bytes of the one buffer through which the parts of the Gram matrices go in turn, CYCLED_GRAM_BYTES when
        they do not all fit in the GPU memory beside a chunk; by default all parts stay in the GPU memory

    max_band_bytes: int, optional
        the most bytes of a band of the ring buffer (FrameBands), by default the size of a storage binding
    """

    def __init__(
        self,
        n_frames: int,
        fov_shape: tuple[int, int],
        block_shape: tuple[int, int],
        offset: np.ndarray,
        omega_seed: int,
        chunk_frames: int,
        detrender: OutOfCoreDetrender | None = None,
        n_columns: int = 28,
        origins: np.ndarray | None = None,
        gram_buffer_bytes: int | None = None,
        max_band_bytes: int | None = None,
    ):
        super().__init__()
        device = pygfx.renderers.wgpu.get_shared().device
        height, width = fov_shape
        block_height, block_width = block_shape
        if block_width % 4 != 0:
            raise ValueError(f"block_gram.wgsl reads 4 pixels of a row at once, the block width is {block_width}")
        if n_columns > 28:
            raise ValueError(f"block_sketch.wgsl sums at most 28 columns, not {n_columns}")
        if detrender is not None and detrender.n_frames != n_frames:
            raise ValueError(f"the detrender is for {detrender.n_frames} frames, not {n_frames}")
        self._n_frames = n_frames
        self._fov_shape = fov_shape
        self._block_shape = block_shape
        self._seed = omega_seed
        self.n_columns = n_columns
        if origins is None:
            origins = [
                (row, column)
                for row in get_block_starts(height, block_height)
                for column in get_block_starts(width, block_width)
            ]
        self.origins = np.array(origins, dtype=np.uint32)
        self.n_pixels = block_height * block_width
        self.n_tiles = -(-self.n_pixels // TILE)
        self.n_pairs = self.n_tiles * (self.n_tiles + 1) // 2
        n_blocks = len(self.origins)
        # the ring buffer of the frames, the largest buffers, first: a chunk, and with a detrender the frames of the
        # pieces whose envelope is not summed yet and their halo before them, at most all frames of the movie; slot
        # t % ring_frames for frame t, in bands of rows
        self.ring_frames = chunk_frames
        if detrender is not None:
            self.ring_frames += 2 * detrender.reach + detrender.longest_piece
        self.ring_frames = min(self.ring_frames, n_frames)
        self.ring = FrameBands(self.ring_frames, fov_shape, block_height, self.origins, max_band_bytes)
        self._max_band_bytes = max_band_bytes
        # the virtual frames of the trend (_write_trend_frames), in bands as the ring buffer
        self._trend_frames = None
        binding_bytes = min(device.limits["max-storage-buffer-binding-size"], device.limits["max-buffer-size"])
        # the Gram matrices in parts, each in a buffer of its own or all in one buffer in turn, and their float64 sums
        # on the host
        block_bytes = 4 * self.n_pairs * TILE * TILE
        self._block_bytes = block_bytes
        self.cycles_grams = gram_buffer_bytes is not None
        part_bytes = gram_buffer_bytes if self.cycles_grams else min(MAX_PART_BYTES, binding_bytes)
        blocks_per_part = max(1, min(part_bytes, binding_bytes) // block_bytes)
        cycled_gram = None
        if self.cycles_grams:
            cycled_gram = create_empty_buffer(device, min(blocks_per_part, n_blocks) * block_bytes)
        # two buffers in host memory of at most CYCLED_GRAM_BYTES, into which the GPU copies the Gram matrices in pieces
        # in turn, so that the host adds one piece to the float64 sums while the GPU copies or computes the next one
        self._staging_blocks = max(1, min(CYCLED_GRAM_BYTES // block_bytes, blocks_per_part, n_blocks))
        usage = wgpu.BufferUsage.MAP_READ | wgpu.BufferUsage.COPY_DST
        self._gram_staging = [
            device.create_buffer(size=self._staging_blocks * block_bytes, usage=usage) for _ in range(2)
        ]
        self._n_staged = 0
        self.gram_parts = []
        for first in range(0, n_blocks, blocks_per_part):
            n = min(blocks_per_part, n_blocks - first)
            gram = cycled_gram if self.cycles_grams else create_empty_buffer(device, n * block_bytes)
            self.gram_parts.append(GramPart(first, n, create_buffer(device, self.origins[first : first + n]), gram))
        self._gram_sums = np.zeros((n_blocks, self.n_pairs, TILE, TILE))
        self._n_additions = 0
        # with the parts in turn, the rows u and m of the virtual frames of the trend (_add_trend_grams) that the next
        # turn of the parts adds
        self._trend_rows = []
        sketch_bytes = 4 * n_blocks * self.n_tiles * TILE * n_columns
        self._sketch = create_empty_buffer(device, sketch_bytes)
        self._sketch_compensation = create_empty_buffer(device, sketch_bytes)
        self._omega_sums = create_empty_buffer(device, 8 * n_blocks * n_columns)
        self._pixel_sums = create_empty_buffer(device, 24 * height * width)
        self._previous = create_empty_buffer(device, 4 * height * width)
        self._origins = create_buffer(device, self.origins)
        self._offset = create_buffer(device, np.ascontiguousarray(offset, dtype=np.float32))
        self._chunk_frames = chunk_frames
        # the first and the last frame of the movie less the offset, float64, once they are added
        self.first_frame = None
        self.last_frame = None
        self._detrender = detrender
        self.trend_sums = None
        if detrender is not None:
            block_pixels = np.array(
                [
                    ((row + np.arange(block_height))[:, None] * width + column + np.arange(block_width)).ravel()
                    for row, column in self.origins.tolist()
                ]
            )
            self.trend_sums = TrendSums(detrender, height * width, block_pixels, n_columns)
            self._weights = create_buffer(device, detrender.weights)
            self._anchor = create_buffer(device, detrender.anchor)
            # the next piece whose sums are not added yet
            self._next_piece = 0
        # the frames added so far, and the frames of add_tiles in the ring buffer after them whose sums wait
        self.n_added = 0
        self._waiting_frames = 0

    @property
    def n_blocks(self) -> int:
        return len(self.origins)

    def destroy(self):
        """frees all GPU buffers now, instead of when they are collected; the sums of the trend stay"""
        super().destroy()
        buffers = [
            self._sketch,
            self._sketch_compensation,
            self._omega_sums,
            self._pixel_sums,
            self._previous,
            self._origins,
            self._offset,
        ]
        self.ring.destroy()
        if self._trend_frames is not None:
            self._trend_frames.destroy()
        for part in self.gram_parts:
            buffers.append(part.origins)
        # the buffers of the Gram matrices, one for all parts in turn, and its buffers in host memory
        buffers += list({id(part.gram): part.gram for part in self.gram_parts}.values()) + self._gram_staging
        if self._detrender is not None:
            buffers += [self._weights, self._anchor]
        for buffer in buffers:
            buffer.destroy()

    @staticmethod
    def get_gram_bytes(block_shape: tuple[int, int], n_blocks: int) -> int:
        """the bytes of the Gram matrices of n_blocks blocks on the GPU, their pairs of tiles in float32"""
        n_tiles = -(-block_shape[0] * block_shape[1] // TILE)
        return 4 * n_blocks * (n_tiles * (n_tiles + 1) // 2) * TILE * TILE

    @staticmethod
    def get_buffer_bytes(fov_shape: tuple[int, int], block_shape: tuple[int, int], n_blocks: int, n_columns: int = 28):
        """
        the bytes of the GPU buffers of a FirstRead besides its ring buffer and its Gram matrices (get_gram_bytes): the
        sketches and their compensation, the random values of the frames of a submission, the sums of the pixels, and
        the products of the pieces of the trend
        """
        n_tiles = -(-block_shape[0] * block_shape[1] // TILE)
        n_pairs = n_tiles * (n_tiles + 1) // 2
        n_pixels = fov_shape[0] * fov_shape[1]
        return (
            8 * n_blocks * n_tiles * TILE * n_columns
            + 4 * n_columns * max(16 * n_blocks, MAX_SUBMISSION_FLOP // (n_pairs * TILE * TILE * 2))
            + 8 * n_blocks * n_columns
            + 28 * n_pixels
            + max(MAX_PRODUCT_BYTES, 64 * n_pixels)
        )

    def add_chunk(self, frames: np.ndarray):
        """adds the next chunk of frames [n, height, width] of the movie, n at most chunk_frames"""
        frames = np.ascontiguousarray(frames, dtype=np.float32)
        n = frames.shape[0]
        self._check_chunk(n)
        # the frames into the ring buffer, in runs of consecutive slots, then the offset subtracted there
        written = 0
        while written < n:
            slot = (self.n_added + written) % self.ring_frames
            count = min(n - written, self.ring_frames - slot)
            self.ring.write(frames[written : written + count], slot)
            written += count
        self.ring.subtract_offset(self._offset, self.n_added, n)
        self.add_ring_frames(n)

    def add_tiles(self, tiles: wgpu.GPUBuffer, n: int):
        """
        adds the next n frames of the movie, float32 in tiles as MotionCorrection.correct_frames writes them, n at most
        chunk_frames, into the ring buffer less offset. Their sums run for a chunk at once (add_ring_frames): for the
        frames that wait before frames that would make more than chunk_frames frames wait, and after the last frame of
        the movie.
        """
        if self._waiting_frames + n > self._chunk_frames:
            self._add_waiting_frames()
        self._check_chunk(self._waiting_frames + n)
        self.ring.write_tiles(tiles, self._offset, self.n_added + self._waiting_frames, n)
        self._waiting_frames += n
        if self.n_added + self._waiting_frames == self._n_frames:
            self._add_waiting_frames()

    def _add_waiting_frames(self):
        """the sums of the frames of add_tiles that wait in the ring buffer"""
        n, self._waiting_frames = self._waiting_frames, 0
        self.add_ring_frames(n)

    def _check_chunk(self, n: int):
        if n > self._chunk_frames:
            raise ValueError(f"a chunk has at most {self._chunk_frames} frames, got {n}")
        if self.n_added + n > self._n_frames:
            raise ValueError(f"{self.n_added + n} frames added to a movie of {self._n_frames}")

    def add_ring_frames(self, n: int):
        """
        adds the next n frames of the movie less offset, n at most chunk_frames, which the ring buffer holds: frame t of
        the movie in slot t % ring_frames of its bands. The sums go in submissions of at most MAX_SUBMISSION_FLOP of
        block_gram.wgsl. With the parts of the Gram matrices in turn, their products follow the other sums
        (_cycle_grams).
        """
        self._check_chunk(n)
        if self.n_added == 0:
            self.first_frame = self._read_frame(0)
        frames_per_submission = max(16, MAX_SUBMISSION_FLOP // (self.n_blocks * self.n_pairs * TILE * TILE * 2))
        for first in range(0, n, frames_per_submission):
            self._encode_sums(self.n_added + first, min(frames_per_submission, n - first))
            if not self.cycles_grams:
                self._count_additions(1)
        if self.cycles_grams:
            self._cycle_grams(self.n_added, n)
        self.n_added += n
        if self.n_added == self._n_frames:
            self.last_frame = self._read_frame(self._n_frames - 1)
        if self._detrender is not None:
            self._add_trend_pieces()
        if self.n_added == self._n_frames:
            if self.cycles_grams:
                # the virtual frames of the trend of the last pieces
                self._cycle_grams(self.n_added, 0)
            else:
                self._flush_grams()
            # the frames and the buffers of the pieces and of the virtual frames of the trend are no longer needed
            self.ring.destroy()
            if self._trend_frames is not None:
                self._trend_frames.destroy()
            GPUComputation.destroy(self)

    def _count_additions(self, n: int):
        """
        counts n additions to the Gram matrices on the GPU, and adds them to the float64 sums after FLUSH_ADDITIONS
        """
        self._n_additions += n
        if self._n_additions >= FLUSH_ADDITIONS:
            self._flush_grams()

    def _flush_grams(self):
        """
        adds the Gram matrices on the GPU to their float64 sums on the host, in pieces through the buffers in host
        memory (_stage_grams), then clears them
        """
        staged = None
        for part in self.gram_parts:
            for offset in range(0, part.n_blocks, self._staging_blocks):
                n = min(self._staging_blocks, part.n_blocks - offset)
                staged = self._stage_grams(self._new_encoder(), part, offset, n, staged)
        self._add_staged_sums(*staged)
        encoder = self._new_encoder()
        for part in self.gram_parts:
            encoder.clear_buffer(part.gram)
        self._submit(encoder)
        self._n_additions = 0

    def _stage_grams(self, encoder: wgpu.GPUCommandEncoder, part: GramPart, offset: int, n: int, staged: tuple | None):
        """
        Submits encoder with a copy of the Gram matrices of the n blocks of part from its block offset on into the next
        buffer in host memory, and requests its map; then adds staged, the copy before, to the float64 sums
        (_add_staged_sums). The host adds a copy while the GPU works on the next one: a map is requested before the
        next submission, since wgpu-py's poll thread waits for the last submission at the time of a request. Returns
        this copy: the first block of the movie, n, the buffer and its map.
        """
        staging = self._gram_staging[self._n_staged % 2]
        self._n_staged += 1
        nbytes = n * self._block_bytes
        encoder.copy_buffer_to_buffer(part.gram, offset * self._block_bytes, staging, 0, nbytes)
        self._submit(encoder)
        copy = (part.first + offset, n, staging, staging.map_async(wgpu.MapMode.READ, 0, nbytes))
        if staged is not None:
            self._add_staged_sums(*staged)
        return copy

    def _cycle_grams(self, first: int, n: int):
        """
        With the parts of the Gram matrices in turn: for each part, its buffer cleared, then the products of the n
        frames of the movie from frame first on, in the ring buffer, and of the virtual frames of the trend that wait
        (_add_trend_grams), then the part added to the float64 sums through the buffers in host memory (_stage_grams),
        while the GPU computes the next part. The products of a part go in submissions of at most MAX_SUBMISSION_FLOP.
        """
        trend_rows, self._trend_rows = self._trend_rows, []
        if n == 0 and not trend_rows:
            return
        gram = self._shader("out_of_core/block_gram", "cycled")
        set_constants_and_resources(gram, {**self._get_gram_sizes(), "ring_frames": self.ring_frames}, {})
        trend = None
        if trend_rows:
            u = np.concatenate([rows[0] for rows in trend_rows])
            m = np.concatenate([rows[1] for rows in trend_rows])
            trend_frames, n_slots = self._write_trend_frames(u, m)
            trend = self._shader("out_of_core/block_gram", "cycled trend")
            set_constants_and_resources(trend, {**self._get_gram_sizes(), "ring_frames": 2 * n_slots}, {})
        # the copy into host memory that is submitted and not yet added (_stage_grams)
        staged = None
        for part in self.gram_parts:
            frames_per_submission = max(16, MAX_SUBMISSION_FLOP // (part.n_blocks * self.n_pairs * TILE * TILE * 2))
            dispatches = self.ring.get_block_dispatches(part.first, part.n_blocks)
            set_constants_and_resources(
                gram, {}, {0: dispatches.buffers_a, 6: dispatches.buffers_b, 2: part.origins, 3: part.gram}
            )
            gram.set_uniform(7, dispatches.rows)
            encoder = self._new_encoder()
            encoder.clear_buffer(part.gram)
            for start in range(first, first + n, frames_per_submission):
                count = min(frames_per_submission, first + n - start)
                gram.set_uniform(5, np.array([start, count, 0, 0], dtype=np.uint32))
                for entry, n_blocks in enumerate(dispatches.counts):
                    gram.encode(encoder, self.n_pairs, n_blocks, uniform_entry=entry)
                self._submit(encoder)
                encoder = self._new_encoder()
            if trend is not None:
                self._encode_trend_grams(encoder, trend, trend_frames, n_slots, len(u), part)
            staged = self._stage_grams(encoder, part, 0, part.n_blocks, staged)
        self._add_staged_sums(*staged)

    def _get_gram_sizes(self) -> dict[str, int]:
        """the constants of the sizes of block_gram.wgsl"""
        block_height, block_width = self._block_shape
        return {"width": self._fov_shape[1], "block_height": block_height, "block_width": block_width}

    def _encode_trend_grams(
        self,
        encoder: wgpu.GPUCommandEncoder,
        gram: ComputeShader,
        frames: FrameBands,
        n_slots: int,
        n: int,
        part: GramPart,
    ):
        """
        encodes the products of the virtual frames of the trend (_write_trend_frames) with block_gram.wgsl for the
        blocks of part: u u^T added for the n frames u in the slots 0:n, then m m^T subtracted for the n frames m in
        the slots n_slots:n_slots + n, block by block in this order
        """
        dispatches = frames.get_block_dispatches(part.first, part.n_blocks)
        n_dispatches = len(dispatches.counts)
        set_constants_and_resources(
            gram,
            {},
            {0: 2 * dispatches.buffers_a, 6: 2 * dispatches.buffers_b, 2: part.origins, 3: part.gram},
        )
        chunks = [[0, n, 0, 0]] * n_dispatches + [[n_slots, n, 1, 0]] * n_dispatches
        gram.set_uniform(5, np.array(chunks, dtype=np.uint32))
        gram.set_uniform(7, np.concatenate([dispatches.rows, dispatches.rows]))
        for entry, n_blocks in enumerate(2 * dispatches.counts):
            gram.encode(encoder, self.n_pairs, n_blocks, uniform_entry=entry)

    def _add_staged_sums(self, first: int, n: int, staging: wgpu.GPUBuffer, map_request: wgpu.GPUPromise):
        """
        adds the Gram matrices of the n blocks of the movie from block first on, copied into staging in host memory, to
        their float64 sums once map_request resolves, then unmaps staging
        """
        map_request.sync_wait()
        nbytes = n * self._block_bytes
        values = np.frombuffer(staging.read_mapped(0, nbytes, copy=False), dtype=np.float32)
        self._gram_sums[first : first + n] += values.reshape(n, self.n_pairs, TILE, TILE)
        staging.unmap()

    def _read_frame(self, t: int) -> np.ndarray:
        """frame t of the movie less the offset, from the ring buffer, in float64"""
        return self.ring.read_frame(t % self.ring_frames).astype(np.float64)

    def _encode_sums(self, first: int, n: int):
        """
        the sums of the n frames of the movie from frame first on, in the ring buffer; the Gram matrices only with all
        parts in the GPU memory
        """
        height, width = self._fov_shape
        block_height, block_width = self._block_shape
        encoder = self._new_encoder()

        for part in [] if self.cycles_grams else self.gram_parts:
            gram = self._shader("out_of_core/block_gram", part.first)
            dispatches = self.ring.get_block_dispatches(part.first, part.n_blocks)
            set_constants_and_resources(
                gram,
                {**self._get_gram_sizes(), "ring_frames": self.ring_frames},
                {0: dispatches.buffers_a, 6: dispatches.buffers_b, 2: part.origins, 3: part.gram},
            )
            gram.set_uniform(5, np.array([first, n, 0, 0], dtype=np.uint32))
            gram.set_uniform(7, dispatches.rows)
            for entry, n_blocks in enumerate(dispatches.counts):
                gram.encode(encoder, self.n_pairs, n_blocks, uniform_entry=entry)

        # the random values of the frames for each block, once, then the sketches of the tiles of the blocks
        omega = self._shader("out_of_core/block_omega", random=True)
        omega_values = self._buffer("omega_values", 4 * self.n_blocks * n * self.n_columns)
        set_constants_and_resources(
            omega,
            {
                "n_frames": n,
                "n_frames_padded": round_up(self._n_frames, 4),
                "n_columns": self.n_columns,
                "n_blocks": self.n_blocks,
            },
            {0: omega_values},
        )
        omega.set_uniform(1, np.array([self._seed, first, 0, 0], dtype=np.uint32))
        n_pairs = (first + n - (first & ~1) + 1) // 2
        omega.encode(encoder, *dispatch_grid(-(-self.n_blocks * self.n_columns * n_pairs // 256)))
        sketch = self._shader("out_of_core/block_sketch")
        dispatches = self.ring.get_block_dispatches()
        set_constants_and_resources(
            sketch,
            {
                "width": width,
                "n_frames": n,
                "ring_frames": self.ring_frames,
                "n_columns": self.n_columns,
                "block_height": block_height,
                "block_width": block_width,
                "n_blocks": self.n_blocks,
            },
            {
                0: dispatches.buffers_a,
                7: dispatches.buffers_b,
                2: self._origins,
                3: self._sketch,
                4: self._sketch_compensation,
                5: self._omega_sums,
                10: omega_values,
            },
        )
        sketch.set_uniform(6, np.array([first, 0, 0, 0], dtype=np.uint32))
        sketch.set_uniform(8, dispatches.rows)
        for entry, n_blocks in enumerate(dispatches.counts):
            sketch.encode(encoder, self.n_tiles, n_blocks, uniform_entry=entry)

        sums = self._shader("out_of_core/pixel_sums")
        set_constants_and_resources(
            sums,
            {"n_pixels": height * width, "width": width, "n_frames": n, "ring_frames": self.ring_frames},
            {0: self.ring.buffers, 2: self._previous, 3: self._pixel_sums},
        )
        sums.set_uniform(4, np.array([int(first > 0), first, 0, 0], dtype=np.uint32))
        sums.set_uniform(5, self.ring.pixel_bands)
        for band in range(self.ring.n_bands):
            sums.encode(encoder, *dispatch_grid(-(-self.ring.get_band_pixels(band) // 256)), uniform_entry=band)

        self._submit(encoder)

    def _add_trend_pieces(self):
        """
        the sums of the pieces whose frames and halo are in the ring buffer, in groups of at most MAX_PRODUCT_BYTES of
        products, and the Gram matrices of the trend of the functions that they complete; after the last frame, those of
        all remaining pieces and functions
        """
        device = pygfx.renderers.wgpu.get_shared().device
        detrender = self._detrender
        pieces = detrender.pieces
        height, width = self._fov_shape
        n_pixels = height * width
        complete = self.n_added == self._n_frames
        last = self._next_piece
        while last < len(pieces) and (complete or pieces[last, 1] + detrender.reach <= self.n_added):
            last += 1
        group = max(1, MAX_PRODUCT_BYTES // (64 * n_pixels))
        for start in range(self._next_piece, last, group):
            batch = pieces[start : min(start + group, last)]
            n = len(batch)
            table_first = int(batch[0, 0])
            table = create_buffer(device, detrender.get_table(table_first, int(batch[-1, 1])))
            ranges = create_buffer(device, np.ascontiguousarray(batch[:, :2], dtype=np.uint32))
            # the segments of the batch, runs of consecutive pieces of at most max_segment frames that a workgroup takes
            # together: the first piece of each and its number of pieces
            segments = []
            for i, (f0, f1) in enumerate(batch[:, :2].tolist()):
                if segments and f1 - int(batch[segments[-1][0], 0]) <= detrender.max_segment:
                    segments[-1][1] += 1
                else:
                    segments.append([i, 1])
            segment_buffer = create_buffer(device, np.array(segments, dtype=np.uint32))
            products = self._buffer("trend_products", 64 * n * n_pixels)
            omega_products = self._buffer("omega_products", 16 * n * self.n_blocks * self.n_columns)
            encoder = self._new_encoder()
            shader = self._shader("out_of_core/trend_products")
            set_constants_and_resources(
                shader,
                {
                    "n_pixels": n_pixels,
                    "width": width,
                    "n_frames": self._n_frames,
                    "ring_frames": self.ring_frames,
                    "radius": detrender.radius,
                    "half_window": detrender.half_window,
                    "n_doublings": detrender.window.bit_length() - 1,
                    "line_edges": detrender.edge_mode == "line",
                    "padding": detrender.padding,
                    "n_anchor": detrender.n_anchor,
                    "capacity": detrender.capacity,
                },
                {
                    0: self.ring.buffers,
                    2: self._weights,
                    3: self._anchor,
                    4: table,
                    5: ranges,
                    6: products,
                    11: segment_buffer,
                },
            )
            shader.set_uniform(7, np.array([table_first, 0, 0, 0], dtype=np.uint32))
            shader.set_uniform(8, self.ring.pixel_bands)
            for band in range(self.ring.n_bands):
                pixel_grid = dispatch_grid(self.ring.get_band_pixels(band))
                shader.encode(encoder, len(segments), *pixel_grid, uniform_entry=band)
            omega = self._shader("out_of_core/omega_basis", random=True)
            set_constants_and_resources(
                omega,
                {
                    "n_frames_padded": round_up(self._n_frames, 4),
                    "n_columns": self.n_columns,
                    "n_blocks": self.n_blocks,
                },
                {0: table, 1: ranges, 2: omega_products},
            )
            omega.set_uniform(3, np.array([self._seed, table_first, 0, 0], dtype=np.uint32))
            omega.encode(encoder, n, self.n_blocks)
            self._submit(encoder)
            rows = self.trend_sums.add_pieces(
                batch,
                read_buffer(products, np.float32, (n, n_pixels, 16)),
                read_buffer(omega_products, np.float32, (n, self.n_blocks, self.n_columns, 4)),
            )
            self._add_trend_grams(*rows)
        self._next_piece = last
        if complete:
            self._add_trend_grams(*self.trend_sums.finish())

    def _add_trend_grams(self, u: np.ndarray, m: np.ndarray):
        """
        adds u u^T to the Gram matrices and subtracts m m^T, for the rows [n, n_pixels] of TrendSums; with the parts of
        the Gram matrices in turn, the rows wait for the next turn (_cycle_grams)
        """
        n = len(u)
        if n == 0:
            return
        if self.cycles_grams:
            self._trend_rows.append((u, m))
            return
        frames, n_slots = self._write_trend_frames(u, m)
        encoder = self._new_encoder()
        for part in self.gram_parts:
            gram = self._shader("out_of_core/block_gram", ("trend", part.first))
            set_constants_and_resources(gram, {**self._get_gram_sizes(), "ring_frames": 2 * n_slots}, {})
            self._encode_trend_grams(encoder, gram, frames, n_slots, n, part)
        self._submit(encoder)
        self._count_additions(2)

    def _write_trend_frames(self, u: np.ndarray, m: np.ndarray) -> tuple[FrameBands, int]:
        """
        the rows u and m [n, n_pixels] of TrendSums as virtual frames: u in the slots 0:n, m in the slots
        n_slots:n_slots + n of frames in bands as the ring buffer, of at least 2 n slots. Returns them and n_slots.
        """
        height, width = self._fov_shape
        n = len(u)
        if self._trend_frames is None or self._trend_frames.n_slots < 2 * n:
            if self._trend_frames is not None:
                self._trend_frames.destroy()
            self._trend_frames = FrameBands(
                2 * n, self._fov_shape, self._block_shape[0], self.origins, self._max_band_bytes
            )
        n_slots = self._trend_frames.n_slots // 2
        self._trend_frames.write(np.reshape(u, (n, height, width)), 0)
        self._trend_frames.write(np.reshape(m, (n, height, width)), n_slots)
        return self._trend_frames, n_slots

    def finalize_grams(self, root_sums: np.ndarray) -> Iterator[GramPart]:
        """
        After the last frame, the float64 sums of the Gram matrices less the products of root_sums [n_blocks, n_tiles
        64], the sums of the pixels of each block over the frames divided by sqrt(n_frames), 0 for the pixels that pad
        the blocks: the Gram matrices of the values less their means over the frames, in float64. Yields each part
        after its Gram matrices are written in float32 into its buffer, for GramDecomposition, which must finish with a
        part before the next one: with the parts in turn, they share one buffer. After the last part, the float64 sums
        are freed, and read_grams no longer applies.
        """
        device = pygfx.renderers.wgpu.get_shared().device
        if self.n_added != self._n_frames:
            raise ValueError(f"the Gram matrices of {self.n_added} of {self._n_frames} frames are not finished")
        sums = self._gram_sums
        pair = 0
        for tj in range(self.n_tiles):
            for ti in range(tj + 1):
                rows = root_sums[:, ti * TILE : (ti + 1) * TILE]
                columns = root_sums[:, tj * TILE : (tj + 1) * TILE]
                sums[:, pair] -= rows[:, :, None] * columns[:, None, :]
                pair += 1
        for part in self.gram_parts:
            values = np.ascontiguousarray(sums[part.first : part.first + part.n_blocks], dtype=np.float32)
            device.queue.write_buffer(part.gram, 0, values)
            yield part
        self._gram_sums = None

    def read_grams(self, blocks: np.ndarray | None = None) -> np.ndarray:
        """
        the Gram matrices [n_blocks, n_pixels, n_pixels] in float64 of all blocks or of the indices blocks, from the
        float64 sums: of all frames after the last frame
        """
        blocks = np.arange(self.n_blocks) if blocks is None else np.asarray(blocks)
        sums = self._gram_sums[blocks]
        n_padded = self.n_tiles * TILE
        grams = np.zeros((sums.shape[0], n_padded, n_padded))
        pair = 0
        for tj in range(self.n_tiles):
            for ti in range(tj + 1):
                rows, columns = slice(ti * TILE, (ti + 1) * TILE), slice(tj * TILE, (tj + 1) * TILE)
                grams[:, rows, columns] = sums[:, pair]
                grams[:, columns, rows] = sums[:, pair].transpose(0, 2, 1)
                pair += 1
        return grams[:, : self.n_pixels, : self.n_pixels]

    def read_sketches(self) -> np.ndarray:
        """
        the start sketches [n_blocks, n_pixels, n_columns] in float64, the sums less their compensation, with a
        detrender of the detrended values
        """
        shape = (self.n_blocks, self.n_tiles * TILE, self.n_columns)
        sketches = read_buffer(self._sketch, np.float32, shape).astype(np.float64)
        sketches -= read_buffer(self._sketch_compensation, np.float32, shape)
        sketches = sketches[:, : self.n_pixels]
        if self.trend_sums is not None:
            sketches -= self.trend_sums.sketch_corrections
        return sketches

    def read_omega_sums(self) -> np.ndarray:
        """the sums over the frames of the random values of each block and column [n_blocks, n_columns], float64"""
        sums = read_buffer(self._omega_sums, np.float32, (2, self.n_blocks, self.n_columns)).astype(np.float64)
        return sums[0] - sums[1]

    def read_pixel_sums(self) -> np.ndarray:
        """
        [3, height, width] in float64: the sum of the values less offset of each pixel, of their squares and of the
        squares of their differences from the frame before
        """
        sums = read_buffer(self._pixel_sums, np.float32, (2, 3, *self._fov_shape)).astype(np.float64)
        return sums[0] - sums[1]
