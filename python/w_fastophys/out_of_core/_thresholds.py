"""
masknmf's noise thresholds of the rank selection (threshold_heuristic) for the out-of-core compression
(docs/out_of_core/out_of_core_svd.pdf), see get_roughness_statistics
"""

import numpy as np
import pygfx

from ..compress._compressor import N_SIMULATIONS, get_seeds, get_spatial_roughness
from ..core._computation import GPUComputation
from ..core._gpu import create_buffer, dispatch_grid, round_up, set_constants_and_resources
from ._bands import FrameBands
from ._first_read import FirstRead
from ._gram_decomposition import GramDecomposition
from ._second_read import SecondRead, TemporalSums

# the columns of the start sketches of the simulated blocks: masknmf's rank 1 and 5 more, rounded up to 4, the columns
# of the random matrices of the simulated blocks of the compressor in VRAM
SIMULATION_COLUMNS = 8


class NoiseFrames(GPUComputation):
    """
    The frames of the blocks of standard normal noise of the compressor in VRAM for the seeds noise_seeds
    (noise_frames.wgsl): block b in the columns b block_width:(b + 1) block_width of frames of block_height rows,
    origins [n_blocks, 2] the first row and column of each block in them.
    """

    def __init__(self, n_frames: int, block_shape: tuple[int, int], noise_seeds: np.ndarray):
        super().__init__()
        self._seeds = create_buffer(pygfx.renderers.wgpu.get_shared().device, noise_seeds.astype(np.uint32))
        self._n_frames = n_frames
        self._block_shape = block_shape
        self.n_blocks = len(noise_seeds)
        self.fov_shape = (block_shape[0], self.n_blocks * block_shape[1])
        self.origins = np.array([(0, b * block_shape[1]) for b in range(self.n_blocks)], dtype=np.uint32)

    def write(self, frames: FrameBands, first_frame: int, n: int, slot: int):
        """writes the n frames from first_frame on to frames in bands, from its slot slot on, modulo its slots"""
        shader = self._shader("out_of_core/noise_frames", random=True)
        set_constants_and_resources(
            shader,
            {
                "block_width": self._block_shape[1],
                "n_blocks": self.n_blocks,
                "n_frames_padded": round_up(self._n_frames, 4),
                "ring_frames": frames.n_slots,
            },
            {0: self._seeds, 1: frames.buffers},
        )
        shader.set_uniform(2, np.array([first_frame, n, slot, 0], dtype=np.uint32))
        shader.set_uniform(3, frames.pixel_bands)
        encoder = self._new_encoder()
        for band in range(frames.n_bands):
            shader.encode(encoder, *dispatch_grid(-(-n * frames.get_band_pixels(band) // 256)), uniform_entry=band)
        self._submit(encoder)


def get_roughness_statistics(
    n_frames: int,
    block_shape: tuple[int, int],
    seed: int,
    chunk_frames: int,
    gram_buffer_bytes: int | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """
    masknmf's threshold_heuristic up to its percentiles, out of core: the spatial and temporal roughness statistics of
    the rank 1 decompositions of N_SIMULATIONS blocks of standard normal noise of n_frames frames, the noise and the
    random matrices of the compressor in VRAM for seed (get_seeds). masknmf decomposes the noise with mean 0 and noise
    std 1. The frames of the noise are generated in chunks of chunk_frames frames, twice: for the sums of the first read
    (FirstRead, with gram_buffer_bytes) and the decompositions (GramDecomposition), then for the temporal components
    (SecondRead) and their roughness. A block without components has masknmf's one component of zeros, as in the
    compressor in VRAM.
    """
    _, omega_seed, noise_seeds = get_seeds(seed)
    noise = NoiseFrames(n_frames, block_shape, noise_seeds[:N_SIMULATIONS])
    n_pixels = block_shape[0] * block_shape[1]
    zeros = np.zeros(noise.fov_shape, dtype=np.float32)
    first = FirstRead(
        n_frames,
        noise.fov_shape,
        block_shape,
        zeros,
        omega_seed,
        chunk_frames,
        n_columns=SIMULATION_COLUMNS,
        origins=noise.origins,
        gram_buffer_bytes=gram_buffer_bytes,
    )
    for start in range(0, n_frames, chunk_frames):
        n = min(chunk_frames, n_frames - start)
        noise.write(first.ring, start, n, start % first.ring_frames)
        first.add_ring_frames(n)
    # the sums of the pixels of each block, its columns of the frames
    sums = first.read_pixel_sums()[0].reshape(block_shape[0], noise.n_blocks, block_shape[1])
    block_sums = sums.transpose(1, 0, 2).reshape(noise.n_blocks, n_pixels)
    ones = np.ones((noise.n_blocks, n_pixels))
    spatial, projections, offsets = GramDecomposition().decompose(
        first,
        first.read_sketches(),
        first.read_omega_sums(),
        block_sums,
        np.zeros((noise.n_blocks, n_pixels)),
        ones,
        ones,
        n_frames,
        1,
    )
    first.destroy()

    # the temporal components of the blocks, with the means of their rows removed, and their roughness sums
    second = SecondRead(noise.fov_shape, block_shape, noise.origins, zeros, zeros, zeros + 1, projections)
    offsets = np.concatenate(offsets).astype(np.float32)
    temporal_sums = TemporalSums(second.n_rows)
    frames = second.get_chunk_frames(chunk_frames)
    for start in range(0, n_frames, chunk_frames):
        n = min(chunk_frames, n_frames - start)
        noise.write(frames, start, n, 0)
        temporal_sums.add_chunk(second.project(n, start) - offsets)
    second.destroy()
    noise.destroy()

    # the statistics of the component of each block, float32 as the compressor in VRAM stores it
    temporal_roughness = temporal_sums.get_roughness()
    spatial_statistics, temporal_statistics = [], []
    for u, first_row in zip(spatial, second.row_ptr):
        if u.shape[1] == 0:
            u = np.zeros((n_pixels, 1))
            temporal = np.zeros(1)
        else:
            temporal = temporal_roughness[first_row : first_row + u.shape[1]]
        spatial_statistics.append(get_spatial_roughness(u.astype(np.float32).astype(np.float64), block_shape))
        temporal_statistics.append(temporal)
    return np.concatenate(spatial_statistics), np.concatenate(temporal_statistics)
