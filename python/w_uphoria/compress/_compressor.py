"""
masknmf's compression of a motion corrected movie (CompressStrategy, pmd_decomposition) on the GPU, see Compressor
"""

import itertools
import math
from collections.abc import Callable, Generator
from dataclasses import dataclass

import numpy as np
import pygfx
import scipy.sparse
import torch
import wgpu
from masknmf.compression import CompressionArray
from masknmf.compression.decomposition import (
    check_fov_size,
    construct_weighting_scheme,
    filter_by_failures,
    update_block_sizes,
)
from masknmf.motion_correction.moco_preprocessing import construct_moco_template
from masknmf.motion_correction.piecewise_rigid_strategy import PiecewiseRigidRegistrationArray
from masknmf.motion_correction.rigid_strategy import RigidRegistrationArray

from ..core._shader import ComputeShader
from ..core._gpu import (
    create_buffer,
    dispatch_grid,
    get_fitting_constant,
    load_shader,
    read_buffer,
    round_up,
    set_constants_and_resources,
)
from ..core._computation import GPUComputation
from ..core._detrend import SplineDetrender
from ..core._kernel_config import get_kernel_config
from ..core._tiles import get_tiled_width
from ..motion_correct._correction import MAX_CORRECTION_BYTES, MotionCorrection, supports_registration
from ..motion_correct._correctors import (
    MotionCorrectionWithEstimation,
    PiecewiseRigidMotionCorrector,
    RigidMotionCorrector,
)

# masknmf's num_oversamples and num_power_iters of truncated_random_svd and iters of threshold_heuristic
N_OVERSAMPLES = 5
N_POWER_ITERATIONS = 4
N_SIMULATIONS = 250
# the rows of a matrix of block_qr.wgsl, 4 per invocation of its workgroups of 256: the most pixels of a block
QR_MAX_ROWS = 1024
# the most components of a block: block_products.wgsl takes at most 7 vec4s of columns, the components and the
# oversamples of the sketch
MAX_COMPONENTS = 4 * 7 - N_OVERSAMPLES
# the bindings of the parts of a row group that block_products.wgsl reads
MAX_MOVIE_PARTS = 8
# the most bytes of the sums of block_sketch (block_products.wgsl) over its splits of 1,024 frames: a dispatch has as
# many chunks as fit, at least one, see get_sketch_dispatches
MAX_SKETCH_SPLIT_BYTES = 64 * 2**20
# masknmf's GB of device_memory_gb
GIGABYTE = 2**30
# the bytes of a row group of more than one row of blocks: the first read and the last stage of a movie do not overlap
# other work, and their time increases with this size (2 GB gave the best time for a movie of 12 GB on the 780M)
MAX_ROW_GROUP_BYTES = 2 * GIGABYTE
# the GPU memory left free of the movie and the stages, for the readbacks, the uploads and the display, and the smallest
# buffer of measure_device_memory
RESERVE_BYTES = GIGABYTE // 2
# the GPU memory of MotionCorrection.correct: the buffers of the raw frames, of the rows of the window, of the spectra
# with one line and of the corrected rows of a chunk, and the staging memory of its uploads, MAX_CORRECTION_BYTES each
# at most
CORRECTION_BYTES = 5 * MAX_CORRECTION_BYTES
MIN_MEASURED_BYTES = 64 * 2**20


def get_seeds(seed: int) -> tuple[int, int, np.ndarray]:
    """
    The seeds of the random matrices of the blocks of the movie and of the simulated blocks of threshold_heuristic, and
    the seeds of the noise of each simulated block, from seed
    """
    seeds = np.random.SeedSequence(seed).generate_state(N_SIMULATIONS + 2)
    return int(seeds[0]), int(seeds[1]), seeds[2:]


def get_block_starts(fov_size: int, block_size: int) -> list[int]:
    """
    masknmf's first pixels of the blocks along a dimension of the field of view: the blocks overlap by
    ceil(block_size / 2) pixels, and a last block ends at the edge
    """
    overlap = math.ceil(block_size / 2)
    starts = list(range(0, fov_size - block_size + 1, block_size - overlap))
    if starts[-1] != fov_size - block_size and fov_size - block_size != 0:
        starts.append(fov_size - block_size)
    return starts


def measure_device_memory(device: wgpu.GPUDevice, buffer_bytes: int, max_bytes: int) -> int:
    """
    The bytes of GPU memory that device can allocate, at most max_bytes: buffers of buffer_bytes until one cannot be
    allocated, then of half that size down to MIN_MEASURED_BYTES, freed again. wgpu-py raises an exception for a buffer
    that the device cannot allocate.
    """
    buffers = []
    total = 0
    size = buffer_bytes
    while total < max_bytes and size >= MIN_MEASURED_BYTES:
        nbytes = min(size, round_up(max_bytes - total, 4))
        try:
            buffers.append(device.create_buffer(size=nbytes, usage=wgpu.BufferUsage.STORAGE | wgpu.BufferUsage.COPY_DST))
            total += nbytes
        except wgpu.GPUError:
            size = size // 8 * 4
    for buffer in buffers:
        buffer.destroy()
    # the memory of destroyed buffers is released when the device is maintained, as for a submit
    device.queue.submit([])
    return total


def get_tsqr_levels(n_frames: int, n_columns: int) -> list[int]:
    """
    The entries per block of each level of the tree of block_qr.wgsl's TSQR of B^T [n_frames, n_columns]: the leaves of
    at most QR_MAX_ROWS frames, then the parents of QR_MAX_ROWS // n_columns children each, up to the root
    """
    fan_in = QR_MAX_ROWS // n_columns
    levels = [-(-n_frames // QR_MAX_ROWS)]
    while levels[-1] > 1:
        levels.append(-(-levels[-1] // fan_in))
    return levels


def get_decomposition_bytes(n_blocks: int, n_pixels: int, rank: int, n_frames_padded: int) -> int:
    """
    the bytes of the GPU buffers of Compressor._decompose_blocks for n_blocks blocks of n_pixels pixels and rank, with
    the split sums of a dispatch of block_sketch (get_sketch_dispatches)
    """
    n_sketch = rank + N_OVERSAMPLES
    kp = 4 * -(-n_sketch // 4)
    rp = 4 * -(-rank // 4)
    # omega, b, tb and temporal over the frames, z, w_q, s and spatial over the pixels, then gram_b, sums_b, values_tb,
    # values_temporal, roughness, rows_tb, n_components and the R of the leaves and nodes of the TSQR; and the row of
    # ones of b
    per_block = (
        (2 * kp + 2 * rp) * (n_frames_padded + n_pixels)
        + kp * kp
        + kp
        + rp * (kp + 1)
        + rp * rp
        + 4 * rp
        + 2
        + n_sketch * kp * sum(get_tsqr_levels(n_frames_padded, n_sketch))
    )
    n_chunks = n_blocks * -(-n_pixels // 512)
    split_bytes = min(n_chunks, get_dispatch_chunks(n_frames_padded)) * get_chunk_split_bytes(n_frames_padded)
    return 4 * (n_blocks * per_block + n_frames_padded) + split_bytes


def get_movie_layout(
    row_starts: list[int],
    col_starts: list[int],
    block_shape: tuple[int, int],
    n_frames: int,
    value_bytes: int,
    binding_bytes: int,
    max_parts: int,
    max_group_bytes: int,
    budget_bytes: float,
    get_stage_bytes: Callable[[int, int, int, int], int],
    resident_groups: int = 2,
) -> tuple[int, int, int, int]:
    """
    The row groups of a movie in tiles of value_bytes values and their parts, as (rows of blocks of a row group, columns
    of blocks of a part, width of a part, bytes). A row group holds as many consecutive rows of blocks as fit in
    max_group_bytes, at least one, and resident_groups of them with the other buffers of a stage,
    get_stage_bytes(blocks, rows, parts, width of a part), in budget_bytes: two for a row group and the next one. It has
    as few parts as fit in one binding of binding_bytes each, at most max_parts, the same number of consecutive columns
    of blocks in each, the last one at most. The bytes are those of the resident_groups row groups and of the other
    buffers of a stage.
    """
    block_height, block_width = block_shape

    def get_rows(n_block_rows: int) -> int:
        """the rows of the largest row group of n_block_rows rows of blocks"""
        return max(
            row_starts[min(k + n_block_rows, len(row_starts)) - 1] + block_height - row_starts[k]
            for k in range(0, len(row_starts), n_block_rows)
        )

    def get_parts(n_rows: int) -> tuple[int, int] | None:
        """
        the columns of blocks of a part and its width for a row group of n_rows rows in as few parts as fit, None if a
        block does not fit
        """
        for n_parts in range(1, len(col_starts) + 1):
            n_block_cols = -(-len(col_starts) // n_parts)
            part_width = max(
                col_starts[min(j + n_block_cols, len(col_starts)) - 1] + block_width - col_starts[j]
                for j in range(0, len(col_starts), n_block_cols)
            )
            if value_bytes * n_rows * get_tiled_width(part_width) * n_frames <= binding_bytes:
                return n_block_cols, part_width
        return None

    def get_layout_bytes(n_block_rows: int) -> tuple[int, int] | None:
        """
        the bytes of resident_groups of the largest row groups of n_block_rows rows of blocks and of the other buffers
        of a stage, and of one row group, None if a block does not fit in one binding or a row group in max_parts parts
        """
        n_rows = get_rows(n_block_rows)
        parts = get_parts(n_rows)
        if parts is None:
            return None
        n_block_cols, part_width = parts
        n_parts = -(-len(col_starts) // n_block_cols)
        if n_parts > max_parts:
            return None
        group_bytes = n_parts * value_bytes * n_rows * get_tiled_width(part_width) * n_frames
        stage_bytes = get_stage_bytes(n_block_rows * len(col_starts), n_rows, n_parts, part_width)
        return resident_groups * group_bytes + stage_bytes, group_bytes

    smallest = get_layout_bytes(1)
    if smallest is None:
        raise ValueError(f"a row of blocks of all frames needs more than {max_parts} bindings of {binding_bytes} bytes")
    if smallest[0] > budget_bytes:
        raise ValueError(
            f"{resident_groups} row group(s) of one row of blocks and a stage need {smallest[0]} bytes of GPU memory, "
            f"{budget_bytes:.0f} are available"
        )
    n_block_rows = 1
    while n_block_rows < len(row_starts):
        layout_bytes = get_layout_bytes(n_block_rows + 1)
        if layout_bytes is None or layout_bytes[0] > budget_bytes or layout_bytes[1] > max_group_bytes:
            break
        n_block_rows += 1
    return n_block_rows, *get_parts(get_rows(n_block_rows)), get_layout_bytes(n_block_rows)[0]


def get_motion_correction_reads(
    group_bytes: list[int], stage_bytes: list[int], budget_bytes: float
) -> list[list[int]]:
    """
    The row groups of each motion correction read, the indices of each: as many consecutive row groups as fit in
    budget_bytes with the largest of their stages, group_bytes and stage_bytes of each row group, at least one. One
    MotionCorrection.correct fills the row groups of a read (see Compressor._decompose_movie).
    """
    reads = []
    for i in range(len(group_bytes)):
        if reads:
            candidate = reads[-1] + [i]
            read_bytes = sum(group_bytes[j] for j in candidate) + max(stage_bytes[j] for j in candidate)
            if read_bytes <= budget_bytes:
                reads[-1] = candidate
                continue
        reads.append([i])
    return reads


def get_spatial_roughness(spatial: np.ndarray, block_shape: tuple[int, int]) -> np.ndarray:
    """
    masknmf's spatial_roughness_statistic of the components [n_pixels, k] of a block, pixels row-major, as masknmf
    computes it: the differences from the top left to the bottom right neighbor are counted twice, those from the bottom
    left to the top right not at all. nan for a component of zeros. The sums run over each component contiguously, so
    that its value does not depend on the other components.
    """
    height, width = block_shape
    components = np.ascontiguousarray(spatial.T).reshape(-1, height, width)
    vertical = np.abs(components[:, :-1] - components[:, 1:]).sum(axis=(1, 2))
    horizontal = np.abs(components[:, :, :-1] - components[:, :, 1:]).sum(axis=(1, 2))
    diagonal = np.abs(components[:, :-1, :-1] - components[:, 1:, 1:]).sum(axis=(1, 2))
    total_terms = (height - 1) * width + height * (width - 1) + 2 * (height - 1) * (width - 1)
    with np.errstate(invalid="ignore", divide="ignore"):
        return (vertical + horizontal + 2 * diagonal) / total_terms / np.abs(components).mean(axis=(1, 2))


def get_temporal_roughness(sums: np.ndarray, n_frames: int) -> np.ndarray:
    """masknmf's temporal_roughness_statistic of traces from their sums of row_roughness.wgsl [..., 4]"""
    numerator = sums[..., 0] / (n_frames - 2)
    denominator = sums[..., 1] / n_frames
    denominator[denominator == 0] = 1.0
    return numerator / denominator


def get_sketch_chunks(
    block_offsets: np.ndarray, frame_width: int, block_shape: tuple[int, int], noise: bool
) -> np.ndarray:
    """
    The chunks of 512 pixels of the blocks of block_products.wgsl's block_sketch, one per workgroup of 256 invocations
    with two pixels each: the block and the first pixel in it, [n_chunks, 2] uint32. Ordered by the row of their first
    pixel in the movie and then by column, block_offsets the offset of each block's first pixel in a frame, so that the
    workgroups that read the same pixels run together; with noise in the order of the blocks.
    """
    n_pixels = block_shape[0] * block_shape[1]
    first_pixels = np.arange(0, n_pixels, 512)
    blocks = np.repeat(np.arange(len(block_offsets)), len(first_pixels))
    pixels = np.tile(first_pixels, len(block_offsets))
    if not noise:
        rows = block_offsets[blocks] // frame_width + pixels // block_shape[1]
        order = np.lexsort((block_offsets[blocks] % frame_width, rows))
        blocks, pixels = blocks[order], pixels[order]
    return np.stack([blocks, pixels], axis=1).astype(np.uint32)


def get_chunk_split_bytes(n_frames_padded: int) -> int:
    """
    the bytes of the split sums of one chunk of 512 pixels of block_sketch (block_products.wgsl): its splits of 1,024
    frames, with the most columns, 7 vec4s
    """
    return -(-n_frames_padded // 1024) * 512 * 7 * 16


def get_dispatch_chunks(n_frames_padded: int) -> int:
    """
    the chunks of a dispatch of block_sketch at most: as many as their split sums fit in MAX_SKETCH_SPLIT_BYTES, at
    least one
    """
    return max(1, MAX_SKETCH_SPLIT_BYTES // get_chunk_split_bytes(n_frames_padded))


def get_sketch_dispatches(chunks: np.ndarray, n_frames_padded: int) -> list[np.ndarray]:
    """the chunks of get_sketch_chunks in the dispatches of block_sketch, get_dispatch_chunks of them in each"""
    n = get_dispatch_chunks(n_frames_padded)
    return [chunks[first : first + n] for first in range(0, len(chunks), n)]


@dataclass
class BlockData:
    """
    The data of a batch of blocks for block_products.wgsl: a row group of the movie in tiles (see TILE_WIDTH), float32
    values or with int16_values int16 values two per u32 to which offset is added, in parts of n_rows rows and
    frame_width columns, one buffer each, with the mean and noise std of their pixels [n_parts n_rows, frame_width], the
    rows of the parts one after the other, and the offset of each block's first pixel in a frame of these rows; or with
    noise the seed of each block. The chunks of each dispatch of block_sketch and their number, see
    get_sketch_dispatches. With weights, masknmf's pixel_weighting of each pixel of each block [n_blocks, n_pixels],
    pixels row-major, for block_qr.wgsl and block_svd.wgsl.
    """

    n_blocks: int
    noise: bool
    block_offsets: wgpu.GPUBuffer
    chunks: list[tuple[wgpu.GPUBuffer, int]]
    movie: list[wgpu.GPUBuffer]
    pixel_mean: wgpu.GPUBuffer
    pixel_noise_std: wgpu.GPUBuffer
    frame_width: int
    n_rows: int
    int16_values: bool = False
    offset: float = 0.0
    weights: wgpu.GPUBuffer | None = None


@dataclass
class BlockDecomposition:
    """
    masknmf's blockwise_decomposition of a batch of blocks: the spatial components [n_pixels, k] of each block, the
    temporal components [k, n_frames] as rows k of each block of temporal [n_blocks rows_per_block, n_frames_padded], the
    rows beyond 0, and their sums of row_roughness.wgsl [n_blocks, rows_per_block, 4]. A block that masknmf leaves empty
    has its one component of zeros.
    """

    spatial: list[np.ndarray]
    temporal: wgpu.GPUBuffer
    rows_per_block: int
    roughness_sums: np.ndarray


class Compressor(GPUComputation):
    """
    masknmf's compression of a motion corrected movie into U and V (CompressStrategy, pmd_decomposition) on the GPU,
    with the parameters of CompressStrategy without spatial or temporal averaging, frame weighting or denoisers, of all
    frames. The random matrices are drawn on the GPU (see get_seeds).

    Parameters
    ----------
    block_sizes: (int, int)
        height and width of the blocks, truncated to the field of view

    max_components: int
        max number of components of a block

    sim_conf: int
        percentile of the roughness statistics of simulated noise blocks below which components are kept

    max_consecutive_failures: int
        number of rejected components after which the components of a block are no longer kept

    compute_normalizer: bool
        whether the pixels are normalized by their noise std

    pixel_weighting: np.ndarray, optional
        masknmf's pixel_weighting, the weight of each pixel [height, width]: the spatial basis of each block is that of
        its weighted pixels, the final projection that of its pixels (see _decompose_blocks). With the motion_corrector
        of compress, it is multiplied by masknmf's shift mask of the shifts (construct_moco_template), as masknmf's
        pipelines weight the compression after their motion correction

    detrender: SplineDetrender, optional
        masknmf's detrender: the traces of the pixels are detrended before the decompositions of the blocks, the trend
        is the CompressionArray's spatial_trend_basis and temporal_trend_basis, its mean is in the mean image. With the
        int16 values of the GPU motion correction (see compress), the detrended values are rounded to int16

    device_memory_gb: float, optional
        GPU memory in GB of 2^30 bytes for a row group of the movie, the next one and the other buffers of a stage, as
        masknmf's device_memory_gb (see get_movie_layout). By default the memory that the device can allocate less
        RESERVE_BYTES, measured by compress up to what the largest layout needs (measure_device_memory)

    """

    def __init__(
        self,
        block_sizes: tuple[int, int] = (32, 32),
        max_components: int = 20,
        sim_conf: int = 5,
        max_consecutive_failures: int = 1,
        compute_normalizer: bool = True,
        pixel_weighting: np.ndarray | None = None,
        detrender: SplineDetrender | None = None,
        device_memory_gb: float | None = None,
    ):
        super().__init__()
        self._block_sizes = block_sizes
        self._max_components = max_components
        self._sim_conf = sim_conf
        self._max_consecutive_failures = max_consecutive_failures
        self._compute_normalizer = compute_normalizer
        self._pixel_weighting = None if pixel_weighting is None else np.asarray(pixel_weighting, dtype=np.float32)
        self._detrender = detrender
        self._device_memory_gb = device_memory_gb

        # the frames of the movie and the shape of its blocks, see _set_movie_shape
        self._n_frames = None
        self._n_frames_padded = None
        self._block_shape = None
        # the structure of cell_gram.wgsl for the Gram matrices of blocks of rows, per (n_blocks, rows per block)
        self._gram_structures = {}
        # the (row_ptr, cols) of rows_combination.wgsl for blocks of rows, see _get_block_csr
        self._block_csrs = {}

    def _set_movie_shape(self, n_frames: int, fov_shape: tuple[int, int]):
        """the frames of a movie and the shape of its blocks, masknmf's block sizes truncated to the field of view"""
        self._n_frames = n_frames
        self._n_frames_padded = round_up(n_frames, 4)
        self._block_shape = tuple(update_block_sizes(self._block_sizes, fov_shape))

    @property
    def _n_pixels(self) -> int:
        return self._block_shape[0] * self._block_shape[1]

    def _get_stage_bytes(self, n_blocks: int, n_rows: int, n_parts: int, part_width: int) -> int:
        """
        The bytes of the GPU buffers of a stage of n_blocks blocks of the movie in n_parts parts of n_rows rows and
        part_width columns, besides the movie: those of _decompose_blocks and of the pixel statistics, and with a
        detrender the trend coefficients and those of its encode (see get_movie_layout)
        """
        n_part_pixels = n_parts * n_rows * part_width
        rank = min(self._max_components, self._n_frames)
        stage_bytes = get_decomposition_bytes(n_blocks, self._n_pixels, rank, self._n_frames_padded) + 8 * n_part_pixels
        if self._detrender is not None:
            stage_bytes += 4 * n_part_pixels * round_up(self._detrender.spline_rank, 4)
            stage_bytes += self._detrender.get_encode_bytes(n_rows * part_width, part_width)
        return stage_bytes

    def destroy(self):
        """frees the GPU buffers of the compression now, see GPUComputation.destroy"""
        for buffers in [*self._block_csrs.values(), *self._gram_structures.values()]:
            for buffer in buffers:
                buffer.destroy()
        self._block_csrs.clear()
        self._gram_structures.clear()
        super().destroy()

    def compress(
        self,
        dataset,
        seed: int = 0,
        motion_corrector: RigidMotionCorrector | PiecewiseRigidMotionCorrector | None = None,
    ) -> CompressionArray | tuple[RigidRegistrationArray | PiecewiseRigidRegistrationArray, CompressionArray]:
        """
        masknmf's pmd_decomposition of dataset, an array-like of the motion corrected movie [n_frames, height, width],
        with the random matrices drawn from seed (see get_seeds). The movie is read in groups of rows of blocks, or for a
        masknmf RigidRegistrationArray or PiecewiseRigidRegistrationArray of a movie of 8-bit or 16-bit integers motion
        corrected on the GPU into int16 values (see _decompose_movie). With motion_corrector, dataset is a raw movie of
        8-bit or 16-bit integers whose shifts motion_corrector estimates: first its template if it has none, then the
        shifts in the motion correction read if the movie has one read and the buffers of the estimation fit beside it
        (MotionCorrectionWithEstimation), else before the reads. The pixel weighting is then multiplied by masknmf's
        shift mask of these shifts.

        Returns masknmf's CompressionArray of U, V, the mean image, the noise std image (noise_variance_image) and
        u_local_projector (spatial_compressed_local_projector), with a detrender also spatial_trend_basis and
        temporal_trend_basis. With motion_corrector, returns masknmf's registration array of motion_correct and the
        CompressionArray, as the browser version returns its motionCorrection with the compression.
        """
        n_frames, height, width = dataset.shape
        if self._detrender is not None and self._detrender.n_frames != n_frames:
            raise ValueError(f"the detrender is for {self._detrender.n_frames} frames, not {n_frames}")
        check_fov_size((height, width))
        weighting = self._pixel_weighting
        if weighting is not None and weighting.shape != (height, width):
            raise ValueError(f"the pixel weighting has the shape {weighting.shape}, the frames {(height, width)}")
        self._set_movie_shape(n_frames, (height, width))
        block_height, block_width = self._block_shape
        if block_width > 64:
            raise ValueError(f"block_products.wgsl reads rows of at most 64 pixels of a block, not {block_width}")
        if min(self._max_components, n_frames) > MAX_COMPONENTS:
            raise ValueError(
                f"block_products.wgsl takes at most {MAX_COMPONENTS} components, not {self._max_components}"
            )
        row_starts = get_block_starts(height, block_height)
        col_starts = get_block_starts(width, block_width)
        # the template of motion_corrector, with reads of its own; its GPU buffers are freed before the GPU memory of
        # the compression is measured
        if motion_corrector is not None:
            if motion_corrector.template is None:
                motion_corrector.compute_template(dataset)
            motion_corrector.destroy()

        # the roughness statistics of the simulated blocks and the decompositions of the blocks of the movie, their GPU
        # stages submitted together
        stages = self._run_stages(
            [
                self._get_roughness_statistics(seed),
                self._decompose_movie(dataset, row_starts, col_starts, seed, motion_corrector),
            ]
        )
        (spatial_statistics, temporal_statistics), decomposition = stages
        blocks, mean_image, noise_std_image, trend_coefficients, registration = decomposition
        # the GPU work is done
        self.destroy()
        thresholds = (
            np.percentile(spatial_statistics, self._sim_conf),
            np.percentile(temporal_statistics, self._sim_conf),
        )

        # the components kept in each block, blocks in masknmf's order
        components = []
        for spatial, temporal, sums in blocks:
            kept = self._select_components(spatial, sums, thresholds)
            components.append((spatial[:, kept].astype(np.float32), temporal[kept]))

        # U, u_local_projector and V as masknmf assembles them: the spatial components weighted by the block weights
        # over their sum over the blocks with components at each pixel, the temporal components stacked
        block_weights = construct_weighting_scheme(block_height, block_width).numpy()
        pixels = np.arange(height * width).reshape(height, width)
        cumulative_weights = np.zeros((height, width), dtype=np.float32)
        u_rows, u_cols, unweighted, weighted, v = [], [], [], [], []
        n_columns = 0
        for (k, j), (spatial, temporal) in zip(itertools.product(row_starts, col_starts), components):
            n_kept = spatial.shape[1]
            if n_kept == 0:
                continue
            cumulative_weights[k : k + block_height, j : j + block_width] += block_weights
            u_rows.append(np.repeat(pixels[k : k + block_height, j : j + block_width].ravel(), n_kept))
            u_cols.append(np.tile(np.arange(n_columns, n_columns + n_kept), block_height * block_width))
            unweighted.append(spatial.ravel())
            weighted.append((spatial * block_weights.reshape(-1, 1)).ravel())
            v.append(temporal)
            n_columns += n_kept
        if n_columns == 0:
            raise ValueError("no block has components")
        rows = np.concatenate(u_rows)
        weighted = np.concatenate(weighted) * np.reciprocal(cumulative_weights.ravel()[rows])
        shape = (height * width, n_columns)
        # the entries in coalesced order, by row then column, from a CSR matrix of their positions
        order = scipy.sparse.csr_matrix((np.arange(rows.size), (rows, np.concatenate(u_cols))), shape=shape)
        order.sort_indices()
        indices = torch.from_numpy(
            np.stack([np.repeat(np.arange(shape[0]), np.diff(order.indptr)), order.indices.astype(np.int64)])
        )
        u = torch.sparse_coo_tensor(indices, torch.from_numpy(weighted[order.data]), shape, is_coalesced=True)
        u_local_projector = torch.sparse_coo_tensor(
            indices, torch.from_numpy(np.concatenate(unweighted)[order.data]), shape, is_coalesced=True
        )
        # masknmf's trend: the coefficients of the pixels and the basis centered over the frames, its mean in the mean
        # image
        trend = {}
        if self._detrender is not None:
            basis_t = self._detrender.get_basis().T.astype(np.float64)
            basis_mean = basis_t.mean(axis=1)
            mean_image = (mean_image + (trend_coefficients @ basis_mean).reshape(height, width)).astype(np.float32)
            trend = {
                "spatial_trend_basis": torch.from_numpy(trend_coefficients),
                "temporal_trend_basis": torch.from_numpy((basis_t - basis_mean[:, None]).astype(np.float32)),
            }
        compression = CompressionArray.from_tensors(
            (n_frames, height, width),
            u,
            torch.from_numpy(np.concatenate(v)),
            torch.from_numpy(mean_image),
            torch.from_numpy(noise_std_image),
            spatial_compressed_local_projector=u_local_projector,
            device="cpu",
            **trend,
        )
        return compression if motion_corrector is None else (registration, compression)

    def _decompose_movie(
        self,
        dataset,
        row_starts: list[int],
        col_starts: list[int],
        seed: int,
        motion_corrector: RigidMotionCorrector | PiecewiseRigidMotionCorrector | None = None,
    ) -> Generator[
        tuple[wgpu.GPUCommandEncoder, list],
        list[np.ndarray],
        tuple[
            list,
            np.ndarray,
            np.ndarray,
            np.ndarray | None,
            RigidRegistrationArray | PiecewiseRigidRegistrationArray | None,
        ],
    ]:
        """
        The decompositions of the blocks of dataset (see compress), in row groups of consecutive rows of blocks, each in
        parts of consecutive columns of blocks in one buffer binding each (see get_movie_layout), the rows of each part
        in tiles (see TILE_WIDTH). A masknmf RigidRegistrationArray or PiecewiseRigidRegistrationArray of a movie of
        8-bit or 16-bit integers, or with motion_corrector a raw movie, is motion corrected on the GPU
        (MotionCorrection) into int16 values, in motion correction reads of the raw movie (see
        get_motion_correction_reads); other datasets are read as dataset[start:stop, first_row:last_row, :] in float32
        and tiled on the GPU (_write_tiled_movie), one row group at a time. With a detrender, each row group is
        detrended in place. The decompositions weight the pixels with _get_pixel_weighting. A generator of GPU stages
        for _run_stages that returns, per block in masknmf's order, its spatial components, its temporal components
        [k, n_frames] and their roughness sums, the mean and noise std images, with a detrender the coefficients of the
        trend of each pixel [n_pixels, spline_rank], and with motion_corrector masknmf's registration array of
        motion_correct, else None.
        """
        device = pygfx.renderers.wgpu.get_shared().device
        n_frames, height, width = dataset.shape
        block_height, block_width = self._block_shape
        # masknmf limits the components of a block to the number of frames
        max_components = min(self._max_components, n_frames)
        blocks_seed, _, _ = get_seeds(seed)
        # the motion correction, with motion_corrector created once the layout is known
        corrected = motion_corrector is not None or supports_registration(dataset)
        correction = MotionCorrection(dataset) if motion_corrector is None and corrected else None
        value_bytes = 2 if corrected else 4

        # The row groups and their parts, the first column of blocks of each part: in device_memory_gb, or in the GPU
        # memory that the device can allocate less RESERVE_BYTES, measured up to what the largest layout needs. The
        # float32 path holds a row group and the next one. The motion corrected path holds the row groups of a motion
        # correction read, at least one, and the buffers of the motion correction, see get_motion_correction_reads.
        binding_bytes = min(device.limits["max-storage-buffer-binding-size"], device.limits["max-buffer-size"])
        resident_groups = 1 if corrected else 2
        # the blocks are weighted with a pixel weighting or with the shift mask of motion_corrector
        weighted = self._pixel_weighting is not None or motion_corrector is not None

        def get_stage_bytes(n_blocks: int, n_rows: int, n_parts: int, part_width: int) -> int:
            """
            the bytes of a stage (see _get_stage_bytes), with the weights of the pixels of its blocks and with the
            motion correction the bytes of its buffers too
            """
            stage_bytes = self._get_stage_bytes(n_blocks, n_rows, n_parts, part_width)
            if weighted:
                stage_bytes += 4 * n_blocks * self._n_pixels
            return stage_bytes + CORRECTION_BYTES if corrected else stage_bytes

        def get_layout(budget: float) -> tuple[int, int, int, int]:
            """get_movie_layout of the movie in budget bytes"""
            return get_movie_layout(
                row_starts,
                col_starts,
                self._block_shape,
                n_frames,
                value_bytes,
                binding_bytes,
                MAX_MOVIE_PARTS,
                MAX_ROW_GROUP_BYTES,
                budget,
                get_stage_bytes,
                resident_groups,
            )

        def get_row_groups(n_block_rows: int, n_block_cols: int, part_width: int) -> tuple[list, list, list, list]:
            """the rows of blocks and the rows of each row group of a layout, and the bytes of each and of its stage"""
            groups = [
                list(range(k, min(k + n_block_rows, len(row_starts)))) for k in range(0, len(row_starts), n_block_rows)
            ]
            ranges = [(row_starts[rows[0]], row_starts[rows[-1]] + block_height) for rows in groups]
            n_parts = -(-len(col_starts) // n_block_cols)
            row_bytes = value_bytes * get_tiled_width(part_width) * n_frames
            group_bytes = [n_parts * (last - first) * row_bytes for first, last in ranges]
            stage_bytes = [
                get_stage_bytes(len(rows) * len(col_starts), last - first, n_parts, part_width)
                for rows, (first, last) in zip(groups, ranges)
            ]
            return groups, ranges, group_bytes, stage_bytes

        budget_bytes = math.inf if self._device_memory_gb is None else self._device_memory_gb * GIGABYTE
        layout = get_layout(budget_bytes)
        # the largest layout, with the motion correction all row groups in one read
        largest_bytes = layout[3]
        if corrected:
            _, _, group_bytes, stage_bytes = get_row_groups(*layout[:3])
            largest_bytes = sum(group_bytes) + max(stage_bytes)
        available_bytes = measure_device_memory(device, binding_bytes, largest_bytes + RESERVE_BYTES)
        budget_bytes = min(budget_bytes, available_bytes - RESERVE_BYTES)
        n_block_rows, n_block_cols, part_width, _ = get_layout(budget_bytes)
        block_row_groups, row_ranges, group_bytes, stage_bytes = get_row_groups(n_block_rows, n_block_cols, part_width)
        part_block_cols = list(range(0, len(col_starts), n_block_cols))
        part_first_cols = [col_starts[j] for j in part_block_cols]
        # the bytes of a row of all frames of a part in tiles
        part_row_bytes = value_bytes * get_tiled_width(part_width) * n_frames
        # with the motion correction, the row groups of each motion correction read and the parts of the row groups of
        # the current read
        reads = get_motion_correction_reads(group_bytes, stage_bytes, budget_bytes) if corrected else None
        read_parts = {}
        # With motion_corrector, the shifts are estimated in the motion correction read if the movie has one and the
        # buffers of the estimation fit beside it, measured up to what they need; else first, with the buffers of the
        # estimation freed before the reads. The layout does not depend on it.
        registration = None
        if motion_corrector is not None:
            estimation_bytes = motion_corrector.get_estimation_bytes(dataset) if len(reads) == 1 else None
            in_read = False
            if estimation_bytes is not None:
                read_bytes = sum(group_bytes) + max(stage_bytes)
                needed_bytes = read_bytes + estimation_bytes + RESERVE_BYTES
                in_read = (
                    self._device_memory_gb is None or read_bytes + estimation_bytes <= self._device_memory_gb * GIGABYTE
                ) and measure_device_memory(device, binding_bytes, needed_bytes) >= needed_bytes
            if in_read:
                correction = MotionCorrectionWithEstimation(dataset, motion_corrector)
            else:
                registration = motion_corrector.motion_correct(dataset)
                motion_corrector.destroy()
                correction = MotionCorrection(registration)

        mean_image = np.zeros((height, width), dtype=np.float32)
        noise_std_image = np.zeros((height, width), dtype=np.float32)
        trend_coefficients = None
        if self._detrender is not None:
            rank = self._detrender.spline_rank
            rank4 = round_up(rank, 4)
            trend_coefficients = np.zeros((height * width, rank), dtype=np.float32)
        blocks = []
        for i, (block_rows, (first_row, last_row)) in enumerate(zip(block_row_groups, row_ranges)):
            n_rows = last_row - first_row
            if correction is None:
                parts = [self._buffer(f"movie part {p}", n_rows * part_row_bytes) for p in range(len(part_block_cols))]
                self._write_tiled_movie(dataset, first_row, last_row, parts, part_first_cols, part_width)
            else:
                if i not in read_parts:
                    # the motion correction read of the row groups that start with row group i
                    read_groups = next(groups for groups in reads if groups[0] == i)
                    read_parts = {
                        j: [
                            self._buffer(f"movie {k} part {p}", (row_ranges[j][1] - row_ranges[j][0]) * part_row_bytes)
                            for p in range(len(part_block_cols))
                        ]
                        for k, j in enumerate(read_groups)
                    }
                    correction.correct(
                        [(row_ranges[j][0], row_ranges[j][1] - row_ranges[j][0], read_parts[j]) for j in read_groups],
                        part_first_cols,
                        part_width,
                    )
                parts = read_parts[i]
            if i == 0:
                # the weight of each pixel, with motion_corrector from its shifts, which the first read gives
                if isinstance(correction, MotionCorrectionWithEstimation):
                    registration = correction.registration
                pixel_weighting = self._get_pixel_weighting(registration, (height, width))
            n_part_pixels = len(parts) * n_rows * part_width
            pixel_mean = self._buffer("pixel_mean", 4 * n_part_pixels)
            pixel_noise_std = self._buffer("pixel_noise_std", 4 * n_part_pixels)
            # the first pixel of each block in a frame of the rows of the parts, one after the other, and the weights of
            # the pixels of each block
            offsets = np.array(
                [
                    (j // n_block_cols * n_rows + row_starts[k] - first_row) * part_width
                    + col_starts[j]
                    - col_starts[j // n_block_cols * n_block_cols]
                    for k in block_rows
                    for j in range(len(col_starts))
                ]
            )
            weights = None
            if pixel_weighting is not None:
                block_weights = [
                    pixel_weighting[row_starts[k] : row_starts[k] + block_height, j : j + block_width].ravel()
                    for k in block_rows
                    for j in col_starts
                ]
                weights = create_buffer(device, np.stack(block_weights))
            data = BlockData(
                len(offsets),
                False,
                create_buffer(device, offsets.astype(np.uint32)),
                self._create_sketch_dispatches(get_sketch_chunks(offsets, part_width, self._block_shape, False)),
                parts,
                pixel_mean,
                pixel_noise_std,
                part_width,
                n_rows,
                correction is not None,
                # the detrended int16 values have no offset
                0.0 if correction is None or self._detrender is not None else correction.offset,
                weights,
            )
            encoder = self._new_encoder()
            if self._detrender is not None:
                coefficients = self._buffer("trend_coefficients", 4 * n_part_pixels * rank4)
                for p, part in enumerate(parts):
                    self._detrender.encode(
                        encoder,
                        part,
                        n_rows * part_width,
                        tiled_width=part_width,
                        coefficients=coefficients,
                        coefficients_offset=p * n_rows * part_width,
                        int16_values=correction is not None,
                        offset=0.0 if correction is None else correction.offset,
                    )
            self._encode_pixel_statistics(encoder, data)
            self._submit(encoder)
            # the first column of each part in the field of view and its columns in it
            part_columns = [(col_starts[j], min(part_width, width - col_starts[j])) for j in part_block_cols]
            if self._detrender is not None:
                part_coefficients = read_buffer(coefficients, np.float32, (len(parts), n_rows, part_width, rank4))
                image_coefficients = trend_coefficients.reshape(height, width, rank)
                for p, (first_col, n_cols) in enumerate(part_columns):
                    image_coefficients[first_row:last_row, first_col : first_col + n_cols] = part_coefficients[
                        p, :, :n_cols, :rank
                    ]
            decomposition = yield from self._decompose_blocks(
                "movie", data, max_components, blocks_seed, block_rows[0] * len(col_starts)
            )
            part_means = read_buffer(pixel_mean, np.float32, (len(parts), n_rows, part_width))
            part_noise_stds = read_buffer(pixel_noise_std, np.float32, (len(parts), n_rows, part_width))
            for p, (first_col, n_cols) in enumerate(part_columns):
                mean_image[first_row:last_row, first_col : first_col + n_cols] = part_means[p, :, :n_cols]
                noise_std_image[first_row:last_row, first_col : first_col + n_cols] = part_noise_stds[p, :, :n_cols]
            temporal = read_buffer(
                decomposition.temporal,
                np.float32,
                (len(offsets), decomposition.rows_per_block, self._n_frames_padded),
            )
            blocks.extend(zip(decomposition.spatial, temporal[:, :, :n_frames], decomposition.roughness_sums))
        return blocks, mean_image, noise_std_image, trend_coefficients, registration

    def _get_pixel_weighting(self, registration, fov_shape: tuple[int, int]) -> np.ndarray | None:
        """
        The weight of each pixel of fov_shape: the pixel weighting, with registration, masknmf's registration array of
        the motion_corrector of compress, times masknmf's shift mask of its shifts (construct_moco_template), as
        masknmf's pipelines weight the compression after their motion correction. None without both.
        """
        if registration is None:
            return self._pixel_weighting
        mask = construct_moco_template(registration.shifts.cpu().numpy(), fov_shape).astype(np.float32)
        return mask if self._pixel_weighting is None else self._pixel_weighting * mask

    def _select_components(self, spatial: np.ndarray, sums: np.ndarray, thresholds: tuple[float, float]) -> np.ndarray:
        """
        masknmf's rank selection of the components of a block (blockwise_decomposition_with_rank_selection): those whose
        spatial and temporal roughness statistics are below the thresholds, up to the first max_consecutive_failures
        ones that are not, as filter_by_failures keeps them, whose temporal and spatial std are above 1e-6. Returns the
        indices of the kept components.
        """
        k = spatial.shape[1]
        spatial = spatial.astype(np.float32)
        decisions = (get_spatial_roughness(spatial.astype(np.float64), self._block_shape) < thresholds[0]) & (
            get_temporal_roughness(sums[:k], self._n_frames) < thresholds[1]
        )
        decisions = filter_by_failures(torch.from_numpy(decisions), self._max_consecutive_failures).numpy()
        temporal_std = np.sqrt(sums[:k, 3] / (self._n_frames - 1))
        spatial_std = spatial.std(axis=0, ddof=1)
        return np.flatnonzero(decisions & (temporal_std > 1e-6) & (spatial_std > 1e-6))

    def _get_roughness_statistics(
        self, seed: int
    ) -> Generator[tuple[wgpu.GPUCommandEncoder, list], list[np.ndarray], tuple[np.ndarray, np.ndarray]]:
        """
        masknmf's threshold_heuristic up to its percentiles: the spatial and temporal roughness statistics of the rank 1
        decompositions of N_SIMULATIONS blocks of standard normal noise of all frames, from the seeds of get_seeds. A
        generator of GPU stages for _run_stages.
        """
        device = pygfx.renderers.wgpu.get_shared().device
        _, omega_seed, noise_seeds = get_seeds(seed)
        unused = self._buffer("unused", 16)
        data = BlockData(
            N_SIMULATIONS,
            True,
            create_buffer(device, noise_seeds.astype(np.uint32)),
            self._create_sketch_dispatches(
                get_sketch_chunks(noise_seeds, self._block_shape[1], self._block_shape, True)
            ),
            [unused],
            unused,
            unused,
            self._block_shape[1],
            self._block_shape[0],
        )
        decomposition = yield from self._decompose_blocks("simulation", data, 1, omega_seed)
        spatial = get_spatial_roughness(np.concatenate(decomposition.spatial, axis=1), self._block_shape)
        component_sums = [sums[: s.shape[1]] for s, sums in zip(decomposition.spatial, decomposition.roughness_sums)]
        temporal = get_temporal_roughness(np.concatenate(component_sums), self._n_frames)
        return spatial, temporal

    def _decompose_blocks(
        self, key: str, data: BlockData, rank: int, seed: int, first_block: int = 0
    ) -> Generator[tuple[wgpu.GPUCommandEncoder, list], list[np.ndarray], BlockDecomposition]:
        """
        masknmf's blockwise_decomposition (singlepass, without averaging, frame weighting and denoisers) of the blocks
        of data, with the random matrices of its truncated_random_svd drawn from seed, those of the blocks first_block:
        of a larger batch, on the GPU in float32 in one stage: the sketch and its QR (block_qr.wgsl) with masknmf's
        N_POWER_ITERATIONS power iterations, B = Q^T Y and its Gram matrices, through which the SVD of B and the PCA of
        its temporal projection with masknmf's float32 cutoff give the temporal basis tb (block_pca.wgsl), and the
        spatial basis S = Y tb^T, whose SVD gives the spatial components and the temporal components (block_svd.wgsl).
        With data.weights, the diagonal matrix W of the weights of each block: masknmf takes the truncated SVD of W Y,
        from the QR of the sketch W Z, which block_qr.wgsl writes as W Q, whose products with Y are those of W Y; and
        the basis of W S with the final projection of Y (block_svd.wgsl).

        A generator of GPU stages for _run_stages: each step records the commands of a stage, yields them with the
        buffers to read after them, as (buffer, dtype, shape), and is sent their contents.
        """
        device = pygfx.renderers.wgpu.get_shared().device
        n, n_pixels, n_frames, n_frames_padded = data.n_blocks, self._n_pixels, self._n_frames, self._n_frames_padded
        n_sketch = rank + N_OVERSAMPLES
        k4, r4 = -(-n_sketch // 4), -(-rank // 4)
        kp, rp = 4 * k4, 4 * r4
        if n_pixels > 1024 or rank > 24:
            raise ValueError(
                f"block_qr.wgsl and block_svd.wgsl take blocks of at most 1024 pixels and ranks of at most 24, not "
                f"{n_pixels} pixels and rank {rank}"
            )

        # the sketch Z = Y Omega with Omega [n_frames, n_sketch] of each block (masknmf's randn), stored transposed, and
        # the Q of its QR
        encoder = self._new_encoder()
        omega = self._buffer(f"omega {key}", 4 * n * kp * n_frames_padded)
        self._encode_normal(encoder, key, omega, n * kp, seed, first_block * kp)
        z = self._buffer(f"z {key}", 4 * n * n_pixels * kp)
        self._encode_block_products(encoder, "block_sketch", key, data, omega, k4, z)
        w_q = self._buffer(f"w_q {key}", 4 * n * n_pixels * kp)
        self._encode_block_qr(encoder, key, z, w_q, n, n_sketch, k4, data.weights)

        # masknmf's power iterations: Omega replaced by the Q of the QR of B^T = Y^T Q (the TSQR of block_qr.wgsl), then
        # Q by the Q of the QR of Y times it; b holds B, the row after its blocks is ones, for the PCA's offsets in
        # rows_combination
        b = self._buffer(f"b {key}", 4 * (n * kp + 1) * n_frames_padded)
        ones = np.zeros(n_frames_padded, dtype=np.float32)
        ones[:n_frames] = 1.0
        device.queue.write_buffer(b, 4 * n * kp * n_frames_padded, ones)
        encoder.clear_buffer(b, 0, 4 * n * kp * n_frames_padded)
        for _ in range(N_POWER_ITERATIONS):
            self._encode_block_products(encoder, "block_projection", key, data, w_q, k4, b)
            self._encode_tsqr(encoder, key, b, n, n_sketch, k4)
            self._encode_block_products(encoder, "block_sketch", key, data, b, k4, z)
            self._encode_block_qr(encoder, key, z, w_q, n, n_sketch, k4, data.weights)

        # B = Q^T Y, its Gram matrices and the sums of its rows
        gram_b = self._buffer(f"gram_b {key}", 4 * n * kp * kp)
        sums_b = self._buffer(f"sums_b {key}", 4 * n * kp)
        self._encode_block_products(encoder, "block_projection", key, data, w_q, k4, b)
        self._encode_block_gram(encoder, f"b {key}", b, n, kp, gram_b)
        self._encode_row_sums(encoder, f"b {key}", b, n_frames_padded, 0, n_frames, sums_b, n * kp)

        # the coefficients of tb and its rows of each block (masknmf's SVD of B and PCA of its temporal projection),
        # then tb and S = Y tb^T
        values_tb = self._buffer(f"values_tb {key}", 4 * n * rp * (kp + 1))
        rows_tb = self._buffer(f"rows_tb {key}", 4 * n)
        self._encode_block_pca(encoder, key, gram_b, sums_b, values_tb, rows_tb, n, rank)
        tb = self._buffer(f"tb {key}", 4 * n * rp * n_frames_padded)
        s = self._buffer(f"s {key}", 4 * n * n_pixels * rp)
        row_ptr, cols = self._get_block_csr(n, rp, kp, n * kp)
        self._encode_rows_combination(encoder, f"tb {key}", row_ptr, cols, values_tb, b, tb, n * rp)
        self._encode_block_products(encoder, "block_sketch", f"tb {key}", data, tb, r4, s)

        # the spatial components, the coefficients of the temporal components and their number of each block (masknmf's
        # orthonormal basis of S and final projection onto tb), then the temporal components and the sums of their
        # roughness
        spatial = self._buffer(f"spatial {key}", 4 * n * n_pixels * rp)
        values_temporal = self._buffer(f"values_temporal {key}", 4 * n * rp * rp)
        n_components = self._buffer(f"n_components {key}", 4 * n)
        self._encode_block_svd(encoder, key, s, rows_tb, spatial, values_temporal, n_components, n, rp, data.weights)
        temporal = self._buffer(f"temporal {key}", 4 * n * rp * n_frames_padded)
        sums = self._buffer(f"roughness {key}", 16 * n * rp)
        row_ptr, cols = self._get_block_csr(n, rp, rp)
        self._encode_rows_combination(encoder, f"temporal {key}", row_ptr, cols, values_temporal, tb, temporal, n * rp)
        self._encode_row_roughness(encoder, f"temporal {key}", temporal, n * rp, sums)
        spatial, n_components, roughness_sums = yield encoder, [
            (spatial, np.float32, (n, n_pixels, rp)),
            (n_components, np.uint32, (n,)),
            (sums, np.float32, (n, rp, 4)),
        ]
        # one component of zeros for a block that masknmf leaves empty
        spatial = [
            components[:, :k].astype(np.float64) if k > 0 else np.zeros((n_pixels, 1))
            for components, k in zip(spatial, n_components)
        ]
        return BlockDecomposition(spatial, temporal, rp, roughness_sums.astype(np.float64))

    def _run_stages(self, generators: list[Generator]) -> list:
        """
        Runs generators of GPU stages (see _decompose_blocks) together and returns what they return. In each round,
        every generator still running continues from the contents of its buffers and records its next stage, which is
        submitted at once, then the buffers of all of them are read: a round waits for the GPU once, and the CPU work of
        a generator overlaps the GPU work of those before it.
        """
        contents = dict.fromkeys(range(len(generators)))
        reads = {}
        results = {}
        while contents:
            for i in list(contents):
                try:
                    encoder, reads[i] = generators[i].send(contents[i])
                except StopIteration as stop:
                    results[i] = stop.value
                    del contents[i]
                    continue
                self._submit(encoder)
            for i in contents:
                contents[i] = [read_buffer(*read) for read in reads[i]]
        return [results[i] for i in range(len(generators))]

    def _create_sketch_dispatches(self, chunks: np.ndarray) -> list[tuple[wgpu.GPUBuffer, int]]:
        """the chunks of get_sketch_chunks in a buffer for each dispatch of block_sketch, with their number"""
        device = pygfx.renderers.wgpu.get_shared().device
        dispatches = get_sketch_dispatches(chunks, self._n_frames_padded)
        return [(create_buffer(device, dispatch), len(dispatch)) for dispatch in dispatches]

    def _block_shader(self, entry_point: str, key: str) -> ComputeShader:
        """one shader of block_products.wgsl per entry point and key"""
        if (entry_point, key) not in self._shaders:
            self._shaders[(entry_point, key)] = load_shader("block_products.wgsl", entry_point, random=True)
        return self._shaders[(entry_point, key)]

    def _encode_block_products(
        self,
        encoder: wgpu.GPUCommandEncoder,
        entry_point: str,
        key: str,
        data: BlockData,
        w: wgpu.GPUBuffer,
        n_columns4: int,
        out: wgpu.GPUBuffer,
    ):
        """
        out of block_sketch or block_projection of block_products.wgsl for the blocks of data and w, of
        noise_projection for the projection of noise. block_sketch runs in the dispatches of data.chunks, each one
        followed by sketch_split_sums, which adds its split sums into out
        """
        if entry_point == "block_projection" and data.noise:
            entry_point = "noise_projection"
        shader = self._block_shader(entry_point, key)
        # the parts of the movie in bindings 0 and 8:, the first part again in those beyond them
        parts = data.movie + [data.movie[0]] * (MAX_MOVIE_PARTS - len(data.movie))
        movie = {0: parts[0], 1: data.pixel_mean, 2: data.pixel_noise_std}
        movie.update({7 + p: part for p, part in enumerate(parts[1:], start=1)})
        constants = {
            "noise": data.noise,
            "int16_values": data.int16_values,
            "offset": data.offset,
            "block_height": self._block_shape[0],
            "block_width": self._block_shape[1],
            "frame_width": data.frame_width,
            "n_frames": self._n_frames,
            "n_frames_padded": self._n_frames_padded,
            "n_columns4": n_columns4,
            "n_parts": len(data.movie),
            "part_words": data.n_rows
            * get_tiled_width(data.frame_width)
            * self._n_frames
            // (2 if data.int16_values else 1),
        }
        if entry_point == "block_sketch":
            sums = self._block_shader("sketch_split_sums", key)
            chunk_bytes = get_chunk_split_bytes(self._n_frames_padded)
            split_sums = self._buffer("split_sums", max(n for _, n in data.chunks) * chunk_bytes)
            constants["prefetch_words"] = get_kernel_config().block_sketch_prefetch
            for chunks, n_chunks in data.chunks:
                resources = {**movie, 3: data.block_offsets, 4: w, 7: chunks, 15: split_sums}
                set_constants_and_resources(shader, constants, resources)
                shader.encode(encoder, n_chunks, -(-self._n_frames_padded // 1024))
                set_constants_and_resources(sums, constants, {5: out, 7: chunks, 15: split_sums})
                sums.encode(encoder, n_chunks, 2 * n_columns4)
            return
        if entry_point == "block_projection":
            resources = {**movie, 6: out}
            grid = (data.n_blocks, -(-self._n_frames // 512))
            constants["prefetch_rows"] = get_kernel_config().block_projection_prefetch
        else:
            resources = {6: out}
            grid = (-(-self._n_frames // 512), data.n_blocks)
        set_constants_and_resources(shader, constants, {**resources, 3: data.block_offsets, 4: w})
        shader.encode(encoder, *grid)

    def _encode_normal(
        self,
        encoder: wgpu.GPUCommandEncoder,
        key: str,
        out: wgpu.GPUBuffer,
        n_rows: int,
        seed: int,
        first_row: int,
    ):
        """
        out [n_rows, n_frames_padded] standard normal from seed, the rows first_row: of a larger matrix, 0 beyond the
        frames, see normal.wgsl
        """
        n_frames_padded = self._n_frames_padded
        shader = self._shader("normal", key, random=True)
        set_constants_and_resources(
            shader,
            {
                "n_rows": n_rows,
                "n_cols": n_frames_padded,
                "n_used": n_rows,
                "n_cols_used": self._n_frames,
                "first_row": first_row,
            },
            {0: out},
        )
        shader.set_uniform(1, np.array([seed], dtype=np.uint32))
        shader.encode(encoder, *dispatch_grid(-(-n_rows * n_frames_padded // 256)))

    def _encode_block_gram(
        self,
        encoder: wgpu.GPUCommandEncoder,
        key: str,
        x: wgpu.GPUBuffer,
        n_blocks: int,
        n_rows: int,
        out: wgpu.GPUBuffer,
    ):
        """
        out [n_blocks, n_rows, n_rows] = X_i X_i^T for the blocks X_i of n_rows rows of x [n_blocks n_rows,
        n_frames_padded], see cell_gram.wgsl
        """
        device = pygfx.renderers.wgpu.get_shared().device
        n_frames_padded = self._n_frames_padded
        if (n_blocks, n_rows) not in self._gram_structures:
            self._gram_structures[(n_blocks, n_rows)] = (
                create_buffer(device, (np.arange(n_blocks + 1) * n_rows).astype(np.uint32)),
                create_buffer(device, np.arange(n_blocks * n_rows, dtype=np.uint32)),
                create_buffer(device, (np.arange(n_blocks) * n_rows * n_rows).astype(np.uint32)),
            )
        row_ptr, rows, gram_ptr = self._gram_structures[(n_blocks, n_rows)]
        shader = self._shader("cell_gram", key)
        set_constants_and_resources(
            shader,
            {
                "max_cell_cols": n_rows,
                "n_k": n_frames_padded,
                "k_stride4": n_frames_padded // 4,
                "symmetric": True,
                "accumulate": False,
                "alpha": 1.0,
            },
            {0: row_ptr, 1: rows, 2: gram_ptr, 3: x, 4: x, 5: out},
        )
        nb = n_rows // 4
        shader.encode(encoder, n_blocks, -(-(nb * (nb + 1) // 2) // 256))

    def _encode_rows_combination(
        self,
        encoder: wgpu.GPUCommandEncoder,
        key: str,
        row_ptr: wgpu.GPUBuffer,
        cols: wgpu.GPUBuffer,
        values: wgpu.GPUBuffer,
        rows: wgpu.GPUBuffer,
        out: wgpu.GPUBuffer,
        n_out_rows: int,
    ):
        """
        out [n_out_rows, n_frames_padded] = the sparse matrix (row_ptr, cols, values) times the rows, see
        rows_combination.wgsl
        """
        n4 = self._n_frames_padded // 4
        shader = self._shader("rows_combination", key)
        set_constants_and_resources(
            shader,
            {"n4": n4},
            {
                0: row_ptr,
                1: cols,
                2: values,
                3: rows,
                4: self._buffer("zeros", 16 * n_out_rows * n4),
                5: out,
            },
        )
        shader.encode(encoder, -(-n4 // 256), n_out_rows)

    def _get_block_csr(
        self, n_blocks: int, rows_out: int, rows_in: int, ones_row: int | None = None
    ) -> tuple[wgpu.GPUBuffer, wgpu.GPUBuffer]:
        """
        (row_ptr, cols) of rows_combination.wgsl for blocks of rows: rows_out rows per block of out, each with the
        rows_in rows of its block of the input, then the row of ones ones_row if given. The values are the coefficients
        that block_pca.wgsl and block_svd.wgsl write.
        """
        if (n_blocks, rows_out, rows_in, ones_row) not in self._block_csrs:
            device = pygfx.renderers.wgpu.get_shared().device
            cols = np.broadcast_to(
                np.arange(n_blocks)[:, None, None] * rows_in + np.arange(rows_in), (n_blocks, rows_out, rows_in)
            )
            if ones_row is not None:
                cols = np.concatenate([cols, np.full((n_blocks, rows_out, 1), ones_row)], axis=2)
            row_ptr = np.arange(n_blocks * rows_out + 1) * cols.shape[2]
            self._block_csrs[(n_blocks, rows_out, rows_in, ones_row)] = (
                create_buffer(device, row_ptr.astype(np.uint32)),
                create_buffer(device, np.ascontiguousarray(cols, dtype=np.uint32)),
            )
        return self._block_csrs[(n_blocks, rows_out, rows_in, ones_row)]

    def _encode_block_qr(
        self,
        encoder: wgpu.GPUCommandEncoder,
        key: str,
        z: wgpu.GPUBuffer,
        q: wgpu.GPUBuffer,
        n_blocks: int,
        n_columns: int,
        n_columns4: int,
        weights: wgpu.GPUBuffer | None = None,
    ):
        """
        q = Q of the reduced QR of the first n_columns columns of each block of z [n_blocks, n_pixels, 4 n_columns4],
        with weights [n_blocks, n_pixels] the Q of the weighted rows times the weights, see block_qr.wgsl
        """
        shader = self._shader("block_qr", key)
        constants = {
            "n_pixels": self._n_pixels,
            "n_columns": n_columns,
            "n_columns4": n_columns4,
            "weighted": weights is not None,
        }
        set_constants_and_resources(
            shader, constants, {0: z, 1: q, 4: self._buffer("unused", 16) if weights is None else weights}
        )
        shader.encode(encoder, *dispatch_grid(n_blocks))

    def _encode_tsqr(
        self,
        encoder: wgpu.GPUCommandEncoder,
        key: str,
        b: wgpu.GPUBuffer,
        n_blocks: int,
        n_columns: int,
        n_columns4: int,
    ):
        """
        The first n_columns rows of each block of b [n_blocks 4 n_columns4, n_frames_padded], B^T [n_frames, n_columns]
        transposed, replaced by the Q of the reduced QR of B^T, by a tree of QR decompositions (get_tsqr_levels), see
        block_qr.wgsl
        """
        levels = get_tsqr_levels(self._n_frames, n_columns)
        # the vec4s of an entry of a level of r, then the first vec4 of each level
        entry = n_columns * n_columns4
        offsets = [n_blocks * entry * sum(levels[:i]) for i in range(len(levels) + 1)]
        r = self._buffer(f"r {key}", 16 * offsets[-1])
        columns = {"n_columns": n_columns, "n_columns4": n_columns4, "n_blocks": n_blocks}
        leaves = {"n_frames": self._n_frames, "n_frames_padded": self._n_frames_padded, "n_leaves": levels[0]}
        fan_in = QR_MAX_ROWS // n_columns

        shader = self._shader("block_qr", key, entry_point="tsqr_leaves")
        set_constants_and_resources(shader, {**columns, **leaves}, {2: b, 3: r})
        shader.encode(encoder, *dispatch_grid(n_blocks * levels[0]))
        for i in range(1, len(levels)):
            shader = self._shader("block_qr", (key, i), entry_point="tsqr_nodes")
            nodes = {
                "n_children": levels[i - 1],
                "n_parents": levels[i],
                "children_offset": offsets[i - 1],
                "parents_offset": offsets[i],
                "fan_in": fan_in,
            }
            set_constants_and_resources(shader, {**columns, **nodes}, {3: r})
            shader.encode(encoder, *dispatch_grid(n_blocks * levels[i]))
        # the blocks of the Q of the parents from the level below the root down, then the leaves
        for i in range(len(levels) - 3, -1, -1):
            shader = self._shader("block_qr", (key, i), entry_point="tsqr_apply_nodes")
            nodes = {
                "n_children": levels[i],
                "n_parents": levels[i + 1],
                "children_offset": offsets[i],
                "parents_offset": offsets[i + 1],
                "fan_in": fan_in,
            }
            set_constants_and_resources(shader, {**columns, **nodes}, {3: r})
            shader.encode(encoder, *dispatch_grid(-(-n_blocks * levels[i] * n_columns // 256)))
        if len(levels) > 1:
            shader = self._shader("block_qr", key, entry_point="tsqr_apply_leaves")
            set_constants_and_resources(shader, {**columns, **leaves}, {2: b, 3: r})
            shader.encode(encoder, *dispatch_grid(n_blocks * levels[0]))

    def _encode_block_pca(
        self,
        encoder: wgpu.GPUCommandEncoder,
        key: str,
        gram: wgpu.GPUBuffer,
        sums: wgpu.GPUBuffer,
        values: wgpu.GPUBuffer,
        rows_tb: wgpu.GPUBuffer,
        n_blocks: int,
        rank: int,
    ):
        """
        values, the coefficients of tb for _get_block_csr's (row_ptr, cols), and rows_tb, its rows of each block, from
        the Gram matrices of each block's rows of B gram [n_blocks, kp, kp] and their sums, see block_pca.wgsl
        """
        n_sketch = rank + N_OVERSAMPLES
        shader = self._shader("block_pca", key)
        set_constants_and_resources(
            shader,
            {
                "n_sketch": n_sketch,
                "n_rows_in": 4 * -(-n_sketch // 4),
                "rank": rank,
                "n_rows_out": 4 * -(-rank // 4),
                "n_frames": self._n_frames,
            },
            {0: gram, 1: sums, 2: values, 3: rows_tb},
        )
        shader.encode(encoder, *dispatch_grid(n_blocks))

    def _encode_block_svd(
        self,
        encoder: wgpu.GPUCommandEncoder,
        key: str,
        s: wgpu.GPUBuffer,
        rows_tb: wgpu.GPUBuffer,
        spatial: wgpu.GPUBuffer,
        values: wgpu.GPUBuffer,
        n_components: wgpu.GPUBuffer,
        n_blocks: int,
        n_rows: int,
        weights: wgpu.GPUBuffer | None = None,
    ):
        """
        spatial [n_blocks, n_pixels, n_rows], the spatial components of each block, values, the coefficients of its
        temporal components for _get_block_csr's (row_ptr, cols), and n_components, their number, from S [n_blocks,
        n_pixels, n_rows] and the rows of tb of each block, with weights [n_blocks, n_pixels] from the basis of the
        weighted S, see block_svd.wgsl
        """
        shader = self._shader("block_svd", key)
        constants = {"n_pixels": self._n_pixels, "n_rows": n_rows}
        # the pairs of columns summed at once, as many as the workgroup memory of the device holds
        constants["pair_batch"] = get_fitting_constant("block_svd.wgsl", constants, "pair_batch", range(12, 0, -1))
        constants["weighted"] = weights is not None
        resources = {0: s, 1: rows_tb, 2: spatial, 3: values, 4: n_components}
        set_constants_and_resources(
            shader, constants, {**resources, 5: self._buffer("unused", 16) if weights is None else weights}
        )
        shader.encode(encoder, *dispatch_grid(n_blocks))

    def _encode_row_roughness(
        self, encoder: wgpu.GPUCommandEncoder, key: str, x: wgpu.GPUBuffer, n_rows: int, out: wgpu.GPUBuffer
    ):
        """out [n_rows, 4] the sums of the temporal roughness and std of the rows of x, see row_roughness.wgsl"""
        shader = self._shader("row_roughness", key, reductions=True)
        set_constants_and_resources(
            shader,
            {"n_rows": n_rows, "n_frames": self._n_frames, "n_frames_padded": self._n_frames_padded},
            {0: x, 1: out},
        )
        shader.encode(encoder, *dispatch_grid(n_rows))

    def _encode_pixel_statistics(self, encoder: wgpu.GPUCommandEncoder, data: BlockData):
        """the mean and the noise std of the pixels of a frame of data's movie, part by part, see pixel_statistics.wgsl"""
        n_part_pixels = data.n_rows * data.frame_width
        for p, part in enumerate(data.movie):
            # one shader per part, whose first pixel differs
            shader = self._shader("pixel_statistics", p)
            set_constants_and_resources(
                shader,
                {
                    "width": data.frame_width,
                    "n_rows": data.n_rows,
                    "n_frames": self._n_frames,
                    "compute_normalizer": self._compute_normalizer,
                    "int16_values": data.int16_values,
                    "offset": data.offset,
                    "first_pixel": p * n_part_pixels,
                },
                {0: part, 1: data.pixel_mean, 2: data.pixel_noise_std},
            )
            shader.encode(encoder, *dispatch_grid(-(-n_part_pixels // 256)))

    def _write_tiled_movie(
        self,
        dataset,
        first_row: int,
        last_row: int,
        parts: list[wgpu.GPUBuffer],
        part_first_cols: list[int],
        part_width: int,
        chunk_frames: int = 64,
    ):
        """
        The rows first_row:last_row of dataset in float32 into parts of part_width columns from the columns
        part_first_cols in tiles (see TILE_WIDTH), read as dataset[start:stop, first_row:last_row, :], uploaded and tiled
        (tile_frames.wgsl) chunk_frames frames at a time, without waiting for the GPU
        """
        device = pygfx.renderers.wgpu.get_shared().device
        n_frames, _, width = dataset.shape
        n_rows = last_row - first_row
        for start in range(0, n_frames, chunk_frames):
            stop = min(start + chunk_frames, n_frames)
            frames = dataset[start:stop, first_row:last_row, :]
            if isinstance(frames, torch.Tensor):
                frames = frames.cpu().numpy()
            frames = np.ascontiguousarray(frames, dtype=np.float32)
            chunk = self._buffer("frames", frames.nbytes)
            device.queue.write_buffer(chunk, 0, frames)
            encoder = self._new_encoder()
            for p, (part, first_col) in enumerate(zip(parts, part_first_cols)):
                # one shader per part, whose first column differs
                shader = self._shader("tile_frames", p)
                set_constants_and_resources(
                    shader,
                    {
                        "width": part_width,
                        "source_width": width,
                        "first_column": first_col,
                        "n_rows": n_rows,
                        "n_frames": n_frames,
                    },
                    {0: chunk, 1: part},
                )
                shader.set_uniform(2, np.array([stop - start, start, 0, 0], dtype=np.uint32))
                shader.encode(encoder, *dispatch_grid(-(-(stop - start) * n_rows * part_width // 256)))
            self._submit(encoder)
