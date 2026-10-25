"""
masknmf's compression of a motion corrected movie (CompressStrategy, pmd_decomposition) on the GPU, see Compressor
"""

import itertools
import math
from collections.abc import Generator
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

from ._spmv import ComputeShader
from ._detrend import SplineDetrender
from ._motion_correction import MotionCorrection, get_tiled_width, supports_registration
from ._hals import (
    GPUComputation,
    create_buffer,
    dispatch_grid,
    load_shader,
    read_buffer,
    round_up,
    set_constants_and_resources,
)

# masknmf's num_oversamples of truncated_random_svd and iters of threshold_heuristic
N_OVERSAMPLES = 5
N_SIMULATIONS = 250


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


def get_csr(
    coefficients: list[np.ndarray | None],
    in_rows: int,
    out_rows: int,
    offsets: list[np.ndarray] | None = None,
    ones_row: int = 0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    (row_ptr, cols, values) of rows_combination.wgsl for blocks of rows: row j < k of block i of out is the sum over
    l < m of coefficients[i][j, l] times row l of block i of the input, plus offsets[i][j] times the row of ones
    ones_row. in_rows and out_rows are the rows per block of the input and of out, None for a block without rows.
    """
    counts = np.zeros(len(coefficients) * out_rows, dtype=np.int64)
    cols = [np.zeros(0, dtype=np.int64)]
    values = [np.zeros(0)]
    for i, c in enumerate(coefficients):
        if c is None:
            continue
        k, m = c.shape
        block_cols = np.broadcast_to(i * in_rows + np.arange(m), (k, m))
        block_values = c
        if offsets is not None:
            block_cols = np.concatenate([block_cols, np.full((k, 1), ones_row)], axis=1)
            block_values = np.concatenate([c, offsets[i][:, None]], axis=1)
        counts[i * out_rows : i * out_rows + k] = block_cols.shape[1]
        cols.append(block_cols.ravel())
        values.append(block_values.ravel())
    row_ptr = np.concatenate([[0], np.cumsum(counts)])
    return row_ptr.astype(np.uint32), np.concatenate(cols).astype(np.uint32), np.concatenate(values).astype(np.float32)


def get_sketch_chunks(
    block_offsets: np.ndarray, frame_width: int, block_shape: tuple[int, int], noise: bool
) -> np.ndarray:
    """
    The chunks of 256 pixels of the blocks of block_products.wgsl's block_sketch, one per workgroup: the block and the
    first pixel in it, [n_chunks, 2] uint32. Ordered by the row of their first pixel in the movie and then by column,
    block_offsets the offset of each block's first pixel in a frame, so that the workgroups that read the same pixels
    run together; with noise in the order of the blocks.
    """
    n_pixels = block_shape[0] * block_shape[1]
    first_pixels = np.arange(0, n_pixels, 256)
    blocks = np.repeat(np.arange(len(block_offsets)), len(first_pixels))
    pixels = np.tile(first_pixels, len(block_offsets))
    if not noise:
        rows = block_offsets[blocks] // frame_width + pixels // block_shape[1]
        order = np.lexsort((block_offsets[blocks] % frame_width, rows))
        blocks, pixels = blocks[order], pixels[order]
    return np.stack([blocks, pixels], axis=1).astype(np.uint32)


@dataclass
class BlockData:
    """
    The data of a batch of blocks for block_products.wgsl: the rows first_row:last_row of the movie in tiles (see
    TILE_WIDTH), float32 values or with int16_values int16 values two per u32 to which offset is added, with the mean
    and noise std of its pixels [n_rows, frame_width], and the offset of each block's first pixel in a frame of movie;
    or with noise the seed of each block. The chunks of block_sketch, see get_sketch_chunks.
    """

    n_blocks: int
    noise: bool
    block_offsets: wgpu.GPUBuffer
    chunks: wgpu.GPUBuffer
    movie: wgpu.GPUBuffer
    pixel_mean: wgpu.GPUBuffer
    pixel_noise_std: wgpu.GPUBuffer
    frame_width: int
    n_rows: int
    int16_values: bool = False
    offset: float = 0.0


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
    with the parameters of CompressStrategy without spatial or temporal averaging, pixel or frame weighting or
    denoisers, of all frames. The random matrices are drawn on the GPU (see get_seeds).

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

    detrender: SplineDetrender, optional
        masknmf's detrender: the traces of the pixels are detrended before the decompositions of the blocks, the trend
        is the CompressionArray's spatial_trend_basis and temporal_trend_basis, its mean is in the mean image. Not with
        the int16 values of the GPU motion correction (see compress)

    """

    def __init__(
        self,
        block_sizes: tuple[int, int] = (32, 32),
        max_components: int = 20,
        sim_conf: int = 5,
        max_consecutive_failures: int = 1,
        compute_normalizer: bool = True,
        detrender: SplineDetrender | None = None,
    ):
        super().__init__()
        self._block_sizes = block_sizes
        self._max_components = max_components
        self._sim_conf = sim_conf
        self._max_consecutive_failures = max_consecutive_failures
        self._compute_normalizer = compute_normalizer
        self._detrender = detrender

        # the frames of the movie and the shape of its blocks, see _set_movie_shape
        self._n_frames = None
        self._n_frames_padded = None
        self._block_shape = None
        # the structure of cell_gram.wgsl for the Gram matrices of blocks of rows, per (n_blocks, rows per block)
        self._gram_structures = {}

    def _set_movie_shape(self, n_frames: int, fov_shape: tuple[int, int]):
        """the frames of a movie and the shape of its blocks, masknmf's block sizes truncated to the field of view"""
        self._n_frames = n_frames
        self._n_frames_padded = round_up(n_frames, 4)
        self._block_shape = tuple(update_block_sizes(self._block_sizes, fov_shape))

    @property
    def _n_pixels(self) -> int:
        return self._block_shape[0] * self._block_shape[1]

    def compress(self, dataset, seed: int = 0) -> CompressionArray:
        """
        masknmf's pmd_decomposition of dataset, an array-like of the motion corrected movie [n_frames, height, width],
        with the random matrices drawn from seed (see get_seeds). The movie is read in groups of rows of blocks, or for a
        masknmf RigidRegistrationArray or PiecewiseRigidRegistrationArray of an int16 or uint16 movie motion corrected
        on the GPU into int16 values (see _decompose_movie).

        Returns masknmf's CompressionArray of U, V, the mean image, the noise std image (noise_variance_image) and
        u_local_projector (spatial_compressed_local_projector), with a detrender also spatial_trend_basis and
        temporal_trend_basis
        """
        n_frames, height, width = dataset.shape
        if self._detrender is not None and supports_registration(dataset):
            raise ValueError(
                "the detrender is not ported for the int16 values of the GPU motion correction, pass the motion "
                "corrected movie as an array"
            )
        if self._detrender is not None and self._detrender.basis.shape[0] != n_frames:
            raise ValueError(f"the detrender is for {self._detrender.basis.shape[0]} frames, not {n_frames}")
        check_fov_size((height, width))
        self._set_movie_shape(n_frames, (height, width))
        block_height, block_width = self._block_shape
        if block_width > 64:
            raise ValueError(f"block_products.wgsl reads rows of at most 64 pixels of a block, not {block_width}")
        row_starts = get_block_starts(height, block_height)
        col_starts = get_block_starts(width, block_width)

        # the roughness statistics of the simulated blocks and the decompositions of the blocks of the movie, their GPU
        # stages submitted together
        stages = self._run_stages(
            [self._get_roughness_statistics(seed), self._decompose_movie(dataset, row_starts, col_starts, seed)]
        )
        (spatial_statistics, temporal_statistics), (blocks, mean_image, noise_std_image, trend_coefficients) = stages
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
            basis_t = self._detrender.basis.T.astype(np.float64)
            basis_mean = basis_t.mean(axis=1)
            mean_image = (mean_image + (trend_coefficients @ basis_mean).reshape(height, width)).astype(np.float32)
            trend = {
                "spatial_trend_basis": torch.from_numpy(trend_coefficients),
                "temporal_trend_basis": torch.from_numpy((basis_t - basis_mean[:, None]).astype(np.float32)),
            }
        return CompressionArray.from_tensors(
            (n_frames, height, width),
            u,
            torch.from_numpy(np.concatenate(v)),
            torch.from_numpy(mean_image),
            torch.from_numpy(noise_std_image),
            spatial_compressed_local_projector=u_local_projector,
            device="cpu",
            **trend,
        )

    def _decompose_movie(
        self, dataset, row_starts: list[int], col_starts: list[int], seed: int
    ) -> Generator[
        tuple[wgpu.GPUCommandEncoder, list], list[np.ndarray], tuple[list, np.ndarray, np.ndarray, np.ndarray | None]
    ]:
        """
        The decompositions of the blocks of dataset (see compress), in groups of as many consecutive rows of blocks as
        fit in one buffer binding, the rows of each group in tiles (see TILE_WIDTH). A masknmf RigidRegistrationArray
        or PiecewiseRigidRegistrationArray of an int16 or uint16 movie of even width is motion corrected on the GPU
        (MotionCorrection) into int16 values, the rows of all groups at once; other datasets are read as
        dataset[start:stop, first_row:last_row, :] in float32 and tiled on the GPU (_write_tiled_movie), one group at a
        time, and detrended in place with a detrender. A generator of GPU stages for _run_stages that returns, per block
        in masknmf's order, its spatial components, its temporal components [k, n_frames] and their roughness sums, the
        mean and noise std images, and with a detrender the coefficients of the trend of each pixel [n_pixels,
        spline_rank].
        """
        device = pygfx.renderers.wgpu.get_shared().device
        n_frames, height, width = dataset.shape
        block_height = self._block_shape[0]
        # masknmf limits the components of a block to the number of frames
        max_components = min(self._max_components, n_frames)
        blocks_seed, _, _ = get_seeds(seed)
        correction = MotionCorrection(dataset) if supports_registration(dataset) else None
        value_bytes = 4 if correction is None else 2
        # the bytes of a row of all frames in tiles
        row_bytes = value_bytes * get_tiled_width(width) * n_frames

        # groups of consecutive rows of blocks whose rows of all frames fit in one buffer binding
        max_binding_bytes = device.limits["max-storage-buffer-binding-size"]
        block_row_groups = [[0]]
        for k in range(1, len(row_starts)):
            n_rows = row_starts[k] + block_height - row_starts[block_row_groups[-1][0]]
            if n_rows * row_bytes <= max_binding_bytes:
                block_row_groups[-1].append(k)
            else:
                block_row_groups.append([k])
        if block_height * row_bytes > max_binding_bytes:
            raise ValueError(f"a row of blocks of all frames needs more than {max_binding_bytes} bytes")
        row_ranges = [(row_starts[rows[0]], row_starts[rows[-1]] + block_height) for rows in block_row_groups]
        if correction is not None:
            movies = [
                self._buffer(f"movie {i}", (last_row - first_row) * row_bytes)
                for i, (first_row, last_row) in enumerate(row_ranges)
            ]
            correction.correct([(movie, first, last - first) for movie, (first, last) in zip(movies, row_ranges)])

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
                movie = self._buffer("movie", n_rows * row_bytes)
                self._write_tiled_movie(dataset, first_row, last_row, movie)
            else:
                movie = movies[i]
            pixel_mean = self._buffer("pixel_mean", 4 * n_rows * width)
            pixel_noise_std = self._buffer("pixel_noise_std", 4 * n_rows * width)
            offsets = np.array([(row_starts[k] - first_row) * width + col for k in block_rows for col in col_starts])
            data = BlockData(
                len(offsets),
                False,
                create_buffer(device, offsets.astype(np.uint32)),
                create_buffer(device, get_sketch_chunks(offsets, width, self._block_shape, False)),
                movie,
                pixel_mean,
                pixel_noise_std,
                width,
                n_rows,
                correction is not None,
                0.0 if correction is None else correction.offset,
            )
            encoder = self._new_encoder()
            if self._detrender is not None:
                coefficients = self._buffer("trend_coefficients", 4 * n_rows * width * rank4)
                self._detrender.encode(encoder, movie, n_rows * width, tiled_width=width, coefficients=coefficients)
            self._encode_pixel_statistics(encoder, data)
            self._submit(encoder)
            if self._detrender is not None:
                trend_coefficients[first_row * width : last_row * width] = read_buffer(
                    coefficients, np.float32, (n_rows * width, rank4)
                )[:, :rank]
            decomposition = yield from self._decompose_blocks(
                "movie", data, max_components, blocks_seed, block_rows[0] * len(col_starts)
            )
            mean_image[first_row:last_row] = read_buffer(pixel_mean, np.float32, (last_row - first_row, width))
            noise_std_image[first_row:last_row] = read_buffer(
                pixel_noise_std, np.float32, (last_row - first_row, width)
            )
            temporal = read_buffer(
                decomposition.temporal,
                np.float32,
                (len(offsets), decomposition.rows_per_block, self._n_frames_padded),
            )
            blocks.extend(zip(decomposition.spatial, temporal[:, :, :n_frames], decomposition.roughness_sums))
        return blocks, mean_image, noise_std_image, trend_coefficients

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
            create_buffer(device, get_sketch_chunks(noise_seeds, self._block_shape[1], self._block_shape, True)),
            unused,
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
        masknmf's blockwise_decomposition (singlepass, without averaging, weighting and denoisers) of the blocks of
        data, with the random matrices of its truncated_random_svd drawn from seed, those of the blocks first_block:
        of a larger batch. The products with the blocks and the Gram matrices of their products are computed on the
        GPU, the small factorizations on the CPU in float64: the QR of the sketch, the SVD of B through its Gram
        matrices, the PCA of the temporal projection with masknmf's float32 cutoff, the SVD of the spatial basis S and
        of masknmf's final projection onto the temporal basis tb, (Uo^T S) tb, through Uo^T S.

        A generator of GPU stages for _run_stages: each step records the commands of a stage, yields them with the
        buffers to read after them, as (buffer, dtype, shape), and is sent their contents.
        """
        device = pygfx.renderers.wgpu.get_shared().device
        n, n_pixels, n_frames, n_frames_padded = data.n_blocks, self._n_pixels, self._n_frames, self._n_frames_padded
        n_sketch = rank + N_OVERSAMPLES
        k4, r4 = -(-n_sketch // 4), -(-rank // 4)
        kp, rp = 4 * k4, 4 * r4

        # the sketch Z = Y Omega with Omega [n_frames, n_sketch] of each block (masknmf's randn), stored transposed
        encoder = self._new_encoder()
        omega = self._buffer(f"omega {key}", 4 * n * kp * n_frames_padded)
        self._encode_normal(encoder, key, omega, n * kp, seed, first_block * kp)
        z = self._buffer(f"z {key}", 4 * n * n_pixels * kp)
        self._encode_block_products(encoder, "block_sketch", key, data, omega, k4, z)
        (z,) = yield encoder, [(z, np.float32, (n, n_pixels, kp))]
        z = z[:, :, :n_sketch].astype(np.float64)

        # masknmf's QR of the sketch, then B = Q^T Y, its Gram matrices and the sums of its rows; the row after the
        # blocks of b is ones, for the PCA's offsets in rows_combination
        q = np.linalg.qr(z)[0]
        w_q = np.zeros((n, n_pixels, kp), dtype=np.float32)
        w_q[:, :, :n_sketch] = q
        w_q_buffer = self._buffer(f"w_q {key}", w_q.nbytes)
        device.queue.write_buffer(w_q_buffer, 0, w_q)
        b = self._buffer(f"b {key}", 4 * (n * kp + 1) * n_frames_padded)
        ones = np.zeros(n_frames_padded, dtype=np.float32)
        ones[:n_frames] = 1.0
        device.queue.write_buffer(b, 4 * n * kp * n_frames_padded, ones)
        gram_b = self._buffer(f"gram_b {key}", 4 * n * kp * kp)
        sums_b = self._buffer(f"sums_b {key}", 4 * n * kp)
        encoder = self._new_encoder()
        encoder.clear_buffer(b, 0, 4 * n * kp * n_frames_padded)
        self._encode_block_products(encoder, "block_projection", key, data, w_q_buffer, k4, b)
        self._encode_block_gram(encoder, f"b {key}", b, n, kp, gram_b)
        self._encode_row_sums(encoder, f"b {key}", b, n_frames_padded, 0, n_frames, sums_b, n * kp)
        gram_b, sums_b = yield encoder, [(gram_b, np.float32, (n, kp, kp)), (sums_b, np.float32, (n, kp))]
        gram_b = gram_b[:, :n_sketch, :n_sketch].astype(np.float64)
        mean_b = sums_b[:, :n_sketch].astype(np.float64) / n_frames

        # masknmf's SVD of B: the left singular vectors and the singular values, descending, of its Gram matrices
        eigenvalues, u = np.linalg.eigh(gram_b)
        u_r = u[:, :, ::-1][:, :, :rank]
        s_r = np.sqrt(np.maximum(eigenvalues[:, ::-1][:, :rank], 0.0))
        empty = ~np.any(s_r != 0, axis=1)

        # the temporal projection P = u_r^T B through its Gram matrices; masknmf drops its rows of std 0, then its PCA
        # with explained_var_cutoff 1.0 keeps the right singular vectors of the centered P until the float32 cumulative
        # sum of the squared singular values reaches their sum: tb = A B - (A mean_b) 1^T
        mean_p = np.einsum("bkr,bk->br", u_r, mean_b)
        centered_gram_p = np.einsum("bkr,bkl,bls->brs", u_r, gram_b, u_r) - n_frames * np.einsum(
            "br,bs->brs", mean_p, mean_p
        )
        a_tb = [None] * n
        offsets_tb = [None] * n
        # the blocks that keep the same rows of P, their eigendecompositions in one call
        positive = np.diagonal(centered_gram_p, axis1=1, axis2=2) > 0
        for kept_rows in np.unique(positive[~empty], axis=0):
            blocks = np.flatnonzero(~empty & np.all(positive == kept_rows, axis=1))
            kept = np.flatnonzero(kept_rows)
            if kept.size == 0:
                empty[blocks] = True
                continue
            eigenvalues_p, v_p = np.linalg.eigh(centered_gram_p[np.ix_(blocks, kept, kept)])
            eigenvalues_p, v_p = eigenvalues_p[:, ::-1], v_p[:, :, ::-1]
            squares = np.sqrt(np.maximum(eigenvalues_p, 0.0)).astype(np.float32) ** 2
            explained = np.cumsum(squares, axis=1, dtype=np.float32) / np.sum(
                squares, axis=1, dtype=np.float32, keepdims=True
            )
            reached = explained >= 1.0
            n_components = np.where(reached.any(axis=1), reached.argmax(axis=1) + 1, kept.size)
            with np.errstate(divide="ignore"):
                for i, eigenvalues_i, v_i, k1 in zip(blocks, eigenvalues_p, v_p, n_components):
                    s_p = np.sqrt(np.maximum(eigenvalues_i[:k1], 0.0))
                    scale = np.where(s_p > 0, 1.0 / s_p, 0.0)
                    a_tb[i] = (v_i[:, :k1] * scale).T @ u_r[i][:, kept].T
                    offsets_tb[i] = -(a_tb[i] @ mean_b[i])

        # S = Y tb^T and masknmf's orthonormal basis of it, the left singular vectors of nonzero singular values
        tb = self._buffer(f"tb {key}", 4 * n * rp * n_frames_padded)
        s = self._buffer(f"s {key}", 4 * n * n_pixels * rp)
        encoder = self._new_encoder()
        self._encode_rows_combination(
            encoder, f"tb {key}", get_csr(a_tb, kp, rp, offsets_tb, n * kp), b, tb, n * rp
        )
        self._encode_block_products(encoder, "block_sketch", f"tb {key}", data, tb, r4, s)
        (s,) = yield encoder, [(s, np.float32, (n, n_pixels, rp))]
        s = s.astype(np.float64)
        uo = [None] * n
        # the blocks with the same number of rows of tb, their SVDs in one call
        rows_tb = np.array([0 if a is None else a.shape[0] for a in a_tb])
        for k in np.unique(rows_tb[~empty]):
            blocks = np.flatnonzero(~empty & (rows_tb == k))
            u_s, s_s, _ = np.linalg.svd(s[blocks, :, :k], full_matrices=False)
            for i, u_i, s_i in zip(blocks, u_s, s_s):
                if not np.any(s_i != 0):
                    empty[i] = True
                    continue
                uo[i] = u_i[:, s_i != 0]

        # masknmf's final projection onto the temporal basis, (Uo^T S) tb, and its SVD from M = Uo^T S [k2, k1]: the
        # spatial components Uo U_M and the temporal components Sigma_M V_M^T tb of the nonzero singular values
        spatial = [np.zeros((n_pixels, 1))] * n
        coefficients = [None] * n
        # the blocks with the same numbers of columns of Uo and rows of tb, their SVDs in one call
        columns_uo = np.array([0 if u is None else u.shape[1] for u in uo])
        for k2, k1 in np.unique(np.stack([columns_uo, rows_tb], axis=1)[~empty], axis=0):
            blocks = np.flatnonzero(~empty & (columns_uo == k2) & (rows_tb == k1))
            left, singular, right = np.linalg.svd(
                np.stack([uo[i].T @ s[i, :, :k1] for i in blocks]), full_matrices=False
            )
            for i, left_i, singular_i, right_i in zip(blocks, left, singular, right):
                nonzero = singular_i != 0
                if not np.any(nonzero):
                    continue
                spatial[i] = uo[i] @ left_i[:, nonzero]
                coefficients[i] = singular_i[nonzero, None] * right_i[nonzero]

        temporal = self._buffer(f"temporal {key}", 4 * n * rp * n_frames_padded)
        sums = self._buffer(f"roughness {key}", 16 * n * rp)
        encoder = self._new_encoder()
        self._encode_rows_combination(
            encoder, f"temporal {key}", get_csr(coefficients, rp, rp), tb, temporal, n * rp
        )
        self._encode_row_roughness(encoder, f"temporal {key}", temporal, n * rp, sums)
        (roughness_sums,) = yield encoder, [(sums, np.float32, (n, rp, 4))]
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
        noise_projection for the projection of noise
        """
        if entry_point == "block_projection" and data.noise:
            entry_point = "noise_projection"
        shader = self._block_shader(entry_point, key)
        movie = {0: data.movie, 1: data.pixel_mean, 2: data.pixel_noise_std}
        if entry_point == "block_sketch":
            resources = {**movie, 5: out, 7: data.chunks}
            grid = (data.n_blocks * -(-self._n_pixels // 256), 1)
        elif entry_point == "block_projection":
            resources = {**movie, 6: out}
            grid = (data.n_blocks, -(-self._n_frames // 256))
        else:
            resources = {6: out}
            grid = (-(-self._n_frames // 512), data.n_blocks)
        set_constants_and_resources(
            shader,
            {
                "noise": data.noise,
                "int16_values": data.int16_values,
                "offset": data.offset,
                "block_height": self._block_shape[0],
                "block_width": self._block_shape[1],
                "frame_width": data.frame_width,
                "n_frames": self._n_frames,
                "n_frames_padded": self._n_frames_padded,
                "n_columns4": n_columns4,
            },
            {**resources, 3: data.block_offsets, 4: w},
        )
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
        csr: tuple[np.ndarray, np.ndarray, np.ndarray],
        rows: wgpu.GPUBuffer,
        out: wgpu.GPUBuffer,
        n_out_rows: int,
    ):
        """out [n_out_rows, n_frames_padded] = the sparse matrix csr (see get_csr) times the rows, see rows_combination.wgsl"""
        device = pygfx.renderers.wgpu.get_shared().device
        n4 = self._n_frames_padded // 4
        shader = self._shader("rows_combination", key)
        set_constants_and_resources(
            shader,
            {"n4": n4},
            {
                0: create_buffer(device, csr[0]),
                1: create_buffer(device, csr[1]),
                2: create_buffer(device, csr[2]),
                3: rows,
                4: self._buffer("zeros", 16 * n_out_rows * n4),
                5: out,
            },
        )
        shader.encode(encoder, -(-n4 // 256), n_out_rows)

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
        """the mean and the noise std of the pixels of a frame of data's movie, see pixel_statistics.wgsl"""
        shader = self._shader("pixel_statistics")
        set_constants_and_resources(
            shader,
            {
                "width": data.frame_width,
                "n_rows": data.n_rows,
                "n_frames": self._n_frames,
                "compute_normalizer": self._compute_normalizer,
                "int16_values": data.int16_values,
                "offset": data.offset,
            },
            {0: data.movie, 1: data.pixel_mean, 2: data.pixel_noise_std},
        )
        shader.encode(encoder, *dispatch_grid(-(-data.n_rows * data.frame_width // 256)))

    def _write_tiled_movie(self, dataset, first_row: int, last_row: int, movie: wgpu.GPUBuffer, chunk_frames: int = 64):
        """
        The rows first_row:last_row of dataset in float32 into movie in tiles (see TILE_WIDTH), read as
        dataset[start:stop, first_row:last_row, :], uploaded and tiled (tile_frames.wgsl) chunk_frames frames at a
        time, without waiting for the GPU
        """
        device = pygfx.renderers.wgpu.get_shared().device
        n_frames, _, width = dataset.shape
        shader = self._shader("tile_frames")
        for start in range(0, n_frames, chunk_frames):
            stop = min(start + chunk_frames, n_frames)
            frames = dataset[start:stop, first_row:last_row, :]
            if isinstance(frames, torch.Tensor):
                frames = frames.cpu().numpy()
            frames = np.ascontiguousarray(frames, dtype=np.float32)
            chunk = self._buffer("frames", frames.nbytes)
            device.queue.write_buffer(chunk, 0, frames)
            set_constants_and_resources(
                shader, {"width": width, "n_rows": last_row - first_row, "n_frames": n_frames}, {0: chunk, 1: movie}
            )
            shader.set_uniform(2, np.array([stop - start, start, 0, 0], dtype=np.uint32))
            encoder = self._new_encoder()
            shader.encode(encoder, *dispatch_grid(-(-frames.size // 256)))
            self._submit(encoder)
