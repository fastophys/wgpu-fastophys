"""
masknmf's compression of a long movie out of core (docs/out_of_core/out_of_core_svd.pdf), see OutOfCoreCompressor
"""

import os
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pygfx
import scipy.sparse
import torch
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

from ..compress._compressor import (
    CORRECTION_BYTES,
    N_SIMULATIONS,
    get_block_starts,
    get_seeds,
    get_spatial_roughness,
    measure_device_memory,
)
from ..core._gpu import create_empty_buffer
from ..motion_correct._correction import MotionCorrection, supports_registration
from ..motion_correct._correctors import PiecewiseRigidMotionCorrector, RigidMotionCorrector
from ._decomposition import get_mean_and_noise_std
from ._first_read import CYCLED_GRAM_BYTES, FirstRead
from ._gram_decomposition import GramDecomposition
from ._motion_correction import OutOfCoreMotionCorrection, get_tile_bytes
from ._second_read import SecondRead, TemporalSums
from ._thresholds import SIMULATION_COLUMNS, get_roughness_statistics
from ._trend import OutOfCoreDetrender

# the frames of masknmf's first template, the median of the first frames
TEMPLATE_FRAMES = 500
# the most bytes of free GPU memory that get_streaming_layout measures, and the part of them that a chunk takes
MAX_MEASURED_BYTES = 4 << 30
CHUNK_PART = 0.5
# the frames that a registration array corrects at once, masknmf's frame_batch_size
BATCH_FRAMES = 300


def compact_v_file(v_path: Path, n_frames: int, n_file_columns: int, columns: np.ndarray, chunk_frames: int):
    """
    The columns of the file of V [n_frames, n_file_columns] at the start of the file, [n_frames, columns.size], in
    place, then the file truncated to them: chunk by chunk of frames, the compact rows of a chunk end before the rows
    of the next chunk in the file
    """
    candidates = np.memmap(v_path, dtype=np.float32, mode="r+", shape=(n_frames, n_file_columns))
    compact = np.memmap(v_path, dtype=np.float32, mode="r+", shape=(n_frames, columns.size))
    for start in range(0, n_frames, chunk_frames):
        rows = candidates[start : start + chunk_frames][:, columns]
        compact[start : start + len(rows)] = rows
    compact.flush()
    del candidates, compact
    os.truncate(v_path, 4 * n_frames * columns.size)


@dataclass
class OutOfCoreCompression:
    """
    The result of OutOfCoreCompressor.compress, or of a filter of OutOfCoreFilters: U [n_pixels, rank] and masknmf's
    u_local_projector as CSR matrices, V in the file v_path, and the mean and noise std images. The file holds float32
    [n_frames, v_file_columns] with a frame per row, and V [n_frames, rank] is its columns v_columns, less v_offsets
    [rank] if given (read_v): the compressor writes the temporal components of all candidates of the blocks, its rank
    selection keeps some, and the file then keeps only their columns (compact_v_file). With a detrender, masknmf's
    trend: trend_coefficients [rank of the basis, n_pixels], its spatial_trend_basis transposed, float32, and the
    detrender, whose basis less its mean over the frames is the temporal_trend_basis; the mean of the trend is in the
    mean image. streaming_chunk_frames is that of the compression, for the steps that read V after it.
    """

    shape: tuple[int, int, int]
    u: scipy.sparse.csr_matrix
    u_local_projector: scipy.sparse.csr_matrix
    v_path: Path
    v_file_columns: int
    v_columns: np.ndarray
    mean_image: np.ndarray
    noise_std_image: np.ndarray
    streaming_chunk_frames: int
    v_offsets: np.ndarray | None = None
    trend_coefficients: np.ndarray | None = None
    detrender: OutOfCoreDetrender | None = None

    @property
    def rank(self) -> int:
        return self.u.shape[1]

    @property
    def compact(self) -> bool:
        """whether the file of V holds only the columns of V, in their order"""
        return self.v_file_columns == self.rank and np.array_equal(self.v_columns, np.arange(self.rank))

    def read_v(self, first: int = 0, last: int | None = None) -> np.ndarray:
        """the frames first:last of V, [n, rank]"""
        values = np.memmap(self.v_path, dtype=np.float32, mode="r", shape=(self.shape[0], self.v_file_columns))
        v = np.array(values[first:last]) if self.compact else values[first:last][:, self.v_columns]
        if self.v_offsets is not None:
            v -= self.v_offsets
        return v

    def fits_gpu_binding(self) -> bool:
        """whether V [rank, n_frames] fits in one binding of the GPU, as the steps in the GPU memory hold it"""
        device = pygfx.renderers.wgpu.get_shared().device
        binding_bytes = min(device.limits["max-storage-buffer-binding-size"], device.limits["max-buffer-size"])
        return 4 * self.rank * -(-self.shape[0] // 4) * 4 <= binding_bytes

    def to_compression_array(self) -> CompressionArray:
        """
        masknmf's CompressionArray of the compression, with V [rank, n_frames] read from its file into memory, for the
        steps in the GPU memory after it (get_compression, CompressionBuffers): U, V, the images and the trend as the
        Compressor gives them
        """
        n_frames, chunk = self.shape[0], self.streaming_chunk_frames
        v = np.empty((self.rank, n_frames), dtype=np.float32)
        for start in range(0, n_frames, chunk):
            v[:, start : start + chunk] = self.read_v(start, start + chunk).T
        trend = {}
        if self.trend_coefficients is not None:
            basis_t = self.detrender.get_basis().T.astype(np.float64)
            trend = {
                "spatial_trend_basis": torch.from_numpy(np.ascontiguousarray(self.trend_coefficients.T)),
                "temporal_trend_basis": torch.from_numpy((basis_t - basis_t.mean(axis=1)[:, None]).astype(np.float32)),
            }
        return CompressionArray.from_tensors(
            self.shape,
            get_sparse_tensor(self.u),
            torch.from_numpy(v),
            torch.from_numpy(self.mean_image),
            torch.from_numpy(self.noise_std_image),
            spatial_compressed_local_projector=get_sparse_tensor(self.u_local_projector),
            device="cpu",
            **trend,
        )


def get_sparse_tensor(matrix: scipy.sparse.csr_matrix) -> torch.Tensor:
    """a CSR matrix as a coalesced torch sparse tensor of float32 values, as masknmf holds U"""
    coo = matrix.tocoo()
    indices = torch.from_numpy(np.stack([coo.row, coo.col]).astype(np.int64))
    return torch.sparse_coo_tensor(indices, torch.from_numpy(coo.data.astype(np.float32)), matrix.shape).coalesce()


class OutOfCoreCompressor:
    """
    masknmf's compression of a motion corrected movie (CompressStrategy, pmd_decomposition) out of core: the movie is
    read twice in chunks of streaming_chunk_frames frames, and the GPU memory does not depend on the number of frames.
    The first read sums the Gram matrix and the start sketch of each block and the sums of each pixel (FirstRead).
    masknmf's decomposition of each block then runs from these sums on the GPU (GramDecomposition). The second read
    computes the temporal components of each block (SecondRead) into the file of V, and their roughness sums. masknmf's
    rank selection keeps the components below the thresholds of its simulated noise blocks (get_roughness_statistics,
    before the first read): the file keeps the temporal components of all candidates, and the compression the columns
    of the kept ones (OutOfCoreCompression).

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

    pixel_weighting: np.ndarray, optional
        masknmf's pixel_weighting [height, width]

    streaming_chunk_frames: int, optional
        the frames of the movie and of V that the GPU holds at once: the frames of a chunk of both reads and of V, and
        at most those of a chunk of the simulated noise blocks. With the motion correction, at least the frames of one
        of its batches. By default get_streaming_layout, from the free GPU memory. The compression holds the
        value, for the steps that read V after it.
    """

    def __init__(
        self,
        block_sizes: tuple[int, int] = (32, 32),
        max_components: int = 20,
        sim_conf: int = 5,
        max_consecutive_failures: int = 1,
        pixel_weighting: np.ndarray | None = None,
        streaming_chunk_frames: int | None = None,
    ):
        self._block_sizes = block_sizes
        self._max_components = max_components
        self._sim_conf = sim_conf
        self._max_consecutive_failures = max_consecutive_failures
        self._pixel_weighting = pixel_weighting
        self._streaming_chunk_frames = streaming_chunk_frames

    @staticmethod
    def get_streaming_layout(
        fov_shape: tuple[int, int],
        block_height: int,
        n_blocks: int,
        gram_bytes: int,
        extra_frames: int = 0,
        extra_bytes: int = 0,
        min_frames: int = 16,
        chunk_frames: int | None = None,
    ) -> tuple[int, int | None]:
        """
        The default streaming_chunk_frames for a field of view and n_blocks blocks of block_height rows, or
        chunk_frames if given, and the gram_buffer_bytes of FirstRead: all Gram matrices of the first read, gram_bytes,
        stay in the GPU memory (None) if a chunk of at least min_frames frames fits beside them, or chunk_frames if
        given; else their parts go in turn through one buffer of CYCLED_GRAM_BYTES (see FirstRead). A chunk takes the
        part CHUNK_PART of the free GPU memory less the Gram matrices on the GPU, the other buffers, extra_bytes, and
        extra_frames more frames of the first read, for the float32 frames of the chunk and its temporal components, 28
        per block. The free memory is measured up to MAX_MEASURED_BYTES more than these buffers with all Gram matrices.
        The ring buffer of the first read, the chunk and extra_frames, and the frames of a chunk of the second read are
        in bands of rows (FrameBands), and a band of block_height rows of them fits in one binding. Raises if fewer
        than min_frames fit, or if chunk_frames does not fit the bindings.
        """
        device = pygfx.renderers.wgpu.get_shared().device
        pixel_bytes = 4 * fov_shape[0] * fov_shape[1]
        frame_bytes = pixel_bytes + 4 * 28 * n_blocks
        fixed = extra_bytes + pixel_bytes * extra_frames
        free = measure_device_memory(device, 256 << 20, fixed + gram_bytes + MAX_MEASURED_BYTES)
        layouts = [(gram_bytes, None), (min(gram_bytes, CYCLED_GRAM_BYTES), CYCLED_GRAM_BYTES)]
        memory_frames = [int(CHUNK_PART * (free - fixed - gram_on_gpu) // frame_bytes) for gram_on_gpu, _ in layouts]
        binding_bytes = min(device.limits["max-storage-buffer-binding-size"], device.limits["max-buffer-size"])
        gib = binding_bytes / 2**30
        # the most frames of a chunk: a band of block_height rows of the ring buffer of the first read, the chunk and
        # the frames that the detrender needs, in one binding
        max_frames = binding_bytes // (4 * block_height * fov_shape[1]) - extra_frames
        if chunk_frames is not None:
            if chunk_frames > max_frames:
                raise ValueError(
                    f"a chunk of {chunk_frames} frames does not fit the bindings of {gib:.2f} GiB of this GPU: at most "
                    f"{max_frames} frames"
                )
            return chunk_frames, None if chunk_frames <= memory_frames[0] else CYCLED_GRAM_BYTES
        if max_frames < min_frames:
            raise ValueError(
                f"a band of {block_height} rows of the ring buffer of the first read, {min_frames} frames of a chunk and "
                f"{extra_frames} frames for the detrender, does not fit a binding of {gib:.2f} GiB"
            )
        for (_, gram_buffer_bytes), frames in zip(layouts, memory_frames):
            if frames >= min_frames:
                return min(frames, max_frames), gram_buffer_bytes
        needed = fixed + layouts[1][0] + min_frames * frame_bytes / CHUNK_PART
        raise ValueError(
            f"the out-of-core compression needs {needed / 2**30:.2f} GiB of GPU memory, {free / 2**30:.2f} GiB are free"
        )

    def compress(
        self,
        dataset,
        v_path: str | Path,
        thresholds: tuple[float, float] | None = None,
        seed: int = 0,
        offset: np.ndarray | None = None,
        detrender: OutOfCoreDetrender | None = None,
        motion_corrector: RigidMotionCorrector | PiecewiseRigidMotionCorrector | None = None,
    ) -> OutOfCoreCompression | tuple[RigidRegistrationArray | PiecewiseRigidRegistrationArray, OutOfCoreCompression]:
        """
        The compression of dataset, an array-like of the motion corrected movie [n_frames, height, width], V written to
        v_path. thresholds are the spatial and temporal roughness thresholds of the rank selection, by default the
        sim_conf percentiles of the statistics of masknmf's simulated noise blocks (get_roughness_statistics). seed is
        that of the random matrices and of the noise, as for the Compressor. offset [height, width] is subtracted from
        the frames before the sums, by default the template of the motion correction, else the median of the first
        TEMPLATE_FRAMES frames, masknmf's first template. With detrender, the pixels are detrended as with the detrender
        of the Compressor.

        A masknmf RigidRegistrationArray or PiecewiseRigidRegistrationArray of a movie of 8-bit or 16-bit integers is
        motion corrected on the GPU in both reads, float32 as masknmf corrects it (MotionCorrection.correct_frames).
        With motion_corrector, dataset is a raw movie of 8-bit or 16-bit integers whose shifts motion_corrector
        estimates, after the template if it has none: piecewise rigid shifts in the first read, batch by batch
        (OutOfCoreMotionCorrection); rigid shifts in a read of their own before the two reads, since masknmf's rigid
        window depends on the largest shift of all frames. The pixel weighting is then multiplied by masknmf's shift
        mask of the shifts, and compress returns masknmf's registration array of the shifts with the compression.
        """
        n_frames, height, width = dataset.shape
        check_fov_size((height, width))
        block_shape = tuple(update_block_sizes(self._block_sizes, (height, width)))
        n_pixels = block_shape[0] * block_shape[1]
        rank = min(self._max_components, n_frames)
        weighting = np.ones((height, width)) if self._pixel_weighting is None else np.asarray(self._pixel_weighting)
        # the motion correction of both reads, and the registration array of motion_corrector
        correction = None
        registration = None
        if motion_corrector is not None:
            if motion_corrector.template is None:
                motion_corrector.compute_template(dataset)
            motion_corrector.destroy()
            if offset is None:
                offset = motion_corrector.template
            if isinstance(motion_corrector, PiecewiseRigidMotionCorrector):
                correction = OutOfCoreMotionCorrection(dataset, motion_corrector)
            else:
                registration = motion_corrector.motion_correct(dataset)
                motion_corrector.destroy()
                correction = MotionCorrection(registration)
        elif supports_registration(dataset):
            correction = MotionCorrection(dataset)
            if offset is None:
                offset = getattr(dataset.strategy, "template", None)
        if offset is None:
            offset = np.median(np.asarray(dataset[: min(TEMPLATE_FRAMES, n_frames)], dtype=np.float32), axis=0)
        offset = np.asarray(offset, dtype=np.float32)

        # chunk: streaming_chunk_frames, the frames of a chunk of the reads and of V, for which the ring buffer of
        # FirstRead fits too, and whether the parts of the Gram matrices go in turn through one buffer
        # (gram_buffer_bytes). With the motion correction, its batches go to the first read, at most chunk frames each,
        # and the buffers of the estimation and the corrected frames of a batch take GPU memory too.
        n_blocks = len(get_block_starts(height, block_shape[0])) * len(get_block_starts(width, block_shape[1]))
        extra_frames = 0 if detrender is None else 2 * detrender.reach + detrender.longest_piece
        extra_bytes = FirstRead.get_buffer_bytes((height, width), block_shape, n_blocks)
        min_frames = 16
        if correction is not None:
            batch_size = min(BATCH_FRAMES if motion_corrector is None else motion_corrector.batch_size, n_frames)
            min_frames = batch_size
            extra_bytes += CORRECTION_BYTES + get_tile_bytes(dataset.shape, batch_size)
            if isinstance(correction, OutOfCoreMotionCorrection):
                extra_bytes += motion_corrector.get_estimation_bytes(dataset) or 0
            if self._streaming_chunk_frames is not None and self._streaming_chunk_frames < batch_size:
                raise ValueError(
                    f"streaming_chunk_frames is {self._streaming_chunk_frames}, less than the {batch_size} frames of a "
                    "batch of the motion correction"
                )
        chunk, gram_buffer_bytes = self.get_streaming_layout(
            (height, width),
            block_shape[0],
            n_blocks,
            FirstRead.get_gram_bytes(block_shape, n_blocks),
            extra_frames,
            extra_bytes,
            min_frames,
            self._streaming_chunk_frames,
        )
        chunk = min(chunk, n_frames)

        # masknmf's thresholds from its simulated noise blocks, side by side in frames, without reads of the movie, in
        # chunks of at most chunk frames, with their GPU memory freed before the first read
        if thresholds is None:
            noise_fov = (block_shape[0], N_SIMULATIONS * block_shape[1])
            noise_chunk, noise_gram_buffer_bytes = self.get_streaming_layout(
                noise_fov,
                block_shape[0],
                N_SIMULATIONS,
                FirstRead.get_gram_bytes(block_shape, N_SIMULATIONS),
                extra_bytes=FirstRead.get_buffer_bytes(noise_fov, block_shape, N_SIMULATIONS, SIMULATION_COLUMNS),
            )
            statistics = get_roughness_statistics(
                n_frames, block_shape, seed, min(chunk, noise_chunk), noise_gram_buffer_bytes
            )
            thresholds = tuple(np.percentile(values, self._sim_conf) for values in statistics)

        # the first read
        if correction is not None:
            # the corrected frames of a batch, in tiles
            device = pygfx.renderers.wgpu.get_shared().device
            tiles = create_empty_buffer(device, get_tile_bytes(dataset.shape, batch_size))
        first = FirstRead(
            n_frames,
            (height, width),
            block_shape,
            offset,
            get_seeds(seed)[0],
            chunk,
            detrender,
            gram_buffer_bytes=gram_buffer_bytes,
        )
        if correction is None:
            for start in range(0, n_frames, chunk):
                first.add_chunk(np.asarray(dataset[start : start + chunk], dtype=np.float32))
        elif isinstance(correction, OutOfCoreMotionCorrection):
            correction.estimate(lambda batch_tiles, start, n: first.add_tiles(batch_tiles, n))
            registration = correction.registration
        else:
            for start in range(0, n_frames, batch_size):
                batch = slice(start, min(start + batch_size, n_frames))
                correction.correct_frames(tiles, batch)
                first.add_tiles(tiles, batch.stop - batch.start)
        if registration is not None:
            weighting = weighting * construct_moco_template(registration.shifts.cpu().numpy(), (height, width))
        # the sums of each pixel, of the detrended values with a detrender
        raw_sums = first.read_pixel_sums()
        sums, first_frame, last_frame = raw_sums, first.first_frame, first.last_frame
        if detrender is not None:
            detrended, first_frame, last_frame = first.trend_sums.get_detrended_sums(
                raw_sums.reshape(3, -1), first_frame.ravel(), last_frame.ravel()
            )
            sums = detrended.reshape(3, height, width)
            first_frame, last_frame = first_frame.reshape(height, width), last_frame.reshape(height, width)
        mean, noise_std = get_mean_and_noise_std(sums, first_frame, last_frame, n_frames)

        # the decompositions of the blocks on the GPU, from the values of the pixels of each block
        origins = first.origins
        pixels = [(slice(row, row + block_shape[0]), slice(column, column + block_shape[1])) for row, column in origins]

        def get_block_values(image: np.ndarray) -> np.ndarray:
            return np.stack([image[block_pixels].ravel() for block_pixels in pixels])

        spatial, projections, row_offsets = GramDecomposition().decompose(
            first,
            first.read_sketches(),
            first.read_omega_sums(),
            get_block_values(sums[0]),
            get_block_values(mean),
            get_block_values(noise_std),
            get_block_values(weighting),
            n_frames,
            rank,
        )
        first.destroy()
        # the means of the temporal components over the frames, 0 for the blocks of a movie up to rounding
        row_offsets = np.concatenate(row_offsets).astype(np.float32)

        # the second read: the temporal components of all candidates into the file of V, and their roughness sums
        coefficients = None if detrender is None else first.trend_sums.coefficients
        second = SecondRead(
            (height, width), block_shape, origins, offset, mean, noise_std, projections, detrender, coefficients
        )
        temporal_sums = TemporalSums(second.n_rows)
        v_path = Path(v_path)
        v_file_columns = max(second.n_rows, 1)
        candidates = np.memmap(v_path, dtype=np.float32, mode="w+", shape=(n_frames, v_file_columns))
        for start in range(0, n_frames, chunk):
            n = min(chunk, n_frames - start)
            if correction is None:
                v = second.project_chunk(np.asarray(dataset[start : start + n], dtype=np.float32), start)
            else:
                for batch_start in range(start, start + n, batch_size):
                    batch = slice(batch_start, min(batch_start + batch_size, start + n))
                    correction.correct_frames(tiles, batch)
                    second.write_tiles(tiles, batch.start - start, batch.stop - batch.start, chunk)
                v = second.project(n, start)
            v -= row_offsets
            candidates[start : start + len(v), : second.n_rows] = v
            temporal_sums.add_chunk(v)
        candidates.flush()
        del candidates
        second.destroy()
        if correction is not None:
            correction.destroy()

        # masknmf's rank selection of each block
        roughness, temporal_std = temporal_sums.get_roughness(), temporal_sums.get_std()
        kept = []
        for u, first_row in zip(spatial, second.row_ptr):
            k = u.shape[1]
            if k == 0:
                kept.append(np.zeros(0, dtype=int))
                continue
            u32 = u.astype(np.float32)
            rows = slice(first_row, first_row + k)
            decisions = (get_spatial_roughness(u32.astype(np.float64), block_shape) < thresholds[0]) & (
                roughness[rows] < thresholds[1]
            )
            decisions = filter_by_failures(torch.from_numpy(decisions), self._max_consecutive_failures).numpy()
            spatial_std = u32.std(axis=0, ddof=1)
            kept.append(np.flatnonzero(decisions & (temporal_std[rows] > 1e-6) & (spatial_std > 1e-6)))

        # U and u_local_projector as masknmf assembles them, and the columns of the file of V of the kept components
        block_weights = construct_weighting_scheme(*block_shape).numpy()
        pixel_index = np.arange(height * width).reshape(height, width)
        cumulative_weights = np.zeros((height, width))
        entries, v_columns = [], []
        n_columns = 0
        for (row, column), u, first_row, block_kept in zip(origins, spatial, second.row_ptr, kept):
            if block_kept.size == 0:
                continue
            pixels = (slice(row, row + block_shape[0]), slice(column, column + block_shape[1]))
            cumulative_weights[pixels] += block_weights
            components = u[:, block_kept].astype(np.float32)
            rows = np.repeat(pixel_index[pixels].ravel(), block_kept.size)
            columns = np.tile(np.arange(n_columns, n_columns + block_kept.size), n_pixels)
            entries.append((rows, columns, components.ravel(), (components * block_weights.reshape(-1, 1)).ravel()))
            v_columns.append(first_row + block_kept)
            n_columns += block_kept.size
        if n_columns == 0:
            raise ValueError("no block has components")
        rows, columns, unweighted, weighted = (np.concatenate(parts) for parts in zip(*entries))
        weighted = weighted / cumulative_weights.ravel()[rows]
        shape = (height * width, n_columns)
        u = scipy.sparse.csr_matrix((weighted, (rows, columns)), shape=shape)
        u_local_projector = scipy.sparse.csr_matrix((unweighted, (rows, columns)), shape=shape)

        # the file of V keeps only the columns of the kept components
        v_columns = np.concatenate(v_columns)
        if n_columns < v_file_columns:
            compact_v_file(v_path, n_frames, v_file_columns, v_columns, chunk)
            v_file_columns, v_columns = n_columns, np.arange(n_columns)

        # masknmf's coefficients of the trend of the values, those of the values less offset plus offset, since the
        # functions of the basis sum to 1 at each frame
        trend_coefficients = None
        if detrender is not None:
            trend_coefficients = (coefficients + offset.reshape(1, -1)).astype(np.float32)
        compression = OutOfCoreCompression(
            shape=(n_frames, height, width),
            u=u,
            u_local_projector=u_local_projector,
            v_path=v_path,
            v_file_columns=v_file_columns,
            v_columns=v_columns,
            mean_image=(raw_sums[0] / n_frames + offset).astype(np.float32),
            noise_std_image=noise_std.astype(np.float32),
            streaming_chunk_frames=chunk,
            trend_coefficients=trend_coefficients,
            detrender=detrender,
        )
        return compression if registration is None else (registration, compression)
