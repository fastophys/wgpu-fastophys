"""
masknmf's demixing of an out-of-core compression, with V read from its file in chunks of frames: OutOfCoreDemixer
"""

from collections.abc import Callable, Iterator
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass

import numpy as np
import pygfx
import scipy.sparse as sp
import torch
import wgpu
from masknmf.demixing import NoSignalsDetectedError
from masknmf.demixing.demixing_results import DemixingResults

from ..core._computation import GPUComputation
from ..core._detrend import MAX_ENVELOPE_BYTES, SplineDetrender
from ..core._gpu import (
    create_buffer,
    create_empty_buffer,
    dispatch_grid,
    encode_readback,
    read_buffer,
    read_buffers,
    read_mapped_values,
    round_up,
    set_constants_and_resources,
)
from ..compress._buffers import CompressionBuffers, get_compression
from ..compress._compressor import measure_device_memory
from ..demix._buffers import SignalBuffers
from ..demix._correlation import CorrelationImages
from ..demix._demixer import despeckle_signals, fit_affine_scales
from ..demix._hals import HALS
from ..demix._merge import SignalMerger
from ..demix._results import get_demixing_results
from ..demix._superpixels import get_patch_pairs, get_patches, select_pure_superpixels
from ._background import OutOfCoreFluctuatingBaseline
from ._compressor import OutOfCoreCompression, get_sparse_tensor
from ._local_correlation import OutOfCoreLocalCorrelationImage
from ._sums import add_to_sums

# the frames of the windows of the local correlation image of an initialization, which overlap by half
WINDOW_FRAMES = 10_000
# the bytes of V of a chunk of frames by default
CHUNK_BYTES = 64 << 20
# the bytes of each write_buffer of the rows of V of a chunk: write_buffer holds the queue while it copies the data,
# and the writes and submissions of the main thread wait for it
UPLOAD_PIECE_BYTES = 8 << 20
# the part of the free GPU memory, less the estimated buffers that the steps make later, that the chunks of V that
# stay on the GPU take, and the bytes that it leaves free besides
RESIDENT_PART = 0.8
RESIDENT_MARGIN_BYTES = 512 << 20


def get_window_starts(n_frames: int, window_frames: int) -> list[int]:
    """the first frames of the windows of window_frames frames every window_frames // 2 frames, the last one ending at
    the last frame"""
    if n_frames <= window_frames:
        return [0]
    starts = list(range(0, n_frames - window_frames + 1, window_frames // 2))
    return starts if starts[-1] + window_frames == n_frames else starts + [n_frames - window_frames]


@dataclass
class TraceSums:
    """
    Sums over all frames of the traces c of signals: their sums [n] and max |c| [n], their means and the norms of c less
    the mean [n] and the sums of the standardized traces c~ [n] (standardize.wgsl), V c [rank, n] and c c^T [n, n], and
    with a ring term c q1^T [n, ring_rank_padded], float64
    """

    sums: np.ndarray
    max_abs: np.ndarray
    vc: np.ndarray
    cc: np.ndarray
    means: np.ndarray | None = None
    norms: np.ndarray | None = None
    tilde_sums: np.ndarray | None = None
    cq: np.ndarray | None = None

    def select(self, indices: np.ndarray) -> "TraceSums":
        """the sums of the signals indices"""
        pick = lambda x: None if x is None else x[indices]
        return TraceSums(
            self.sums[indices],
            self.max_abs[indices],
            self.vc[:, indices],
            self.cc[np.ix_(indices, indices)],
            pick(self.means),
            pick(self.norms),
            pick(self.tilde_sums),
            pick(self.cq),
        )


class OutOfCoreCorrelationImages(CorrelationImages):
    """
    The CorrelationImages of a movie of chunk_frames frames whose V each chunk overwrites (OutOfCoreDemixer), over all
    n_frames frames: the Gram matrices of the cells summed over the chunks of read_chunks, which writes V of each
    chunk into the buffer of the movie, and v_sums, the row sums of V over all frames. Their standardized traces, W
    and the products of the traces come from the sums ``trace_sums`` of the signals, as masknmf's formulas give them
    from the frames: c~ = (c - m) / |c - m|, W = V c~ = (V c - V 1 m) / |c - m|, c_s . c~_i = (c_s . c_i - m_i
    sum(c_s)) / |c_i - m_i|, 0 where the norm is 0. The products with the ring term q1 come from ``ring_sums``, V q1^T,
    q1 q1^T and q1 1, and from c q1^T of trace_sums: c~ q1^T = (c q1^T - m (q1 1)^T) / |c - m|.
    """

    def __init__(self, compression: CompressionBuffers, n_frames: int, read_chunks, v_sums: np.ndarray):
        self._all_frames = n_frames
        self._read_chunks = read_chunks
        self._all_v_sums = v_sums
        # the sums of the current signals and of the current ring term ("v_q1", "q1_gram", "q1_sums")
        self.trace_sums = None
        self.ring_sums = None
        super().__init__(compression)

    @property
    def n_frames(self) -> int:
        return self._all_frames

    def _encode_v_gram(self, encoder):
        device = pygfx.renderers.wgpu.get_shared().device
        comp = self._compression
        v = comp.temporal_compressed
        n_frames_padded = comp.n_frames_padded
        gram = self._buffer("chunk_gram", 4 * self._gram_size)
        total = np.zeros(self._gram_size)
        for _ in self._read_chunks():
            chunk_encoder = self._new_encoder()
            self._encode_cell_gram(chunk_encoder, "v", v, v, n_frames_padded, n_frames_padded, gram, symmetric=True)
            self._submit(chunk_encoder)
            total += read_buffer(gram, np.float32, (self._gram_size,))
        device.queue.write_buffer(self._gram, 0, total.astype(np.float32))
        device.queue.write_buffer(self._v_sums, 0, self._all_v_sums.astype(np.float32))

    def _encode_standardize(self, encoder, signals):
        device = pygfx.renderers.wgpu.get_shared().device
        sums = self.trace_sums
        n = signals.n_signals
        stats = self._buffer("stats", 16 * n)
        max_abs = self._buffer("max_abs", 4 * n)
        values = np.stack([sums.means, sums.norms, sums.tilde_sums, sums.sums], axis=1)
        device.queue.write_buffer(stats, 0, values.astype(np.float32))
        device.queue.write_buffer(max_abs, 0, sums.max_abs.astype(np.float32))
        return None, stats, max_abs

    def _encode_w(self, encoder, key, c_tilde, signals, out):
        device = pygfx.renderers.wgpu.get_shared().device
        sums = self.trace_sums
        w = np.zeros((self._compression.rank, round_up(signals.size, 4)))
        norms = sums.norms[signals]
        with np.errstate(divide="ignore", invalid="ignore"):
            w[:, : signals.size] = (sums.vc[:, signals] - self._all_v_sums[:, None] * sums.means[signals]) / norms
        w[:, np.flatnonzero(norms == 0)] = 0.0
        device.queue.write_buffer(out, 0, w.astype(np.float32))

    def _encode_trace_products(self, encoder, key, signals, c_tilde, graph, graph_buffers, products, self_products):
        device = pygfx.renderers.wgpu.get_shared().device
        sums = self.trace_sums
        neighbor_ptr, neighbors = (np.asarray(x, dtype=np.int64) for x in graph)
        edge_signals = np.repeat(np.arange(signals.n_signals), np.diff(neighbor_ptr))
        norms = sums.norms
        with np.errstate(divide="ignore", invalid="ignore"):
            values = (sums.cc[neighbors, edge_signals] - sums.means[edge_signals] * sums.sums[neighbors]) / norms[
                edge_signals
            ]
            values[norms[edge_signals] == 0] = 0.0
            if neighbors.size > 0:
                device.queue.write_buffer(products, 0, values.astype(np.float32))
            if self_products is not None:
                diagonal = (np.diag(sums.cc) - sums.means * sums.sums) / norms
                diagonal[norms == 0] = 0.0
                device.queue.write_buffer(self_products, 0, diagonal.astype(np.float32))

    def _write_sums(self, name: str, values: np.ndarray) -> wgpu.GPUBuffer:
        """the sums values, float32, into the buffer name"""
        device = pygfx.renderers.wgpu.get_shared().device
        buffer = self._buffer(name, 4 * values.size)
        device.queue.write_buffer(buffer, 0, np.ascontiguousarray(values, dtype=np.float32))
        return buffer

    def _encode_v_q1(self, encoder, signals):
        return self._write_sums("x", self.ring_sums["v_q1"])

    def _encode_q1_gram(self, encoder, signals):
        return self._write_sums("h", self.ring_sums["q1_gram"])

    def _encode_q1_sums(self, encoder, signals):
        q1_sums = np.zeros((4, signals.ring_rank_padded))
        q1_sums[0] = self.ring_sums["q1_sums"]
        return self._write_sums("q1_sums", q1_sums)

    def _encode_c_q1(self, encoder, c_tilde, signals):
        sums = self.trace_sums
        c_q1 = np.zeros((round_up(signals.n_signals, 4), signals.ring_rank_padded))
        q1_sums = self.ring_sums["q1_sums"]
        with np.errstate(divide="ignore", invalid="ignore"):
            c_q1[: signals.n_signals] = (sums.cq - sums.means[:, None] * q1_sums) / sums.norms[:, None]
        c_q1[np.flatnonzero(sums.norms == 0)] = 0.0
        return self._write_sums("c_q1", c_q1)


class OutOfCoreMerger(SignalMerger):
    """The SignalMerger of OutOfCoreDemixer, its rank-1 fits by fit(signals, components, unions, entries) over all
    frames"""

    def __init__(self, compression: CompressionBuffers, frame_batch_size: int | None, fit):
        super().__init__(compression, frame_batch_size)
        self._fit_frames = fit

    def _fit(self, signals, components, unions, entries):
        return self._fit_frames(signals, components, unions, entries)


@dataclass
class OutOfCoreSignals:
    """
    Signals of OutOfCoreDemixer, the entries of a: a_pixels and a_signals [n_entries], sorted by (signal, pixel), with
    the values a_values, of n_signals signals, and their traces: the columns c_columns of c, float32 [n_frames, *] with
    a frame per row
    """

    a_pixels: np.ndarray
    a_signals: np.ndarray
    a_values: np.ndarray
    n_signals: int
    c: np.ndarray
    c_columns: np.ndarray


class OutOfCoreDemixer(GPUComputation):
    """
    masknmf's demixing (InitializingState, DemixingState) of an out-of-core compression, V read from its file in chunks
    of chunk_frames frames, by default chunks of CHUNK_BYTES of V, the traces and the ring term in the memory of the
    host. The first chunks of V stay on the GPU after their first read, as many as fit (_get_resident_chunks); the
    others go to the GPU as the rows of the file, and v_columns.wgsl selects their columns, offsets and transposes them.
    ``initialize_signals`` finds new signals, before the first pass from the largest value of each pixel over the local
    correlation images of windows of window_frames frames that overlap by half, each as the Demixer computes it for a
    movie of these frames (``get_correlation_image``), after a pass from those of the residual of its signals; its
    other steps use all frames. ``initialize_signals_custom`` fits given signals. ``demix`` runs a pass from initial
    signals, whose outputs ``get_results`` exports.

    Parameters
    ----------
    compression: OutOfCoreCompression

    window_frames: int
        the frames of the windows of the local correlation image, at most the frames of the compression

    chunk_frames: int, optional
        the frames of V read at once

    frame_batch_size: int
        masknmf's frame_batch_size (SignalDemixer's default), the max number of signals of a group
    """

    def __init__(
        self,
        compression: OutOfCoreCompression,
        window_frames: int = WINDOW_FRAMES,
        chunk_frames: int | None = None,
        frame_batch_size: int = 5000,
    ):
        super().__init__()
        device = pygfx.renderers.wgpu.get_shared().device
        n_frames, height, width = compression.shape
        self._compression = compression
        self.window_frames = min(window_frames, n_frames)
        if chunk_frames is None:
            chunk_frames = max(64, CHUNK_BYTES // (4 * compression.rank) // 4 * 4)
        self._chunk_frames = min(chunk_frames, n_frames)
        self._frame_batch_size = frame_batch_size
        # the file of V, its columns and their offsets for v_columns.wgsl, the chunks of V that stay on the GPU by
        # index, their most number, set at the first read, and the chunk whose rows of the file of V are on the GPU
        self._v_file = np.memmap(
            compression.v_path, dtype=np.float32, mode="r", shape=(n_frames, compression.v_file_columns)
        )
        offsets = np.zeros(compression.rank) if compression.v_offsets is None else compression.v_offsets
        self._v_columns = create_buffer(device, compression.v_columns.astype(np.uint32))
        self._v_offsets = create_buffer(device, offsets.astype(np.float32))
        self._resident = {}
        self._n_resident = None
        self._rows_chunk = None
        # the thread that uploads the rows of the next chunk (_prefetch_v), and its upload that is not known to be done
        self._upload_thread = ThreadPoolExecutor(max_workers=1)
        self._pending_upload: Future | None = None
        # the thread that adds the values that a read downloads for each chunk to its sums on the host, chunk after
        # chunk, while the GPU works on the next chunk (_read_traces), and computes c and q1 of the next chunk
        # (_prefetch_v): (first frame, the rows of _get_chunk_rows or their Future) of the chunk of the last
        self._host_thread = ThreadPoolExecutor(max_workers=1)
        self._prepared_rows = None
        # c Omega of the random matrices of Y of the main read before a support update, for the correction of Y after
        # it (_correct_next_y): {"columns": the columns of c of the signals, "products": {(k, seed): c Omega}}
        self._y_traces = None
        # U, its local projector and the images on the GPU without V, for movies of the frames of windows and chunks
        self._spatial = CompressionBuffers(
            {
                "shape": compression.shape,
                "u": get_sparse_tensor(compression.u),
                "v": None,
                "mean_img": torch.from_numpy(compression.mean_image),
                "var_img": torch.from_numpy(compression.noise_std_image),
                "u_local_projector": get_sparse_tensor(compression.u_local_projector),
                "spatial_trend_basis": None,
                "temporal_trend_basis": None,
            }
        )
        # the movie of a chunk of frames, whose buffer of V each chunk overwrites
        self._movie = self._spatial.with_temporal(
            self._buffer("v", 4 * compression.rank * round_up(self._chunk_frames, 4)),
            compression.mean_image,
            compression.noise_std_image,
            self._chunk_frames,
        )
        # the mean of the rows of V over all frames, float64, from the reads of the windows or of a custom
        # initialization, that from the windows, and the robust noise term of each window by its first frame
        self._v_mean = None
        self._window_v_mean = None
        self._window_noise = {}
        # the movie of window_frames frames of get_correlation_image and its local correlation image, made at the first
        # use
        self._window_movie = None
        self._window_local = None
        # the local correlation image, the peaks and the pure superpixels of the last initialize_signals
        self._superpixels = None
        # whether the outputs of the last pass of demix are computed, and its global residual correlation image, which
        # get_results computes with the sign and detrender of the pass
        self._pass_done = False
        self._residual_image = None
        self._residual_image_parameters = None
        # the signals of demix, their traces at the columns ``columns`` of c [n_frames, *], and the steps of demix: the
        # ring model of the downsampling factor and ring radius of the last pass, the background rank, q1 of the ring
        # term [n_frames, ring_rank_padded] and the sums of q1 of the last ring update
        self._signals = None
        self.columns = None
        self._c = None
        self._hals = None
        self._correlation = None
        self._merger = None
        self._background = None
        self._background_parameters = None
        self._background_rank = None
        self._ring_sums = None
        self._q1 = None

    def initialize_signals(
        self,
        mad_threshold: int = 1,
        mad_correlation_threshold: float = 0.9,
        min_peak_distance: int = 3,
        residual_threshold: float = 0.3,
        patch_size: tuple[int, int] = (100, 100),
        detrender: SplineDetrender | None = None,
        sign: str = "unconstrained",
        carry_background: bool = False,
    ) -> OutOfCoreSignals:
        """
        masknmf's superpixel initialization (InitializingState._initialize_signals_superpixels, superpixel_init), as
        Demixer.initialize_signals, of U V before the first pass, or of the residual of the signals of the last pass
        of ``demix``, with their ring term if carry_background. The peaks above mad_correlation_threshold of the
        local correlation image of get_correlation_image with mad_threshold, sign and detrender, the max of their
        windows of min_peak_distance pixels around them, are one-pixel signals, updated with the signals by one
        temporal and one spatial HALS update over all frames (spatial_temporal_ini_uv). Of them the pure superpixels of
        each patch of patch_size pixels are selected by successive projection with residual_threshold, from the
        products of their traces over all frames.

        Returns the signals, unchanged, followed by the pure superpixels, their traces in the memory of the host,
        without a ring term: ``demix`` starts without one. The signals of the demixer do not change. Raises
        NoSignalsDetectedError without peaks or pure superpixels.
        """
        if self._signals is not None:
            return self._initialize_on_residual(
                mad_threshold,
                mad_correlation_threshold,
                min_peak_distance,
                residual_threshold,
                patch_size,
                detrender,
                sign,
                carry_background,
            )
        fov_shape = self._compression.shape[1:]
        image = self.get_correlation_image(mad_threshold, sign, detrender)
        peaks = self._find_peaks(image, mad_correlation_threshold, min_peak_distance)
        patches, patch_ptr, members = get_patches(peaks, fov_shape, patch_size)
        neighbor_ptr, neighbors = get_patch_pairs(patches, patch_ptr, members)
        rows = self._compression.u[peaks]
        baselines = rows @ self._v_mean
        traces = np.empty((self._compression.shape[0], peaks.size), dtype=np.float32)
        sums, self_products, pair_products, v_products = self._get_superpixel_sums(
            rows, baselines.astype(np.float32), neighbor_ptr, neighbors, traces
        )

        # masknmf's spatial HALS update (spatial_update_hals) of the values 1 with the traces c, with the baseline
        # b = U mean(V) - mean(c) after the temporal update: a = max(1 + U V c / |c|^2 - c^T c / |c|^2 - b sum(c) /
        # |c|^2, 0), as each signal is the only one at its pixel
        n_frames = self._compression.shape[0]
        n_peaks = peaks.size
        entry_peaks = np.repeat(np.arange(n_peaks), np.diff(rows.indptr))
        with np.errstate(divide="ignore", invalid="ignore"):
            term1 = np.bincount(entry_peaks, weights=rows.data * v_products, minlength=n_peaks) / self_products
            term2 = self_products / self_products
            b = baselines - sums / n_frames
            a = np.maximum(1.0 + term1 - term2 - b * (sums / self_products), 0.0)

        pure = select_pure_superpixels(
            patch_ptr, members, neighbor_ptr, pair_products, self_products, sums, residual_threshold
        )
        if pure.size == 0:
            raise NoSignalsDetectedError(
                "No pure superpixels passed the residual threshold. Lower the threshold or verify input data quality."
            )
        self._superpixels = (image, peaks, peaks[pure])
        return OutOfCoreSignals(
            peaks[pure], np.arange(pure.size), a[pure].astype(np.float32), pure.size, traces, pure
        )

    def _initialize_on_residual(
        self,
        mad_threshold: int,
        mad_correlation_threshold: float,
        min_peak_distance: int,
        residual_threshold: float,
        patch_size: tuple[int, int],
        detrender: SplineDetrender | None,
        sign: str,
        carry_background: bool,
    ) -> OutOfCoreSignals:
        """
        initialize_signals after a pass, as Demixer.initialize_signals: the local correlation image of the residual
        of the signals, with their ring term if carry_background, then masknmf's spatial_temporal_ini_uv without a ring
        term of the signals followed by a one-pixel signal of value 1 and trace 0 at each peak, with masknmf's baseline
        b = x - a mean(c), x = U mean(V) - a mean(c) of the traces before the updates: one read of V and c for the
        temporal update and the sums of the spatial update and of the pure superpixels, which keeps the traces, then
        the spatial update
        """
        device = pygfx.renderers.wgpu.get_shared().device
        comp = self._compression
        n_frames, height, width = comp.shape
        n_padded = round_up(self._chunk_frames, 4)
        old = self._signals
        n_old = old.n_signals
        old_pixels = old.structures["a_pixels"].astype(np.int64)
        old_entry_signals = np.repeat(np.arange(n_old), np.diff(old.structures["a_ptr"]))
        old_values = read_buffer(old.buffers["a_values"], np.float32, (old_pixels.size,)).copy()
        without_ring = SignalBuffers.from_buffers(
            self._movie,
            old_pixels,
            old_entry_signals,
            n_old,
            old.buffers["a_values"],
            old.buffers["temporal_demixed"],
            old.buffers["b"],
            self._frame_batch_size,
        )
        image = self.get_correlation_image(mad_threshold, sign, detrender, old if carry_background else without_ring)
        peaks = self._find_peaks(image, mad_correlation_threshold, min_peak_distance)
        n = n_old + peaks.size
        pixels = np.concatenate([old_pixels, peaks])
        entry_signals = np.concatenate([old_entry_signals, n_old + np.arange(peaks.size)])
        values = np.concatenate([old_values, np.ones(peaks.size, dtype=np.float32)])
        superpixels = SignalBuffers.from_buffers(
            self._movie,
            pixels,
            entry_signals,
            n,
            create_buffer(device, values),
            create_empty_buffer(device, 4 * n * n_padded),
            create_empty_buffer(device, 4 * height * width),
            self._frame_batch_size,
        )
        self._hals.set_signals(superpixels)

        # x and b from the sums of the traces before the updates, those of the pass and zeros
        a = sp.csr_matrix((values.astype(np.float64), (pixels, entry_signals)), shape=(height * width, n))
        old_sums = np.concatenate([self._correlation.trace_sums.sums, np.zeros(peaks.size)])
        x = comp.u @ self._v_mean - a @ (old_sums / n_frames)
        device.queue.write_buffer(superpixels.buffers["b"], 0, (x - a @ (old_sums / n_frames)).astype(np.float32))

        # one read: the temporal update, the sums of the spatial update, the sums of the traces and the products of
        # those of the peaks of each patch (trace_products.wgsl, the signals before them without pairs). traces gets
        # the traces of the signals, unchanged, then the new ones of the peaks
        patches, patch_ptr, members = get_patches(peaks, (height, width), patch_size)
        neighbor_ptr, neighbors = get_patch_pairs(patches, patch_ptr, members)
        products = self._shader("trace_products", "superpixels", reductions=True)
        set_constants_and_resources(
            products,
            {"n4": n_padded // 4},
            {
                0: superpixels.buffers["temporal_demixed"],
                1: superpixels.buffers["temporal_demixed"],
                2: create_buffer(device, np.concatenate([np.zeros(n_old), neighbor_ptr]).astype(np.uint32)),
                3: create_buffer(device, (n_old + neighbors).astype(np.uint32)),
                4: self._buffer("pair_products", 4 * neighbors.size),
                5: self._buffer("self_products", 4 * n),
            },
        )
        products.set_uniform(6, np.array([n, 0, 0, 0], dtype=np.uint32))
        traces = np.empty((n_frames, n), dtype=np.float32)
        s = superpixels.structures
        sizes = {"c_sum": n, "c_sq": n, "gram": s["neighbors"].size, "diff": s["n_pair_values"]}
        sums = {name: np.zeros(size) for name, size in sizes.items()}
        c_sums = np.zeros(n)
        pair_products = np.zeros(neighbors.size)
        self_products = np.zeros(n)
        ones = self._buffer("ones", 4 * n)
        device.queue.write_buffer(ones, 0, np.ones(n, dtype=np.float32))
        for first in range(0, n_frames, self._chunk_frames):
            last = min(first + self._chunk_frames, n_frames)
            self._write_v(first, last)
            old_c = self._c[first:last][:, self.columns]
            c = np.zeros((n, n_padded), dtype=np.float32)
            c[:n_old, : last - first] = old_c.T
            device.queue.write_buffer(superpixels.buffers["temporal_demixed"], 0, c)
            encoder = self._new_encoder()
            self._hals.temporal_update(True, encoder)
            self._hals.encode_spatial_sums(encoder, ones)
            products.encode(encoder, *dispatch_grid(n))
            self._submit(encoder)
            self._prefetch_v(last, with_traces=False)
            # c and the sums of the chunk in one transfer
            sum_names = [name for name, size in sizes.items() if size > 0]
            values = iter(
                read_buffers(
                    [(superpixels.buffers["temporal_demixed"], np.float32, (n, n_padded))]
                    + [(self._hals.spatial_sums[name], np.float32, (sizes[name],)) for name in sum_names]
                    + ([(self._buffers["pair_products"], np.float32, (neighbors.size,))] if neighbors.size > 0 else [])
                    + [(self._buffers["self_products"], np.float32, (n,))]
                )
            )
            c = next(values)[:, : last - first]
            traces[first:last, :n_old] = old_c
            traces[first:last, n_old:] = c[n_old:].T
            c_sums += c.sum(axis=1, dtype=np.float64)
            for name in sum_names:
                sums[name] += next(values)
            if neighbors.size > 0:
                pair_products += next(values)
            self_products += next(values)

        # the spatial update with b from the new traces, then the pure superpixels
        device.queue.write_buffer(superpixels.buffers["b"], 0, (x - a @ (c_sums / n_frames)).astype(np.float32))
        self._spatial_update(sums, superpixels)
        new_values = read_buffer(superpixels.buffers["a_values"], np.float32, (pixels.size,))
        pure = select_pure_superpixels(
            patch_ptr, members, neighbor_ptr, pair_products, self_products[n_old:], c_sums[n_old:], residual_threshold
        )
        if pure.size == 0:
            raise NoSignalsDetectedError(
                "No pure superpixels passed the residual threshold. Lower the threshold or verify input data quality."
            )
        self._superpixels = (image, peaks, peaks[pure])
        return OutOfCoreSignals(
            np.concatenate([old_pixels, peaks[pure]]),
            np.concatenate([old_entry_signals, n_old + np.arange(pure.size)]),
            np.concatenate([old_values, new_values[old_pixels.size + pure]]),
            n_old + pure.size,
            traces,
            np.concatenate([np.arange(n_old), n_old + pure]),
        )

    def initialize_signals_custom(self, signals: OutOfCoreSignals, c_nonneg: bool = True) -> OutOfCoreSignals:
        """
        masknmf's custom initialization (InitializingState._initialize_signals_custom, process_custom_signals) of
        signals, footprints and traces of the same frames, as Demixer.initialize_signals_custom: the traces scaled by
        masknmf's affine fit (fit_affine_scales, from V c^T, c^T c and the sums of c in one read), the signals whose
        scaled trace is 0 dropped.

        Returns the signals of the last pass of ``demix``, unchanged, followed by the custom signals, their traces in
        the memory of the host. The signals of the demixer do not change.
        """
        device = pygfx.renderers.wgpu.get_shared().device
        comp = self._compression
        n_frames, height, width = comp.shape
        n_padded = round_up(self._chunk_frames, 4)
        n = signals.n_signals
        n4 = round_up(n, 4)
        a = torch.sparse_coo_tensor(
            np.stack([np.asarray(signals.a_pixels, dtype=np.int64), np.asarray(signals.a_signals, dtype=np.int64)]),
            np.asarray(signals.a_values, dtype=np.float32),
            (height * width, n),
        ).coalesce()

        # W = V c^T, c^T c and the sums of c over all frames, and the sums of the rows of V
        w = np.zeros((comp.rank, n))
        ctc = np.zeros((n, n))
        c_sums = np.zeros(n)
        v_sums = np.zeros(comp.rank)
        c_t = self._buffer("custom_c_t", 4 * n4 * n_padded)
        w_chunk = self._buffer("custom_w", 4 * comp.rank * n4)
        for first in range(0, n_frames, self._chunk_frames):
            last = min(first + self._chunk_frames, n_frames)
            self._write_v(first, last)
            c = np.asarray(signals.c[first:last][:, signals.c_columns])
            padded = np.zeros((n4, n_padded), dtype=np.float32)
            padded[:n, : last - first] = c.T
            device.queue.write_buffer(c_t, 0, padded)
            encoder = self._new_encoder()
            g = self._gemm("custom_w")
            g.set_arguments(self._buffers["v"], c_t, w_chunk, comp.rank, n4, n_padded)
            g.encode(encoder)
            self._submit(encoder)
            self._prefetch_v(last, with_traces=False)
            # the sums of the rows of V in the layout of the buffer of the movie, on the host
            v = np.zeros((comp.rank, n_padded), dtype=np.float32)
            v[:, : last - first] = comp.read_v(first, last).T
            v_sums += v.sum(axis=1, dtype=np.float64)
            w += read_buffer(w_chunk, np.float32, (comp.rank, n4))[:, :n]
            c64 = c.astype(np.float64)
            ctc += c64.T @ c64
            c_sums += c64.sum(axis=0)
        self._v_mean = v_sums / n_frames
        scales = fit_affine_scales(
            a, get_sparse_tensor(comp.u), w, ctc, c_sums, comp.u @ self._v_mean, n_frames, c_nonneg
        ).astype(np.float32)

        # the traces of the signals of the last pass, then the scaled ones, the signals whose scaled trace is 0 dropped
        n_old = 0 if self._signals is None else self._signals.n_signals
        traces = np.empty((n_frames, n_old + n), dtype=np.float32)
        norms = np.zeros(n)
        for first in range(0, n_frames, self._chunk_frames):
            last = min(first + self._chunk_frames, n_frames)
            c = signals.c[first:last][:, signals.c_columns] * scales
            traces[first:last, n_old:] = c
            norms += np.einsum("ij,ij->j", c, c, dtype=np.float64)
            if n_old > 0:
                traces[first:last, :n_old] = self._c[first:last][:, self.columns]
        keep = np.flatnonzero(norms)
        a = torch.index_select(a, 1, torch.from_numpy(keep)).coalesce()
        pixels, entry_signals = a.indices().numpy()
        values = a.values().numpy()
        columns = n_old + keep
        if self._signals is not None:
            old = self.get_signals()
            pixels = np.concatenate([old.a_pixels, pixels])
            entry_signals = np.concatenate([old.a_signals, n_old + entry_signals])
            values = np.concatenate([old.a_values, values])
            columns = np.concatenate([np.arange(n_old), columns])
        order = np.lexsort((pixels, entry_signals))
        return OutOfCoreSignals(pixels[order], entry_signals[order], values[order], n_old + keep.size, traces, columns)

    def get_signals(self) -> OutOfCoreSignals:
        """the signals of ``demix``, of its last iteration or the end of its last pass, with their traces"""
        signals = self._signals
        s = signals.structures
        return OutOfCoreSignals(
            s["a_pixels"].astype(np.int64),
            np.repeat(np.arange(signals.n_signals), np.diff(s["a_ptr"])),
            read_buffer(signals.buffers["a_values"], np.float32, (s["a_pixels"].size,)).copy(),
            signals.n_signals,
            self._c,
            self.columns.copy(),
        )

    def get_correlation_image(
        self,
        mad_threshold: int = 1,
        sign: str = "unconstrained",
        detrender: SplineDetrender | None = None,
        signals: SignalBuffers | None = None,
    ) -> np.ndarray:
        """
        The largest value of each pixel over masknmf's local correlation images of U V, or of the residual
        U V - a c^T - U q0 q1 of signals, the signals of demix with their ring term, in windows of window_frames frames
        every window_frames // 2 frames, the last one ending at the last frame (get_window_starts): each as the Demixer
        computes it for a movie of the frames of the window, with the robust noise term of these frames
        (CorrelationImages, LocalCorrelationImage), its traces detrended by detrender, a SplineDetrender of
        window_frames frames, if given. c and q1 of each window come from their arrays. V of a window goes to the GPU
        as the rows of the file of V (_write_window_v). With a ring term, V - q0 q1 of the window replaces V in its
        buffer (out_of_core/subtract_ring.wgsl, the sums of subtract_ring.wgsl in VRAM), and its local correlation image
        is that of the signals without the ring term (LocalCorrelationImage then needs no buffer of its own for
        V - q0 q1). Keeps the mean of the rows of V over all frames, computed at the first call from the frames of each
        window after those of the window before.
        """
        device = pygfx.renderers.wgpu.get_shared().device
        comp = self._compression
        n_frames, height, width = comp.shape
        window = self.window_frames
        n_frames_padded = round_up(window, 4)
        # the movie of a window and its local correlation image, kept so that the largest buffers are not made again
        # for each image, and the signals on the movie, whose V and c each window overwrites
        if self._window_local is None:
            v_buffer = create_empty_buffer(device, 4 * comp.rank * n_frames_padded)
            self._window_movie = self._spatial.with_temporal(v_buffer, comp.mean_image, comp.noise_std_image, window)
            self._window_local = OutOfCoreLocalCorrelationImage(self._window_movie)
        movie, local = self._window_movie, self._window_local
        v_buffer = movie.temporal_compressed
        window_signals = None
        subtract = None
        if signals is not None:
            s = signals.structures
            window_signals = SignalBuffers.from_buffers(
                movie,
                s["a_pixels"].astype(np.int64),
                np.repeat(np.arange(signals.n_signals), np.diff(s["a_ptr"])),
                signals.n_signals,
                signals.buffers["a_values"],
                create_empty_buffer(device, 4 * signals.n_signals * n_frames_padded),
                signals.buffers["b"],
                self._frame_batch_size,
            )
            if signals.ring_rank > 0:
                # V - q0 q1 of the window in place, q1 of its frames in a buffer of their own
                rrp = signals.ring_rank_padded
                window_q1 = self._buffer("window_q1", 4 * rrp * n_frames_padded)
                subtract = self._shader("out_of_core/subtract_ring")
                set_constants_and_resources(
                    subtract,
                    {"rank": comp.rank, "n4": n_frames_padded // 4, "ring_rank_padded": rrp},
                    {0: v_buffer, 1: signals.buffers["ring_left"], 2: window_q1},
                )
        image = np.full((height, width), -np.inf, dtype=np.float32)
        # the sums of the rows of V for their mean, at the first call
        v_sums = np.zeros(comp.rank) if self._window_v_mean is None else None
        previous_end = 0
        for first in get_window_starts(n_frames, window):
            # the frames of the window after those of the window before, from the file, for the sums
            if v_sums is not None:
                v_sums += comp.read_v(max(previous_end, first), first + window).sum(axis=0, dtype=np.float64)
            previous_end = first + window

            # V of the window on the GPU, for its robust noise term and the image
            self._write_window_v(first)
            if first not in self._window_noise:
                correlation = CorrelationImages(movie)
                self._window_noise[first] = correlation.robust_noise
                correlation.destroy()
            if window_signals is not None:
                c = np.zeros((signals.n_signals, n_frames_padded), dtype=np.float32)
                c[:, :window] = self._c[first : first + window][:, self.columns].T
                device.queue.write_buffer(window_signals.buffers["temporal_demixed"], 0, c)
            if subtract is not None:
                q1 = np.zeros((rrp, n_frames_padded), dtype=np.float32)
                q1[:, :window] = self._q1[first : first + window].T
                device.queue.write_buffer(window_q1, 0, q1)
                encoder = self._new_encoder()
                # workgroups of 256 vec4s of frames of 8 rows
                subtract.encode(encoder, -(-(n_frames_padded // 4) // 256), -(-comp.rank // 8))
                self._submit(encoder)
            local.compute(self._window_noise[first], mad_threshold, sign, window_signals, detrender)
            np.maximum(image, local.get_image(), out=image)
        if v_sums is not None:
            self._window_v_mean = v_sums / n_frames
        self._v_mean = self._window_v_mean
        return image

    def get_superpixels(self) -> tuple[np.ndarray, np.ndarray, np.ndarray] | None:
        """the local correlation image [height, width], the peaks and the pure superpixels (pixels in row-major order)
        of the last initialize_signals, or None"""
        return self._superpixels

    def demix(
        self,
        signals: OutOfCoreSignals,
        maxiter: int = 25,
        support_threshold: float | list | tuple = 0.9,
        deletion_threshold: float = 0.2,
        min_brightness: float | None = 1.0,
        ring_model_start_pt: int | None = 0,
        background_downsampling_factor: int = 20,
        ring_radius: int = 10,
        merge_threshold: float = 0.8,
        merge_overlap_threshold: float = 0.4,
        update_frequency: int = 4,
        c_nonneg: bool = True,
        reassign_background: bool = False,
        detrender: SplineDetrender | None = None,
        sign: str = "unconstrained",
        seed: int = 0,
        max_speckle_size: int | None = 3,
        speckle_connectivity: int = 8,
        speckle_rel_threshold: float = 0.1,
    ) -> Iterator[int]:
        """
        A pass of masknmf's demix from signals, the signals of initialize_signals or initialize_signals_custom, as
        Demixer.demix with its parameters, without a ring term at the start (carry_background False): a generator that
        yields each iteration after it and computes the outputs of the pass after the last one, which get_results
        exports, except the global residual correlation image, which get_results computes. c [n_frames, *] holds the
        traces of the current signals at its columns ``columns``, with room for the merged signals, and q1 [n_frames,
        ring_rank_padded] the ring term, float32 in the memory of the host, a frame per row.

        Each iteration reads V and c once, in chunks of frames: the spatial update from the sums over all frames of
        the read before, then the temporal update of each chunk, with the sums of its new c for the next spatial update
        (HALS of a movie of chunk_frames frames, its V and c those of the chunk). The temporal update of the last
        iteration is unconstrained. b is 0, as masknmf's static baseline in its loop. The signals whose a or c is 0
        after its update are deleted, as Demixer deletes them. Every update_frequency iterations, the support update
        of Demixer (``_update_supports``) from the sums of the traces over all frames (TraceSums). From iteration
        ring_model_start_pt on, the ring update of each iteration (OutOfCoreFluctuatingBaseline) reads V and c twice
        per SVD, except Y of its SVDs, which the read of the iteration before computes when no support update comes
        between, and Y of the second SVD of an estimate of the background rank, which the read of Y of the first one
        computes (get_y_requests). q1 and its sums over all frames come from the sums of the last SVD, and the sums of
        the spatial
        update from those of the read before without a ring term (_update_ring_right); after a deletion of signals
        whose trace is 0, from one more read of V and c (_read_ring_right). With
        max_speckle_size, the footprints are despeckled after the last iteration (despeckle_signals), then the ring
        term, if the ring model runs, and c are updated once more, c unconstrained, and the signals whose trace is
        identically zero are deleted. Then with reassign_background and a ring term, the part of it that the
        Laplacian attributes to the signals moves into c (_reassign_background). The outputs: the residual and
        background-to-signal correlation images from the sums of the last traces over all frames, and the global
        residual correlation image of get_correlation_image with a mad_threshold of 1, sign, the signals and
        detrender, a SplineDetrender of window_frames frames.
        """
        if maxiter < 1:
            raise ValueError("the out-of-core demix needs at least one iteration")
        if isinstance(support_threshold, (list, tuple)):
            if len(support_threshold) == 2:
                support_threshold = np.linspace(support_threshold[0], support_threshold[1], maxiter).tolist()
            elif len(support_threshold) != maxiter:
                raise ValueError(f"Length of list ``support_threshold`` is not equal to maxiter, which is {maxiter}")
        elif isinstance(support_threshold, float):
            support_threshold = [support_threshold] * maxiter
        else:
            raise ValueError(f"support_threshold has invalid type: {type(support_threshold)}")
        min_brightness_list = [None] * maxiter if min_brightness is None else np.linspace(0, min_brightness, maxiter)
        device = pygfx.renderers.wgpu.get_shared().device
        comp = self._compression
        n_frames, height, width = comp.shape
        n_signals = signals.n_signals
        n_padded = round_up(self._chunk_frames, 4)
        movie = self._movie
        # the signals on the movie of a chunk of frames, whose buffer of c each chunk overwrites
        signal_buffers = SignalBuffers.from_buffers(
            movie,
            np.asarray(signals.a_pixels, dtype=np.int64),
            np.asarray(signals.a_signals, dtype=np.int64),
            n_signals,
            create_buffer(device, np.asarray(signals.a_values, dtype=np.float32)),
            create_empty_buffer(device, 4 * n_signals * n_padded),
            create_empty_buffer(device, 4 * height * width),
            self._frame_batch_size,
        )
        if self._hals is None:
            self._hals = HALS(movie, signal_buffers)
            self._correlation = OutOfCoreCorrelationImages(
                movie, n_frames, self._read_v_chunks, self._v_mean * n_frames
            )
            self._merger = OutOfCoreMerger(movie, self._frame_batch_size, self._fit_merges)
        else:
            self._hals.set_signals(signal_buffers)
        if self._background_parameters != (background_downsampling_factor, ring_radius):
            self._background = OutOfCoreFluctuatingBaseline(
                movie,
                get_sparse_tensor(comp.u),
                background_downsampling_factor,
                ring_radius,
                n_frames,
                self._read_in_chunks_with_c,
            )
            self._background_parameters = (background_downsampling_factor, ring_radius)
        self._signals = signal_buffers
        self._background.set_signals(signal_buffers)
        self._background_rank = None
        # the seed of the next ring update, which uses it and the next one when it estimates the background rank
        self._next_seed = seed
        # c of this pass, with room for the merged signals: a merge of k signals adds one, so fewer than n_signals are
        # added in a pass
        self._c = np.zeros((n_frames, 2 * n_signals), dtype=np.float32)
        self._q1 = None
        self._n_columns = n_signals
        self.columns = np.arange(n_signals)

        self._pass_done = False
        # the spatial sums of the signals without a ring term, and Y of the ring update of the first iteration
        sums = self._read_traces(
            source=(signals.c, np.asarray(signals.c_columns)),
            y_request=self._get_y_request() if ring_model_start_pt == 0 else None,
        )
        background_enabled = False
        # whether W of the correlation images is that of the current c, after a support update
        supports_current = False
        for iteration in range(maxiter):
            if ring_model_start_pt is not None and iteration >= ring_model_start_pt:
                background_enabled = True
            if background_enabled:
                self._update_ring_term(self._take_seed())
                sums = self._update_ring_right(sums)
            elif sums is None:
                sums = self._read_traces()
            self._spatial_update(sums)
            s = self._signals.structures
            a = read_buffer(self._signals.buffers["a_values"], np.float32, (s["a_pixels"].size,))
            entry_signals = np.repeat(np.arange(self._signals.n_signals), np.diff(s["a_ptr"]))
            self._keep_signals(np.flatnonzero(np.bincount(entry_signals, weights=a, minlength=self._signals.n_signals)))
            nonneg = c_nonneg and iteration < maxiter - 1
            supports = bool(update_frequency) and (iteration + 1) % update_frequency == 0
            # the outputs need the sums of the last traces
            dense = supports or (iteration == maxiter - 1 and not max_speckle_size)
            # Y of the ring update of the next iteration, whose M is that of the new traces, with a support update
            # between them also c Omega for the correction of Y after it (_update_supports), and the random matrices
            # of an estimate of the background rank if it estimates the rank again
            next_ring = ring_model_start_pt is not None and iteration + 1 >= ring_model_start_pt
            y_request = None
            if next_ring and iteration < maxiter - 1:
                y_request = self._get_y_request(supports and min_brightness_list[iteration] is not None)
            sums, nonzero, c_sums, trace_sums = self._read_traces(
                update=nonneg, dense=dense, y_request=y_request, y_traces=supports and y_request is not None
            )
            # masknmf's deletion of the traces that sum to 0, or after an unconstrained update that are identically 0
            keep = np.flatnonzero(c_sums != 0 if nonneg else nonzero)
            if self._keep_signals(keep):
                sums = None
                if dense:
                    trace_sums = trace_sums.select(keep)
            supports_current = supports
            if supports:
                sums = self._update_supports(
                    trace_sums,
                    merge_threshold,
                    merge_overlap_threshold,
                    support_threshold[iteration],
                    deletion_threshold,
                    min_brightness_list[iteration],
                )
            yield iteration

        if max_speckle_size:
            # masknmf's despeckle_spatial and the refit after it: the ring term if the ring model runs, and c,
            # unconstrained
            self._set_signals(
                despeckle_signals(
                    movie,
                    self._signals,
                    max_speckle_size,
                    speckle_connectivity,
                    speckle_rel_threshold,
                    self._frame_batch_size,
                )
            )
            if background_enabled:
                self._update_ring_term(self._take_seed())
                self._update_ring_right(None, spatial=False)
            _, nonzero, _, trace_sums = self._read_traces(update=False, dense=True)
            keep = np.flatnonzero(nonzero)
            if self._keep_signals(keep):
                trace_sums = trace_sums.select(keep)
            supports_current = False
        if supports_current:
            # the sums of the signals after the support update, with their statistics
            trace_sums = self._correlation.trace_sums
        if reassign_background and self._signals.ring_rank > 0:
            trace_sums = self._reassign_background(trace_sums, max(1, ring_radius // 2))
            supports_current = False

        # the outputs of the pass, as Demixer computes them: W of the support update of the last iteration if it had
        # one, its merges, deletions and expansion keep c
        correlation = self._correlation
        if supports_current:
            correlation.update_residual(self._signals)
        else:
            trace_sums.means = trace_sums.sums / n_frames
            trace_sums.norms, trace_sums.tilde_sums = self._read_trace_stats(self.columns, trace_sums.means)
            correlation.trace_sums = trace_sums
            correlation.set_uv_norms(self._signals)
            correlation.update_residual(self._signals, np.zeros(0, dtype=np.int64))
        correlation.set_background_images(self._signals)
        # the GPU memory of the work buffers of the ring update, the next update makes them again
        self._background.destroy()
        # the global residual correlation image of the pass, computed by get_results
        self._residual_image = None
        self._residual_image_parameters = (sign, detrender)
        self._pass_done = True

    def get_results(self) -> DemixingResults:
        """masknmf's DemixingResults of the last pass of demix (get_demixing_results), with V read from its file into
        memory. The global residual correlation image of the pass is computed at the first call (get_correlation_image
        of the signals with mad_threshold 1 and the sign and detrender of the pass)."""
        if not self._pass_done:
            raise RuntimeError("get_results needs a finished pass of demix")
        if self._residual_image is None:
            sign, detrender = self._residual_image_parameters
            self._residual_image = self.get_correlation_image(1, sign, detrender, self._signals)
        comp = self._compression
        n_frames = comp.shape[0]
        chunk = self._chunk_frames
        signals = self._signals
        c = np.empty((n_frames, signals.n_signals), dtype=np.float32)
        for first in range(0, n_frames, chunk):
            c[first : first + chunk] = self._c[first : first + chunk][:, self.columns]
        ring_term = None
        if signals.ring_rank > 0:
            r = signals.ring_rank
            q0 = read_buffer(signals.buffers["ring_left"], np.float32, (comp.rank, signals.ring_rank_padded))
            ring_term = (q0[:, :r].copy(), np.ascontiguousarray(self._q1[:, :r].T))
        return get_demixing_results(
            get_compression(comp.to_compression_array()),
            signals,
            self._correlation,
            self._residual_image,
            c,
            ring_term,
        )

    @property
    def signals(self) -> SignalBuffers | None:
        """the signals of the current iteration of ``demix`` on the movie of a chunk of frames: a and the ring term q0,
        their traces in c at the columns ``columns``"""
        return self._signals

    @property
    def background_rank(self) -> int | None:
        """masknmf's background rank, None until the ring model estimates it"""
        return self._background_rank

    def _keep_signals(self, keep: np.ndarray) -> bool:
        """masknmf's delete_comp of the signals not in keep, sorted indices, and its update_hals_scheduler. Returns
        whether signals were deleted."""
        if keep.size == self._signals.n_signals:
            return False
        if keep.size == 0:
            raise ValueError("All Components are slated to be deleted")
        self._set_signals(self._signals.index_select(keep, self._frame_batch_size))
        self.columns = self.columns[keep]
        return True

    def _set_signals(self, signals: SignalBuffers):
        """the signals of the HALS updates and the ring model"""
        self._signals = signals
        self._hals.set_signals(signals)
        self._background.set_signals(signals)

    def _update_ring_term(self, seed: int):
        """masknmf's fluctuating_baseline_update over all frames (OutOfCoreFluctuatingBaseline.update), which
        estimates the background rank when it is None"""
        signals = self._signals
        ring_left = signals.buffers["ring_left"]
        self._background_rank = self._background.update(self._background_rank, seed)
        # the ring term is in new buffers when its padded rank changed
        if signals.buffers["ring_left"] is not ring_left:
            self._hals.set_signals(signals)

    def _take_seed(self) -> int:
        """the seed of the next ring update, after which the one of the update after it"""
        seed = self._next_seed
        self._next_seed += 2
        return seed

    def _get_y_request(self, estimate: bool = False) -> list[tuple[int, int]]:
        """the columns and the seeds of the random matrices of the next ring update, with estimate those of an estimate
        of the background rank, for Y from a read of _read_traces (OutOfCoreFluctuatingBaseline.get_y_requests)"""
        return self._background.get_y_requests(None if estimate else self._background_rank, self._next_seed)

    def _update_ring_right(self, sums: dict | None, spatial: bool = True) -> dict | None:
        """
        q1 of the ring term of the last ring update into q1 [n_frames, ring_rank_padded] and its sums over all frames,
        from the sums of its last SVD (OutOfCoreFluctuatingBaseline.write_ring_right). With spatial, returns the sums of
        HALS.encode_spatial_sums with the new ring term from sums, those of the current signals without a ring term:
        diff less q0 (c q1^T) (_add_ring_term). Without sums, a read of V and c computes them (_read_ring_right).
        """
        if spatial and sums is None:
            return self._read_ring_right()
        comp = self._compression
        signals = self._signals
        rrp = signals.ring_rank_padded
        if self._q1 is None or self._q1.shape[1] != rrp:
            self._q1 = np.zeros((comp.shape[0], rrp), dtype=np.float32)
        ring, cq = self._background.write_ring_right(self._q1, signals.ring_rank)
        self._ring_sums = ring
        self._correlation.ring_sums = ring
        if not spatial:
            return None
        q0 = read_buffer(signals.buffers["ring_left"], np.float32, (comp.rank, rrp))
        return self._add_ring_term(sums, q0, cq, -1.0)

    def _add_ring_term(self, sums: dict, q0: np.ndarray, cq: np.ndarray, sign: float) -> dict:
        """
        The sums of HALS.encode_spatial_sums of the current signals with sign q0[k] . cq[i] added to the value of diff
        of each column k of U of each pair of a signal i and a block, q0 [rank, ring_rank_padded] and cq = c q1^T
        [n_signals, ring_rank_padded], the pairs of each block in one product
        """
        s = self._signals.structures
        block_col_ptr, _, _ = self._spatial.get_block_structure()
        block_col_ptr = block_col_ptr.astype(np.int64)
        pair_blocks = s["pair_blocks"].astype(np.int64)
        pair_signals = s["pair_signals"].astype(np.int64)
        sizes = block_col_ptr[pair_blocks + 1] - block_col_ptr[pair_blocks]
        offsets = np.cumsum(sizes) - sizes
        diff = sums["diff"].astype(np.float64)
        q0 = q0.astype(np.float64)
        order = np.argsort(pair_blocks, kind="stable")
        for pairs in np.split(order, np.flatnonzero(np.diff(pair_blocks[order])) + 1):
            if pairs.size == 0:
                continue
            block = pair_blocks[pairs[0]]
            values = q0[block_col_ptr[block] : block_col_ptr[block + 1]] @ cq[pair_signals[pairs]].T
            diff[offsets[pairs][None, :] + np.arange(sizes[pairs[0]])[:, None]] += sign * values
        return {**sums, "diff": diff}

    def _reassign_background(self, trace_sums: TraceSums, laplacian_offset: int) -> TraceSums:
        """
        masknmf's reassign_background_to_signal, c unconstrained, and apply_reassignment_background_term over all
        frames: X of FluctuatingBaseline.get_reassignment, c += (X q1)^T in one pass over c and q1, then
        q0 -= P^T a C with C = (X q1) q1^T = X H, H = q1 q1^T. Returns the sums of the new traces from trace_sums, those
        of the old ones, and the sums of q1 (_read_ring_right): V c^T + (V q1^T) X^T, c c^T + c q1^T X^T + X q1 c^T +
        X H X^T, c q1^T + X H and the sums + X q1 1, with max |c| from the read.
        """
        n_frames = self._compression.shape[0]
        x = self._background.get_reassignment(laplacian_offset).astype(np.float64)
        max_abs = np.zeros(x.shape[0])
        for first in range(0, n_frames, self._chunk_frames):
            last = min(first + self._chunk_frames, n_frames)
            c = self._c[first:last][:, self.columns] + self._q1[first:last] @ x.T
            c = c.astype(np.float32)
            self._c[first:last, self.columns] = c
            max_abs = np.maximum(max_abs, np.abs(c).max(axis=0, initial=0.0))
        ring = self._ring_sums
        x_h = x @ ring["q1_gram"]
        self._background.apply_reassignment(x_h)
        cq = trace_sums.cq
        return TraceSums(
            trace_sums.sums + x @ ring["q1_sums"],
            max_abs,
            trace_sums.vc + ring["v_q1"] @ x.T,
            trace_sums.cc + cq @ x.T + x @ cq.T + x_h @ x.T,
            cq=cq + x_h,
        )

    def _update_supports(
        self,
        trace_sums: TraceSums,
        merge_threshold: float,
        merge_overlap_threshold: float,
        support_threshold: float,
        deletion_threshold: float,
        min_brightness: float | None,
    ) -> dict:
        """
        masknmf's merge_signals and support_update_routine, as Demixer._update_supports, from the sums trace_sums of
        the traces of the current signals over all frames: their statistics (_read_trace_stats), the merges with their
        fits over all frames (_fit_merges), and after a merge or deletion the sums of the new signals. With c Omega of
        the main read before it (_y_traces), Y of the next ring update for the new signals (_correct_next_y). Returns
        the sums of the spatial update of the new signals (_get_spatial_sums).
        """
        old_signals, old_columns = self._signals, self.columns
        old_values = None
        if self._y_traces is not None:
            s = old_signals.structures
            old_values = read_buffer(old_signals.buffers["a_values"], np.float32, (s["a_pixels"].size,)).copy()
        correlation = self._correlation
        correlation.set_uv_norms(self._signals)
        trace_sums.means = trace_sums.sums / self._compression.shape[0]
        trace_sums.norms, trace_sums.tilde_sums = self._read_trace_stats(self.columns, trace_sums.means)
        correlation.trace_sums = trace_sums
        pairs = correlation.get_merge_pairs(self._signals, merge_threshold, merge_overlap_threshold)
        self._merged = None
        signals, preserved = self._merger.merge(self._signals, pairs)
        if self._merged is not None:
            trace_sums = self._add_merged_sums(trace_sums, preserved)
            self.columns = np.concatenate([self.columns[preserved], self._merged["columns"]])
            correlation.trace_sums = trace_sums
        correlation.update_residual(signals, preserved)
        keep = correlation.get_signals_to_keep(deletion_threshold, min_brightness)
        # masknmf estimates the background rank again after a deletion test with min_brightness
        if min_brightness is not None:
            self._background_rank = None
        if keep.size < signals.n_signals:
            signals = signals.index_select(keep, self._frame_batch_size)
            trace_sums = trace_sums.select(keep)
            self.columns = self.columns[keep]
            correlation.trace_sums = trace_sums
            correlation.update_residual(signals, keep)
        self._set_signals(correlation.expand_masks(support_threshold, self._frame_batch_size))
        if self._y_traces is not None:
            self._correct_next_y(old_signals, old_values, old_columns)
        return self._get_spatial_sums(trace_sums)

    def _correct_next_y(self, old_signals: SignalBuffers, old_values: np.ndarray, old_columns: np.ndarray):
        """
        Y of the next ring update for the signals after a support update, without a read
        (OutOfCoreFluctuatingBaseline.correct_next_y): c Omega of the signals before it, old_signals with the values
        old_values and the columns old_columns of c, and of the signals after it whose trace did not change from the
        main read (_y_traces), that of the merged signals from _fit_merges
        """
        traces, self._y_traces = self._y_traces, None
        rows = {column: i for i, column in enumerate(traces["columns"])}
        merged_rows = {} if self._merged is None else {column: i for i, column in enumerate(self._merged["columns"])}
        old_products, new_products = {}, {}
        for request, products in traces["products"].items():
            old_products[request] = products[[rows[column] for column in old_columns]]
            new_rows = [
                products[rows[column]] if column in rows else self._merged["t_omega"][request][merged_rows[column]]
                for column in self.columns
            ]
            new_products[request] = np.stack(new_rows) if new_rows else np.zeros((0, products.shape[1]))
        s = self._signals.structures
        new_values = read_buffer(self._signals.buffers["a_values"], np.float32, (s["a_pixels"].size,))
        background = self._background
        background.correct_next_y(
            (background.get_downsampled_footprints(old_signals, old_values), old_products),
            (background.get_downsampled_footprints(self._signals, new_values), new_products),
        )

    def _get_spatial_sums(self, trace_sums: TraceSums) -> dict:
        """the sums of HALS.encode_spatial_sums over all frames of the current signals (diff not divided by c_sq) from
        the sums of their traces"""
        s = self._signals.structures
        neighbor_ptr = s["neighbor_ptr"].astype(np.int64)
        edge_signals = np.repeat(np.arange(self._signals.n_signals), np.diff(neighbor_ptr))
        block_col_ptr, _, _ = self._spatial.get_block_structure()
        block_col_ptr = block_col_ptr.astype(np.int64)
        pair_blocks = s["pair_blocks"].astype(np.int64)
        pair_signals = s["pair_signals"].astype(np.int64)
        diff = [trace_sums.vc[block_col_ptr[b] : block_col_ptr[b + 1], i] for i, b in zip(pair_signals, pair_blocks)]
        return {
            "c_sum": trace_sums.sums.copy(),
            "c_sq": np.diag(trace_sums.cc).copy(),
            "gram": trace_sums.cc[edge_signals, s["neighbors"].astype(np.int64)],
            "diff": np.concatenate(diff) if diff else np.zeros(0),
        }

    def _read_v_chunks(self) -> Iterator[tuple[int, int]]:
        """V of each chunk of frames written into its buffer (_write_v), yields the first and the end frame"""
        n_frames = self._compression.shape[0]
        for first in range(0, n_frames, self._chunk_frames):
            last = min(first + self._chunk_frames, n_frames)
            self._write_v(first, last)
            yield first, last

    def _read_trace_stats(self, columns: np.ndarray, means: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """the norms |c - m| of the traces at the columns of c less their means, and the sums of the
        standardized traces (c - m) / |c - m|, 0 where the norm is 0, as standardize.wgsl computes them"""
        n_frames = self._compression.shape[0]
        squares = np.zeros(columns.size)
        sums = np.zeros(columns.size)
        for first in range(0, n_frames, self._chunk_frames):
            centered = self._c[first : first + self._chunk_frames][:, columns].astype(np.float64) - means
            squares += np.einsum("ij,ij->j", centered, centered)
            sums += centered.sum(axis=0)
        norms = np.sqrt(squares)
        with np.errstate(divide="ignore", invalid="ignore"):
            tilde_sums = np.where(norms > 0, sums / norms, 0.0)
        return norms, tilde_sums

    def _fit_merges(self, signals: SignalBuffers, components: list, unions: list, entries: list):
        """
        masknmf's rank_1_NMF_fit of each component of the merge over all frames, as rank_1_nmf_fit.wgsl computes it:
        5 reads of the traces of the members, s and the norms on the host. The last read writes the temporal fits t to
        new columns of c and sums them with the traces, and with V on the GPU, t in float32 as c holds it, a read of V
        (_read_in_chunks), into _merged. Returns the spatial fits and a buffer of temporal fits, which c replaces.
        """
        device = pygfx.renderers.wgpu.get_shared().device
        comp = self._compression
        n_frames = comp.shape[0]
        n_padded = round_up(self._chunk_frames, 4)
        n_components = len(components)
        n_components4 = round_up(n_components, 4)
        s = signals.structures
        a_values = read_buffer(signals.buffers["a_values"], np.float32, (s["a_pixels"].size,)).astype(np.float64)
        members_all = np.unique(np.concatenate(components))
        fits = []
        for members, union, member_entries in zip(components, unions, entries):
            index = member_entries.reshape(union.size, members.size)
            a = np.where(index != 0xFFFFFFFF, a_values[np.minimum(index, a_values.size - 1)], 0.0)
            spatial = a.sum(axis=1) / members.size
            fits.append({"positions": np.searchsorted(members_all, members), "a": a, "s": spatial, "mask": spatial > 0})
        if self._n_columns + n_components > self._c.shape[1]:
            raise RuntimeError("c has no room for the merged signals")
        new_columns = np.arange(self._n_columns, self._n_columns + n_components)
        self._n_columns += n_components
        n_signals = signals.n_signals
        ring = signals.ring_rank > 0
        merged = {
            "sums": np.zeros(n_components),
            "max_abs": np.zeros(n_components),
            "vt": np.zeros((comp.rank, n_components)),
            "ct": np.zeros((n_signals, n_components)),
            "tt": np.zeros((n_components, n_components)),
            "tq": np.zeros((n_components, signals.ring_rank_padded)) if ring else None,
        }
        def fit_chunk(first: int, last: int) -> np.ndarray:
            """t of the chunk first:last from the fits, and the sums of the fits"""
            c = self._c[first:last][:, self.columns[members_all]].astype(np.float64)
            t = np.zeros((last - first, n_components))
            for g, fit in enumerate(fits):
                members_c = c[:, fit["positions"]]
                t[:, g] = np.maximum(members_c @ fit["d"] / fit["s_norm"], 0.0)
                fit["dots"] += members_c.T @ t[:, g]
                fit["t_norm"] += t[:, g] @ t[:, g]
            return t

        # t of each chunk of the last read by its first frame, until the host thread adds it, and for the correction of
        # Y of the next ring update after the support update t Omega [n_components4, k8] of each of its random matrices
        chunk_fits = {}
        requests = [] if self._y_traces is None else list(self._y_traces["products"])
        t_omegas = []

        def encode_chunk(encoder: wgpu.GPUCommandEncoder, first: int, last: int) -> list:
            """t of the chunk into c and its buffer, V t^T of the chunk, and t Omega for the correction of Y"""
            t = fit_chunk(first, last)
            self._c[first:last, new_columns] = t
            chunk_fits[first] = t
            t4 = np.zeros((n_components4, n_padded), dtype=np.float32)
            t4[:n_components, : last - first] = self._c[first:last, new_columns].T
            t_buffer = self._buffer("merge_t", t4.nbytes)
            device.queue.write_buffer(t_buffer, 0, t4)
            vt = self._buffer("merge_vt", 4 * comp.rank * n_components4)
            g = self._gemm("merge_vt")
            g.set_arguments(self._buffers["v"], t_buffer, vt, comp.rank, n_components4, n_padded)
            g.encode(encoder)
            omega_outputs = []
            if requests:
                omega_outputs = self._background.encode_omega_products(
                    encoder, requests, t_buffer, n_components4, first, last
                )
                if not t_omegas:
                    t_omegas.extend(np.zeros(shape) for _, shape in omega_outputs)
            return [(vt, np.float32, (comp.rank, n_components4))] + [
                (buffer, np.float32, shape) for buffer, shape in omega_outputs
            ]

        def add_chunk(values: Iterator[np.ndarray], first: int, last: int):
            """the sums of t of the chunk first:last with V and the traces, and t Omega"""
            t = chunk_fits.pop(first)
            add_to_sums(merged["vt"], next(values)[:, :n_components])
            for t_omega in t_omegas:
                add_to_sums(t_omega, next(values))
            traces = self._c[first:last][:, self.columns].astype(np.float64)
            np.add(merged["ct"], traces.T @ t, out=merged["ct"])
            np.add(merged["tt"], t.T @ t, out=merged["tt"])
            np.add(merged["sums"], t.sum(axis=0), out=merged["sums"])
            np.maximum(merged["max_abs"], np.abs(t).max(axis=0, initial=0.0), out=merged["max_abs"])
            if ring:
                np.add(merged["tq"], t.T @ self._q1[first:last], out=merged["tq"])

        for iteration in range(5):
            for fit in fits:
                norm = fit["s"] @ fit["s"]
                fit["d"] = fit["a"].T @ fit["s"]
                fit["s_norm"] = 1.0 if norm == 0 else norm
                fit["dots"] = np.zeros(fit["positions"].size)
                fit["t_norm"] = 0.0
            if iteration < 4:
                for first in range(0, n_frames, self._chunk_frames):
                    fit_chunk(first, min(first + self._chunk_frames, n_frames))
            else:
                self._read_in_chunks(encode_chunk, add_chunk, with_traces=False)
            for fit in fits:
                t_norm = 1.0 if fit["t_norm"] == 0 else fit["t_norm"]
                fit["s"] = np.maximum(fit["a"] @ fit["dots"] / t_norm * fit["mask"], 0.0)
        merged["columns"] = new_columns
        merged["t_omega"] = {request: t_omega[:n_components] for request, t_omega in zip(requests, t_omegas)}
        self._merged = merged
        n4 = round_up(self._chunk_frames, 4) // 4
        spatial = np.concatenate([fit["s"] for fit in fits]).astype(np.float32)
        return spatial, self._buffer("temporal_fits", 16 * n_components * n4)

    def _add_merged_sums(self, trace_sums: TraceSums, preserved: np.ndarray) -> TraceSums:
        """the sums of the signals after a merge: those of the preserved signals, then those of the merged ones from
        _fit_merges, with their statistics (_read_trace_stats)"""
        merged = self._merged
        n_frames = self._compression.shape[0]
        means = merged["sums"] / n_frames
        norms, tilde_sums = self._read_trace_stats(merged["columns"], means)
        ct = merged["ct"][preserved]
        return TraceSums(
            np.concatenate([trace_sums.sums[preserved], merged["sums"]]),
            np.concatenate([trace_sums.max_abs[preserved], merged["max_abs"]]),
            np.concatenate([trace_sums.vc[:, preserved], merged["vt"]], axis=1),
            np.block([[trace_sums.cc[np.ix_(preserved, preserved)], ct], [ct.T, merged["tt"]]]),
            np.concatenate([trace_sums.means[preserved], means]),
            np.concatenate([trace_sums.norms[preserved], norms]),
            np.concatenate([trace_sums.tilde_sums[preserved], tilde_sums]),
            None if merged["tq"] is None else np.concatenate([trace_sums.cq[preserved], merged["tq"]]),
        )

    def _read_traces(
        self,
        source: tuple | None = None,
        update: bool | None = None,
        dense: bool = False,
        y_request: list[tuple[int, int]] | None = None,
        y_traces: bool = False,
    ) -> dict | tuple[dict, np.ndarray, np.ndarray, TraceSums | None]:
        """
        One read of V and c in chunks. With source, (traces, columns), c is the columns of the traces, written to c.
        With update, a bool, c of each chunk is read from c, updated by HALS.temporal_update with c_nonneg update, q1 of
        the chunk from q1 if the signals have a ring term, and written back. Otherwise c is read from c.

        Returns the sums over all frames of HALS.encode_spatial_sums of each chunk without a ring term, float64, diff
        not divided by c_sq: with a ring term, q0 (c q1^T) from the sums of c q1^T of the chunks is added back to diff
        (_add_ring_term). With update, also returns whether each new trace is nonzero at a frame and its sums, and with
        dense the TraceSums of the new traces (without their statistics): V c and c c^T from GEMMs of each chunk, and
        c q1^T with a ring term. With y_request, a list of (columns, seed), the read also computes Y = M Omega of the
        new traces for the SVDs of the ring model with these columns and seeds (OutOfCoreFluctuatingBaseline.encode_y,
        set_next_y), and with y_traces c Omega of the new traces for the correction of Y after a support update
        (_y_traces).
        """
        device = pygfx.renderers.wgpu.get_shared().device
        comp = self._compression
        n_padded = round_up(self._chunk_frames, 4)
        signals = self._signals
        hals = self._hals
        n_signals = signals.n_signals
        n4 = round_up(n_signals, 4)
        rrp = signals.ring_rank_padded
        s = signals.structures
        sizes = {"c_sum": n_signals, "c_sq": n_signals, "gram": s["neighbors"].size, "diff": s["n_pair_values"]}
        sums = {name: np.zeros(n) for name, n in sizes.items()}
        # c q1^T of the spatial sums, for diff without the ring term
        ring_c = np.zeros((n_signals, rrp)) if rrp > 0 else None
        nonzero = np.zeros(n_signals, dtype=bool)
        c_sums = np.zeros(n_signals)
        max_abs = np.zeros(n_signals)
        vc = np.zeros((comp.rank, n_signals)) if dense else None
        cc = np.zeros((n_signals, n_signals)) if dense else None
        cq = np.zeros((n_signals, rrp)) if dense and rrp > 0 else None
        # Y of each request of y_request, and with y_traces c Omega [n4, k8] of each
        ys = []
        c_omegas = []
        sum_names = [name for name, n in sizes.items() if n > 0]
        ones = self._buffer("ones", 4 * n_signals)
        device.queue.write_buffer(ones, 0, np.ones(n_signals, dtype=np.float32))
        c_buffer = signals.buffers["temporal_demixed"]

        def accumulate(values: Iterator[np.ndarray], first: int, last: int):
            """the values of the chunk first:last into c and the sums, in the order of the reads below"""
            if source is not None or update is not None:
                c = next(values)[:, : last - first]
                self._c[first:last, self.columns] = c.T
                np.logical_or(nonzero, np.any(c != 0, axis=1), out=nonzero)
                np.add(c_sums, c.sum(axis=1, dtype=np.float64), out=c_sums)
                np.maximum(max_abs, np.abs(c).max(axis=1, initial=0.0), out=max_abs)
            for name in sum_names:
                add_to_sums(sums[name], next(values))
            if dense:
                add_to_sums(vc, next(values)[:, :n_signals])
                add_to_sums(cc, next(values)[:n_signals, :n_signals])
                if cq is not None:
                    add_to_sums(cq, next(values)[:n_signals])
            if ring_c is not None:
                add_to_sums(ring_c, next(values))
            for y in ys:
                add_to_sums(y, next(values))
            for c_omega in c_omegas:
                add_to_sums(c_omega, next(values))

        def encode_chunk(encoder: wgpu.GPUCommandEncoder, first: int, last: int) -> list:
            """the work of the chunk first:last after V, and the reads of its results (_read_in_chunks)"""
            if source is not None:
                c = np.zeros((n_signals, n_padded), dtype=np.float32)
                c[:, : last - first] = source[0][first:last][:, source[1]].T
                device.queue.write_buffer(c_buffer, 0, c)
            else:
                self._write_c(first, last)
            if rrp > 0:
                self._write_q1(first, last)
            if update is not None:
                hals.temporal_update(update, encoder)
            hals.encode_spatial_sums(encoder, ones)
            if dense or y_traces:
                # c in rows padded to a multiple of 4
                c4 = self._buffer("c4", 4 * n4 * n_padded)
                encoder.clear_buffer(c4)
                encoder.copy_buffer_to_buffer(c_buffer, 0, c4, 0, 4 * n_signals * n_padded)
            if dense:
                # V c^T, c c^T and c q1^T of the chunk
                vc_chunk = self._buffer("vc", 4 * comp.rank * n4)
                g = self._gemm("vc")
                g.set_arguments(self._buffers["v"], c4, vc_chunk, comp.rank, n4, n_padded)
                g.encode(encoder)
                cc_chunk = self._buffer("cc", 4 * n4 * n4)
                g = self._gemm("cc")
                g.set_arguments(c4, c4, cc_chunk, n4, n4, n_padded)
                g.encode(encoder)
                if cq is not None:
                    cq_chunk = self._buffer("cq", 4 * n4 * rrp)
                    g = self._gemm("cq")
                    g.set_arguments(c4, signals.buffers["ring_right"], cq_chunk, n4, rrp, n_padded)
                    g.encode(encoder)
            y_outputs = [] if y_request is None else self._background.encode_y(encoder, y_request, first, last)
            omega_outputs = []
            if y_traces:
                omega_outputs = self._background.encode_omega_products(
                    encoder, y_request, c4, n4, first, last, with_omega=False
                )
            # c and the sums of the chunk in one transfer, added on the host thread
            reads = []
            if source is not None or update is not None:
                reads.append((c_buffer, np.float32, (n_signals, n_padded)))
            reads += [(hals.spatial_sums[name], np.float32, (sizes[name],)) for name in sum_names]
            if dense:
                reads.append((self._buffers["vc"], np.float32, (comp.rank, n4)))
                reads.append((self._buffers["cc"], np.float32, (n4, n4)))
                if cq is not None:
                    reads.append((self._buffers["cq"], np.float32, (n4, rrp)))
            if ring_c is not None:
                reads.append((hals.ring_c, np.float32, (n_signals, rrp)))
            reads += [(buffer, np.float32, shape) for buffer, shape in y_outputs + omega_outputs]
            if not ys:
                ys.extend(np.zeros(shape) for _, shape in y_outputs)
                c_omegas.extend(np.zeros(shape) for _, shape in omega_outputs)
            return reads

        self._read_in_chunks(encode_chunk, accumulate, with_traces=source is None)
        if ring_c is not None:
            q0 = read_buffer(signals.buffers["ring_left"], np.float32, (comp.rank, rrp))
            sums = self._add_ring_term(sums, q0, ring_c, 1.0)
        if y_request is not None:
            self._background.set_next_y(dict(zip(y_request, ys)))
        if y_traces:
            products = {request: c_omega[:n_signals] for request, c_omega in zip(y_request, c_omegas)}
            self._y_traces = {"columns": self.columns.copy(), "products": products}
        if update is None:
            return sums
        trace_sums = TraceSums(c_sums.copy(), max_abs, vc, cc, cq=cq) if dense else None
        return sums, nonzero, c_sums, trace_sums

    def _read_ring_right(self, spatial: bool = True) -> dict | None:
        """
        One read of V and c in chunks after a ring update: q1 of each chunk (OutOfCoreFluctuatingBaseline
        .encode_ring_right) into the buffers of the ring term and q1 [n_frames, ring_rank_padded], and the sums over all
        frames of q1 for the correlation images: V q1^T, q1 q1^T and q1 1, float64. With spatial, returns the sums of
        HALS.encode_spatial_sums of each chunk with the new ring term, diff not divided by c_sq.
        """
        device = pygfx.renderers.wgpu.get_shared().device
        comp = self._compression
        n_frames = comp.shape[0]
        n_padded = round_up(self._chunk_frames, 4)
        signals = self._signals
        n_signals = signals.n_signals
        rrp = signals.ring_rank_padded
        if self._q1 is None or self._q1.shape[1] != rrp:
            self._q1 = np.zeros((n_frames, rrp), dtype=np.float32)
        s = signals.structures
        sizes = {"c_sum": n_signals, "c_sq": n_signals, "gram": s["neighbors"].size, "diff": s["n_pair_values"]}
        sums = {name: np.zeros(n) for name, n in sizes.items()}
        ones = self._buffer("ones", 4 * n_signals)
        device.queue.write_buffer(ones, 0, np.ones(n_signals, dtype=np.float32))
        v_q1 = self._buffer("v_q1", 4 * comp.rank * rrp)
        ring = {"v_q1": np.zeros((comp.rank, rrp)), "q1_gram": np.zeros((rrp, rrp)), "q1_sums": np.zeros(rrp)}
        sum_names = [name for name, n in sizes.items() if n > 0] if spatial else []

        def encode_chunk(encoder: wgpu.GPUCommandEncoder, first: int, last: int) -> list:
            """q1 of the chunk and its sums, and the reads of q1 and the sums in one transfer"""
            self._background.encode_ring_right(encoder)
            if spatial:
                self._hals.encode_spatial_sums(encoder, ones)
            g = self._gemm("v_q1")
            g.set_arguments(self._buffers["v"], signals.buffers["ring_right"], v_q1, comp.rank, rrp, n_padded)
            g.encode(encoder)
            reads = [(signals.buffers["ring_right"], np.float32, (rrp, n_padded)), (v_q1, np.float32, (comp.rank, rrp))]
            return reads + [(self._hals.spatial_sums[name], np.float32, (sizes[name],)) for name in sum_names]

        def add_chunk(values: Iterator[np.ndarray], first: int, last: int):
            """q1 of the chunk first:last into q1, and the sums"""
            q1 = next(values)[:, : last - first]
            self._q1[first:last] = q1.T
            q1 = q1.astype(np.float64)
            np.add(ring["q1_gram"], q1 @ q1.T, out=ring["q1_gram"])
            np.add(ring["q1_sums"], q1.sum(axis=1), out=ring["q1_sums"])
            add_to_sums(ring["v_q1"], next(values))
            for name in sum_names:
                add_to_sums(sums[name], next(values))

        self._read_in_chunks_with_c(encode_chunk, add_chunk)
        self._ring_sums = ring
        self._correlation.ring_sums = ring
        return sums if spatial else None

    def _read_in_chunks_with_c(
        self,
        encode_chunk: Callable[[wgpu.GPUCommandEncoder, int, int], list[tuple[wgpu.GPUBuffer, type, tuple]]],
        add_chunk: Callable[[Iterator[np.ndarray], int, int], None],
    ):
        """_read_in_chunks with c of the current signals of each chunk written into its buffer before encode_chunk
        (_write_c)"""

        def encode(encoder: wgpu.GPUCommandEncoder, first: int, last: int) -> list:
            self._write_c(first, last)
            return encode_chunk(encoder, first, last)

        self._read_in_chunks(encode, add_chunk)

    def _write_c(self, first: int, last: int):
        """c of the current signals of the frames first:last into its buffer, 0 beyond them (_get_chunk_rows)"""
        device = pygfx.renderers.wgpu.get_shared().device
        device.queue.write_buffer(self._signals.buffers["temporal_demixed"], 0, self._get_chunk_rows(first, last)[0])

    def _write_q1(self, first: int, last: int):
        """q1 of the ring term of the frames first:last into its buffers, q1 and q1^T, 0 beyond them
        (_get_chunk_rows)"""
        device = pygfx.renderers.wgpu.get_shared().device
        b = self._signals.buffers
        _, q1, q1_t = self._get_chunk_rows(first, last)
        device.queue.write_buffer(b["ring_right"], 0, q1)
        device.queue.write_buffer(b["ring_right_t"], 0, q1_t)

    def _get_chunk_rows(self, first: int, last: int) -> tuple:
        """
        c of the current signals of the frames first:last in the layout of its buffer [n_signals, chunk_frames rounded
        up to 4], 0 beyond them, and with a ring term q1 and q1^T in those of theirs: from _prefetch_v, which the host
        thread computes while the GPU works on the chunk before, or computed now (_make_chunk_rows)
        """
        if self._prepared_rows is not None and self._prepared_rows[0] == first:
            rows = self._prepared_rows[1]
            if isinstance(rows, Future):
                rows = rows.result()
        else:
            rows = self._make_chunk_rows(first, last)
        # for the other write of the chunk
        self._prepared_rows = (first, rows)
        return rows

    def _make_chunk_rows(self, first: int, last: int) -> tuple:
        """c of the current signals of the frames first:last and with a ring term q1 and q1^T, see _get_chunk_rows"""
        n_padded = round_up(self._chunk_frames, 4)
        c = np.zeros((self._signals.n_signals, n_padded), dtype=np.float32)
        c[:, : last - first] = self._c[first:last][:, self.columns].T
        rrp = self._signals.ring_rank_padded
        if rrp == 0 or self._q1 is None:
            return c, None, None
        q1 = np.zeros((rrp, n_padded), dtype=np.float32)
        q1[:, : last - first] = self._q1[first:last].T
        return c, q1, np.ascontiguousarray(q1.T)

    def _spatial_update(self, sums: dict, signals: SignalBuffers | None = None):
        """HALS.encode_spatial_update from the sums of _read_traces, diff divided by c_sq as masknmf divides it, for
        signals, the signals of the HALS, by default those of demix"""
        device = pygfx.renderers.wgpu.get_shared().device
        s = (self._signals if signals is None else signals).structures
        block_col_ptr, _, _ = self._spatial.get_block_structure()
        value_signals = np.repeat(s["pair_signals"].astype(np.int64), np.diff(block_col_ptr)[s["pair_blocks"]])
        with np.errstate(divide="ignore", invalid="ignore"):
            diff = sums["diff"] / sums["c_sq"][value_signals]
        for name, values in {**sums, "diff": diff}.items():
            if values.size > 0:
                device.queue.write_buffer(self._hals.spatial_sums[name], 0, values.astype(np.float32))
        encoder = self._new_encoder()
        self._hals.encode_spatial_update(encoder)
        self._submit(encoder)

    def _write_v(self, first: int, last: int, encoder: wgpu.GPUCommandEncoder | None = None):
        """
        V of the chunk of frames first:last into the buffer of the movie [rank, chunk_frames rounded up to 4], 0 beyond
        them: a copy of its buffer if the chunk stays on the GPU, else v_columns.wgsl from the rows of the file of V,
        which _prefetch_v uploads for this chunk or _upload_rows uploads now. The first chunks of V stay on the GPU
        after their first read, as many as _get_resident_chunks gives. Into encoder if given, then _wait_for_upload
        before its submission, else submitted.
        """
        device = pygfx.renderers.wgpu.get_shared().device
        comp = self._compression
        chunk = first // self._chunk_frames
        n_padded = round_up(self._chunk_frames, 4)
        nbytes = 4 * comp.rank * n_padded
        v = self._buffers["v"]
        if chunk == 0:
            # a read starts: c and q1 of the chunks of an earlier read are not current
            self._prepared_rows = None
        submit = encoder is None
        if submit:
            self._wait_for_upload()
            encoder = self._new_encoder()
        if chunk in self._resident:
            encoder.copy_buffer_to_buffer(self._resident[chunk], 0, v, 0, nbytes)
        else:
            if self._rows_chunk != chunk:
                self._upload_rows(first, last)
            self._rows_chunk = None
            self._encode_v_columns(encoder, "chunk", v, n_padded, last - first, 0, n_padded)
            if self._n_resident is None:
                self._n_resident = self._get_resident_chunks()
            if len(self._resident) < self._n_resident:
                resident = create_empty_buffer(device, nbytes)
                encoder.copy_buffer_to_buffer(v, 0, resident, 0, nbytes)
                self._resident[chunk] = resident
        if submit:
            self._submit(encoder)

    def _read_in_chunks(
        self,
        encode_chunk: Callable[[wgpu.GPUCommandEncoder, int, int], list[tuple[wgpu.GPUBuffer, type, tuple]]],
        add_chunk: Callable[[Iterator[np.ndarray], int, int], None],
        with_traces: bool = True,
    ):
        """
        One read of V in chunks of frames: for each chunk first:last, V into the buffer of the movie (_write_v), then
        encode_chunk(encoder, first, last) encodes the work of the chunk and returns the reads (buffer, dtype, shape)
        of its results, which the same submission copies into a buffer that maps for reading. add_chunk(values, first,
        last) adds the values of the reads, in their order, on the host thread, chunk after chunk. The work of the
        next chunk is encoded while the GPU works on the chunk before it and submitted when that one ends: a map waits
        for all submitted work. The rows of V of the next chunk go to the GPU after each submission (_prefetch_v, with
        with_traces also c and q1). Returns when the host thread has added all chunks.
        """
        n_frames = self._compression.shape[0]
        pending = None
        added = []
        for first in range(0, n_frames, self._chunk_frames):
            last = min(first + self._chunk_frames, n_frames)
            encoder = self._new_encoder()
            self._write_v(first, last, encoder)
            reads = encode_chunk(encoder, first, last)
            staging, offsets = encode_readback(encoder, reads)
            if pending is not None:
                pending[0].map_sync(wgpu.MapMode.READ)
            # the rows of V of the chunk on the GPU before its submission
            self._wait_for_upload()
            self._submit(encoder)
            self._prefetch_v(last, with_traces)
            if pending is not None:
                added.append(self._host_thread.submit(add_chunk, iter(read_mapped_values(*pending[:3])), *pending[3:]))
            pending = (staging, offsets, reads, first, last)
        pending[0].map_sync(wgpu.MapMode.READ)
        added.append(self._host_thread.submit(add_chunk, iter(read_mapped_values(*pending[:3])), *pending[3:]))
        for result in added:
            result.result()

    def _write_window_v(self, first: int):
        """V of the window of frames from first into the buffer of the movie of a window [rank, window_frames rounded up
        to 4], 0 beyond them: v_columns.wgsl from the rows of the file of V of each chunk of frames of the window"""
        window = self.window_frames
        n_padded = round_up(window, 4)
        v = self._window_movie.temporal_compressed
        # the rows of the next chunk on the GPU are overwritten
        self._rows_chunk = None
        for start in range(0, window, self._chunk_frames):
            n = min(self._chunk_frames, window - start)
            self._upload_rows(first + start, first + start + n)
            encoder = self._new_encoder()
            # the last chunk also writes the zeros of the columns beyond the window
            columns = n if start + n < window else n_padded - start
            self._encode_v_columns(encoder, "window", v, n_padded, n, start, columns)
            self._submit(encoder)

    def _encode_v_columns(
        self, encoder, key: str, v: wgpu.GPUBuffer, n_cols: int, n_frames: int, first_column: int, n_columns: int
    ):
        """
        v_columns.wgsl of the shader of key: the rows of the file of V of n_frames frames in their buffer, selected,
        offset and transposed into the columns first_column to first_column + n_columns of v [rank, n_cols], 0 in those
        beyond the frames. The uniform of the shader holds the last values given at the submission.
        """
        comp = self._compression
        shader = self._shader("out_of_core/v_columns", key)
        set_constants_and_resources(
            shader,
            {"rank": comp.rank, "n_file_columns": comp.v_file_columns, "n_cols": n_cols},
            {0: self._buffers["v_rows"], 1: self._v_columns, 2: self._v_offsets, 3: v},
        )
        shader.set_uniform(4, np.array([n_frames, first_column, n_columns, 0], dtype=np.uint32))
        # tiles of 32 rows of v and 32 columns
        shader.encode(encoder, -(-comp.rank // 32), -(-n_columns // 32))

    def _upload_rows(self, first: int, last: int):
        """the rows of the file of V of the frames first:last into their buffer on the GPU [chunk_frames,
        v_file_columns], after the upload of _prefetch_v"""
        self._wait_for_upload()
        self._write_rows(self._v_file[first:last])

    def _write_rows(self, rows: np.ndarray):
        """rows of the file of V into the start of their buffer on the GPU, in writes of UPLOAD_PIECE_BYTES"""
        device = pygfx.renderers.wgpu.get_shared().device
        buffer = self._get_rows_buffer()
        data = rows.reshape(-1).view(np.uint8)
        for start in range(0, data.size, UPLOAD_PIECE_BYTES):
            device.queue.write_buffer(buffer, start, data[start : start + UPLOAD_PIECE_BYTES])

    def _prefetch_v(self, first: int, with_traces: bool = True):
        """
        The rows of the file of V of the chunk from frame first into their buffer on the GPU while the GPU works on
        the chunk before it, unless the chunk stays on the GPU or first is the end of the frames: _write_rows on the
        upload thread, whose copy of the rows runs while this thread waits for the GPU. _wait_for_upload waits for it,
        before the next use of the queue that depends on it. With with_traces and c, the host thread computes c and q1
        of the chunk for _write_c and _write_q1 (_get_chunk_rows), from c and q1, which a read does not change.
        """
        n_frames = self._compression.shape[0]
        if first >= n_frames:
            self._prepared_rows = None
            return
        last = min(first + self._chunk_frames, n_frames)
        if with_traces and self._c is not None:
            self._prepared_rows = (first, self._host_thread.submit(self._make_chunk_rows, first, last))
        chunk = first // self._chunk_frames
        if chunk in self._resident:
            return
        self._wait_for_upload()
        self._pending_upload = self._upload_thread.submit(self._write_rows, self._v_file[first:last])
        self._rows_chunk = chunk

    def _wait_for_upload(self):
        """waits until the upload of _prefetch_v is done, and raises its error"""
        if self._pending_upload is not None:
            upload, self._pending_upload = self._pending_upload, None
            upload.result()

    def _get_rows_buffer(self) -> wgpu.GPUBuffer:
        """the buffer of the rows of the file of V of a chunk [chunk_frames, v_file_columns]"""
        return self._buffer("v_rows", 4 * self._chunk_frames * self._compression.v_file_columns)

    def _get_resident_chunks(self) -> int:
        """
        The number of chunks of V that stay on the GPU: RESIDENT_PART of the free GPU memory less the estimated buffers
        that the steps make later (_get_reserved_bytes) and RESIDENT_MARGIN_BYTES, at most all chunks
        """
        device = pygfx.renderers.wgpu.get_shared().device
        comp = self._compression
        n_chunks = -(-comp.shape[0] // self._chunk_frames)
        chunk_bytes = 4 * comp.rank * round_up(self._chunk_frames, 4)
        reserved = self._get_reserved_bytes() + RESIDENT_MARGIN_BYTES
        free = measure_device_memory(device, 256 << 20, reserved + int((n_chunks + 1) * chunk_bytes / RESIDENT_PART))
        return int(min(n_chunks, max(0.0, RESIDENT_PART * (free - reserved)) // chunk_bytes))

    def _get_reserved_bytes(self) -> int:
        """
        An estimate of the GPU memory of the buffers that the steps make after the first read: the movie of a window and
        its local correlation image if they are not made yet, the envelopes of its detrender, the Gram matrices of the
        cells of CorrelationImages, the work buffers of the ring model for its largest rank (background_sketch + 5
        columns of FluctuatingBaseline) as they grow, and the buffers of the signals of HALS, CorrelationImages, the
        reads and the windows for a signal per 200 pixels, at least 1000
        """
        comp = self._compression
        height, width = comp.shape[1:]
        n_pixels = height * width
        window4 = round_up(self.window_frames, 4)
        chunk4 = round_up(self._chunk_frames, 4)
        reserved = 0
        if self._window_local is None:
            # V of the window, the traces of a band of rows and the band before, the partial sums
            reserved += 4 * comp.rank * window4 + 4 * (self._spatial.cell_size + 1) * width * window4 + 128 * n_pixels
        # the envelopes of the detrender of a band of the local correlation image
        reserved += min(MAX_ENVELOPE_BYTES, 4 * self._spatial.cell_size * width * window4)
        cell_col_ptr, cell_cols = self._spatial.get_cell_structure()
        gram_size = int(np.sum(round_up(np.diff(cell_col_ptr).astype(np.int64), 4) ** 2))
        reserved += 6 * 4 * gram_size
        # left_t, x_t and wx_t [k8, n_pixels] and the partial sums of the two projections [k8, tile columns of U] of the
        # ring model, each up to 1.5 times its size as check_buffer_size grows it, and p1, z, phi and the products
        # [rank, k8]
        k8 = round_up(300 + 5, 8)
        reserved += int(1.5 * 4 * k8 * (3 * n_pixels + 2 * cell_cols.size)) + 4 * 4 * comp.rank * k8
        # W and the sums [rank, n4] of the signals, their rows of frames of a chunk, and their traces in a window
        n4 = round_up(max(1000, n_pixels // 200), 4)
        reserved += 4 * 4 * comp.rank * n4 + 24 * 4 * n4 * chunk4 + 4 * n4 * window4
        return reserved

    def destroy(self):
        """frees the chunks of V on the GPU and the buffers by name now, after the upload of _prefetch_v, see
        GPUComputation.destroy"""
        self._wait_for_upload()
        self._rows_chunk = None
        for buffer in self._resident.values():
            buffer.destroy()
        self._resident.clear()
        super().destroy()

    def _find_peaks(self, image: np.ndarray, mad_correlation_threshold: float, min_peak_distance: int) -> np.ndarray:
        """masknmf's peaks of the local correlation image (find_local_peaks_2d), as Demixer finds them
        (local_peaks.wgsl): the pixels of the superpixels in row-major order"""
        device = pygfx.renderers.wgpu.get_shared().device
        height, width = image.shape
        peaks = self._buffer("peaks", 4 * height * width)
        shader = self._shader("local_peaks")
        set_constants_and_resources(
            shader,
            {
                "height": height,
                "width": width,
                "radius": min_peak_distance,
                "threshold": float(mad_correlation_threshold),
            },
            {0: create_buffer(device, np.ascontiguousarray(image, dtype=np.float32)), 1: peaks},
        )
        encoder = self._new_encoder()
        shader.encode(encoder, *dispatch_grid(-(-height * width // 256)))
        self._submit(encoder)
        pixels = np.flatnonzero(read_buffer(peaks, np.uint32, (height * width,)))
        if pixels.size == 0:
            raise NoSignalsDetectedError(
                "No Signals passed correlation threshold. Lower the threshold or verify input data quality."
            )
        return pixels

    def _encode_traces(self, rows, baselines: np.ndarray, first: int, last: int):
        """
        the traces of one-pixel signals of value 1 at the pixels of the rows of U rows after a temporal HALS update from
        0, max(U[p] V - baselines, 0), in the frames first:last, into the buffer that it returns, [n_signals,
        chunk_frames rounded up to 4], 0 beyond the frames (superpixel_traces.wgsl). Keeps V of these frames for
        _get_superpixel_sums.
        """
        device = pygfx.renderers.wgpu.get_shared().device
        n4 = round_up(self._chunk_frames, 4) // 4
        n_signals = rows.shape[0]
        self._write_v(first, last)
        c = self._buffer("traces", 16 * n_signals * n4)
        shader = self._shader("out_of_core/superpixel_traces")
        set_constants_and_resources(
            shader,
            {"n4": n4, "n_peaks": n_signals},
            {
                0: create_buffer(device, rows.indptr.astype(np.uint32)),
                1: create_buffer(device, rows.indices.astype(np.uint32)),
                2: create_buffer(device, rows.data.astype(np.float32)),
                3: create_buffer(device, baselines),
                4: self._buffers["v"],
                5: c,
            },
        )
        shader.set_uniform(9, np.array([last - first, 0, 0, 0], dtype=np.uint32))
        encoder = self._new_encoder()
        shader.encode(encoder, *dispatch_grid(-(-n_signals * n4 // 64)))
        self._submit(encoder)
        return c

    def _get_superpixel_sums(
        self, rows, baselines: np.ndarray, neighbor_ptr: np.ndarray, neighbors: np.ndarray, traces: np.memmap
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """
        The sums over all frames of the traces of the one-pixel signals at the pixels of the rows of U rows
        (_encode_traces), V read once in chunks: the sum of each trace, its product with itself and with the traces of
        the pairs of neighbors of get_patch_pairs (trace_products.wgsl), and V c at the nonzero columns of rows
        (superpixel_traces.wgsl). The traces go to traces [n_frames, n_signals]. Returns (sums, self products, pair
        products, V c at the nonzeros of rows), float64.
        """
        device = pygfx.renderers.wgpu.get_shared().device
        n_frames = self._compression.shape[0]
        n4 = round_up(self._chunk_frames, 4) // 4
        n_signals = rows.shape[0]
        nnz = rows.data.size
        totals = [np.zeros(n) for n in (n_signals, n_signals, neighbors.size, nnz)]
        products = self._shader("out_of_core/superpixel_traces", entry_point="superpixel_products")
        pairs = self._shader("trace_products", "superpixels", reductions=True)
        graph = {
            2: create_buffer(device, neighbor_ptr.astype(np.uint32)),
            3: create_buffer(device, neighbors.astype(np.uint32)),
        }
        entry_peaks = create_buffer(device, np.repeat(np.arange(n_signals), np.diff(rows.indptr)).astype(np.uint32))
        columns = create_buffer(device, rows.indices.astype(np.uint32))
        for first in range(0, n_frames, self._chunk_frames):
            last = min(first + self._chunk_frames, n_frames)
            c = self._encode_traces(rows, baselines, first, last)
            encoder = self._new_encoder()
            sums = self._buffer("sums", 4 * n_signals)
            self._encode_row_sums(encoder, "traces", c, 4 * n4, 0, last - first, sums, n_signals)
            set_constants_and_resources(
                pairs,
                {"n4": n4},
                {
                    0: c,
                    1: c,
                    **graph,
                    4: self._buffer("pair_products", 4 * neighbors.size),
                    5: self._buffer("self_products", 4 * n_signals),
                },
            )
            pairs.set_uniform(6, np.array([n_signals, 0, 0, 0], dtype=np.uint32))
            pairs.encode(encoder, *dispatch_grid(n_signals))
            set_constants_and_resources(
                products,
                {"n4": n4, "nnz": nnz},
                {1: columns, 4: self._buffers["v"], 6: c, 7: entry_peaks, 8: self._buffer("v_products", 4 * nnz)},
            )
            products.encode(encoder, *dispatch_grid(-(-nnz // 64)))
            self._submit(encoder)
            self._prefetch_v(last, with_traces=False)
            # the traces and the sums of the chunk in one transfer
            parts = [
                (total, name, n)
                for total, name, n in zip(
                    totals,
                    ("sums", "self_products", "pair_products", "v_products"),
                    (n_signals, n_signals, neighbors.size, nnz),
                )
                if n > 0
            ]
            values = iter(
                read_buffers(
                    [(c, np.float32, (n_signals, 4 * n4))]
                    + [(self._buffers[name], np.float32, (n,)) for _, name, n in parts]
                )
            )
            traces[first:last] = next(values)[:, : last - first].T
            for total, _, _ in parts:
                total += next(values)
        return tuple(totals)
