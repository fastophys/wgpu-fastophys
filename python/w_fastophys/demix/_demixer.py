"""
masknmf's superpixel and custom initializations and demixing loop on the GPU, see Demixer
"""

import itertools
from collections.abc import Iterator

import numpy as np
import pygfx
import scipy.sparse as sp
import torch
import wgpu
from masknmf.demixing import NoSignalsDetectedError
from masknmf.demixing.demixing_results import DemixingResults
from masknmf.demixing.despeckle import despeckle

from ..core._gpu import (
    set_constants_and_resources,
    create_buffer,
    create_empty_buffer,
    read_buffer,
    dispatch_grid,
    round_up,
)
from ..core._computation import GPUComputation
from ..core._detrend import SplineDetrender
from ..compress._buffers import CompressionBuffers
from ._buffers import SignalBuffers, concatenated_ranges, compute_overlap_graph, compute_hals_schedule
from ._hals import HALS
from ._background import FluctuatingBaseline
from ._correlation import CorrelationImages
from ._merge import SignalMerger
from ._local_correlation import LocalCorrelationImage
from ._results import get_demixing_results
from ._windows import WindowedCorrelationImage, get_window_frames
from ._superpixels import get_patches, get_patch_pairs, select_pure_superpixels


def despeckle_signals(
    compression: CompressionBuffers,
    signals: SignalBuffers,
    max_speckle_size: int,
    connectivity: int,
    rel_threshold: float,
    frame_batch_size: int | None,
) -> SignalBuffers:
    """
    masknmf's despeckle_spatial: the signals without the entries of a that masknmf's despeckle drops, its zeros and
    its small detached islands, with the same c, b and ring term, their groups computed with frame_batch_size
    """
    device = pygfx.renderers.wgpu.get_shared().device
    s = signals.structures
    b = signals.buffers
    n_pixels = compression.fov_shape[0] * compression.fov_shape[1]
    # the entries of a, by (signal, pixel)
    pixels = s["a_pixels"].astype(np.int64)
    entry_signals = np.repeat(np.arange(signals.n_signals), np.diff(s["a_ptr"]))
    values = read_buffer(b["a_values"], np.float32, (pixels.size,)).copy()
    a = torch.sparse_coo_tensor(np.stack([pixels, entry_signals]), values, (n_pixels, signals.n_signals))
    a_clean, _ = despeckle(
        a,
        compression.fov_shape,
        max_speckle_size=max_speckle_size,
        connectivity=connectivity,
        rel_threshold=rel_threshold,
    )
    kept_pixels, kept_signals = a_clean.indices().numpy()
    keep = np.isin(entry_signals * n_pixels + pixels, kept_signals * n_pixels + kept_pixels)
    despeckled = SignalBuffers.from_buffers(
        compression,
        pixels[keep],
        entry_signals[keep],
        signals.n_signals,
        create_buffer(device, values[keep]),
        b["temporal_demixed"],
        b["b"],
        frame_batch_size,
    )
    despeckled.set_ring_term_buffers(b["ring_left"], b["ring_right"], b["ring_right_t"], signals.ring_rank)
    return despeckled


def fit_affine_scales(
    a: torch.Tensor,
    u: torch.Tensor,
    w: np.ndarray,
    ctc: np.ndarray,
    c_sums: np.ndarray,
    uv_mean: np.ndarray,
    n_frames: int,
    c_nonneg: bool,
) -> np.ndarray:
    """
    masknmf's alternating_least_squares_affine_fit of traces c [n_frames, n] to the footprints a, a coalesced sparse
    COO tensor [n_pixels, n]: the scales m [n] of the traces, nonnegative if c_nonneg, and the baseline b that minimize
    ||U V - a diag(m) c^T - b 1^T||, by 25 rounds of a coordinate descent on m in masknmf's groups of signals
    (color_and_get_tensors, groups of at most 1500) and the b of m. In float64 from sums over the supports or the
    frames: c_i . (a^T U V)_i = (a_i^T U) W_i with W = V c^T [rank, at least n], a^T a and c^T c [n, n] on the
    overlapping signals, the sums of c [n], and a^T b from a^T 1 (b starts at 1) and a^T (U v_mean), uv_mean
    [n_pixels]. u is U, a sparse COO tensor [n_pixels, rank]. Returns m.
    """
    n_pixels, rank = u.shape
    n = a.shape[1]
    pixels, signals = a.indices().numpy()
    a_t = sp.csr_matrix((a.values().numpy().astype(np.float64), (signals, pixels)), shape=(n, n_pixels))

    # c_i . (a^T U V)_i = (a_i^T U) W_i, a^T U from the rows of U at the pixels of a, the entries of U sorted by row
    u = u.coalesce()
    u_rows, u_cols = u.indices().numpy()
    u_ptr = np.searchsorted(u_rows, np.arange(n_pixels + 1))
    support = np.unique(pixels)
    lengths = np.diff(u_ptr)[support]
    entries = concatenated_ranges(u_ptr[support], lengths)
    support_ptr = np.concatenate([[0], np.cumsum(lengths)])
    u_support = sp.csr_matrix(
        (u.values().numpy()[entries].astype(np.float64), u_cols[entries], support_ptr),
        shape=(support.size, rank),
    )
    atu = (a_t[:, support] @ u_support).tocoo()
    ctauv = np.bincount(atu.row, weights=atu.data * w[atu.col, atu.row], minlength=n)

    # a^T a, c^T c where a^T a is used, and a^T (U v_mean)
    ata = (a_t @ a_t.T).tocsr()
    ata_ctc = ata.multiply(ctc).tocsr()
    a_sq = ata.diagonal()
    c_sq = np.diagonal(ctc)
    a_uv_mean = a_t @ uv_mean.astype(np.float64)

    # masknmf's groups: the colors of the overlap graph of a, in groups of at most 1500 signals
    has_support = np.bincount(signals, minlength=n) > 0
    neighbor_ptr, neighbors = compute_overlap_graph(pixels, signals, n, n_pixels)
    group_ptr, group_signals = compute_hals_schedule(has_support, neighbor_ptr, neighbors, 1500)
    groups = np.split(group_signals.astype(np.int64), group_ptr[1:-1].astype(np.int64))

    m = np.ones(n)
    atb = np.asarray(a_t.sum(axis=1)).ravel()
    for _ in range(25):
        catb_one = atb * c_sums
        for group in groups:
            with np.errstate(divide="ignore", invalid="ignore"):
                step = (ctauv[group] - catb_one[group] - ata_ctc[group] @ m) / (c_sq[group] * a_sq[group])
            m[group] += np.nan_to_num(step, nan=0.0)
            if c_nonneg:
                m[group] = np.maximum(m[group], 0.0)
        atb = a_uv_mean - ata @ (m * c_sums / n_frames)
    return m


class Demixer(GPUComputation):
    """
    masknmf's demixing of a dataset (InitializingState, DemixingState) on the GPU: ``initialize_signals`` finds new
    signals in the residual of the signals by superpixels, ``initialize_signals_custom`` fits given footprints and
    traces, ``demix`` runs a pass from initial signals one iteration at a time, the signals of the current iteration in
    ``signals``, and computes masknmf's outputs at the end of the pass, which ``get_results`` exports. The local
    correlation images of a movie of more frames than a window (get_window_frames) are the largest value of each pixel
    over windows that overlap by half, as those of OutOfCoreDemixer.

    Parameters
    ----------
    compression: CompressionBuffers

    compression_results: dict
        the compression results, see ``load_compression``: U for the ring model and the tensors of the export

    frame_batch_size: int
        masknmf's frame_batch_size (SignalDemixer's default), the max number of signals of a group

    window_frames: int or None
        the frames of the windows of the local correlation images; a movie of at most these frames has the image of
        all its frames, as masknmf. None: those of get_window_frames, windows of WINDOW_FRAMES frames for a movie of
        more than WINDOW_THRESHOLD_FRAMES frames, else all frames
    """

    def __init__(
        self,
        compression: CompressionBuffers,
        compression_results: dict,
        frame_batch_size: int = 5000,
        window_frames: int | None = None,
    ):
        super().__init__()
        device = pygfx.renderers.wgpu.get_shared().device
        height, width = compression.fov_shape
        self._compression = compression
        self._compression_results = compression_results
        self._frame_batch_size = frame_batch_size
        self._correlation = CorrelationImages(compression)
        self._merger = SignalMerger(compression, frame_batch_size)
        # the frames of the windows of the local correlation images: a movie of at most these frames has the image of
        # all its frames, a movie of more frames the largest value of each pixel over windows of these frames that
        # overlap by half, as OutOfCoreDemixer, and the image of the last windows and its buffer
        self.window_frames = get_window_frames(compression.n_frames, window_frames)
        self._local_correlation = None
        self._windows = None
        if compression.n_frames <= self.window_frames:
            self._local_correlation = LocalCorrelationImage(compression)
        else:
            self._windows = WindowedCorrelationImage(
                compression,
                compression_results["mean_img"].numpy(),
                compression_results["var_img"].numpy(),
                compression.n_frames,
                self.window_frames,
                LocalCorrelationImage,
                frame_batch_size,
            )
        self._window_image = None
        self._window_image_buffer = None
        # the ring model of the downsampling factor and ring radius of the last pass
        self._background = None
        self._background_parameters = None
        self._hals = None
        self._signals = None
        self._background_rank = None
        # whether the outputs of the last pass of demix are computed, see get_results
        self._pass_done = False
        # (mad_threshold, carry_background) of the local correlation image of initialize_signals, None after a pass
        self._initialization_image = None
        # the local correlation image, superpixels and pure superpixels of the last initialize_signals
        self._superpixels = None
        # x of a_spmm_t for a^T 1
        self._ones = create_buffer(device, np.ones(height * width, dtype=np.float32))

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
    ) -> SignalBuffers:
        """
        masknmf's superpixel initialization (InitializingState._initialize_signals_superpixels, superpixel_init) on the
        residual of ``signals``, the signals of the last pass of ``demix``, with their ring term if carry_background, or
        on U V before the first pass. The local correlation image of the residual with mad_threshold and sign, its
        traces detrended by detrender, a SplineDetrender of window_frames frames, if given, is computed again after a
        pass or when mad_threshold or carry_background change, masknmf ignores a change of sign or detrender.
        Its peaks above mad_correlation_threshold, the max of their windows of min_peak_distance pixels around them,
        are one-pixel signals, updated with the signals by one temporal and one spatial HALS update without a ring term.
        Of them the pure superpixels of each patch of patch_size pixels are selected by successive projection with
        residual_threshold.

        Returns the signals, unchanged, followed by the pure superpixels, with the ring term of the signals if
        carry_background. The signals of the Demixer do not change. Raises NoSignalsDetectedError without peaks or
        pure superpixels.
        """
        signals = self._signals
        if signals is not None and not carry_background and signals.ring_rank > 0:
            signals = self._without_ring_term(signals)
        if self._initialization_image != (mad_threshold, carry_background):
            self._compute_image(mad_threshold, sign, signals, detrender)
            self._initialization_image = (mad_threshold, carry_background)

        peaks = self._get_superpixels(mad_correlation_threshold, min_peak_distance)
        superpixels = self._update_superpixels(signals, peaks)
        n_old = 0 if signals is None else signals.n_signals
        pure = self._select_pure_superpixels(superpixels, n_old, peaks, patch_size, residual_threshold)
        self._superpixels = (self._get_image(), peaks, peaks[pure])

        # the signals, as they are, followed by the pure superpixels as superpixels has them
        initialized = self._extend_signals(signals, peaks[pure])
        b = initialized.buffers
        n_old_entries = 0 if signals is None else signals.structures["a_pixels"].size
        encoder = self._new_encoder()
        superpixels.encode_copy(encoder, n_old + pure, b["a_values"], b["temporal_demixed"], n_old_entries, n_old)
        self._submit(encoder)
        if signals is not None and signals.ring_rank > 0:
            ring = signals.buffers
            initialized.set_ring_term_buffers(
                ring["ring_left"], ring["ring_right"], ring["ring_right_t"], signals.ring_rank
            )
        return initialized

    def initialize_signals_custom(
        self,
        spatial_footprints: torch.Tensor,
        temporal_footprints: np.ndarray | torch.Tensor,
        c_nonneg: bool = True,
    ) -> SignalBuffers:
        """
        masknmf's custom initialization (InitializingState._initialize_signals_custom, process_custom_signals) from
        spatial footprints, a sparse COO tensor [n_pixels, n] whose entries (explicit zeros included) are the supports,
        and their traces [n_frames, n]: the traces scaled by masknmf's affine fit (``_fit_affine_scales``), the signals
        whose scaled trace is 0 dropped. Not ported: masknmf's initialization without traces.

        Returns the signals of the last pass of ``demix``, unchanged and without their ring term, followed by the
        custom signals (masknmf's append_signals). The signals of the Demixer do not change.
        """
        comp = self._compression
        height, width = comp.fov_shape
        a = spatial_footprints.coalesce().cpu()
        c = np.asarray(temporal_footprints, dtype=np.float32)
        if c.shape[1] != a.shape[1]:
            raise ValueError(f"Provided different number of temporal ({c.shape[1]}) vs spatial ({a.shape[1]}) signals.")
        if c.shape[0] != comp.n_frames:
            raise ValueError(
                f"Data mismatch: Temporal footprints have {c.shape[0]} time points and video data has {comp.n_frames} "
                f"time points"
            )

        c = c * self._fit_affine_scales(a, c, c_nonneg).astype(np.float32)
        keep = np.flatnonzero(np.linalg.norm(c, axis=0))
        a = torch.index_select(a, 1, torch.from_numpy(keep)).coalesce()
        c = c[:, keep]
        if self._signals is not None:
            a = torch.cat([self._signals.get_a(), a], dim=1).coalesce()
            c = np.concatenate([self._signals.get_c(), c], axis=1)
        b = np.zeros(height * width, dtype=np.float32)
        return SignalBuffers(comp, a, c, b, frame_batch_size=self._frame_batch_size)

    def _fit_affine_scales(self, a: torch.Tensor, c: np.ndarray, c_nonneg: bool) -> np.ndarray:
        """masknmf's alternating_least_squares_affine_fit of the traces c [n_frames, n] to the footprints a
        (fit_affine_scales), W = V c^T from a GEMM over the frames. Returns the scales m of the traces."""
        device = pygfx.renderers.wgpu.get_shared().device
        comp = self._compression
        n_frames, n_frames_padded = comp.n_frames, comp.n_frames_padded
        n = a.shape[1]
        n4 = round_up(n, 4)

        # W = V c^T [rank, n4]
        c_t = np.zeros((n4, n_frames_padded), dtype=np.float32)
        c_t[:n, :n_frames] = c.T
        c_t_buffer = self._buffer("custom_c_t", c_t.nbytes)
        device.queue.write_buffer(c_t_buffer, 0, c_t)
        w = self._buffer("custom_w", 4 * comp.rank * n4)
        encoder = self._new_encoder()
        g = self._gemm("custom_w", n_splits=8, accumulate_splits=True)
        g.set_arguments(comp.temporal_compressed, c_t_buffer, w, comp.rank, n4, n_frames_padded)
        g.encode(encoder)
        self._submit(encoder)
        w = read_buffer(w, np.float32, (comp.rank, n4))
        c64 = c.astype(np.float64)
        return fit_affine_scales(
            a,
            self._compression_results["u"],
            w,
            c64.T @ c64,
            c64.sum(axis=0),
            self._correlation.get_std_corr_img_mean(),
            n_frames,
            c_nonneg,
        )

    def _without_ring_term(self, signals: SignalBuffers) -> SignalBuffers:
        """signals with the buffers of a, c and b of signals, without a ring term"""
        s = signals.structures
        b = signals.buffers
        return SignalBuffers.from_buffers(
            self._compression,
            s["a_pixels"],
            np.repeat(np.arange(signals.n_signals), np.diff(s["a_ptr"])),
            signals.n_signals,
            b["a_values"],
            b["temporal_demixed"],
            b["b"],
            frame_batch_size=self._frame_batch_size,
        )

    def _get_superpixels(self, mad_correlation_threshold: float, min_peak_distance: int) -> np.ndarray:
        """masknmf's peaks of the local correlation image (find_local_peaks_2d), the pixels of the superpixels in
        row-major order, see local_peaks.wgsl"""
        height, width = self._compression.fov_shape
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
            {0: self._get_image_buffer(), 1: peaks},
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

    def _compute_image(
        self, mad_threshold: int, sign: str, signals: SignalBuffers | None, detrender: SplineDetrender | None
    ):
        """
        masknmf's local correlation image of the residual of signals, or of U V without signals, with mad_threshold
        and sign, its traces detrended by detrender, a SplineDetrender of window_frames frames, if given: that of all
        frames (LocalCorrelationImage), or for a movie of more than window_frames frames the largest value of each
        pixel over its windows (WindowedCorrelationImage), with V, c and q1 of the frames of each window from their
        buffers on the GPU (gather_columns.wgsl)
        """
        if self._local_correlation is not None:
            self._local_correlation.compute(self._correlation.robust_noise, mad_threshold, sign, signals, detrender)
            return
        device = pygfx.renderers.wgpu.get_shared().device
        comp = self._compression
        window = self.window_frames
        window_padded = round_up(window, 4)

        def gather(key: str, x: wgpu.GPUBuffer, n_rows: int, first: int, out: wgpu.GPUBuffer):
            # the columns of the frames of the window from first of x [n_rows, n_frames_padded] into out
            shader = self._shader("gather_columns", key)
            set_constants_and_resources(
                shader,
                {"n_rows": n_rows, "x_stride": comp.n_frames_padded, "n_columns": window, "n_out_cols": window_padded},
                {0: x, 1: create_buffer(device, np.arange(first, first + window, dtype=np.uint32)), 2: out},
            )
            encoder = self._new_encoder()
            shader.encode(encoder, -(-window_padded // 256), *dispatch_grid(n_rows))
            self._submit(encoder)

        image = self._windows.compute(
            lambda first, v: gather("window_v", comp.temporal_compressed, comp.rank, first, v),
            lambda first, c: gather("window_c", signals.buffers["temporal_demixed"], signals.n_signals, first, c),
            lambda first, q1: gather("window_q1", signals.buffers["ring_right"], signals.ring_rank_padded, first, q1),
            mad_threshold,
            sign,
            signals,
            detrender,
        )
        if self._window_image_buffer is not None:
            self._window_image_buffer.destroy()
        self._window_image = image
        self._window_image_buffer = create_buffer(device, np.ascontiguousarray(image.reshape(-1)))

    def _get_image_buffer(self) -> wgpu.GPUBuffer:
        """the buffer of the image of the last _compute_image [height * width]"""
        if self._local_correlation is not None:
            return self._local_correlation.image
        return self._window_image_buffer

    def _get_image(self) -> np.ndarray:
        """the image of the last _compute_image [height, width]"""
        if self._local_correlation is not None:
            return self._local_correlation.get_image()
        return self._window_image.copy()

    def _extend_signals(self, signals: SignalBuffers | None, pixels: np.ndarray) -> SignalBuffers:
        """new signals: those of signals, their a and c copied, followed by signals of one entry each at pixels, their
        a and c 0, b 0, the groups of the support of a, without a ring term"""
        device = pygfx.renderers.wgpu.get_shared().device
        comp = self._compression
        height, width = comp.fov_shape
        n_old = 0 if signals is None else signals.n_signals
        n = n_old + pixels.size
        old_pixels = np.zeros(0, dtype=np.int64)
        old_signals = np.zeros(0, dtype=np.int64)
        if signals is not None:
            s = signals.structures
            old_pixels = s["a_pixels"].astype(np.int64)
            old_signals = np.repeat(np.arange(n_old), np.diff(s["a_ptr"]))
        a_values = create_empty_buffer(device, 4 * (old_pixels.size + pixels.size))
        temporal_demixed = create_empty_buffer(device, 4 * n * comp.n_frames_padded)
        if signals is not None:
            encoder = self._new_encoder()
            signals.encode_copy(encoder, np.arange(n_old), a_values, temporal_demixed)
            self._submit(encoder)
        return SignalBuffers.from_buffers(
            comp,
            np.concatenate([old_pixels, pixels]),
            np.concatenate([old_signals, n_old + np.arange(pixels.size)]),
            n,
            a_values,
            temporal_demixed,
            create_empty_buffer(device, 4 * height * width),
            frame_batch_size=self._frame_batch_size,
        )

    def _update_superpixels(self, signals: SignalBuffers | None, peaks: np.ndarray) -> SignalBuffers:
        """
        masknmf's spatial_temporal_ini_uv: signals followed by a one-pixel signal of value 1 and trace 0 at each peak,
        updated by a temporal and then a spatial HALS update without a ring term, the groups of the support of a, with
        masknmf's baseline b = x - a mean(c), x = U mean(V) - a mean(c) of the traces before the updates.
        """
        device = pygfx.renderers.wgpu.get_shared().device
        comp = self._compression
        height, width = comp.fov_shape
        superpixels = self._extend_signals(signals, peaks)
        n = superpixels.n_signals
        n_old_entries = 0 if signals is None else signals.structures["a_pixels"].size
        b = superpixels.buffers
        device.queue.write_buffer(b["a_values"], 4 * n_old_entries, np.ones(peaks.size, dtype=np.float32))
        if self._hals is None:
            self._hals = HALS(comp, superpixels)
        else:
            self._hals.set_signals(superpixels)

        c = b["temporal_demixed"]
        sums = self._buffer("superpixel_sums", 4 * n)
        x = self._buffer("superpixel_x", 4 * height * width)
        encoder = self._new_encoder()
        self._encode_row_sums(encoder, "superpixel_sums", c, comp.n_frames_padded, 0, comp.n_frames, sums, n)
        self._encode_a_spmv(encoder, superpixels, sums, self._correlation.std_corr_img_mean, x)
        self._encode_a_spmv(encoder, superpixels, sums, x, b["b"])
        self._hals.temporal_update(True, encoder)
        self._encode_row_sums(encoder, "superpixel_sums", c, comp.n_frames_padded, 0, comp.n_frames, sums, n)
        self._encode_a_spmv(encoder, superpixels, sums, x, b["b"])
        self._hals.spatial_update(encoder)
        self._submit(encoder)
        return superpixels

    def _encode_a_spmv(
        self,
        encoder: wgpu.GPUCommandEncoder,
        signals: SignalBuffers,
        sums: wgpu.GPUBuffer,
        x: wgpu.GPUBuffer,
        out: wgpu.GPUBuffer,
    ):
        """out = x - a (sums / n_frames) for the a of signals, see a_spmv.wgsl"""
        comp = self._compression
        height, width = comp.fov_shape
        b = signals.buffers
        shader = self._shader("a_spmv")
        set_constants_and_resources(
            shader,
            {"n_pixels": height * width, "n_frames": comp.n_frames},
            {
                0: b["pixel_ptr"],
                1: b["pixel_entries"],
                2: b["pixel_signals"],
                3: b["a_values"],
                4: sums,
                5: x,
                6: out,
            },
        )
        shader.encode(encoder, *dispatch_grid(-(-height * width // 256)))

    def _select_pure_superpixels(
        self,
        superpixels: SignalBuffers,
        n_old: int,
        peaks: np.ndarray,
        patch_size: tuple[int, int],
        residual_threshold: float,
    ) -> np.ndarray:
        """
        masknmf's pure superpixels, of the superpixels after the first n_old signals of superpixels: successive
        projection in each patch of patch_size pixels, from the products of their traces (trace_products.wgsl on the
        pairs of each patch) and their sums, the L1 norms of the nonnegative traces.

        Returns the pure superpixels, indices of the superpixels, sorted.
        """
        device = pygfx.renderers.wgpu.get_shared().device
        comp = self._compression
        n = superpixels.n_signals
        c = superpixels.buffers["temporal_demixed"]
        patches, patch_ptr, members = get_patches(peaks, comp.fov_shape, patch_size)
        neighbor_ptr, neighbors = get_patch_pairs(patches, patch_ptr, members)
        products = self._buffer("superpixel_products", 4 * neighbors.size)
        self_products = self._buffer("superpixel_self_products", 4 * n)
        shader = self._shader("trace_products", "superpixels", reductions=True)
        set_constants_and_resources(
            shader,
            {"n4": comp.n_frames_padded // 4},
            {
                0: c,
                1: c,
                # the graph of all signals, the first n_old without pairs
                2: create_buffer(device, np.concatenate([np.zeros(n_old), neighbor_ptr]).astype(np.uint32)),
                3: create_buffer(device, (n_old + neighbors).astype(np.uint32)),
                4: products,
                5: self_products,
            },
        )
        shader.set_uniform(6, np.array([n, 0, 0, 0], dtype=np.uint32))
        encoder = self._new_encoder()
        shader.encode(encoder, *dispatch_grid(n))
        self._submit(encoder)
        pure = select_pure_superpixels(
            patch_ptr,
            members,
            neighbor_ptr,
            read_buffer(products, np.float32, (neighbors.size,)),
            read_buffer(self_products, np.float32, (n,))[n_old:],
            read_buffer(self._buffer("superpixel_sums", 4 * n), np.float32, (n,))[n_old:],
            residual_threshold,
        )
        if pure.size == 0:
            raise NoSignalsDetectedError(
                "No pure superpixels passed the residual threshold. Lower the threshold or verify input data quality."
            )
        return pure

    def demix(
        self,
        signals: SignalBuffers,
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
        carry_background: bool = False,
        max_speckle_size: int | None = 3,
        speckle_connectivity: int = 8,
        speckle_rel_threshold: float = 0.1,
    ) -> Iterator[int]:
        """
        A pass of masknmf's demix from signals, with its parameters: a generator that yields each iteration after it
        and computes the outputs of the pass after the last one, the residual and background-to-signal correlation
        images and the global residual correlation image, its traces detrended by detrender, a SplineDetrender of
        window_frames frames, if given. b of signals is
        set to 0, as masknmf's static baseline is in its loop. The temporal update of the last iteration is
        unconstrained. The random matrices of the ring model are drawn on the GPU from seed. The pass starts from the
        ring term of signals and its rank with carry_background, as masknmf's SignalDemixer.demix, otherwise without a
        ring term. With max_speckle_size, the footprints are despeckled after the last iteration (``_despeckle``), then
        the ring term, if the ring model runs, and c are updated once more, c unconstrained, and the signals whose
        trace is identically zero are deleted. Then with reassign_background, if the signals have a ring term, the part
        of it that the Laplacian attributes to the signals moves into c, unconstrained
        (``FluctuatingBaseline.reassign_background_to_signal``), and out of the ring term
        (``FluctuatingBaseline.apply_reassignment_background_term``). Not ported: denoise, which is a no-op in masknmf,
        and the refit of dilated supports after the last iteration (final_refit_radius, final_refit_iters).
        """
        comp = self._compression
        if not carry_background and signals.ring_rank > 0:
            signals = self._without_ring_term(signals)

        # masknmf's schedules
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

        # the start of the pass, masknmf's DemixingState and the start of its demix
        self._pass_done = False
        # the end of the pass writes the global residual correlation image over the image of initialize_signals
        self._initialization_image = None
        encoder = self._new_encoder()
        encoder.clear_buffer(signals.buffers["b"])
        self._submit(encoder)
        if self._background_parameters != (background_downsampling_factor, ring_radius):
            self._background = FluctuatingBaseline(
                comp, self._compression_results["u"], background_downsampling_factor, ring_radius
            )
            self._background_parameters = (background_downsampling_factor, ring_radius)
        self._set_signals(signals)
        self._background_rank = signals.ring_rank if signals.ring_rank > 0 else None
        # update uses seed and seed + 1 when it estimates the background rank
        seeds = itertools.count(seed, 2)

        background_enabled = False
        # whether W and the uv norms of the last support update are those of the current c and ring term
        supports_current = False
        for iteration in range(maxiter):
            if ring_model_start_pt is not None and iteration >= ring_model_start_pt:
                background_enabled = True
            if background_enabled:
                self._update_ring_term(next(seeds))
            self._update_signals(c_nonneg and iteration < maxiter - 1)
            supports_current = False
            if update_frequency and (iteration + 1) % update_frequency == 0:
                self._update_supports(
                    merge_threshold,
                    merge_overlap_threshold,
                    support_threshold[iteration],
                    deletion_threshold,
                    min_brightness_list[iteration],
                )
                supports_current = True
            yield iteration

        if max_speckle_size:
            # masknmf's despeckle_spatial and the refit after it: the ring term if the ring model runs, and c,
            # unconstrained. Its static baseline updates set b to 0
            self._despeckle(max_speckle_size, speckle_connectivity, speckle_rel_threshold)
            if background_enabled:
                self._update_ring_term(next(seeds))
            encoder = self._new_encoder()
            self._hals.temporal_update(False, encoder)
            self._submit(encoder)
            self._delete_zero_traces()
            supports_current = False

        if reassign_background and self._signals.ring_rank > 0:
            x_q1 = self._background.reassign_background_to_signal(max(1, ring_radius // 2), False)
            self._background.apply_reassignment_background_term(x_q1)
            supports_current = False

        # the outputs of the pass, with W for the last c and the uv norms for the last ring term: those of the support
        # update of the last iteration if it had one, its merges, deletions and expansion keep c and the ring term
        signals = self._signals
        if supports_current:
            self._correlation.update_residual(signals)
        else:
            self._correlation.set_uv_norms(signals)
            self._correlation.update_residual(signals, np.zeros(0, dtype=np.int64))
        self._correlation.set_background_images(signals)
        self._compute_image(1, sign, signals, detrender)
        self._pass_done = True

    def _set_signals(self, signals: SignalBuffers):
        """the signals of the HALS updates and the ring model"""
        self._signals = signals
        if self._hals is None:
            self._hals = HALS(self._compression, signals)
        else:
            self._hals.set_signals(signals)
        self._background.set_signals(signals)

    def _update_ring_term(self, seed: int):
        """masknmf's fluctuating_baseline_update, which estimates the background rank when it is None"""
        signals = self._signals
        ring_left = signals.buffers["ring_left"]
        self._background_rank = self._background.update(self._background_rank, seed)
        # the ring term is in new buffers when its padded rank changed
        if signals.buffers["ring_left"] is not ring_left:
            self._hals.set_signals(signals)

    def _update_signals(self, c_nonneg: bool):
        """
        masknmf's spatial and temporal updates, each followed by the deletion of the signals whose a or c is 0. The
        temporal update is recorded while the spatial one runs, and again after a deletion. A trace that can be
        negative can sum to 0: after an unconstrained temporal update, the test is that of ``_delete_zero_traces``.
        """
        encoder = self._new_encoder()
        self._hals.spatial_update(encoder)
        a_sums = self._encode_a_sums(encoder)
        self._submit(encoder)
        encoder = self._new_encoder()
        self._hals.temporal_update(c_nonneg, encoder)
        c_sums = self._encode_c_sums(encoder)
        if self._delete_zero_signals(a_sums):
            encoder = self._new_encoder()
            self._hals.temporal_update(c_nonneg, encoder)
            c_sums = self._encode_c_sums(encoder)
        self._submit(encoder)
        if c_nonneg:
            self._delete_zero_signals(c_sums)
        else:
            self._delete_zero_traces()

    def _encode_a_sums(self, encoder: wgpu.GPUCommandEncoder) -> wgpu.GPUBuffer:
        """masknmf's a^T 1 of the signals, see a_spmm_t.wgsl"""
        comp = self._compression
        signals = self._signals
        b = signals.buffers
        height, width = comp.fov_shape
        sums = self._buffer("a_sums", 4 * signals.n_signals)
        shader = self._shader("a_spmm_t", "a_sums")
        set_constants_and_resources(
            shader,
            {"n_pixels": height * width, "n_j": 1},
            {0: b["a_ptr"], 1: b["a_pixels"], 2: b["a_values"], 3: self._ones, 4: sums},
        )
        shader.set_uniform(5, np.array([signals.n_signals, 0, 0, 0], dtype=np.uint32))
        shader.encode(encoder, 1, signals.n_signals)
        return sums

    def _encode_c_sums(self, encoder: wgpu.GPUCommandEncoder) -> wgpu.GPUBuffer:
        """masknmf's sums of the traces over the frames"""
        comp = self._compression
        signals = self._signals
        sums = self._buffer("c_sums", 4 * signals.n_signals)
        c = signals.buffers["temporal_demixed"]
        self._encode_row_sums(encoder, "c_sums", c, comp.n_frames_padded, 0, comp.n_frames, sums, signals.n_signals)
        return sums

    def _delete_zero_signals(self, sums: wgpu.GPUBuffer) -> bool:
        """
        masknmf's delete_comp of the signals whose sums are 0 and its update_hals_scheduler. Returns whether signals
        were deleted.
        """
        return self._keep_signals(np.flatnonzero(read_buffer(sums, np.float32, (self._signals.n_signals,)) != 0))

    def _delete_zero_traces(self):
        """
        masknmf's deletion after an unconstrained temporal update: of the signals whose trace is identically zero, as a
        trace fit to the compression centered over the frames can sum to 0
        """
        comp = self._compression
        signals = self._signals
        c = read_buffer(signals.buffers["temporal_demixed"], np.float32, (signals.n_signals, comp.n_frames_padded))
        self._keep_signals(np.flatnonzero(np.any(c[:, : comp.n_frames] != 0, axis=1)))

    def _keep_signals(self, keep: np.ndarray) -> bool:
        """
        masknmf's delete_comp of the signals not in keep, sorted indices, and its update_hals_scheduler. Returns whether
        signals were deleted.
        """
        signals = self._signals
        if keep.size == signals.n_signals:
            return False
        if keep.size == 0:
            raise ValueError("All Components are slated to be deleted")
        self._set_signals(signals.index_select(keep, self._frame_batch_size))
        return True

    def _update_supports(
        self,
        merge_threshold: float,
        merge_overlap_threshold: float,
        support_threshold: float,
        deletion_threshold: float,
        min_brightness: float | None,
    ):
        """
        masknmf's merge_signals and support_update_routine. The ring term is the one of this iteration for both of its
        residual correlation images, merges and deletions keep it.
        """
        correlation = self._correlation
        correlation.set_uv_norms(self._signals)
        pairs = correlation.get_merge_pairs(self._signals, merge_threshold, merge_overlap_threshold)
        signals, preserved = self._merger.merge(self._signals, pairs)
        correlation.update_residual(signals, preserved)
        keep = correlation.get_signals_to_keep(deletion_threshold, min_brightness)
        # masknmf estimates the background rank again after a deletion test with min_brightness
        if min_brightness is not None:
            self._background_rank = None
        if keep.size < signals.n_signals:
            signals = signals.index_select(keep, self._frame_batch_size)
            correlation.update_residual(signals, keep)
        self._set_signals(correlation.expand_masks(support_threshold, self._frame_batch_size))

    def _despeckle(self, max_speckle_size: int, connectivity: int, rel_threshold: float):
        """masknmf's despeckle_spatial of the signals, see despeckle_signals"""
        self._set_signals(
            despeckle_signals(
                self._compression, self._signals, max_speckle_size, connectivity, rel_threshold, self._frame_batch_size
            )
        )

    @property
    def signals(self) -> SignalBuffers | None:
        """the signals of the current iteration of ``demix``, new ones after each change of the signals"""
        return self._signals

    @property
    def background_rank(self) -> int | None:
        """masknmf's background rank, None until the ring model estimates it"""
        return self._background_rank

    def get_superpixels(self) -> tuple[np.ndarray, np.ndarray, np.ndarray] | None:
        """
        The local correlation image [height, width] of the last ``initialize_signals``, and the pixels of its superpixels
        and of its pure superpixels, row-major. None before the first initialization.
        """
        return self._superpixels

    def get_results(self) -> DemixingResults:
        """masknmf's DemixingResults of the last pass of ``demix``, see ``get_demixing_results``"""
        if not self._pass_done:
            raise RuntimeError("get_results needs a finished pass of demix")
        return get_demixing_results(self._compression_results, self._signals, self._correlation, self._get_image())

    def destroy(self):
        """frees the buffers by name, and those of the windows of the local correlation images and of their image,
        now, see GPUComputation.destroy"""
        if self._windows is not None:
            self._windows.destroy()
        if self._window_image_buffer is not None:
            self._window_image_buffer.destroy()
            self._window_image_buffer = None
        super().destroy()
