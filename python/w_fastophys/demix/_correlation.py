"""
masknmf's correlation images on the GPU, see CorrelationImages
"""

import numpy as np
import pygfx
import wgpu
from scipy.ndimage import maximum_filter1d

from ..core._gpu import (
    set_constants_and_resources,
    create_buffer,
    create_empty_buffer,
    read_buffer,
    dispatch_grid,
    round_up,
)
from ..core._computation import GPUComputation
from ..compress._buffers import CompressionBuffers
from ._buffers import SignalBuffers, compute_overlap_graph, concatenated_ranges


def dilate_supports(
    pixels: np.ndarray, signals: np.ndarray, n_signals: int, fov_shape: tuple[int, int], radius: int = 5
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    masknmf's sparse_dilation_routine: for each signal the pixels within the (2 radius + 1) x (2 radius + 1) box around
    the pixels of its support, clipped to the fov, as (pixel, signal) coordinates without duplicates, sorted by (signal,
    pixel), and whether each is a pixel of the support. With separable max filters on the bounding boxes of the
    signals plus the radius, stacked in one array per size rounded up to a multiple of 16.
    """
    height, width = fov_shape
    pixels = np.asarray(pixels, dtype=np.int64)
    signals = np.asarray(signals, dtype=np.int64)
    rows, cols = pixels // width, pixels % width
    first_row = np.full(n_signals, height, dtype=np.int64)
    first_col = np.full(n_signals, width, dtype=np.int64)
    end_row = np.zeros(n_signals, dtype=np.int64)
    end_col = np.zeros(n_signals, dtype=np.int64)
    np.minimum.at(first_row, signals, rows)
    np.minimum.at(first_col, signals, cols)
    np.maximum.at(end_row, signals, rows + 1)
    np.maximum.at(end_col, signals, cols + 1)
    box_heights = round_up(np.maximum(end_row - first_row, 0) + 2 * radius, 16)
    box_widths = round_up(np.maximum(end_col - first_col, 0) + 2 * radius, 16)

    # the signals of each box size and their entries, in signal order
    _, signal_sizes = np.unique(box_heights * (width + 2 * radius + 16) + box_widths, return_inverse=True)
    n_sizes = int(signal_sizes.max(initial=-1)) + 1
    size_signals = np.argsort(signal_sizes, kind="stable")
    size_signal_ptr = np.concatenate([[0], np.cumsum(np.bincount(signal_sizes, minlength=n_sizes))])
    size_entries = np.argsort(signal_sizes[signals], kind="stable")
    size_entry_ptr = np.concatenate([[0], np.cumsum(np.bincount(signal_sizes[signals], minlength=n_sizes))])

    # the dilated entries of each size: sorted by signal, and by pixel within a signal (the row-major box order)
    box_indices = np.empty(n_signals, dtype=np.int64)
    counts = np.zeros(n_signals, dtype=np.int64)
    dilated = []
    for size in range(n_sizes):
        members = size_signals[size_signal_ptr[size] : size_signal_ptr[size + 1]]
        box_indices[members] = np.arange(members.size)
        entries = size_entries[size_entry_ptr[size] : size_entry_ptr[size + 1]]
        entry_signals = signals[entries]
        support = np.zeros((members.size, box_heights[members[0]], box_widths[members[0]]), dtype=np.uint8)
        support[
            box_indices[entry_signals],
            rows[entries] - first_row[entry_signals] + radius,
            cols[entries] - first_col[entry_signals] + radius,
        ] = 1
        boxes = maximum_filter1d(support, 2 * radius + 1, axis=1, mode="constant")
        boxes = maximum_filter1d(boxes, 2 * radius + 1, axis=2, mode="constant")
        box, box_rows, box_cols = np.nonzero(boxes)
        on_support = support[box, box_rows, box_cols] > 0
        s = members[box]
        dilated_rows = box_rows + first_row[s] - radius
        dilated_cols = box_cols + first_col[s] - radius
        inside = (dilated_rows >= 0) & (dilated_rows < height) & (dilated_cols >= 0) & (dilated_cols < width)
        s = s[inside]
        dilated.append((s, dilated_rows[inside] * width + dilated_cols[inside], on_support[inside]))
        counts += np.bincount(s, minlength=n_signals)

    # placed in the order of all signals: an entry's place is the start of its signal plus its distance to the first
    # entry of its signal in its size
    signal_ptr = np.concatenate([[0], np.cumsum(counts)])
    dilated_pixels = np.empty(signal_ptr[-1], dtype=np.int64)
    dilated_on_support = np.empty(signal_ptr[-1], dtype=bool)
    for s, size_pixels, size_on_support in dilated:
        is_first = np.diff(s, prepend=-1) != 0
        places = signal_ptr[s] + np.arange(s.size) - np.flatnonzero(is_first)[np.cumsum(is_first) - 1]
        dilated_pixels[places] = size_pixels
        dilated_on_support[places] = size_on_support
    return dilated_pixels, np.repeat(np.arange(n_signals), counts), dilated_on_support


def get_candidate_pairs(
    pixels: np.ndarray, signals: np.ndarray, n_signals: int, fov_shape: tuple[int, int], radius: int = 5
) -> np.ndarray:
    """[n_pairs, 2] int64, the pairs (i, j), i < j, of signals whose supports dilated by the box overlap, the candidates
    of masknmf's merge test (_compute_indices_to_merge), sorted by (i, j)"""
    dilated_pixels, dilated_signals, _ = dilate_supports(pixels, signals, n_signals, fov_shape, radius)
    neighbor_ptr, neighbors = compute_overlap_graph(
        dilated_pixels, dilated_signals, n_signals, fov_shape[0] * fov_shape[1]
    )
    i = np.repeat(np.arange(n_signals), np.diff(neighbor_ptr))
    upper = neighbors > i
    return np.stack([i[upper], neighbors[upper]], axis=1).astype(np.int64)


def compute_dilated_overlap_graph(
    dilated_pixels: np.ndarray, dilated_signals: np.ndarray, structures: dict, n_signals: int
) -> tuple[np.ndarray, np.ndarray]:
    """
    For each signal i the signals s != i with an entry of a at a pixel of the dilated support of i, from the (pixel,
    signal) coordinates of the dilated entries and the pixel-major view of a (see compute_signal_structures). Returns
    neighbor_ptr and neighbors as compute_overlap_graph does.
    """
    pixel_ptr = structures["pixel_ptr"].astype(np.int64)
    counts = np.diff(pixel_ptr)[dilated_pixels]
    i = np.repeat(dilated_signals, counts)
    s = structures["pixel_signals"][concatenated_ranges(pixel_ptr[dilated_pixels], counts)].astype(np.int64)
    other = i != s
    edge_keys = np.unique(i[other] * n_signals + s[other])
    neighbor_ptr = np.concatenate([[0], np.cumsum(np.bincount(edge_keys // n_signals, minlength=n_signals))])
    return neighbor_ptr, edge_keys % n_signals


class CorrelationImages(GPUComputation):
    """
    The parts of masknmf's correlation images that depend on the compression and the ring term only.

    Per dataset: the Gram matrix of the rows of V for the columns of U of each cell (see compute_cell_tiles), and the
    row sums of V. diag(U V V^T U^T) and U V 1 are quadratic and linear forms of the rows of U with them. From them the
    robust noise term (``robust_noise``) and the mean and normalizer of the standard correlation images, which depend on
    U V only: masknmf computes them again for each pass (a DemixingState), with the same values.

    With the ring term of the signals: the norms of the rows of U (V - q0 q1) (``set_uv_norms``), part of the
    normalizer of the residual correlation images. At the end of a pass: the mean and normalizer of the background
    movie U q0 q1 (``set_background_images``).

    Parameters
    ----------
    compression: CompressionBuffers
    """

    def __init__(self, compression: CompressionBuffers):
        super().__init__()
        device = pygfx.renderers.wgpu.get_shared().device
        self._compression = compression
        if compression.max_cell_cols > 192:
            raise ValueError(
                f"cell_gram.wgsl stages at most 192 columns of U per cell, got: {compression.max_cell_cols}"
            )

        # one n_pad x n_pad matrix per cell, n_pad = n_cols rounded up to a multiple of 4
        cell_col_ptr, _ = compression.get_cell_structure()
        n_pad = round_up(np.diff(cell_col_ptr).astype(np.int64), 4)
        self._gram_size = int(np.sum(n_pad**2))
        self._gram_ptr = create_buffer(device, np.concatenate([[0], np.cumsum(n_pad**2)[:-1]]).astype(np.uint32))

        n_pixels = compression.fov_shape[0] * compression.fov_shape[1]
        self._n_pixels = n_pixels
        self._std_corr_img_mean = create_empty_buffer(device, 4 * n_pixels)
        self._std_corr_img_normalizer = create_empty_buffer(device, 4 * n_pixels)
        self._uv_norms = create_empty_buffer(device, 4 * n_pixels)
        self._resid_corr_img_mean = create_empty_buffer(device, 4 * n_pixels)
        self._resid_corr_img_normalizer = create_empty_buffer(device, 4 * n_pixels)
        self._bkgd_corr_img_mean = create_empty_buffer(device, 4 * n_pixels)
        self._bkgd_corr_img_normalizer = create_empty_buffer(device, 4 * n_pixels)
        self._resid_corr_img_support_values = None
        # (max of the support values, brightness) per signal, see residual_support_values.wgsl
        self._signal_maxima = None
        self._residual_signals = None
        # c~ and W' of the last update_residual, for expand_masks
        self._residual_buffers = None
        # bound to the outputs that an epilogue of cell_quadratic_form does not write
        self._unused = create_empty_buffer(device, 16)
        self._merge_candidates = None
        # W = V c~ of the signals of the last get_merge_pairs or update_residual and its columns, in one of two buffers
        self._w = None
        self._w_turn = 0

        # the Gram matrices of the rows of V and the row sums, and with them the std of U V at each pixel
        self._gram = create_empty_buffer(device, 4 * self._gram_size)
        self._v_sums = create_empty_buffer(device, 4 * compression.rank)
        noise_std = create_empty_buffer(device, 4 * n_pixels)
        encoder = self._new_encoder()
        n_frames = self.n_frames
        self._encode_v_gram(encoder)
        self._encode_quadratic_form(
            encoder, "noise_std", self._gram, self._v_sums, 1, n_frames, noise_std, self._unused
        )
        self._submit(encoder)

        # masknmf's robust noise term (DemixingState._sketch_robust_variance_term), one value for all pixels: the 0.1
        # quantile over the pixels of the std of U V. Then the mean and normalizer of the standard correlation images,
        # which include it (_compute_standard_correlation_image).
        self._robust_noise = float(np.quantile(read_buffer(noise_std, np.float32, (n_pixels,)), 0.1))
        noise_term = np.float32(n_frames) * np.float32(self._robust_noise) ** 2
        encoder = self._new_encoder()
        self._encode_quadratic_form(
            encoder,
            "standard",
            self._gram,
            self._v_sums,
            0,
            n_frames,
            self._std_corr_img_normalizer,
            self._std_corr_img_mean,
            float(noise_term),
        )
        self._submit(encoder)

    @property
    def n_frames(self) -> int:
        """the frames over which the correlation images are computed, those of the compression"""
        return self._compression.n_frames

    def _encode_v_gram(self, encoder: wgpu.GPUCommandEncoder):
        """the Gram matrices of the rows of V of the columns of U of each cell into _gram, and the row sums of V into
        _v_sums"""
        comp = self._compression
        v = comp.temporal_compressed
        n_frames_padded = comp.n_frames_padded
        self._encode_cell_gram(encoder, "v", v, v, n_frames_padded, n_frames_padded, self._gram, symmetric=True)
        self._encode_row_sums(encoder, "v", v, n_frames_padded, 0, comp.n_frames, self._v_sums, comp.rank)

    def _encode_cell_gram(
        self,
        encoder: wgpu.GPUCommandEncoder,
        key: str,
        p: wgpu.GPUBuffer,
        q: wgpu.GPUBuffer,
        n_k: int,
        k_stride: int,
        out: wgpu.GPUBuffer,
        symmetric: bool,
        accumulate: bool = False,
        alpha: float = 1.0,
    ):
        """per cell out_c (+)= alpha * P_c Q_c^T over the first n_k columns of the rows, see cell_gram.wgsl"""
        comp = self._compression
        tiles = comp.spatial_compressed
        shader = self._shader("cell_gram", key)
        set_constants_and_resources(
            shader,
            {
                "max_cell_cols": comp.max_cell_cols,
                "n_k": n_k,
                "k_stride4": k_stride // 4,
                "symmetric": symmetric,
                "accumulate": accumulate,
                "alpha": alpha,
            },
            {0: tiles.cell_col_ptr, 1: tiles.cell_cols, 2: self._gram_ptr, 3: p, 4: q, 5: out},
        )
        # workgroups of 256 blocks per cell, for the cell with the most blocks
        nb = -(-comp.max_cell_cols // 4)
        max_blocks = nb * (nb + 1) // 2 if symmetric else nb * nb
        shader.encode(encoder, comp.n_cells[0] * comp.n_cells[1], -(-max_blocks // 256))

    def _encode_quadratic_form(
        self,
        encoder: wgpu.GPUCommandEncoder,
        key: str,
        gram: wgpu.GPUBuffer,
        sums: wgpu.GPUBuffer,
        epilogue: int,
        n_sum: int,
        out0: wgpu.GPUBuffer,
        out1: wgpu.GPUBuffer,
        noise_term: float = 0.0,
    ):
        """quadratic and linear forms of the rows of U with the matrices of the cells and a vector, see
        cell_quadratic_form.wgsl"""
        comp = self._compression
        tiles = comp.spatial_compressed
        shader = self._shader("cell_quadratic_form", key)
        set_constants_and_resources(
            shader,
            {
                "cell_size": comp.cell_size,
                "n_cells_x": comp.n_cells[1],
                "n_cells_y": comp.n_cells[0],
                "max_cell_cols": comp.max_cell_cols,
                "epilogue": epilogue,
                "n_sum": float(n_sum),
            },
            {
                0: tiles.cell_col_ptr,
                1: tiles.cell_cols,
                2: tiles.tiles,
                3: self._gram_ptr,
                4: gram,
                5: sums,
                6: out0,
                7: out1,
            },
        )
        shader.set_uniform(8, np.array([noise_term, 0.0, 0.0, 0.0], dtype=np.float32))
        shader.encode(encoder, comp.n_cells[0] * comp.n_cells[1])

    def set_uv_norms(self, signals: SignalBuffers):
        """
        The norms of the rows of U (V - q0 q1) with the ring term of signals, for the residual correlation images of
        ``update_residual`` with that ring term: masknmf's norms of U V and the terms of the ring term in
        _compute_residual_correlation_image, which it computes with the current ring term each time. From the Gram
        matrices of the cells: (V - q0 q1)(V - q0 q1)^T = V V^T + q0 (q0 H)^T - 2 q0 X^T on the rows that the
        quadratic forms read, with X = V q1^T and H = q1 q1^T.
        """
        comp = self._compression
        rrp = signals.ring_rank_padded
        encoder = self._new_encoder()
        gram = self._gram
        if rrp > 0:
            q0 = signals.buffers["ring_left"]
            x = self._encode_v_q1(encoder, signals)
            h = self._encode_q1_gram(encoder, signals)
            # q0 H, as q0 H^T: H is exactly symmetric, both entries are the same products in the same order
            y = self._buffer("y", 4 * comp.rank * rrp)
            g = self._gemm("y")
            g.set_arguments(q0, h, y, comp.rank, rrp, rrp)
            g.encode(encoder)

            gram = self._buffer("ring_gram", 4 * self._gram_size)
            encoder.copy_buffer_to_buffer(self._gram, 0, gram, 0, 4 * self._gram_size)
            for key, operand, alpha in (("q0_h", y, 1.0), ("x", x, -2.0)):
                self._encode_cell_gram(
                    encoder, key, q0, operand, rrp, rrp, gram, symmetric=False, accumulate=True, alpha=alpha
                )
        self._encode_quadratic_form(encoder, "uv_norms", gram, self._v_sums, 2, 1, self._uv_norms, self._unused)
        self._submit(encoder)

    def _encode_v_q1(self, encoder: wgpu.GPUCommandEncoder, signals: SignalBuffers) -> wgpu.GPUBuffer:
        """X = V q1^T [rank, ring_rank_padded] with the ring term of signals"""
        comp = self._compression
        rrp = signals.ring_rank_padded
        # X sums all frames and the correction cancels much of V V^T, so more splits and shorter sums in each: for a
        # ring rank of 40 the default target gives 5 splits of 3904 frames, with twice masknmf's error of uv_norms
        # (sanity_check_correlation.py)
        x = self._buffer("x", 4 * comp.rank * rrp)
        g = self._gemm("x", target_workgroups=2048)
        q1 = signals.buffers["ring_right"]
        g.set_arguments(comp.temporal_compressed, q1, x, comp.rank, rrp, comp.n_frames_padded)
        g.encode(encoder)
        return x

    def _encode_q1_gram(self, encoder: wgpu.GPUCommandEncoder, signals: SignalBuffers) -> wgpu.GPUBuffer:
        """H = q1 q1^T [ring_rank_padded, ring_rank_padded] with the ring term of signals"""
        rrp = signals.ring_rank_padded
        q1 = signals.buffers["ring_right"]
        h = self._buffer("h", 4 * rrp * rrp)
        g = self._gemm("h")
        g.set_arguments(q1, q1, h, rrp, rrp, self._compression.n_frames_padded)
        g.encode(encoder)
        return h

    def _encode_q1_sums(self, encoder: wgpu.GPUCommandEncoder, signals: SignalBuffers) -> wgpu.GPUBuffer:
        """q1 1 in the first row of a [4, ring_rank_padded] matrix with the ring term of signals"""
        comp = self._compression
        rrp = signals.ring_rank_padded
        q1_sums = self._buffer("q1_sums", 16 * rrp)
        encoder.clear_buffer(q1_sums)
        self._encode_row_sums(
            encoder, "q1", signals.buffers["ring_right"], comp.n_frames_padded, 0, comp.n_frames, q1_sums, n_rows=rrp
        )
        return q1_sums

    def _encode_c_q1(
        self, encoder: wgpu.GPUCommandEncoder, c_tilde: wgpu.GPUBuffer, signals: SignalBuffers
    ) -> wgpu.GPUBuffer:
        """c~ q1^T [round_up(n_signals, 4), ring_rank_padded] from the standardized traces c~ of _encode_standardize
        and the ring term of signals"""
        n4 = round_up(signals.n_signals, 4)
        rrp = signals.ring_rank_padded
        c_q1 = self._buffer("c_q1", 4 * n4 * rrp)
        g = self._gemm("c_q1")
        g.set_arguments(c_tilde, signals.buffers["ring_right"], c_q1, n4, rrp, self._compression.n_frames_padded)
        g.encode(encoder)
        return c_q1

    def set_background_images(self, signals: SignalBuffers):
        """
        masknmf's background-to-signal correlation images at the end of a pass (_compute_standard_correlation_image of
        U q0 q1 without the noise term) with the ring term of signals: the mean and normalizer of the background movie
        U q0 q1 at each pixel. From the Gram matrices of the cells: (q0 q1)(q0 q1)^T = q0 (q0 H)^T with H = q1 q1^T.
        Without a ring term both are 0.
        """
        device = pygfx.renderers.wgpu.get_shared().device
        comp = self._compression
        rrp = signals.ring_rank_padded
        encoder = self._new_encoder()
        if rrp == 0:
            encoder.clear_buffer(self._bkgd_corr_img_mean)
            encoder.clear_buffer(self._bkgd_corr_img_normalizer)
            self._submit(encoder)
            return
        q0 = signals.buffers["ring_left"]
        h = self._encode_q1_gram(encoder, signals)
        # q0 H, as q0 H^T: H is exactly symmetric, both entries are the same products in the same order
        y = self._buffer("y", 4 * comp.rank * rrp)
        g = self._gemm("y")
        g.set_arguments(q0, h, y, comp.rank, rrp, rrp)
        g.encode(encoder)
        gram = self._buffer("background_gram", 4 * self._gram_size)
        self._encode_cell_gram(encoder, "background", q0, y, rrp, rrp, gram, symmetric=False)

        # q0 q1 1: q1 1 in the first row of a [4, rrp] matrix, q0 q1 1 in the first column of [rank, 4]
        q1_sums = self._encode_q1_sums(encoder, signals)
        ring_v = self._buffer("ring_v", 16 * comp.rank)
        g = self._gemm("ring_v")
        g.set_arguments(q0, q1_sums, ring_v, comp.rank, 4, rrp)
        g.encode(encoder)
        background_sums = self._buffer("background_sums", 4 * comp.rank)
        shader = self._shader("gather_columns", "background_sums")
        set_constants_and_resources(
            shader,
            {"n_rows": comp.rank, "x_stride": 4, "n_columns": 1, "n_out_cols": 1},
            {0: ring_v, 1: create_buffer(device, np.zeros(1, dtype=np.uint32)), 2: background_sums},
        )
        shader.encode(encoder, 1, *dispatch_grid(comp.rank))

        self._encode_quadratic_form(
            encoder,
            "background",
            gram,
            background_sums,
            0,
            self.n_frames,
            self._bkgd_corr_img_normalizer,
            self._bkgd_corr_img_mean,
        )
        self._submit(encoder)

    def _encode_standardize(
        self, encoder: wgpu.GPUCommandEncoder, signals: SignalBuffers
    ) -> tuple[wgpu.GPUBuffer, wgpu.GPUBuffer, wgpu.GPUBuffer]:
        """c~ [round_up(n_signals, 4), n_frames_padded], its rows beyond the signals 0, and the stats and max |c| of
        standardize.wgsl"""
        comp = self._compression
        n = signals.n_signals
        c_tilde = self._buffer("c_tilde", 4 * round_up(n, 4) * comp.n_frames_padded)
        encoder.clear_buffer(c_tilde)
        stats = self._buffer("stats", 16 * n)
        max_abs = self._buffer("max_abs", 4 * n)
        shader = self._shader("standardize", reductions=True)
        set_constants_and_resources(
            shader,
            {"n_frames": comp.n_frames, "n4": comp.n_frames_padded // 4},
            {0: signals.buffers["temporal_demixed"], 1: c_tilde, 2: stats, 3: max_abs},
        )
        shader.encode(encoder, n)
        return c_tilde, stats, max_abs

    def _encode_w(
        self,
        encoder: wgpu.GPUCommandEncoder,
        key: str,
        c_tilde: wgpu.GPUBuffer,
        signals: np.ndarray,
        out: wgpu.GPUBuffer,
    ):
        """
        W = V c~ [rank, round_up(signals.size, 4)] of the signals ``signals``, all signals or the last ones, from their
        rows of the standardized traces c~ of _encode_standardize, into out
        """
        comp = self._compression
        n_frames_padded = comp.n_frames_padded
        n4 = round_up(signals.size, 4)
        if signals.size > 0 and signals[0] > 0:
            # the rows of c~ of the last signals, in a buffer of their own
            source = self._buffer(f"{key}_c_tilde", 4 * n4 * n_frames_padded)
            encoder.clear_buffer(source)
            encoder.copy_buffer_to_buffer(
                c_tilde, 4 * int(signals[0]) * n_frames_padded, source, 0, 4 * signals.size * n_frames_padded
            )
            c_tilde = source
        # 8 splits of the frames: the residual normalizer cancels much of each pixel's energy, with 1 split its error
        # was 5 times masknmf's (sanity_check_residual.py). The splits add into W, their partial products would be
        # 8 times its size
        g = self._gemm(key, n_splits=8, accumulate_splits=True)
        g.set_arguments(comp.temporal_compressed, c_tilde, out, comp.rank, n4, n_frames_padded)
        g.encode(encoder)

    def _encode_trace_products(
        self,
        encoder: wgpu.GPUCommandEncoder,
        key: str | None,
        signals: SignalBuffers,
        c_tilde: wgpu.GPUBuffer,
        graph: tuple[np.ndarray, np.ndarray],
        graph_buffers: tuple[wgpu.GPUBuffer, wgpu.GPUBuffer],
        products: wgpu.GPUBuffer,
        self_products: wgpu.GPUBuffer | None,
    ):
        """
        products[e] = c_s . c~_i for each edge e = (i, s) of the graph (neighbor_ptr, neighbors) of the signals, on the
        host and in graph_buffers, and self_products[i] = c_i . c~_i if self_products is given (trace_products.wgsl),
        from the standardized traces c~ of _encode_standardize
        """
        comp = self._compression
        constants = {"n4": comp.n_frames_padded // 4}
        if self_products is None:
            constants["compute_self_products"] = False
        shader = self._shader("trace_products", key, reductions=True)
        set_constants_and_resources(
            shader,
            constants,
            {
                0: signals.buffers["temporal_demixed"],
                1: c_tilde,
                2: graph_buffers[0],
                3: graph_buffers[1],
                4: products,
                5: self._unused if self_products is None else self_products,
            },
        )
        shader.set_uniform(6, np.array([signals.n_signals, 0, 0, 0], dtype=np.uint32))
        shader.encode(encoder, *dispatch_grid(signals.n_signals))

    def _next_w(self, nbytes: int) -> wgpu.GPUBuffer:
        """the other of the two buffers of W, so that the previous W can be read while the next one is written"""
        self._w_turn = 1 - self._w_turn
        return self._buffer(f"w_{self._w_turn}", nbytes)

    def get_merge_pairs(
        self, signals: SignalBuffers, merge_threshold: float = 0.8, overlap_threshold: float = 0.4
    ) -> np.ndarray:
        """
        masknmf's merge test (_compute_indices_to_merge): the pairs of signals whose supports dilated by an 11 x 11 box
        overlap and whose standard correlation images, thresholded at merge_threshold over the whole field of view,
        overlap by more than overlap_threshold of each thresholded area (an area of 0 counts as 1). Standardizes the
        traces and computes W = V c~ for all signals, which the residual correlation images reuse.

        Returns [n_pairs, 2] int64, pairs (i, j) with i < j, sorted.
        """
        device = pygfx.renderers.wgpu.get_shared().device
        comp = self._compression
        tiles = comp.spatial_compressed
        n = signals.n_signals
        n4 = round_up(n, 4)
        n_cells = comp.n_cells[0] * comp.n_cells[1]
        n_words = -(-comp.cell_size**2 // 32)
        row_words = round_up(n_cells * n_words, 4)

        encoder = self._new_encoder()
        c_tilde, stats, _ = self._encode_standardize(encoder, signals)
        # which overwrites those of the last update_residual
        self._residual_buffers = None
        w = self._next_w(4 * comp.rank * n4)
        self._encode_w(encoder, "w", c_tilde, np.arange(n), w)
        self._w = (w, n4)
        bits = self._buffer("bits", 4 * n * row_words)
        encoder.clear_buffer(bits)
        shader = self._shader("standard_image_bitmasks")
        set_constants_and_resources(
            shader,
            {
                "cell_size": comp.cell_size,
                "n_cells_x": comp.n_cells[1],
                "n_cells_y": comp.n_cells[0],
                "max_cell_cols": comp.max_cell_cols,
                "threshold": merge_threshold,
                "row_words": row_words,
            },
            {
                0: tiles.cell_col_ptr,
                1: tiles.cell_cols,
                2: tiles.tiles,
                3: w,
                4: self._std_corr_img_mean,
                5: self._std_corr_img_normalizer,
                6: stats,
                7: bits,
            },
        )
        shader.set_uniform(8, np.array([n, n4, 0, 0], dtype=np.uint32))
        shader.encode(encoder, -(-n // 64), n_cells)
        self._submit(encoder)

        # the candidate pairs on the host while the GPU computes, and each of their signals with itself for the areas
        s = signals.structures
        pairs = get_candidate_pairs(s["a_pixels"], np.repeat(np.arange(n), np.diff(s["a_ptr"])), n, comp.fov_shape)
        if pairs.shape[0] == 0:
            self._merge_candidates = (pairs, np.zeros(0, dtype=np.uint32), np.ones(n, dtype=np.float32))
            return pairs
        paired = np.unique(pairs)
        all_pairs = np.concatenate([pairs, np.stack([paired, paired], axis=1)]).astype(np.uint32)

        encoder = self._new_encoder()
        overlap_counts = self._buffer("overlap_counts", 4 * all_pairs.shape[0])
        shader = self._shader("bitmask_overlaps", reductions=True)
        set_constants_and_resources(
            shader, {"n_row_words": row_words}, {0: bits, 1: create_buffer(device, all_pairs), 2: overlap_counts}
        )
        shader.set_uniform(3, np.array([all_pairs.shape[0], 0, 0, 0], dtype=np.uint32))
        shader.encode(encoder, *dispatch_grid(all_pairs.shape[0]))
        self._submit(encoder)
        counts = read_buffer(overlap_counts, np.uint32, (all_pairs.shape[0],))

        # masknmf's fractions in float32, areas of 0 as 1
        areas = np.ones(n, dtype=np.float32)
        areas[paired] = np.maximum(counts[pairs.shape[0] :], 1)
        overlaps = counts[: pairs.shape[0]].astype(np.float32)
        threshold = np.float32(overlap_threshold)
        merge = (overlaps / areas[pairs[:, 0]] > threshold) & (overlaps / areas[pairs[:, 1]] > threshold)
        self._merge_candidates = (pairs, counts[: pairs.shape[0]], areas)
        return pairs[merge]

    def get_merge_candidates(self) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """
        Of the last ``get_merge_pairs``: the candidate pairs [n_pairs, 2], the number of pixels where both of their
        thresholded images are above the threshold, and the number of pixels above it for each signal as masknmf
        divides by it, 0 as 1 (1 for the signals in no pair).
        """
        return self._merge_candidates

    def update_residual(self, signals: SignalBuffers, preserved: np.ndarray | None = None):
        """
        masknmf's residual correlation images (_compute_residual_correlation_image) of signals, with their ring term,
        the robust noise term and the uv_norms of ``set_uv_norms``, which must have their ring term: masknmf's mean of
        U V' and the normalizer of the residual at each pixel and the values of each signal's image on its support, with
        their max per signal for the support update (``get_signals_to_keep``).

        W = V c~ of the signals of the previous ``get_merge_pairs`` or ``update_residual`` is reused: signal j <
        preserved.size is signal preserved[j] there, W is computed for the signals after them. preserved None: the same
        signals, an empty preserved: W is computed for all signals, also without a previous one.
        """
        device = pygfx.renderers.wgpu.get_shared().device
        comp = self._compression
        tiles = comp.spatial_compressed
        s = signals.structures
        b = signals.buffers
        n = signals.n_signals
        n4 = round_up(n, 4)
        rank = comp.rank
        preserved = np.arange(n) if preserved is None else np.asarray(preserved)
        n_added = n - preserved.size

        encoder = self._new_encoder()
        c_tilde, stats, max_abs = self._encode_standardize(encoder, signals)

        # W: the preserved signals' columns, a GEMM for the others
        source, source_n4 = (self._unused, 0) if preserved.size == 0 else self._w
        added_n4 = round_up(n_added, 4)
        w_added = self._unused
        if n_added > 0:
            w_added = self._buffer("w_added", 4 * rank * added_n4)
            # 8 splits as for W in get_merge_pairs, the default target gives 1 split for 257 or more signals
            self._encode_w(encoder, "w_added", c_tilde, np.arange(preserved.size, n), w_added)
        w = self._next_w(4 * rank * n4)
        shader = self._shader("assemble_columns")
        set_constants_and_resources(
            shader,
            {"n_rows": rank},
            {0: source, 1: create_buffer(device, preserved.astype(np.uint32)), 2: w_added, 3: w},
        )
        shader.set_uniform(4, np.array([source_n4, added_n4, n4, preserved.size, n_added, 0, 0, 0], dtype=np.uint32))
        shader.encode(encoder, -(-n4 // 256), *dispatch_grid(rank))
        self._w = (w, n4)

        # W' = V' c~ and v' = V' 1 with V' = V - q0 q1
        rrp = signals.ring_rank_padded
        w_prime = w
        v_prime = self._v_sums
        if rrp > 0:
            q0 = b["ring_left"]
            c_q1 = self._encode_c_q1(encoder, c_tilde, signals)
            ring_w = self._buffer("ring_w", 4 * rank * n4)
            g = self._gemm("ring_w")
            g.set_arguments(q0, c_q1, ring_w, rank, n4, rrp)
            g.encode(encoder)
            w_prime = self._buffer("w_prime", 4 * rank * n4)
            self._encode_x_sub_y(encoder, "w_prime", w, ring_w, w_prime, rank * n4, 1)

            # q1 1 in the first row of a [4, rrp] matrix, q0 q1 1 in the first column of [rank, 4]
            q1_sums = self._encode_q1_sums(encoder, signals)
            ring_v = self._buffer("ring_v", 16 * rank)
            g = self._gemm("ring_v")
            g.set_arguments(q0, q1_sums, ring_v, rank, 4, rrp)
            g.encode(encoder)
            v_prime = self._buffer("v_prime", 4 * rank)
            self._encode_x_sub_y(encoder, "v_prime", self._v_sums, ring_v, v_prime, rank, 4)

        # c_s . c~_i for the signals that overlap
        products = self._buffer("products", 4 * s["neighbors"].size)
        self_products = self._buffer("self_products", 4 * n)
        self._encode_trace_products(
            encoder,
            None,
            signals,
            c_tilde,
            (s["neighbor_ptr"], s["neighbors"]),
            (b["neighbor_ptr"], b["neighbors"]),
            products,
            self_products,
        )

        noise_term = np.float32(self.n_frames) * np.float32(self._robust_noise) ** 2
        sizes = np.array([n4, 0], dtype=np.uint32)
        sizes[1:] = np.array([noise_term], dtype=np.float32).view(np.uint32)
        n_pixels = self._n_pixels
        norm2 = self._buffer("norm2", 4 * n_pixels)
        x_entries = self._buffer("x_entries", 4 * s["a_pixels"].size)
        uv_sums = self._buffer("uv_sums", 4 * n_pixels)
        constants = {"cell_size": comp.cell_size, "n_cells_x": comp.n_cells[1], "n_frames": float(self.n_frames)}
        shader = self._shader("residual_pixels", entry_point="residual_pixels_x")
        set_constants_and_resources(
            shader,
            constants,
            {
                0: tiles.cell_col_ptr,
                1: tiles.cell_cols,
                2: tiles.tiles,
                3: w_prime,
                4: v_prime,
                5: b["pixel_ptr"],
                6: b["pixel_entries"],
                7: b["pixel_signals"],
                18: x_entries,
                20: uv_sums,
            },
        )
        shader.set_uniform(19, sizes)
        shader.encode(encoder, comp.n_cells[0] * comp.n_cells[1])
        shader = self._shader("residual_pixels")
        set_constants_and_resources(
            shader,
            constants,
            {
                5: b["pixel_ptr"],
                6: b["pixel_entries"],
                7: b["pixel_signals"],
                8: b["a_values"],
                9: stats,
                10: b["neighbor_ptr"],
                11: b["neighbors"],
                12: products,
                13: self_products,
                14: self._uv_norms,
                15: self._resid_corr_img_mean,
                16: self._resid_corr_img_normalizer,
                17: norm2,
                18: x_entries,
                20: uv_sums,
            },
        )
        shader.set_uniform(19, sizes)
        shader.encode(encoder, comp.n_cells[0] * comp.n_cells[1])

        self._resid_corr_img_support_values = self._buffer("support_values", 4 * s["a_pixels"].size)
        self._signal_maxima = self._buffer("signal_maxima", 8 * n)
        shader = self._shader("residual_support_values", reductions=True)
        set_constants_and_resources(
            shader,
            {},
            {
                0: b["a_ptr"],
                1: b["a_pixels"],
                2: b["a_values"],
                3: b["pixel_ptr"],
                4: b["pixel_entries"],
                5: b["pixel_signals"],
                6: stats,
                7: max_abs,
                8: b["neighbor_ptr"],
                9: b["neighbors"],
                10: products,
                11: self_products,
                12: norm2,
                13: x_entries,
                14: self._resid_corr_img_support_values,
                15: self._signal_maxima,
            },
        )
        shader.set_uniform(16, np.array([n, sizes[1]], dtype=np.uint32))
        shader.encode(encoder, *dispatch_grid(n))
        self._submit(encoder)
        self._residual_signals = signals
        self._residual_buffers = {"c_tilde": c_tilde, "w_prime": w_prime}

    def get_resid_corr_img_mean(self) -> np.ndarray:
        return read_buffer(self._resid_corr_img_mean, np.float32, (self._n_pixels,)).copy()

    def get_resid_corr_img_normalizer(self) -> np.ndarray:
        return read_buffer(self._resid_corr_img_normalizer, np.float32, (self._n_pixels,)).copy()

    def get_resid_corr_img_support_values(self) -> np.ndarray:
        """the values on the support of a of the signals of the last update_residual, in the order of their entries
        (signal-major, see SignalBuffers.structures)"""
        n_entries = self._residual_signals.structures["a_pixels"].size
        return read_buffer(self._resid_corr_img_support_values, np.float32, (n_entries,)).copy()

    def get_signals_to_keep(self, deletion_threshold: float = 0.2, min_brightness: float | None = None) -> np.ndarray:
        """
        masknmf's deletion test (_flag_components_for_deletion) on the signals of the last ``update_residual``: the
        signals with a value of their residual correlation image above deletion_threshold on their support and, if
        min_brightness is not None, a brightness max |a| max |c| of at least min_brightness. Compared in float32 with
        the thresholds rounded to float32, as torch compares them.

        Returns the indices of the signals to keep, sorted.
        """
        n = self._residual_signals.n_signals
        maxima = read_buffer(self._signal_maxima, np.float32, (n, 2))
        # a value above the threshold, as masknmf counts them: the max of the values is above it
        has_entries = np.diff(self._residual_signals.structures["a_ptr"]) > 0
        keep = has_entries & (maxima[:, 0] > np.float32(deletion_threshold))
        n_correlated = int(np.count_nonzero(keep))
        if min_brightness is not None:
            keep &= maxima[:, 1] >= np.float32(min_brightness)
        if not keep.any():
            if n_correlated == 0:
                raise ValueError(
                    f"all {n} remaining signal(s) were deleted: none had a residual correlation above "
                    f"deletion_threshold={deletion_threshold}"
                )
            raise ValueError(f"all {n} remaining signal(s) were deleted: none met min_brightness={min_brightness}")
        return np.flatnonzero(keep)

    def expand_masks(self, support_threshold: float = 0.9, frame_batch_size: int | None = None) -> SignalBuffers:
        """
        masknmf's mask expansion (_mask_expansion_routine) of the signals of the last ``update_residual``, with the
        threshold support_threshold times the max of each signal's support values, compared in float32 as torch does:
        a keeps the entries of the support at or above the threshold and those at the max, with their values, and has
        zeros at the new pixels, the pixels of the support dilated by an 11 x 11 box where the signal's residual
        correlation image is at or above the threshold. The new signals share c, b and the ring term buffers with the
        old ones, their groups are computed from the new a with frame_batch_size, see ``SignalBuffers``.
        """
        if self._residual_buffers is None:
            raise RuntimeError("expand_masks needs an update_residual after get_merge_pairs")
        device = pygfx.renderers.wgpu.get_shared().device
        comp = self._compression
        tiles = comp.spatial_compressed
        signals = self._residual_signals
        s = signals.structures
        b = signals.buffers
        n = signals.n_signals
        a_ptr = s["a_ptr"].astype(np.int64)
        support_maxima = read_buffer(self._signal_maxima, np.float32, (n, 2))[:, 0]

        # the dilated supports, the entry of a at each of their pixels, and the signals with entries in them
        pixels, dilated_signals, on_support = dilate_supports(
            s["a_pixels"], np.repeat(np.arange(n), np.diff(a_ptr)), n, comp.fov_shape
        )
        dilated_ptr = np.concatenate([[0], np.cumsum(np.bincount(dilated_signals, minlength=n))])
        a_entries = np.full(pixels.size, 0xFFFFFFFF, dtype=np.uint32)
        a_entries[on_support] = np.arange(a_ptr[-1], dtype=np.uint32)
        neighbor_ptr, neighbors = compute_dilated_overlap_graph(pixels, dilated_signals, s, n)

        # their products with the standardized traces, then the residual correlation images at the dilated pixels
        encoder = self._new_encoder()
        neighbor_ptr_buffer = create_buffer(device, neighbor_ptr.astype(np.uint32))
        neighbors_buffer = create_buffer(device, neighbors.astype(np.uint32))
        products = self._buffer("dilated_products", 4 * neighbors.size)
        self._encode_trace_products(
            encoder,
            "dilated",
            signals,
            self._residual_buffers["c_tilde"],
            (neighbor_ptr, neighbors),
            (neighbor_ptr_buffer, neighbors_buffer),
            products,
            None,
        )
        values = self._buffer("dilated_values", 4 * pixels.size)
        dilated_x = self._buffer("dilated_x", 4 * pixels.size)
        dilated_ptr_buffer = create_buffer(device, dilated_ptr.astype(np.uint32))
        pixels_buffer = create_buffer(device, pixels.astype(np.uint32))
        a_entries_buffer = create_buffer(device, a_entries)
        constants = {"cell_size": comp.cell_size, "n_cells_x": comp.n_cells[1]}
        sizes = np.array([n, round_up(n, 4), 0, 0], dtype=np.uint32)
        shader = self._shader("residual_image_values", entry_point="residual_image_values_x")
        set_constants_and_resources(
            shader,
            constants,
            {
                0: dilated_ptr_buffer,
                1: pixels_buffer,
                2: a_entries_buffer,
                3: tiles.cell_col_ptr,
                4: tiles.cell_cols,
                5: tiles.tiles,
                6: self._residual_buffers["w_prime"],
                18: dilated_x,
            },
        )
        shader.set_uniform(17, sizes)
        shader.encode(encoder, *dispatch_grid(n))
        shader = self._shader("residual_image_values")
        set_constants_and_resources(
            shader,
            constants,
            {
                0: dilated_ptr_buffer,
                1: pixels_buffer,
                2: a_entries_buffer,
                7: self._resid_corr_img_normalizer,
                8: b["pixel_ptr"],
                9: b["pixel_entries"],
                10: b["pixel_signals"],
                11: b["a_values"],
                12: neighbor_ptr_buffer,
                13: neighbors_buffer,
                14: products,
                15: self._resid_corr_img_support_values,
                16: values,
                18: dilated_x,
            },
        )
        shader.set_uniform(17, sizes)
        shader.encode(encoder, *dispatch_grid(n))
        self._submit(encoder)

        # the new supports among the dilated entries, and the place of each old entry among the new ones, no_index
        # (see scatter.wgsl) for the old entries that are dropped
        dilated_values = read_buffer(values, np.float32, (pixels.size,))
        thresholds = support_maxima * np.float32(support_threshold)
        in_support = (dilated_values >= thresholds[dilated_signals]) | (
            on_support & (dilated_values == support_maxima[dilated_signals])
        )
        places = np.where(in_support[on_support], np.cumsum(in_support)[on_support] - 1, 0xFFFFFFFF)

        # the values of the kept old entries at their places, zeros at the new entries
        a_values = create_empty_buffer(device, 4 * int(np.count_nonzero(in_support)))
        encoder = self._new_encoder()
        shader = self._shader("scatter")
        set_constants_and_resources(
            shader, {}, {0: b["a_values"], 1: create_buffer(device, places.astype(np.uint32)), 2: a_values}
        )
        shader.set_uniform(3, np.array([places.size, 0, 0, 0], dtype=np.uint32))
        shader.encode(encoder, *dispatch_grid(-(-places.size // 256)))
        self._submit(encoder)

        expanded = SignalBuffers.from_buffers(
            comp,
            pixels[in_support],
            dilated_signals[in_support],
            n,
            a_values,
            b["temporal_demixed"],
            b["b"],
            frame_batch_size,
        )
        expanded.set_ring_term_buffers(b["ring_left"], b["ring_right"], b["ring_right_t"], signals.ring_rank)
        return expanded

    @property
    def robust_noise(self) -> float:
        """masknmf's robust noise term: the 0.1 quantile over the pixels of the std of U V"""
        return self._robust_noise

    @property
    def std_corr_img_mean(self) -> wgpu.GPUBuffer:
        """[n_pixels] mean of U V over the frames"""
        return self._std_corr_img_mean

    @property
    def std_corr_img_normalizer(self) -> wgpu.GPUBuffer:
        """[n_pixels] norm of U V - mean over the frames, with the robust noise term"""
        return self._std_corr_img_normalizer

    @property
    def uv_norms(self) -> wgpu.GPUBuffer:
        """[n_pixels] norms of the rows of U (V - q0 q1), see ``set_uv_norms``"""
        return self._uv_norms

    def get_std_corr_img_mean(self) -> np.ndarray:
        return read_buffer(self._std_corr_img_mean, np.float32, (self._n_pixels,)).copy()

    def get_std_corr_img_normalizer(self) -> np.ndarray:
        return read_buffer(self._std_corr_img_normalizer, np.float32, (self._n_pixels,)).copy()

    def get_uv_norms(self) -> np.ndarray:
        return read_buffer(self._uv_norms, np.float32, (self._n_pixels,)).copy()

    def get_bkgd_corr_img_mean(self) -> np.ndarray:
        return read_buffer(self._bkgd_corr_img_mean, np.float32, (self._n_pixels,)).copy()

    def get_bkgd_corr_img_normalizer(self) -> np.ndarray:
        return read_buffer(self._bkgd_corr_img_normalizer, np.float32, (self._n_pixels,)).copy()
