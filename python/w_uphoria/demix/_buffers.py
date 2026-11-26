"""The signals on the GPU (SignalBuffers), and the index structures of their footprints"""

import numpy as np
import torch
import wgpu
import pygfx

from ..core._gpu import create_buffer, create_empty_buffer, read_buffer, round_up
from ..compress._buffers import CompressionBuffers


def compute_hals_schedule(
    has_support: np.ndarray,
    neighbor_ptr: np.ndarray,
    neighbors: np.ndarray,
    frame_batch_size: int | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Groups of signals that are updated together, the ``blocks`` of masknmf's HALS updates.

    Same as masknmf's ``_compute_hals_schedule`` on ``a``: ``networkx.coloring.greedy_color(graph,
    strategy="largest_first")`` on the overlap graph of the entries of a, explicit zeros included, nodes are
    sorted by degree, ties in node order, where a self loop adds 2 to the degree of every signal with entries.
    Each node gets the smallest color not used by its neighbors. The signals of each color, sorted, are split
    into groups of at most ``frame_batch_size`` signals. Groups are in color order. No two signals of a group
    overlap in a.

    Parameters
    ----------
    has_support: np.ndarray
        [n_signals] bool, whether each signal has any entries in a

    neighbor_ptr, neighbors: np.ndarray
        overlap graph of a, see ``compute_overlap_graph``

    frame_batch_size: int, optional
        max number of signals of a group, ``None`` does not split the colors

    Returns
    -------
    group_ptr: np.ndarray
        [n_groups + 1] uint32, the signals of group g are ``group_signals[group_ptr[g]:group_ptr[g + 1]]``

    group_signals: np.ndarray
        [n_signals] uint32
    """
    n_signals = has_support.size
    if n_signals == 0:
        return np.zeros(1, dtype=np.uint32), np.zeros(0, dtype=np.uint32)

    degree = np.diff(neighbor_ptr).astype(np.int64) + 2 * has_support

    # stable sort, descending degree
    order = np.argsort(-degree, kind="stable")

    colors = np.full(n_signals, -1, dtype=np.int64)
    for u in order:
        used = set(colors[neighbors[neighbor_ptr[u] : neighbor_ptr[u + 1]]].tolist())
        color = 0
        while color in used:
            color += 1
        colors[u] = color

    # signals of each color in index order
    group_signals = np.argsort(colors, kind="stable").astype(np.uint32)
    color_ptr = np.searchsorted(colors[group_signals], np.arange(colors.max() + 2))

    # split each color into groups of at most frame_batch_size signals
    group_ptr = []
    for start, end in zip(color_ptr[:-1], color_ptr[1:]):
        group_ptr.extend(range(start, end, frame_batch_size or end - start))
    group_ptr.append(n_signals)

    return np.asarray(group_ptr, dtype=np.uint32), group_signals


def concatenated_ranges(starts: np.ndarray, lengths: np.ndarray) -> np.ndarray:
    """concatenation of arange(start, start + length) for each (start, length)"""
    starts = np.asarray(starts, dtype=np.int64)
    lengths = np.asarray(lengths, dtype=np.int64)
    offsets = np.arange(lengths.sum()) - np.repeat(np.cumsum(lengths) - lengths, lengths)
    return np.repeat(starts, lengths) + offsets


def compute_overlap_graph(
    pixels: np.ndarray, signals: np.ndarray, n_signals: int, n_pixels: int
) -> tuple[np.ndarray, np.ndarray]:
    """
    Signals whose supports share a pixel, from the (pixel, signal) coordinates of the entries.

    Returns
    -------
    neighbor_ptr: np.ndarray
        [n_signals + 1] int64, the neighbors of signal i are ``neighbors[neighbor_ptr[i]:neighbor_ptr[i + 1]]``

    neighbors: np.ndarray
        int64, every edge in both directions, sorted by (i, j), without self edges
    """
    order = np.lexsort((signals, pixels))
    pixels_sorted = pixels[order]
    signals_sorted = signals[order]
    pixel_counts = np.bincount(pixels, minlength=n_pixels)
    pixel_ptr = np.concatenate([[0], np.cumsum(pixel_counts)])

    # pair every entry of a pixel shared by several signals with every entry of the same pixel
    entry_counts = pixel_counts[pixels_sorted]
    shared = entry_counts > 1
    i = np.repeat(signals_sorted[shared], entry_counts[shared])
    j = signals_sorted[
        concatenated_ranges(pixel_ptr[pixels_sorted[shared]], entry_counts[shared])
    ]
    keep = i != j
    edge_keys = np.unique(i[keep] * n_signals + j[keep])

    neighbor_ptr = np.searchsorted(edge_keys // n_signals, np.arange(n_signals + 1))
    return neighbor_ptr, edge_keys % n_signals


def compute_signal_structures(
    pixels: np.ndarray,
    signals: np.ndarray,
    n_signals: int,
    compression: CompressionBuffers,
    frame_batch_size: int | None = None,
) -> dict[str, np.ndarray | int]:
    """
    Index structures of the spatial footprints ``a``, from the (pixel, signal) coordinates of its entries.
    Recomputed whenever the support of ``a`` changes.

    Returns a dict with:

    - "order": permutation of the given entries into signal-major order
    - "a_ptr", "a_pixels": signal-major entries, sorted by (signal, pixel)
    - "pixel_ptr", "pixel_entries", "pixel_signals": pixel-major view, ``pixel_entries`` indexes the
      signal-major entries
    - "neighbor_ptr", "neighbors", "neighbor_reverse": overlap graph, signals whose supports share a pixel,
      sorted by (i, j), without self edges. ``neighbor_reverse[e]`` is the index of edge (j, i)
    - "upper_ptr", "upper_edges": edges (i, j) with j > i grouped by i
    - "pair_ptr", "pair_blocks", "pair_signals", "pair_value_offsets": (signal, block) pairs where the
      block overlaps the support of the signal, sorted by (signal, block), with the start of each pair's
      values in the per-pair buffers (one value per column of U in the block)
    - "n_pair_values"
    - "group_ptr", "group_signals": see ``compute_hals_schedule``
    - "max_signal_pairs", "max_neighbors"

    """
    height, width = compression.fov_shape
    cell_size = compression.cell_size
    n_cells_x = width // cell_size
    cell_col_ptr, cell_cols = compression.get_cell_structure()
    block_col_ptr, col_block, _ = compression.get_block_structure()
    n_blocks = block_col_ptr.size - 1

    pixels = np.asarray(pixels, dtype=np.int64)
    signals = np.asarray(signals, dtype=np.int64)
    n_pixels = height * width

    order = np.lexsort((pixels, signals))
    a_pixels = pixels[order]
    a_signals = signals[order]
    a_ptr = np.searchsorted(a_signals, np.arange(n_signals + 1))

    # pixel-major view of the signal-major entries
    pixel_order = np.lexsort((a_signals, a_pixels))
    pixel_entries = pixel_order
    pixel_signals = a_signals[pixel_order]
    pixel_ptr = np.concatenate([[0], np.cumsum(np.bincount(a_pixels, minlength=n_pixels))])

    # overlap graph of a
    neighbor_ptr, edge_j = compute_overlap_graph(a_pixels, a_signals, n_signals, n_pixels)
    edge_i = np.repeat(np.arange(n_signals), np.diff(neighbor_ptr))
    neighbor_reverse = np.searchsorted(edge_i * n_signals + edge_j, edge_j * n_signals + edge_i)

    upper = np.flatnonzero(edge_j > edge_i)
    upper_ptr = np.searchsorted(edge_i[upper], np.arange(n_signals + 1))

    # (signal, block) pairs: blocks of the columns of the cells that the signal's pixels lie in
    rows, cols = a_pixels // width, a_pixels % width
    entry_cells = (rows // cell_size) * n_cells_x + cols // cell_size
    signal_cells = np.unique(a_signals * (n_cells_x * (height // cell_size)) + entry_cells)
    sc_signals = signal_cells // (n_cells_x * (height // cell_size))
    sc_cells = signal_cells % (n_cells_x * (height // cell_size))

    cell_n_cols = np.diff(cell_col_ptr).astype(np.int64)[sc_cells]
    tile_cols = concatenated_ranges(cell_col_ptr[sc_cells], cell_n_cols)
    pair_keys = np.unique(
        np.repeat(sc_signals, cell_n_cols) * n_blocks + col_block[cell_cols[tile_cols]]
    )
    pair_signals = pair_keys // n_blocks
    pair_blocks = pair_keys % n_blocks
    pair_ptr = np.searchsorted(pair_signals, np.arange(n_signals + 1))
    pair_n_values = np.diff(block_col_ptr).astype(np.int64)[pair_blocks]
    pair_value_offsets = np.concatenate([[0], np.cumsum(pair_n_values)])

    # groups of signals that are updated together
    group_ptr, group_signals = compute_hals_schedule(np.diff(a_ptr) > 0, neighbor_ptr, edge_j, frame_batch_size)

    u32 = lambda x: np.asarray(x, dtype=np.uint32)

    return {
        "order": order,
        "a_ptr": u32(a_ptr),
        "a_pixels": u32(a_pixels),
        "pixel_ptr": u32(pixel_ptr),
        "pixel_entries": u32(pixel_entries),
        "pixel_signals": u32(pixel_signals),
        "neighbor_ptr": u32(neighbor_ptr),
        "neighbors": u32(edge_j),
        "neighbor_reverse": u32(neighbor_reverse),
        "upper_ptr": u32(upper_ptr),
        "upper_edges": u32(upper),
        "pair_ptr": u32(pair_ptr),
        "pair_blocks": u32(pair_blocks),
        "pair_signals": u32(pair_signals),
        "pair_value_offsets": u32(pair_value_offsets[:-1]),
        "n_pair_values": int(pair_value_offsets[-1]),
        "group_ptr": group_ptr,
        "group_signals": group_signals,
        "max_signal_pairs": int(max(np.diff(pair_ptr).max(initial=0), 1)),
        "max_neighbors": int(max(np.diff(neighbor_ptr).max(initial=0), 1)),
    }


class SignalBuffers:
    """
    Spatial footprints ``a``, temporal traces ``c``, static baseline ``b`` and the factorized ring term on
    the GPU, with the index structures of ``a``.

    Parameters
    ----------
    compression: CompressionBuffers

    a: torch.Tensor
        sparse COO tensor [n_pixels, n_signals], entries (including explicit zeros) define the support

    c: np.ndarray | torch.Tensor
        [n_frames, n_signals]

    b: np.ndarray | torch.Tensor
        [n_pixels] or [n_pixels, 1]

    factorized_ring_term: tuple[np.ndarray | torch.Tensor, np.ndarray | torch.Tensor] | None
        (q0 [rank, ring_rank], q1 [ring_rank, n_frames]), the fluctuating background is U q0 q1

    frame_batch_size: int, optional
        masknmf's ``frame_batch_size``, the max number of signals of a group. ``None`` does not split
        the groups

    """

    def __init__(
        self,
        compression: CompressionBuffers,
        a: torch.Tensor,
        c: np.ndarray | torch.Tensor,
        b: np.ndarray | torch.Tensor,
        factorized_ring_term: tuple | None = None,
        frame_batch_size: int | None = None,
    ):
        device = pygfx.renderers.wgpu.get_shared().device

        a = a.coalesce()
        pixels, signals = a.indices().cpu().numpy()
        values = a.values().cpu().numpy().astype(np.float32)
        self._set_structures(compression, pixels, signals, a.shape[1], frame_batch_size)
        self._buffers["a_values"] = create_buffer(device, values[self._structures["order"]])

        n_frames, n_frames_padded = compression.n_frames, compression.n_frames_padded
        c = np.asarray(c, dtype=np.float32)
        c_padded = np.zeros((self.n_signals, n_frames_padded), dtype=np.float32)
        c_padded[:, :n_frames] = c.T
        self._buffers["temporal_demixed"] = create_buffer(device, c_padded)
        self._buffers["b"] = create_buffer(
            device, np.asarray(b, dtype=np.float32).reshape(-1)
        )

        self.set_factorized_ring_term(factorized_ring_term)

    @classmethod
    def from_buffers(
        cls,
        compression: CompressionBuffers,
        pixels: np.ndarray,
        signals: np.ndarray,
        n_signals: int,
        a_values: wgpu.GPUBuffer,
        temporal_demixed: wgpu.GPUBuffer,
        b: wgpu.GPUBuffer,
        frame_batch_size: int | None = None,
    ) -> "SignalBuffers":
        """
        Signals from the (pixel, signal) coordinates of the entries of ``a``, sorted by (signal, pixel), and its
        values, ``c`` and ``b`` on the GPU as ``buffers`` holds them: a_values in the order of the entries,
        temporal_demixed [n_signals, n_frames_padded] and b [n_pixels]. Without a ring term, see
        ``set_ring_term_buffers``.
        """
        signal_buffers = cls.__new__(cls)
        signal_buffers._set_structures(compression, pixels, signals, n_signals, frame_batch_size)
        if not np.array_equal(signal_buffers._structures["order"], np.arange(len(pixels))):
            raise ValueError("the entries must be sorted by (signal, pixel), the order of a_values")
        signal_buffers._buffers["a_values"] = a_values
        signal_buffers._buffers["temporal_demixed"] = temporal_demixed
        signal_buffers._buffers["b"] = b
        signal_buffers.set_factorized_ring_term(None)
        return signal_buffers

    def _set_structures(
        self,
        compression: CompressionBuffers,
        pixels: np.ndarray,
        signals: np.ndarray,
        n_signals: int,
        frame_batch_size: int | None,
    ):
        """the index structures of a (see compute_signal_structures) on the host and in buffers"""
        device = pygfx.renderers.wgpu.get_shared().device
        self._compression = compression
        self._n_signals = n_signals
        self._structures = compute_signal_structures(
            pixels, signals, n_signals, compression, frame_batch_size=frame_batch_size
        )
        self._buffers = {
            name: create_buffer(device, self._structures[name])
            for name in (
                "a_ptr",
                "a_pixels",
                "pixel_ptr",
                "pixel_entries",
                "pixel_signals",
                "neighbor_ptr",
                "neighbors",
                "neighbor_reverse",
                "upper_ptr",
                "upper_edges",
                "pair_ptr",
                "pair_blocks",
                "pair_signals",
                "pair_value_offsets",
                "group_signals",
            )
        }

    def set_factorized_ring_term(self, factorized_ring_term: tuple | None):
        """
        (q0 [rank, ring_rank], q1 [ring_rank, n_frames]) or None. Stored with the ring rank padded to a
        multiple of 4, as q0, q1 and q1^T, in new buffers: a HALS that uses these signals needs
        ``HALS.set_signals`` afterwards.
        """
        device = pygfx.renderers.wgpu.get_shared().device
        compression = self._compression

        if factorized_ring_term is None:
            self._ring_rank = 0
            for name in ("ring_left", "ring_right", "ring_right_t"):
                self._buffers[name] = create_empty_buffer(device, 0)
            return

        q0, q1 = (np.asarray(q, dtype=np.float32) for q in factorized_ring_term)
        ring_rank = q0.shape[1]
        self._ring_rank = ring_rank
        rrp = self.ring_rank_padded

        q0_padded = np.zeros((compression.rank, rrp), dtype=np.float32)
        q0_padded[:, :ring_rank] = q0
        q1_padded = np.zeros((rrp, compression.n_frames_padded), dtype=np.float32)
        q1_padded[:ring_rank, : compression.n_frames] = q1

        self._buffers["ring_left"] = create_buffer(device, q0_padded)
        self._buffers["ring_right"] = create_buffer(device, q1_padded)
        self._buffers["ring_right_t"] = create_buffer(
            device, np.ascontiguousarray(q1_padded.T)
        )

    def set_ring_term_buffers(
        self,
        ring_left: wgpu.GPUBuffer,
        ring_right: wgpu.GPUBuffer,
        ring_right_t: wgpu.GPUBuffer,
        ring_rank: int,
    ):
        """
        The factorized ring term of rank ring_rank in GPU buffers: q0 [rank, ring_rank_padded], q1
        [ring_rank_padded, n_frames_padded] and q1^T, as ``set_factorized_ring_term`` stores them. A HALS that
        uses these signals needs ``HALS.set_signals`` afterwards if the buffers or ``ring_rank_padded`` changed.
        """
        self._buffers["ring_left"] = ring_left
        self._buffers["ring_right"] = ring_right
        self._buffers["ring_right_t"] = ring_right_t
        self._ring_rank = ring_rank

    def index_select(self, indices: np.ndarray, frame_batch_size: int | None = None) -> "SignalBuffers":
        """
        The signals ``indices`` (sorted), as masknmf's index_select of a and c: their entries of a and their traces
        in new buffers, with the same b and ring term buffers.
        """
        device = pygfx.renderers.wgpu.get_shared().device
        indices = np.asarray(indices, dtype=np.int64)
        a_ptr = self._structures["a_ptr"].astype(np.int64)
        counts = np.diff(a_ptr)[indices]
        pixels = self._structures["a_pixels"][concatenated_ranges(a_ptr[indices], counts)].astype(np.int64)
        entry_signals = np.repeat(np.arange(indices.size), counts)

        a_values = create_empty_buffer(device, 4 * pixels.size)
        temporal_demixed = create_empty_buffer(device, 4 * indices.size * self._compression.n_frames_padded)
        encoder = device.create_command_encoder()
        self.encode_copy(encoder, indices, a_values, temporal_demixed)
        device.queue.submit([encoder.finish()])

        signal_buffers = SignalBuffers.from_buffers(
            self._compression,
            pixels,
            entry_signals,
            indices.size,
            a_values,
            temporal_demixed,
            self._buffers["b"],
            frame_batch_size,
        )
        signal_buffers.set_ring_term_buffers(
            self._buffers["ring_left"],
            self._buffers["ring_right"],
            self._buffers["ring_right_t"],
            self._ring_rank,
        )
        return signal_buffers

    def encode_copy(
        self,
        encoder: wgpu.GPUCommandEncoder,
        indices: np.ndarray,
        a_values: wgpu.GPUBuffer,
        temporal_demixed: wgpu.GPUBuffer,
        first_entry: int = 0,
        first_row: int = 0,
    ):
        """copy the entries of a and the traces of the signals ``indices`` (sorted) to a_values from first_entry and
        temporal_demixed from first_row, in runs of consecutive signals"""
        a_ptr = self._structures["a_ptr"].astype(np.int64)
        row_size = 4 * self._compression.n_frames_padded
        runs = np.split(indices, np.flatnonzero(np.diff(indices) != 1) + 1) if indices.size else []
        entry = first_entry
        row = first_row
        for run in runs:
            first, last = run[0], run[-1] + 1
            n_entries = a_ptr[last] - a_ptr[first]
            if n_entries > 0:
                encoder.copy_buffer_to_buffer(
                    self._buffers["a_values"], 4 * a_ptr[first], a_values, 4 * entry, 4 * n_entries
                )
            encoder.copy_buffer_to_buffer(
                self._buffers["temporal_demixed"],
                row_size * first,
                temporal_demixed,
                row_size * row,
                row_size * run.size,
            )
            entry += n_entries
            row += run.size

    @property
    def n_signals(self) -> int:
        return self._n_signals

    @property
    def ring_rank(self) -> int:
        """rank of the factorized ring term, 0 if there is no ring term"""
        return self._ring_rank

    @property
    def ring_rank_padded(self) -> int:
        """rank of the factorized ring term padded to a multiple of 4, 0 if there is no ring term"""
        return round_up(self._ring_rank, 4)

    @property
    def structures(self) -> dict:
        """host index structures, see ``compute_signal_structures``"""
        return self._structures

    @property
    def buffers(self) -> dict[str, wgpu.GPUBuffer]:
        return self._buffers

    def get_a(self) -> torch.Tensor:
        """spatial footprints as a sparse COO tensor [n_pixels, n_signals]"""
        s = self._structures
        height, width = self._compression.fov_shape
        values = read_buffer(self._buffers["a_values"], np.float32, (s["a_pixels"].size,))
        signals = np.repeat(np.arange(self.n_signals), np.diff(s["a_ptr"]))
        return torch.sparse_coo_tensor(
            np.stack([s["a_pixels"].astype(np.int64), signals]),
            values.copy(),
            (height * width, self.n_signals),
        ).coalesce()

    def get_c(self) -> np.ndarray:
        """temporal traces [n_frames, n_signals]"""
        c = read_buffer(
            self._buffers["temporal_demixed"],
            np.float32,
            (self.n_signals, self._compression.n_frames_padded),
        )
        return np.ascontiguousarray(c[:, : self._compression.n_frames].T)

    def get_trace(self, signal: int) -> np.ndarray:
        """temporal trace of one signal [n_frames]"""
        device = pygfx.renderers.wgpu.get_shared().device
        row_size = 4 * self._compression.n_frames_padded
        data = device.queue.read_buffer(self._buffers["temporal_demixed"], signal * row_size, row_size)
        return np.frombuffer(data, dtype=np.float32)[: self._compression.n_frames].copy()

    def get_b(self) -> np.ndarray:
        """static baseline [n_pixels]"""
        height, width = self._compression.fov_shape
        return read_buffer(self._buffers["b"], np.float32, (height * width,)).copy()

    def get_factorized_ring_term(self) -> tuple[np.ndarray, np.ndarray] | None:
        """(q0 [rank, ring_rank], q1 [ring_rank, n_frames]), None if there is no ring term"""
        if self._ring_rank == 0:
            return None
        compression = self._compression
        rrp = self.ring_rank_padded
        q0 = read_buffer(self._buffers["ring_left"], np.float32, (compression.rank, rrp))
        q1 = read_buffer(self._buffers["ring_right"], np.float32, (rrp, compression.n_frames_padded))
        return q0[:, : self._ring_rank].copy(), q1[: self._ring_rank, : compression.n_frames].copy()
