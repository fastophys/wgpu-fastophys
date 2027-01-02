"""masknmf's HALS updates of the signals on the GPU (HALS), and the index structures of their work items"""

import numpy as np
import wgpu
import pygfx

from ..core._gpu import (
    check_buffer_size,
    create_buffer,
    create_empty_buffer,
    dispatch_grid,
    get_subgroup_size,
    load_shader,
    next_power_of_two,
    set_constants_and_resources,
)
from ..core._gemm import GEMM, GEMMNN
from ..core._kernel_config import get_kernel_config
from ..compress._buffers import CompressionBuffers
from ._buffers import SignalBuffers, concatenated_ranges


def compute_block_superblocks(
    compression: CompressionBuffers, superblock_size: int
) -> tuple[np.ndarray, int]:
    """
    Superblock of each block of U and the number of superblocks, see ``compute_superblock_structures``. From the
    position of the block in the grid of blocks at a stride of one cell.
    """
    _, _, block_rects = compression.get_block_structure()
    superblock_rows = block_rects[:, 0].astype(np.int64) // compression.cell_size // superblock_size
    superblock_cols = block_rects[:, 1].astype(np.int64) // compression.cell_size // superblock_size
    block_superblock = superblock_rows * (superblock_cols.max() + 1) + superblock_cols
    return block_superblock, int(block_superblock.max()) + 1


def compute_superblock_structures(
    structures: dict, compression: CompressionBuffers, superblock_size: int
) -> dict[str, np.ndarray | int]:
    """
    Index structures of the temporal partial products, from the (signal, block) pairs of
    ``compute_signal_structures``.

    A superblock is a square of ``superblock_size`` x ``superblock_size`` blocks of U, and the superblocks partition
    the grid of blocks. temporal_hals_partials writes one partial row per (signal, superblock) pair where the signal
    overlaps a block of the superblock. Its work items are up to 32 of the signals of a superblock, and the columns of
    a work item are those of the blocks that its signals overlap, block after block in block order, so that a work
    item reads only the rows of V that it uses. The weights of a work item are one slab [column of the item,
    16 signals] per 16 of its signals, zero where a signal does not overlap the column's block.

    Returns a dict with:

    - "items": [n_items, 6] (first partial row, number of partial rows, start of the weights in vec4s, start and end
      of the item's blocks in ``item_blocks``, number of columns) of each work item, the partial rows of a work item
      are consecutive
    - "item_blocks": the blocks of each work item
    - "w_offsets": [n_pairs] start of the weights of each (signal, block) pair in the weights of the work items,
      the weight of column r of the block is at ``w_offsets + 16 * r``
    - "n_w": number of weights of all work items
    - "signal_partial_ptr", "signal_partials": partial rows of each signal
    - "n_partial_rows"

    """
    block_col_ptr, _, _ = compression.get_block_structure()
    n_block_cols = np.diff(block_col_ptr).astype(np.int64)
    n_blocks = n_block_cols.size
    n_signals = structures["pair_ptr"].size - 1
    pair_signals = structures["pair_signals"].astype(np.int64)
    pair_blocks = structures["pair_blocks"].astype(np.int64)
    block_superblock, n_superblocks = compute_block_superblocks(compression, superblock_size)

    # partial rows: (signal, superblock) pairs sorted by (superblock, signal)
    partial_keys, pair_partial_rows = np.unique(
        block_superblock[pair_blocks] * n_signals + pair_signals, return_inverse=True
    )
    partial_superblocks = partial_keys // n_signals
    partial_signals = partial_keys % n_signals

    # work items of each superblock: its partial rows in groups of 32
    superblock_row_ptr = np.searchsorted(partial_superblocks, np.arange(n_superblocks + 1))
    n_superblock_items = -(-np.diff(superblock_row_ptr) // 32)
    item_superblocks = np.repeat(np.arange(n_superblocks), n_superblock_items)
    item_first_rows = (
        superblock_row_ptr[item_superblocks]
        + concatenated_ranges(np.zeros(n_superblocks), n_superblock_items) * 32
    )
    item_n_rows = np.minimum(32, superblock_row_ptr[item_superblocks + 1] - item_first_rows)
    n_items = item_superblocks.size
    pair_items = np.repeat(np.arange(n_items), item_n_rows)[pair_partial_rows]

    # blocks of each work item, in block order, and where their columns start in the columns of the item
    item_block_keys = np.unique(pair_items * n_blocks + pair_blocks)
    item_block_items = item_block_keys // n_blocks
    item_blocks = item_block_keys % n_blocks
    item_block_ptr = np.searchsorted(item_block_items, np.arange(n_items + 1))
    item_block_cols = n_block_cols[item_blocks]
    item_n_cols = np.bincount(item_block_items, weights=item_block_cols, minlength=n_items).astype(np.int64)
    col_starts = np.cumsum(item_block_cols) - item_block_cols
    col_starts = col_starts - col_starts[item_block_ptr[item_block_items]]

    # weights of each (signal, block) pair: slab and slot of its partial row in its work item, columns of its block
    item_n_w = 16 * -(-item_n_rows // 16) * item_n_cols
    item_w_starts = np.cumsum(item_n_w) - item_n_w
    pair_rows_in_items = pair_partial_rows - item_first_rows[pair_items]
    pair_item_blocks = np.searchsorted(item_block_keys, pair_items * n_blocks + pair_blocks)
    w_offsets = (
        item_w_starts[pair_items]
        + 16 * (pair_rows_in_items // 16) * item_n_cols[pair_items]
        + 16 * col_starts[pair_item_blocks]
        + pair_rows_in_items % 16
    )

    signal_partials = np.argsort(partial_signals, kind="stable")
    signal_partial_ptr = np.searchsorted(
        partial_signals[signal_partials], np.arange(n_signals + 1)
    )

    u32 = lambda x: np.asarray(x, dtype=np.uint32)

    return {
        "items": u32(
            np.stack(
                [
                    item_first_rows,
                    item_n_rows,
                    item_w_starts // 4,
                    item_block_ptr[:-1],
                    item_block_ptr[1:],
                    item_n_cols,
                ],
                axis=1,
            )
        ),
        "item_blocks": u32(item_blocks),
        "w_offsets": u32(w_offsets),
        "n_w": int(item_n_w.sum()),
        "signal_partial_ptr": u32(signal_partial_ptr),
        "signal_partials": u32(signal_partials),
        "n_partial_rows": int(partial_keys.size),
    }


def compute_diff_structures(
    structures: dict, compression: CompressionBuffers
) -> dict[str, np.ndarray | int]:
    """
    Work items of spatial_hals_diff, from the (signal, block) pairs of ``compute_signal_structures``.

    A work item is a superblock of 2 x 2 blocks, see ``compute_superblock_structures``, and up to 32 of the signals
    that overlap its blocks. The rows of V of a work item are the columns of U of the blocks that overlap one of its
    signals, block after block in block order.

    Returns a dict with:

    - "items": [n_items, 12] (first column of U of each of up to 4 blocks, first row of each block in the rows of
      the work item, number of rows, number of signals, 2 zeros) of each work item, unused blocks start at the
      number of rows
    - "item_signals": [n_items, 32] signals of each work item, 0 in unused slots
    - "item_pair_offsets": [n_items, 32, 4] start of the values in diff of the (signal, block) pair of each signal
      and block of each work item, 0xFFFFFFFF where the signal does not overlap the block
    - "max_superblock_signals": max number of signals that overlap the blocks of a superblock, a superblock with
      more than 32 has several work items

    """
    block_col_ptr, _, _ = compression.get_block_structure()
    n_block_cols = np.diff(block_col_ptr).astype(np.int64)
    n_blocks = n_block_cols.size
    n_signals = structures["pair_ptr"].size - 1
    pair_signals = structures["pair_signals"].astype(np.int64)
    pair_blocks = structures["pair_blocks"].astype(np.int64)
    block_superblock, n_superblocks = compute_block_superblocks(compression, 2)

    # signals of each superblock: (superblock, signal) keys sorted by (superblock, signal), in work items of up to 32
    keys, pair_keys = np.unique(
        block_superblock[pair_blocks] * n_signals + pair_signals, return_inverse=True
    )
    superblock_key_ptr = np.searchsorted(keys // n_signals, np.arange(n_superblocks + 1))
    n_superblock_items = -(-np.diff(superblock_key_ptr) // 32)
    item_superblocks = np.repeat(np.arange(n_superblocks), n_superblock_items)
    item_first_keys = (
        superblock_key_ptr[item_superblocks]
        + concatenated_ranges(np.zeros(n_superblocks), n_superblock_items) * 32
    )
    item_n_signals = np.minimum(32, superblock_key_ptr[item_superblocks + 1] - item_first_keys)
    n_items = item_superblocks.size
    key_items = np.repeat(np.arange(n_items), item_n_signals)
    key_slots = np.arange(keys.size) - item_first_keys[key_items]

    # blocks of each work item: the blocks that overlap one of its signals, in block order
    pair_items = key_items[pair_keys]
    item_block_keys, pair_item_blocks = np.unique(
        pair_items * n_blocks + pair_blocks, return_inverse=True
    )
    ib_items = item_block_keys // n_blocks
    ib_blocks = item_block_keys % n_blocks
    item_block_ptr = np.searchsorted(ib_items, np.arange(n_items + 1))
    if np.diff(item_block_ptr).max(initial=0) > 4:
        raise ValueError(
            "spatial_hals_diff supports work items of up to 4 blocks, the blocks of U must start at different cells"
        )
    ib_slots = np.arange(ib_items.size) - item_block_ptr[ib_items]

    # first row of each block in the rows of its work item
    ib_n_rows = n_block_cols[ib_blocks]
    ib_row_starts = np.cumsum(ib_n_rows) - ib_n_rows
    ib_row_starts = ib_row_starts - ib_row_starts[item_block_ptr[ib_items]]
    item_n_rows = np.bincount(ib_items, weights=ib_n_rows, minlength=n_items).astype(np.int64)

    items = np.zeros((n_items, 12), dtype=np.int64)
    items[ib_items, ib_slots] = block_col_ptr[ib_blocks]
    items[:, 4:8] = item_n_rows[:, None]
    items[ib_items, 4 + ib_slots] = ib_row_starts
    items[:, 8] = item_n_rows
    items[:, 9] = item_n_signals

    item_signals = np.zeros((n_items, 32), dtype=np.int64)
    item_signals[key_items, key_slots] = keys % n_signals

    item_pair_offsets = np.full((n_items, 32, 4), 0xFFFFFFFF, dtype=np.int64)
    item_pair_offsets[pair_items, key_slots[pair_keys], ib_slots[pair_item_blocks]] = structures[
        "pair_value_offsets"
    ]

    u32 = lambda x: np.asarray(x, dtype=np.uint32)

    return {
        "items": u32(items),
        "item_signals": u32(item_signals),
        "item_pair_offsets": u32(item_pair_offsets),
        "max_superblock_signals": int(np.diff(superblock_key_ptr).max(initial=0)),
    }


def compute_spatial_items(structures: dict) -> tuple[np.ndarray, np.ndarray]:
    """
    Work items of spatial_hals, from the groups and the entries of ``compute_signal_structures``: up to 64 entries of
    one signal, so that the entries of a large signal are spread over many workgroups.

    Returns
    -------
    items: np.ndarray
        [n_items, 2] uint32, (signal, first entry) of each work item, the items of a group in the order of its signals

    group_items: np.ndarray
        [n_groups, 2] uint32, (first work item, number of work items) of each group
    """
    a_ptr = structures["a_ptr"].astype(np.int64)
    signals = structures["group_signals"].astype(np.int64)
    n_items = -(-np.diff(a_ptr)[signals] // 64)
    first_entries = np.repeat(a_ptr[signals], n_items) + concatenated_ranges(np.zeros(signals.size), n_items) * 64
    items = np.stack([np.repeat(signals, n_items), first_entries], axis=1)
    item_ptr = np.concatenate([[0], np.cumsum(n_items)])[structures["group_ptr"].astype(np.int64)]
    group_items = np.stack([item_ptr[:-1], np.diff(item_ptr)], axis=1)
    return items.astype(np.uint32), group_items.astype(np.uint32)


class HALS:
    """
    Spatial and temporal HALS updates of masknmf's localNMF on the GPU

    Parameters
    ----------
    compression: CompressionBuffers

    signals: SignalBuffers

    tuning: dict, optional
        pipeline constants of the kernels, see ``HALS.default_tuning``

    """

    default_tuning = {
        # tuned for the Radeon 780M with tune_hals.py; pairs of frames per workgroup of temporal_hals_partials
        "partials_wg_size": 256,
        # side of the superblocks in blocks of U
        "partials_superblock_size": 4,
        # frames per chunk staged through workgroup memory, in vec4s, a power of two
        "diff_chunk4": 8,
        "temporal_hals_wg_size": 64,
    }

    def __init__(
        self,
        compression: CompressionBuffers,
        signals: SignalBuffers,
        tuning: dict | None = None,
    ):
        self._compression = compression
        self._tuning = {**self.default_tuning, **(tuning or {})}

        if compression.max_block_cols > 32:
            raise ValueError(
                f"spatial_hals_diff supports blocks of up to 32 columns of U, got: {compression.max_block_cols}"
            )
        # spatial_hals_diff stages the rows of V of up to 4 blocks and 32 rows of c, each invocation at most 8 vec4s
        chunk4 = self._tuning["diff_chunk4"]
        if -(-4 * compression.max_block_cols * chunk4 // 256) + -(-32 * chunk4 // 256) > 8:
            raise ValueError(
                f"spatial_hals_diff stages at most 8 vec4s per invocation, diff_chunk4 is too large: "
                f"{self._tuning['diff_chunk4']}"
            )

        # sizes of the workgroup arrays, see set_signals
        self._workgroup_array_sizes = {"max_signal_pairs": 1, "max_neighbors": 1}

        # temporary buffers that are reused by set_signals when they are large enough
        self._temp = {"ring_term": None, "partial": None}

        self._temporal_gram = load_shader("temporal_gram.wgsl", reductions=True)
        self._spatial_hals_diff = load_shader("spatial_hals_diff.wgsl")
        self._spatial_hals_u_diff = load_shader("spatial_hals.wgsl", entry_point="spatial_hals_u_diff")
        self._spatial_hals = load_shader("spatial_hals.wgsl")
        self._temporal_hals_w = load_shader("temporal_hals_w.wgsl")
        self._temporal_hals_ring_w = load_shader(
            "temporal_hals_projection.wgsl", entry_point="temporal_hals_ring_w", reductions=True
        )
        self._temporal_hals_projection = load_shader(
            "temporal_hals_projection.wgsl", reductions=True
        )
        self._temporal_hals_partials = load_shader("temporal_hals_partials.wgsl")
        self._temporal_hals_shaders = {
            c_nonneg: load_shader("temporal_hals.wgsl") for c_nonneg in (True, False)
        }
        # ring_c = c q1^T, reduction over frames, split-K
        self._ring_c_gemm = GEMM("ring_c")
        # ring term of the cumulator = ring_w q1, read by temporal_hals: gemm_nn with q1, only for subgroups of 64,
        # or gemm_nt with q1^T, as the kernel config chooses, by default gemm_nn for subgroups of 64
        ring_term_kernel = get_kernel_config().ring_term_kernel
        if ring_term_kernel is None:
            ring_term_kernel = "gemm_nn" if get_subgroup_size() == 64 else "gemm_nt"
        if ring_term_kernel == "gemm_nn" and get_subgroup_size() != 64:
            raise ValueError(f"gemm_nn.wgsl needs subgroups of 64, got {get_subgroup_size()}")
        if ring_term_kernel == "gemm_nn":
            self._ring_term_gemm, self._ring_term_b = GEMMNN("ring_term"), "ring_right"
        else:
            self._ring_term_gemm, self._ring_term_b = GEMM("ring_term"), "ring_right_t"

        self.set_signals(signals)

    def set_signals(self, signals: SignalBuffers):
        """
        Use new signals, e.g. after the support of ``a`` changed, or the same signals after their factorized
        ring term was set. Pipelines are only recreated when a workgroup array has to grow.
        """
        self._signals = signals
        compression = self._compression
        tuning = self._tuning
        device = pygfx.renderers.wgpu.get_shared().device

        s = signals.structures
        buf = signals.buffers
        n_signals = signals.n_signals
        rrp = signals.ring_rank_padded
        n_frames_padded = compression.n_frames_padded
        tiles = compression.spatial_compressed

        # index structures of the temporal partial products
        self._superblock_structures = compute_superblock_structures(
            s, compression, tuning["partials_superblock_size"]
        )
        sb = self._superblock_structures
        sb_buf = {
            name: create_buffer(device, sb[name])
            for name in (
                "items",
                "item_blocks",
                "w_offsets",
                "signal_partial_ptr",
                "signal_partials",
            )
        }

        # work items of spatial_hals_diff
        self._diff_structures = compute_diff_structures(s, compression)
        diff_buf = {
            name: create_buffer(device, self._diff_structures[name])
            for name in ("items", "item_signals", "item_pair_offsets")
        }

        # work items of spatial_hals, and the first work item and number of work items of each group
        spatial_items, self._spatial_groups = compute_spatial_items(s)
        self._n_spatial_items = len(spatial_items)
        spatial_items_buffer = create_buffer(device, spatial_items)

        self._temp.update(
            {
                "c_sum": create_empty_buffer(device, 4 * n_signals),
                "c_sq": create_empty_buffer(device, 4 * n_signals),
                "gram": create_empty_buffer(device, 4 * s["neighbors"].size),
                "ata": create_empty_buffer(device, 4 * s["neighbors"].size),
                "atb": create_empty_buffer(device, 4 * n_signals),
                "a_sq": create_empty_buffer(device, 4 * n_signals),
                "diff": create_empty_buffer(device, 4 * s["n_pair_values"]),
                "u_diff": create_empty_buffer(device, 4 * s["a_pixels"].size),
                # weights of the work items of temporal_hals_partials, a new buffer so that the weights
                # where a signal does not overlap a block are zero
                "w": create_empty_buffer(device, 4 * sb["n_w"]),
                "ring_c": create_empty_buffer(device, 4 * n_signals * max(rrp, 1)),
                "ring_w": create_empty_buffer(device, 4 * n_signals * max(rrp, 1)),
            }
        )

        # the buffers with a row per signal and frame are only reallocated when they have to grow
        self._temp["ring_term"] = check_buffer_size(
            self._temp["ring_term"], 4 * n_signals * n_frames_padded
        )
        self._temp["partial"] = check_buffer_size(
            self._temp["partial"], 4 * sb["n_partial_rows"] * n_frames_padded
        )

        # uniform with a row per dispatch, so that an update is recorded without writing to buffers:
        # (start in group_signals, number of signals) of each group
        group_ptr = s["group_ptr"].astype(np.int64)
        groups = np.stack([group_ptr[:-1], np.diff(group_ptr)], axis=1).astype(np.uint32)

        # max_signal_pairs and max_neighbors set the sizes of workgroup arrays. They are
        # rounded up to a power of two and never decreased, so that the pipelines are only recreated when one
        # of them grows past a power of two
        sizes = self._workgroup_array_sizes
        for name in sizes:
            sizes[name] = max(sizes[name], next_power_of_two(s[name]))

        set_constants_and_resources(
            self._temporal_gram,
            {"n_frames_padded": n_frames_padded},
            {
                0: buf["temporal_demixed"],
                1: buf["upper_ptr"],
                2: buf["upper_edges"],
                3: buf["neighbors"],
                4: buf["neighbor_reverse"],
                5: self._temp["c_sum"],
                6: self._temp["c_sq"],
                7: self._temp["gram"],
            },
        )

        set_constants_and_resources(
            self._spatial_hals_diff,
            {
                "n_frames_padded": n_frames_padded,
                "max_rows": 4 * compression.max_block_cols,
                "chunk4": tuning["diff_chunk4"],
            },
            {
                0: compression.temporal_compressed,
                1: buf["temporal_demixed"],
                2: diff_buf["items"],
                3: diff_buf["item_signals"],
                4: diff_buf["item_pair_offsets"],
                5: buf["ring_left"],
                6: self._temp["ring_c"],
                7: self._temp["c_sq"],
                8: self._temp["diff"],
            },
        )
        self._spatial_hals_diff.set_uniform(9, np.array([rrp], dtype=np.uint32))

        spatial_hals_constants = {
            "cell_size": compression.cell_size,
            "fov_width": compression.fov_shape[1],
            "max_signal_pairs": sizes["max_signal_pairs"],
            "max_neighbors": sizes["max_neighbors"],
        }
        set_constants_and_resources(
            self._spatial_hals_u_diff,
            spatial_hals_constants,
            {
                1: spatial_items_buffer,
                2: buf["a_ptr"],
                3: buf["a_pixels"],
                8: tiles.cell_col_ptr,
                9: tiles.cell_cols,
                10: tiles.tiles,
                11: compression.col_block,
                12: compression.block_col_ptr,
                13: buf["pair_ptr"],
                14: buf["pair_blocks"],
                15: buf["pair_value_offsets"],
                16: self._temp["diff"],
                23: self._temp["u_diff"],
            },
        )
        # all work items in one dispatch
        self._spatial_hals_u_diff.set_uniform(0, np.array([0, self._n_spatial_items], dtype=np.uint32))

        set_constants_and_resources(
            self._spatial_hals,
            spatial_hals_constants,
            {
                1: spatial_items_buffer,
                2: buf["a_ptr"],
                3: buf["a_pixels"],
                4: buf["a_values"],
                5: buf["pixel_ptr"],
                6: buf["pixel_entries"],
                7: buf["pixel_signals"],
                17: buf["neighbor_ptr"],
                18: buf["neighbors"],
                19: self._temp["gram"],
                20: self._temp["c_sum"],
                21: self._temp["c_sq"],
                22: buf["b"],
                23: self._temp["u_diff"],
            },
        )
        self._spatial_hals.set_uniform(0, self._spatial_groups)

        set_constants_and_resources(
            self._temporal_hals_w,
            {
                "cell_size": compression.cell_size,
                "fov_width": compression.fov_shape[1],
                "max_block_cells": compression.max_block_cells,
            },
            {
                0: buf["a_ptr"],
                1: buf["a_pixels"],
                2: buf["a_values"],
                3: tiles.cell_col_ptr,
                4: tiles.cell_cols,
                5: tiles.tiles,
                6: compression.block_col_ptr,
                7: compression.block_rects,
                8: buf["pair_signals"],
                9: buf["pair_blocks"],
                10: sb_buf["w_offsets"],
                11: self._temp["w"],
            },
        )
        self._temporal_hals_w.set_uniform(12, np.array([s["pair_blocks"].size], dtype=np.uint32))

        set_constants_and_resources(
            self._temporal_hals_ring_w,
            {},
            {
                6: compression.block_col_ptr,
                7: buf["pair_ptr"],
                8: buf["pair_blocks"],
                9: sb_buf["w_offsets"],
                10: self._temp["w"],
                11: buf["ring_left"],
                12: self._temp["ring_w"],
                14: self._temp["atb"],
            },
        )
        self._temporal_hals_ring_w.set_uniform(19, np.array([rrp], dtype=np.uint32))

        set_constants_and_resources(
            self._temporal_hals_projection,
            {},
            {
                0: buf["a_ptr"],
                1: buf["a_pixels"],
                2: buf["a_values"],
                3: buf["pixel_ptr"],
                4: buf["pixel_entries"],
                5: buf["pixel_signals"],
                13: buf["b"],
                14: self._temp["atb"],
                15: self._temp["a_sq"],
                16: buf["neighbor_ptr"],
                17: buf["neighbors"],
                18: self._temp["ata"],
            },
        )

        set_constants_and_resources(
            self._temporal_hals_partials,
            {
                "n_frames_padded": n_frames_padded,
                "wg_size": tuning["partials_wg_size"],
            },
            {
                0: sb_buf["items"],
                1: compression.temporal_compressed,
                2: compression.block_col_ptr,
                3: sb_buf["item_blocks"],
                4: self._temp["w"],
                5: self._temp["partial"],
            },
        )

        for c_nonneg, shader in self._temporal_hals_shaders.items():
            set_constants_and_resources(
                shader,
                {
                    "n_frames": compression.n_frames,
                    "n_frames_padded": n_frames_padded,
                    "c_nonneg": c_nonneg,
                    "wg_size": tuning["temporal_hals_wg_size"],
                },
                {
                    1: buf["group_signals"],
                    2: buf["temporal_demixed"],
                    3: self._temp["ring_term"],
                    4: buf["neighbor_ptr"],
                    5: buf["neighbors"],
                    6: self._temp["ata"],
                    7: self._temp["a_sq"],
                    8: self._temp["partial"],
                    9: sb_buf["signal_partial_ptr"],
                    10: sb_buf["signal_partials"],
                    11: self._temp["atb"],
                },
            )
            shader.set_uniform(0, groups)
            shader.set_uniform(12, np.array([rrp], dtype=np.uint32))

        if rrp > 0:
            self._ring_c_gemm.set_arguments(
                buf["temporal_demixed"],
                buf["ring_right"],
                self._temp["ring_c"],
                m=n_signals,
                n=rrp,
                k=n_frames_padded,
            )
            self._ring_term_gemm.set_arguments(
                self._temp["ring_w"],
                buf[self._ring_term_b],
                self._temp["ring_term"],
                m=n_signals,
                n=n_frames_padded,
                k=rrp,
            )

    @property
    def superblock_structures(self) -> dict:
        """host index structures of the temporal partial products, see ``compute_superblock_structures``"""
        return self._superblock_structures

    @property
    def diff_structures(self) -> dict:
        """host index structures of spatial_hals_diff, see ``compute_diff_structures``"""
        return self._diff_structures

    def _groups(self):
        """(start in group_signals, number of signals) of each group"""
        s = self._signals.structures
        for g in range(s["group_ptr"].size - 1):
            start, end = int(s["group_ptr"][g]), int(s["group_ptr"][g + 1])
            yield start, end - start

    def spatial_update(self, command_encoder: wgpu.GPUCommandEncoder | None = None):
        """
        masknmf ``spatial_update_hals``, updates the values of ``a`` on its support. Recorded into
        ``command_encoder`` if given, otherwise submitted.
        """
        device = pygfx.renderers.wgpu.get_shared().device
        encoder = device.create_command_encoder() if command_encoder is None else command_encoder
        self.encode_spatial_sums(encoder)
        self.encode_spatial_update(encoder)
        if command_encoder is None:
            device.queue.submit([encoder.finish()])

    def encode_spatial_sums(self, encoder: wgpu.GPUCommandEncoder, diff_divisor: wgpu.GPUBuffer | None = None):
        """
        The sums over the frames of ``spatial_update`` into ``spatial_sums``: c_sum, c_sq and the gram of the
        overlapping signals (temporal_gram.wgsl), then diff (spatial_hals_diff.wgsl), divided by diff_divisor
        [n_signals] if given, by c_sq otherwise
        """
        n_signals = self._signals.n_signals

        self._temporal_gram.encode(encoder, *dispatch_grid(n_signals))

        if self._signals.ring_rank_padded > 0:
            self._ring_c_gemm.encode(encoder)

        n_items = self._diff_structures["items"].shape[0]
        if n_items > 0:
            set_constants_and_resources(
                self._spatial_hals_diff, {}, {7: self._temp["c_sq"] if diff_divisor is None else diff_divisor}
            )
            self._spatial_hals_diff.encode(encoder, *dispatch_grid(n_items))

    def encode_spatial_update(self, encoder: wgpu.GPUCommandEncoder):
        """the update of the values of ``a`` of ``spatial_update`` from the sums in ``spatial_sums``"""
        if self._n_spatial_items > 0:
            self._spatial_hals_u_diff.encode(encoder, *dispatch_grid(self._n_spatial_items))
        for group, (_, count) in enumerate(self._spatial_groups):
            if count > 0:
                self._spatial_hals.encode(encoder, *dispatch_grid(int(count)), uniform_entry=group)

    @property
    def spatial_sums(self) -> dict[str, wgpu.GPUBuffer]:
        """the buffers of the sums of ``encode_spatial_sums``: c_sum, c_sq [n_signals], gram [n_neighbors] and diff
        [n_pair_values]"""
        return {name: self._temp[name] for name in ("c_sum", "c_sq", "gram", "diff")}

    @property
    def ring_c(self) -> wgpu.GPUBuffer:
        """the buffer of c q1^T [n_signals, ring_rank_padded] of ``encode_spatial_sums`` when the signals have a ring
        term"""
        return self._temp["ring_c"]

    def temporal_update(
        self, c_nonneg: bool = True, command_encoder: wgpu.GPUCommandEncoder | None = None
    ):
        """
        masknmf ``temporal_update_hals``, updates ``c``. Recorded into ``command_encoder`` if given, otherwise
        submitted.
        """
        device = pygfx.renderers.wgpu.get_shared().device
        encoder = device.create_command_encoder() if command_encoder is None else command_encoder
        compression = self._compression
        n_signals = self._signals.n_signals
        n4 = compression.n_frames_padded // 4

        n_pairs = self._signals.structures["pair_blocks"].size
        if n_pairs > 0:
            self._temporal_hals_w.encode(encoder, *dispatch_grid(n_pairs))
        if self._signals.ring_rank_padded > 0:
            self._temporal_hals_ring_w.encode(encoder, *dispatch_grid(n_signals))
        self._temporal_hals_projection.encode(encoder, *dispatch_grid(n_signals))

        if self._signals.ring_rank_padded > 0:
            self._ring_term_gemm.encode(encoder)

        n_items = self._superblock_structures["items"].shape[0]
        if n_items > 0:
            self._temporal_hals_partials.encode(
                encoder, -(-compression.n_frames_padded // 2 // self._tuning["partials_wg_size"]), n_items
            )

        shader = self._temporal_hals_shaders[c_nonneg]
        n_workgroups_frames = -(-n4 // self._tuning["temporal_hals_wg_size"])
        for group, (_, count) in enumerate(self._groups()):
            shader.encode(encoder, n_workgroups_frames, count, uniform_entry=group)

        if command_encoder is None:
            device.queue.submit([encoder.finish()])
