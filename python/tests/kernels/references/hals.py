"""
The references and the views of the kernels of the spatial and temporal HALS updates (demix/_hals.py), and of the
kernels of the same steps that no step of the pipeline runs (signal_trace.wgsl, temporal_hals_cumulator.wgsl).

The quantities are those of masknmf's spatial_update_hals and temporal_update_hals, with a [p, k] and U [p, r] sparse,
V [r, T], c [k, T] (temporal_demixed), b [p] and the ring term q0 [r, rrp], q1 [rrp, T]. masknmf computes them only
inside its updates, so the references compute them with numpy and scipy, in float64.
"""

import numpy as np
import scipy.sparse

from w_fastophys.demix._buffers import concatenated_ranges

from references.common import KernelInputs, Reference, View

# the entries of a work item of spatial_hals at most, its workgroup size (compute_spatial_items)
ITEM_ENTRIES = 64
# the 32-bit words of an Item of spatial_hals_diff.wgsl: col_starts, row_starts, n_rows, n_signals, 2 of padding
ITEM_WORDS = 12
# the signals of a work item of spatial_hals_diff at most, and the offset of a signal that does not overlap a block
MAX_ITEM_SIGNALS = 32
NO_PAIR = 0xFFFFFFFF
# the weights of a column of a slab of the weights of temporal_hals_partials, one per signal of the slab
SLAB_SIGNALS = 16


def count_pointer_rows(pointers: np.ndarray) -> int:
    """
    n of pointers [n + 1] in a buffer of create_buffer, which zeros follow up to 16 bytes: the index of its last
    nonzero value, the end of the last row
    """
    nonzero = np.flatnonzero(pointers)
    return int(nonzero[-1]) if nonzero.size else 0


def get_pointer_rows(pointers: np.ndarray, n_rows: int) -> np.ndarray:
    """the row of each entry of the first n_rows rows of pointers"""
    return np.repeat(np.arange(n_rows), np.diff(pointers[: n_rows + 1].astype(np.int64)))


def reshape_rows(values: np.ndarray, width: int) -> np.ndarray:
    """the rows of width values of a buffer, without the padding after the last row"""
    return values[: values.size // width * width].reshape(-1, width)


def count_workgroups(inputs: KernelInputs) -> int:
    """the workgroups of a dispatch whose kernel indexes them by wid.y * nwg.x + wid.x"""
    return inputs.grid[0] * inputs.grid[1]


def get_footprints(inputs: KernelInputs, n_pixels: int) -> scipy.sparse.csr_matrix:
    """a, [p, k], from its signal-major entries a_ptr, a_pixels, a_values before the dispatch"""
    a_ptr = inputs.before["a_ptr"]
    n_signals = count_pointer_rows(a_ptr)
    n_entries = int(a_ptr[n_signals])
    values = inputs.before["a_values"][:n_entries].astype(np.float64)
    pixels = inputs.before["a_pixels"][:n_entries]
    return scipy.sparse.csr_matrix(
        (values, (pixels, get_pointer_rows(a_ptr, n_signals))), shape=(n_pixels, n_signals)
    )


def get_spatial_components(inputs: KernelInputs) -> scipy.sparse.csr_matrix:
    """
    U, [p, r], from its cell tiles (CompressionBuffers): entry j of the cell columns holds column cell_cols[j] at the
    pixels of its cell, row by row
    """
    cell_size = inputs.constants["cell_size"]
    n_cells_x = inputs.constants["fov_width"] // cell_size
    cell_col_ptr = inputs.before["cell_col_ptr"].astype(np.int64)
    n_cells = cell_col_ptr.size - 1
    n_entries = int(cell_col_ptr[-1])
    cells = np.repeat(np.arange(n_cells), np.diff(cell_col_ptr))[:, None]
    cell_pixels = np.arange(cell_size * cell_size)
    rows = cells // n_cells_x * cell_size + cell_pixels // cell_size
    cols = cells % n_cells_x * cell_size + cell_pixels % cell_size
    pixels = rows * inputs.constants["fov_width"] + cols
    columns = np.broadcast_to(inputs.before["cell_cols"][:n_entries, None], pixels.shape)
    values = inputs.before["tiles"][: n_entries * cell_size * cell_size].astype(np.float64)
    shape = (n_cells * cell_size * cell_size, int(inputs.before["block_col_ptr"][-1]))
    return scipy.sparse.csr_matrix((values, (pixels.ravel(), columns.ravel())), shape=shape)


def get_pair_columns(
    pair_blocks: np.ndarray, block_col_ptr: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """the pair, the column of U and the column in the block of each column of the blocks of (signal, block) pairs"""
    block_col_ptr = block_col_ptr.astype(np.int64)
    starts = block_col_ptr[pair_blocks]
    n_cols = block_col_ptr[pair_blocks + 1] - starts
    pairs = np.repeat(np.arange(pair_blocks.size), n_cols)
    block_columns = concatenated_ranges(np.zeros(pair_blocks.size), n_cols)
    return pairs, starts[pairs] + block_columns, block_columns


def get_item_entries(inputs: KernelInputs) -> tuple[np.ndarray, np.ndarray]:
    """
    the entries of a of the work items group.start:group.start + group.count of spatial_hals, (signal, first entry)
    each with up to ITEM_ENTRIES entries of the signal, and the signal of each entry
    """
    start, count = (int(word) for word in inputs.before["group"][:2])
    items = reshape_rows(inputs.before["items"], 2)[start : start + count].astype(np.int64)
    signals, first_entries = items[:, 0], items[:, 1]
    n_entries = np.minimum(first_entries + ITEM_ENTRIES, inputs.before["a_ptr"][signals + 1]) - first_entries
    return concatenated_ranges(first_entries, n_entries), np.repeat(signals, n_entries)


def get_spatial_hals_u_diff(inputs: KernelInputs) -> dict[str, np.ndarray]:
    """(U diff_i)[p] of each entry (p, i) of a of the work items, diff_i [r] the values of the pairs of i in diff"""
    u = get_spatial_components(inputs)
    pair_ptr = inputs.before["pair_ptr"]
    n_signals = count_pointer_rows(pair_ptr)
    n_pairs = int(pair_ptr[n_signals])
    pairs, columns, block_columns = get_pair_columns(
        inputs.before["pair_blocks"][:n_pairs].astype(np.int64), inputs.before["block_col_ptr"]
    )
    diff = np.zeros((n_signals, u.shape[1]))
    offsets = inputs.before["pair_value_offsets"][pairs].astype(np.int64) + block_columns
    diff[get_pointer_rows(pair_ptr, n_signals)[pairs], columns] = inputs.before["diff"][offsets]
    entries, signals = get_item_entries(inputs)
    u_diff = inputs.before["u_diff"].astype(np.float64)
    u_diff[entries] = np.asarray(u[inputs.before["a_pixels"][entries]].multiply(diff[signals]).sum(axis=1)).ravel()
    return {"u_diff": u_diff}


def get_spatial_hals(inputs: KernelInputs) -> dict[str, np.ndarray]:
    """
    a[p, i] = max(0, a[p, i] + (U diff_i)[p] - sum_j a[p, j] ctc[j, i] - b[p] sum(c_i) / ||c_i||^2) for the entries of
    the work items, ctc[j, i] = c_j . c_i / ||c_i||^2 from gram for the neighbors j of i, 1 for j = i; u_diff is only
    read
    """
    b = inputs.before["b"].astype(np.float64)
    a = get_footprints(inputs, b.size)
    n_signals = a.shape[1]
    neighbor_ptr = inputs.before["neighbor_ptr"]
    n_edges = int(neighbor_ptr[n_signals])
    edge_signals = get_pointer_rows(neighbor_ptr, n_signals)
    c_sq = inputs.before["c_sq"][:n_signals].astype(np.float64)
    c_sum = inputs.before["c_sum"][:n_signals].astype(np.float64)
    ctc = scipy.sparse.identity(n_signals) + scipy.sparse.csr_matrix(
        (inputs.before["gram"][:n_edges] / c_sq[edge_signals], (inputs.before["neighbors"][:n_edges], edge_signals)),
        shape=(n_signals, n_signals),
    )
    entries, signals = get_item_entries(inputs)
    pixels = inputs.before["a_pixels"][entries]
    a_ctc = np.asarray((a @ ctc).tocsr()[pixels, signals]).ravel()
    a_values = inputs.before["a_values"].astype(np.float64)
    a_values[entries] = np.maximum(
        0.0,
        a_values[entries] + inputs.before["u_diff"][entries] - a_ctc - b[pixels] * c_sum[signals] / c_sq[signals],
    )
    return {"a_values": a_values, "u_diff": inputs.before["u_diff"]}


def get_spatial_hals_diff(inputs: KernelInputs) -> dict[str, np.ndarray]:
    """
    diff[k, i] = (V[k] . c_i - q0[k] . (q1 c_i)) / ||c_i||^2 for the columns k of the blocks of the (signal, block)
    pairs of the work items: up to 4 blocks of a superblock, their columns one after the other, and up to 32 signals
    """
    n_frames_padded = inputs.constants["n_frames_padded"]
    v = reshape_rows(inputs.before["temporal_compressed"], n_frames_padded).astype(np.float64)
    c = reshape_rows(inputs.before["temporal_demixed"], n_frames_padded).astype(np.float64)
    n_items = min(count_workgroups(inputs), inputs.before["items"].size // ITEM_WORDS)
    items = reshape_rows(inputs.before["items"], ITEM_WORDS)[:n_items].astype(np.int64)
    col_starts, row_starts, n_rows, n_signals = items[:, :4], items[:, 4:8], items[:, 8], items[:, 9]
    row_ends = np.minimum(np.concatenate([row_starts[:, 1:], n_rows[:, None]], axis=1), n_rows[:, None])
    item_signals = reshape_rows(inputs.before["item_signals"], MAX_ITEM_SIGNALS)[:n_items].astype(np.int64)
    pair_offsets = reshape_rows(inputs.before["item_pair_offsets"], 4 * MAX_ITEM_SIGNALS)[:n_items]
    pair_offsets = pair_offsets.reshape(n_items, MAX_ITEM_SIGNALS, 4).astype(np.int64)
    # (item, signal slot, block slot) of each pair
    is_pair = (pair_offsets != NO_PAIR) & (np.arange(MAX_ITEM_SIGNALS)[:, None] < n_signals[:, None, None])
    item_index, slots, block_slots = np.nonzero(is_pair)
    n_cols = (row_ends - row_starts)[item_index, block_slots]
    pairs = np.repeat(np.arange(item_index.size), n_cols)
    block_columns = concatenated_ranges(np.zeros(item_index.size), n_cols)
    columns = col_starts[item_index, block_slots][pairs] + block_columns
    signals = item_signals[item_index, slots][pairs]
    products = np.einsum("ij,ij->i", v[columns], c[signals])
    ring_rank_padded = int(inputs.before["ring_rank_padded"][0])
    if ring_rank_padded > 0:
        q0 = reshape_rows(inputs.before["ring_left"], ring_rank_padded).astype(np.float64)
        q1_c = reshape_rows(inputs.before["ring_c"], ring_rank_padded).astype(np.float64)
        products -= np.einsum("ij,ij->i", q0[columns], q1_c[signals])
    diff = inputs.before["diff"].astype(np.float64)
    offsets = pair_offsets[item_index, slots, block_slots][pairs] + block_columns
    diff[offsets] = products / inputs.before["c_sq"][signals]
    return {"diff": diff}


def get_temporal_gram(inputs: KernelInputs) -> dict[str, np.ndarray]:
    """sum(c_i), ||c_i||^2, and c_i . c_j for the edges (i, j) with j > i, written to (i, j) and (j, i)"""
    c = reshape_rows(inputs.before["temporal_demixed"], inputs.constants["n_frames_padded"]).astype(np.float64)
    n_signals = min(count_workgroups(inputs), inputs.before["c_sum"].size)
    c_sum = inputs.before["c_sum"].astype(np.float64)
    c_sq = inputs.before["c_sq"].astype(np.float64)
    c_sum[:n_signals] = c[:n_signals].sum(axis=1)
    c_sq[:n_signals] = (c[:n_signals] ** 2).sum(axis=1)
    upper_ptr = inputs.before["upper_ptr"]
    edges = inputs.before["upper_edges"][: int(upper_ptr[n_signals])].astype(np.int64)
    neighbors = inputs.before["neighbors"][edges]
    products = np.einsum("ij,ij->i", c[get_pointer_rows(upper_ptr, n_signals)], c[neighbors])
    gram = inputs.before["gram"].astype(np.float64)
    gram[edges] = products
    gram[inputs.before["neighbor_reverse"][edges]] = products
    return {"c_sum": c_sum, "c_sq": c_sq, "gram": gram}


def get_temporal_hals_w(inputs: KernelInputs) -> dict[str, np.ndarray]:
    """
    w_i = a_i^T U for the columns of each (signal, block) pair, the weight of column r of the block at the offset of
    the pair + 16 r in the weights of the work items of temporal_hals_partials
    """
    u = get_spatial_components(inputs)
    a_t_u = (get_footprints(inputs, u.shape[0]).T @ u).tocsr()
    n_pairs = int(inputs.before["n_pairs"][0])
    pairs, columns, block_columns = get_pair_columns(
        inputs.before["pair_blocks"][:n_pairs].astype(np.int64), inputs.before["block_col_ptr"]
    )
    w = inputs.before["w"].astype(np.float64)
    offsets = inputs.before["w_offsets"][pairs].astype(np.int64) + SLAB_SIGNALS * block_columns
    w[offsets] = np.asarray(a_t_u[inputs.before["pair_signals"][pairs], columns]).ravel()
    return {"w": w}


def get_temporal_hals_projection(inputs: KernelInputs) -> dict[str, np.ndarray]:
    """a_i . b, a_i . a_i, and a_i . a_j for the edges (i, j) of the overlap graph"""
    b = inputs.before["b"].astype(np.float64)
    a = get_footprints(inputs, b.size)
    n_signals = min(count_workgroups(inputs), inputs.before["atb"].size, a.shape[1])
    atb = inputs.before["atb"].astype(np.float64)
    a_sq = inputs.before["a_sq"].astype(np.float64)
    atb[:n_signals] = (a.T @ b)[:n_signals]
    a_sq[:n_signals] = np.asarray(a.multiply(a).sum(axis=0)).ravel()[:n_signals]
    neighbor_ptr = inputs.before["neighbor_ptr"]
    n_edges = int(neighbor_ptr[n_signals])
    ata = inputs.before["ata"].astype(np.float64)
    edge_signals = get_pointer_rows(neighbor_ptr, n_signals)
    ata[:n_edges] = np.asarray((a.T @ a).tocsr()[edge_signals, inputs.before["neighbors"][:n_edges]]).ravel()
    return {"atb": atb, "a_sq": a_sq, "ata": ata}


def get_temporal_hals_ring_w(inputs: KernelInputs) -> dict[str, np.ndarray]:
    """ring_w_i = w_i q0, w_i [r] the weights of the pairs of i; atb is bound for its length only"""
    ring_rank_padded = int(inputs.before["ring_rank_padded"][0])
    n_signals = min(count_workgroups(inputs), inputs.before["atb"].size)
    pair_ptr = inputs.before["pair_ptr"]
    n_pairs = int(pair_ptr[n_signals])
    block_col_ptr = inputs.before["block_col_ptr"]
    pairs, columns, block_columns = get_pair_columns(
        inputs.before["pair_blocks"][:n_pairs].astype(np.int64), block_col_ptr
    )
    w_rows = np.zeros((n_signals, int(block_col_ptr[-1])))
    offsets = inputs.before["w_offsets"][pairs].astype(np.int64) + SLAB_SIGNALS * block_columns
    w_rows[get_pointer_rows(pair_ptr, n_signals)[pairs], columns] = inputs.before["w"][offsets]
    q0 = reshape_rows(inputs.before["ring_left"], ring_rank_padded)[: w_rows.shape[1]].astype(np.float64)
    ring_w = inputs.before["ring_w"].astype(np.float64)
    ring_w[: n_signals * ring_rank_padded] = (w_rows @ q0).ravel()
    return {"ring_w": ring_w, "atb": inputs.before["atb"]}


def get_temporal_hals_partials(inputs: KernelInputs) -> dict[str, np.ndarray]:
    """
    partial[row, t] = w_row . V[columns of the work item, t] for the partial rows of each work item, its weights one
    slab [column, 16 signals] per 16 of its signals
    """
    n_frames_padded = inputs.constants["n_frames_padded"]
    v = reshape_rows(inputs.before["temporal_compressed"], n_frames_padded).astype(np.float64)
    block_col_ptr = inputs.before["block_col_ptr"].astype(np.int64)
    item_blocks = inputs.before["item_blocks"].astype(np.int64)
    w = inputs.before["w"].astype(np.float64)
    partial = inputs.before["partial"].astype(np.float64)
    partial_rows = reshape_rows(partial, n_frames_padded)
    items = reshape_rows(inputs.before["items"], 6)[: inputs.grid[1]].astype(np.int64)
    for first_row, n_rows, w_start, block_start, block_end, n_cols in items:
        blocks = item_blocks[block_start:block_end]
        columns = concatenated_ranges(block_col_ptr[blocks], np.diff(block_col_ptr)[blocks])
        rows = np.arange(n_rows)[:, None]
        slabs = SLAB_SIGNALS * n_cols * (rows // SLAB_SIGNALS)
        weights = w[4 * w_start + slabs + SLAB_SIGNALS * np.arange(n_cols) + rows % SLAB_SIGNALS]
        partial_rows[first_row : first_row + n_rows] = weights @ v[columns]
    return {"partial": partial}


def get_temporal_hals(inputs: KernelInputs) -> dict[str, np.ndarray]:
    """
    c_i = c_i + (cumulator_i - sum_j ata[i, j] c_j) / ||a_i||^2 for the signals of the group, clipped at 0 if c_nonneg,
    0 after the last frame: cumulator_i the sum of the partial rows of i, minus the ring term, minus atb_i
    """
    n_frames_padded = inputs.constants["n_frames_padded"]
    temporal_demixed = inputs.before["temporal_demixed"].astype(np.float64)
    c = reshape_rows(temporal_demixed, n_frames_padded)
    n_signals = c.shape[0]
    start, count = (int(word) for word in inputs.before["group"][:2])
    signals = inputs.before["group_signals"][start : start + count].astype(np.int64)

    signal_partial_ptr = inputs.before["signal_partial_ptr"]
    n_partials = int(signal_partial_ptr[n_signals])
    partial = reshape_rows(inputs.before["partial"], n_frames_padded).astype(np.float64)
    signal_partials = scipy.sparse.csr_matrix(
        (
            np.ones(n_partials),
            (get_pointer_rows(signal_partial_ptr, n_signals), inputs.before["signal_partials"][:n_partials]),
        ),
        shape=(n_signals, partial.shape[0]),
    )
    cumulator = signal_partials[signals] @ partial - inputs.before["atb"][signals, None]
    if inputs.before["ring_rank_padded"][0] > 0:
        cumulator -= reshape_rows(inputs.before["ring_term"], n_frames_padded)[signals]

    neighbor_ptr = inputs.before["neighbor_ptr"]
    n_edges = int(neighbor_ptr[n_signals])
    ata = scipy.sparse.csr_matrix(
        (
            inputs.before["ata"][:n_edges].astype(np.float64),
            (get_pointer_rows(neighbor_ptr, n_signals), inputs.before["neighbors"][:n_edges]),
        ),
        shape=(n_signals, n_signals),
    )
    a_sq = inputs.before["a_sq"][signals, None].astype(np.float64)
    values = c[signals] + (cumulator - a_sq * c[signals] - ata[signals] @ c) / a_sq
    if inputs.constants["c_nonneg"]:
        values = np.maximum(values, 0.0)
    values[:, inputs.constants["n_frames"] :] = 0.0
    c[signals] = values
    return {"temporal_demixed": temporal_demixed}


def get_temporal_hals_cumulator(inputs: KernelInputs) -> dict[str, np.ndarray]:
    """
    cumulator[i, t] = the sum of the partial rows of the (signal, block) pairs of i - ring_term[i, t] - atb_i over the
    frames of the chunk, 0 after the last frame, for the signals of the grid; the buffer holds the ring term before
    """
    n_frames_padded = inputs.constants["n_frames_padded"]
    start4, size4 = (int(word) for word in inputs.before["chunk"][:2])
    n_signals = inputs.grid[1]
    pair_ptr = inputs.before["pair_ptr"]
    n_pairs = int(pair_ptr[n_signals])
    partial = reshape_rows(inputs.before["partial"], 4 * size4)[:n_pairs].astype(np.float64)
    pair_rows = scipy.sparse.csr_matrix(
        (np.ones(n_pairs), (get_pointer_rows(pair_ptr, n_signals), np.arange(n_pairs))), shape=(n_signals, n_pairs)
    )
    frames = 4 * start4 + np.arange(4 * size4)
    cumulator = inputs.before["cumulator"].astype(np.float64)
    rows = reshape_rows(cumulator, n_frames_padded)[:n_signals]
    values = pair_rows @ partial - rows[:, frames] - inputs.before["atb"][:n_signals, None]
    values[:, frames >= inputs.constants["n_frames"]] = 0.0
    rows[:, frames] = values
    return {"cumulator": cumulator}


def get_signal_trace(inputs: KernelInputs) -> dict[str, np.ndarray]:
    """the trace c[signal, :n_frames] in the y values of positions [n_frames, 3], and its max in maxima[slot]"""
    signal, slot = (int(word) for word in inputs.before["trace"][:2])
    n_frames = inputs.constants["n_frames"]
    start = signal * inputs.constants["n_frames_padded"]
    trace = inputs.before["temporal_demixed"][start : start + n_frames]
    positions = inputs.before["positions"].copy()
    positions[1 : 3 * n_frames : 3] = trace
    maxima = inputs.before["maxima"].copy()
    maxima[slot] = trace.max()
    return {"positions": positions, "maxima": maxima}


def get_lines_view(values: np.ndarray, length: int) -> View:
    """the rows of length values of a buffer as lines"""
    return View("lines", (values.size // length, length))


def get_tiles_view(inputs: KernelInputs) -> View:
    """the tiles of U, one image of the pixels of its cell per entry of the cell columns"""
    cell_size = inputs.constants["cell_size"]
    return View("images", (inputs.before["tiles"].size // cell_size**2, cell_size, cell_size))


def get_spatial_hals_views(inputs: KernelInputs) -> dict[str, View]:
    fov_width = inputs.constants["fov_width"]
    return {
        "group": View("values", (2,)),
        "b": View("image", (inputs.before["b"].size // fov_width, fov_width)),
    }


def get_spatial_hals_u_diff_views(inputs: KernelInputs) -> dict[str, View]:
    return {"group": View("values", (2,)), "tiles": get_tiles_view(inputs)}


def get_spatial_hals_diff_views(inputs: KernelInputs) -> dict[str, View]:
    n_frames_padded = inputs.constants["n_frames_padded"]
    views = {
        "temporal_compressed": get_lines_view(inputs.before["temporal_compressed"], n_frames_padded),
        "temporal_demixed": get_lines_view(inputs.before["temporal_demixed"], n_frames_padded),
        "ring_rank_padded": View("values", (1,)),
    }
    ring_rank_padded = int(inputs.before["ring_rank_padded"][0])
    if ring_rank_padded > 0:
        for name in ("ring_left", "ring_c"):
            views[name] = View("image", (inputs.before[name].size // ring_rank_padded, ring_rank_padded))
    return views


def get_temporal_gram_views(inputs: KernelInputs) -> dict[str, View]:
    n_frames_padded = inputs.constants["n_frames_padded"]
    return {"temporal_demixed": get_lines_view(inputs.before["temporal_demixed"], n_frames_padded)}


def get_temporal_hals_w_views(inputs: KernelInputs) -> dict[str, View]:
    return {"tiles": get_tiles_view(inputs), "n_pairs": View("values", (1,))}


def get_temporal_hals_ring_w_views(inputs: KernelInputs) -> dict[str, View]:
    ring_rank_padded = int(inputs.before["ring_rank_padded"][0])
    return {
        "ring_left": View("image", (inputs.before["ring_left"].size // ring_rank_padded, ring_rank_padded)),
        "ring_w": View("image", (inputs.before["ring_w"].size // ring_rank_padded, ring_rank_padded)),
        "ring_rank_padded": View("values", (1,)),
    }


def get_temporal_hals_partials_views(inputs: KernelInputs) -> dict[str, View]:
    n_frames_padded = inputs.constants["n_frames_padded"]
    return {
        "temporal_compressed": get_lines_view(inputs.before["temporal_compressed"], n_frames_padded),
        "partial": get_lines_view(inputs.before["partial"], n_frames_padded),
    }


def get_temporal_hals_views(inputs: KernelInputs) -> dict[str, View]:
    n_frames_padded = inputs.constants["n_frames_padded"]
    return {
        "group": View("values", (2,)),
        "temporal_demixed": get_lines_view(inputs.before["temporal_demixed"], n_frames_padded),
        "ring_term": get_lines_view(inputs.before["ring_term"], n_frames_padded),
        "partial": get_lines_view(inputs.before["partial"], n_frames_padded),
        "ring_rank_padded": View("values", (1,)),
    }


def get_temporal_hals_cumulator_views(inputs: KernelInputs) -> dict[str, View]:
    size4 = int(inputs.before["chunk"][1])
    return {
        "chunk": View("values", (2,)),
        "partial": get_lines_view(inputs.before["partial"], 4 * size4),
        "cumulator": get_lines_view(inputs.before["cumulator"], inputs.constants["n_frames_padded"]),
    }


def get_signal_trace_views(inputs: KernelInputs) -> dict[str, View]:
    return {
        "temporal_demixed": get_lines_view(inputs.before["temporal_demixed"], inputs.constants["n_frames_padded"]),
        "positions": View("image", (inputs.constants["n_frames"], 3)),
        "trace": View("values", (2,)),
    }


# 1e-6 for the float32 sums against float64, also where the first HALS update of the captures sums one pixel per
# signal exactly (temporal_hals_w, temporal_hals_projection)
REFERENCES = {
    "spatial_hals.spatial_hals": Reference(get_spatial_hals, 1e-6),
    "spatial_hals.spatial_hals_u_diff": Reference(get_spatial_hals_u_diff, 1e-6),
    "spatial_hals_diff.spatial_hals_diff": Reference(get_spatial_hals_diff, 1e-6),
    "temporal_gram.temporal_gram": Reference(get_temporal_gram, 1e-6),
    "temporal_hals.temporal_hals": Reference(get_temporal_hals, 1e-6),
    "temporal_hals_partials.temporal_hals_partials": Reference(get_temporal_hals_partials, 1e-6),
    "temporal_hals_projection.temporal_hals_projection": Reference(get_temporal_hals_projection, 1e-6),
    "temporal_hals_projection.temporal_hals_ring_w": Reference(get_temporal_hals_ring_w, 1e-6),
    "temporal_hals_w.temporal_hals_w": Reference(get_temporal_hals_w, 1e-6),
    "temporal_hals_cumulator.temporal_hals_cumulator": Reference(get_temporal_hals_cumulator, 1e-6),
    "signal_trace.signal_trace": Reference(get_signal_trace, 0.0),
}
VIEWS = {
    "spatial_hals.spatial_hals": get_spatial_hals_views,
    "spatial_hals.spatial_hals_u_diff": get_spatial_hals_u_diff_views,
    "spatial_hals_diff.spatial_hals_diff": get_spatial_hals_diff_views,
    "temporal_gram.temporal_gram": get_temporal_gram_views,
    "temporal_hals.temporal_hals": get_temporal_hals_views,
    "temporal_hals_partials.temporal_hals_partials": get_temporal_hals_partials_views,
    "temporal_hals_projection.temporal_hals_ring_w": get_temporal_hals_ring_w_views,
    "temporal_hals_w.temporal_hals_w": get_temporal_hals_w_views,
    "temporal_hals_cumulator.temporal_hals_cumulator": get_temporal_hals_cumulator_views,
    "signal_trace.signal_trace": get_signal_trace_views,
}
