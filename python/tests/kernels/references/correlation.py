"""
The references and the views of the kernels of the correlation images, the residual and the merge of the signals
(demix/_correlation.py, demix/_merge.py), and of the trace products of the pure superpixels.
"""

import numpy as np
import torch
from scipy import sparse

from masknmf.demixing.signal_demixer import rank_1_NMF_fit

from references.common import KernelInputs, Reference, View

# the index without a target: of a coordinate without an entry of a (no_entry), of a value without a destination
# (no_index), of a member without an entry at a union pixel (none)
NO_INDEX = 0xFFFFFFFF
# the unit roundoff of f32
UNIT_ROUNDOFF = 2.0**-24


def get_cell_pixels(inputs: KernelInputs, cells: np.ndarray) -> np.ndarray:
    """[len(cells), cell_size^2] the pixels of each cell of cells in the image, in row-major order in the cell"""
    cell_size = inputs.constants["cell_size"]
    n_cells_x = inputs.constants["n_cells_x"]
    lids = np.arange(cell_size**2)
    rows = (cells // n_cells_x * cell_size)[:, None] + lids // cell_size
    cols = (cells % n_cells_x * cell_size)[:, None] + lids % cell_size
    return rows * (n_cells_x * cell_size) + cols


def get_spatial_matrix(inputs: KernelInputs) -> sparse.csr_array:
    """
    U [p, r] from the tiles of its cells (compute_cell_tiles), the pixels in row-major order, r the last column of U
    that a cell has plus 1; cell_col_ptr holds exactly the n_cells + 1 pointers (create_storage_buffer)
    """
    col_ptr = inputs.before["cell_col_ptr"].astype(np.int64)
    n_cells = col_ptr.size - 1
    n_cell_pixels = inputs.constants["cell_size"] ** 2
    n_tile_cols = col_ptr[-1]
    pixels = get_cell_pixels(inputs, np.repeat(np.arange(n_cells), np.diff(col_ptr)))
    columns = np.repeat(inputs.before["cell_cols"][:n_tile_cols].astype(np.int64), n_cell_pixels)
    values = inputs.before["tiles"][: n_tile_cols * n_cell_pixels].astype(np.float64)
    shape = (n_cells * n_cell_pixels, int(columns.max()) + 1)
    return sparse.csr_array((values, (pixels.ravel(), columns)), shape=shape)


def get_rows(values: np.ndarray, width: int, n_rows: int | None = None) -> np.ndarray:
    """the first n_rows rows of width values of values in float64, all that values fills if n_rows is None"""
    n_rows = values.size // width if n_rows is None else n_rows
    return values[: n_rows * width].astype(np.float64).reshape(n_rows, width)


def get_entry_products(u: sparse.csr_array, w: np.ndarray, pixels: np.ndarray, signals: np.ndarray) -> np.ndarray:
    """u_p^T w_i for each pixel p of pixels and column i of w of signals"""
    return np.asarray(u[pixels].multiply(w[:, signals].T).sum(axis=1)).ravel()


def look_up_trace_products(inputs: KernelInputs, signal: int, others: np.ndarray) -> np.ndarray:
    """
    c_s . c~_i for the signal i and each signal s of others: self_products[i] for s = i, else the product of the edge
    (i, s) of the graph of trace_products.wgsl, which must have it
    """
    neighbor_ptr = inputs.before["neighbor_ptr"].astype(np.int64)
    neighbors = inputs.before["neighbors"][neighbor_ptr[signal] : neighbor_ptr[signal + 1]]
    products = np.empty(others.size)
    for k, other in enumerate(others):
        if other == signal:
            products[k] = inputs.before["self_products"][signal]
            continue
        edges = np.flatnonzero(neighbors == other)
        if edges.size != 1:
            raise ValueError(f"the graph of the trace products has no edge ({signal}, {other})")
        products[k] = inputs.before["products"][neighbor_ptr[signal] + edges[0]]
    return products


def get_quadratic_forms(inputs: KernelInputs) -> dict[str, np.ndarray]:
    """
    the epilogue of x_p = u_p^T M_c u_p and y_p = u_p^T s for each pixel p of each cell c, with u_p over the columns of
    U of the cell and M_c the matrix of the cell at gram_ptr[c] (cell_gram.wgsl), in rows of 4 ceil(n_cols / 4) values
    """
    constants = inputs.constants
    n_sum = constants["n_sum"]
    n_cells = constants["n_cells_x"] * constants["n_cells_y"]
    n_cell_pixels = constants["cell_size"] ** 2
    col_ptr = inputs.before["cell_col_ptr"].astype(np.int64)
    gram_ptr = inputs.before["gram_ptr"].astype(np.int64)
    tiles = inputs.before["tiles"].astype(np.float64)
    gram = inputs.before["gram"].astype(np.float64)
    sums = inputs.before["sums"].astype(np.float64)
    pixels = get_cell_pixels(inputs, np.arange(n_cells))
    x = np.empty(n_cells * n_cell_pixels)
    y = np.empty(n_cells * n_cell_pixels)
    for cell in range(n_cells):
        start, end = col_ptr[cell], col_ptr[cell + 1]
        n_cols = end - start
        n_padded = 4 * -(-n_cols // 4)
        tile = tiles[start * n_cell_pixels : end * n_cell_pixels].reshape(n_cols, n_cell_pixels)
        m = gram[gram_ptr[cell] : gram_ptr[cell] + n_cols * n_padded].reshape(n_cols, n_padded)[:, :n_cols]
        x[pixels[cell]] = ((m.T @ tile) * tile).sum(axis=0)
        y[pixels[cell]] = sums[inputs.before["cell_cols"][start:end]] @ tile

    out0 = inputs.before["out0"].astype(np.float64)
    mean = y / n_sum
    if constants["epilogue"] == 0:
        noise_term = float(inputs.before["noise_term"][0])
        out0[: x.size] = np.sqrt(np.maximum(x - n_sum * mean**2 + noise_term, 0))
        out1 = inputs.before["out1"].astype(np.float64)
        out1[: x.size] = mean
        return {"out0": out0, "out1": out1}
    if constants["epilogue"] == 1:
        out0[: x.size] = np.sqrt(np.maximum(x / n_sum - mean**2, 0))
    else:
        out0[: x.size] = np.sqrt(x)
    return {"out0": out0}


def pack_cell_bits(inputs: KernelInputs, above: np.ndarray, n_cells: int) -> np.ndarray:
    """
    [k, n_cells * n_words] the bits of above [p, k] by cell: the first 32 bits of the cell are those of its first 32
    pixels in row-major order, the next 32 bits those of the next 32 pixels
    """
    pixels = get_cell_pixels(inputs, np.arange(n_cells))
    n_words = -(-pixels.shape[1] // 32)
    bits = np.zeros((n_cells, 32 * n_words, above.shape[1]), dtype=np.uint64)
    bits[:, : pixels.shape[1]] = above[pixels]
    bits = bits.reshape(n_cells, n_words, 32, -1) << np.arange(32, dtype=np.uint64)[:, None]
    return bits.sum(axis=2).reshape(n_cells * n_words, -1).T.astype(np.uint32)


def unpack_cell_bits(inputs: KernelInputs, words: np.ndarray, n_cells: int) -> np.ndarray:
    """[p, k] the bits of the first n_cells * n_words words of each row of words [k, row_words] (pack_cell_bits)"""
    pixels = get_cell_pixels(inputs, np.arange(n_cells))
    n_words = -(-pixels.shape[1] // 32)
    bits = (words[:, : n_cells * n_words].reshape(-1, n_cells, n_words, 1) >> np.arange(32, dtype=np.uint32)) & 1
    above = np.zeros((pixels.size, words.shape[0]), dtype=bool)
    above[pixels] = bits.reshape(-1, n_cells, 32 * n_words)[:, :, : pixels.shape[1]].transpose(1, 2, 0)
    return above


def get_standard_image_bitmasks(inputs: KernelInputs) -> dict[str, np.ndarray]:
    """
    the bits of image_i(p) = (u_p^T W_i - m_p s_i) / n_p > threshold for each signal i and pixel p, 0 where n_p is not
    positive or image_i(p) is not finite, s_i the sum of c~_i (stats of standardize.wgsl)
    """
    constants = inputs.constants
    n_signals, w_cols = (int(n) for n in inputs.before["sizes"][:2])
    u = get_spatial_matrix(inputs)
    n_pixels, rank = u.shape
    n_cells = n_pixels // constants["cell_size"] ** 2
    w = get_rows(inputs.before["w"], w_cols, rank)[:, :n_signals]
    mean = inputs.before["mean"][:n_pixels, None].astype(np.float64)
    normalizer = inputs.before["normalizer"][:n_pixels, None].astype(np.float64)
    offsets = mean * get_rows(inputs.before["stats"], 4, n_signals)[:, 2]
    with np.errstate(divide="ignore", invalid="ignore"):
        images = (u @ w - offsets) / normalizer
        # the rounding of the kernel's f32 sums of max_cell_cols products, its subtraction and its division
        error = (constants["max_cell_cols"] + 3) * UNIT_ROUNDOFF * (abs(u) @ abs(w) + abs(offsets)) / normalizer
    above = (normalizer > 0) & np.isfinite(images) & (images > constants["threshold"])
    # a bit whose image value lies within the rounding of the kernel from the threshold can go either way: it is that of
    # the kernel. Every other bit must be that of the reference
    row_words = constants["row_words"]
    captured = unpack_cell_bits(inputs, inputs.after["bits"][: n_signals * row_words].reshape(n_signals, -1), n_cells)
    above = np.where(np.abs(images - constants["threshold"]) <= error, captured, above)

    bits = inputs.before["bits"].copy()
    packed = pack_cell_bits(inputs, above, n_cells)
    bits[: n_signals * row_words].reshape(n_signals, row_words)[:, : packed.shape[1]] = packed
    return {"bits": bits}


def get_standardized_traces(inputs: KernelInputs) -> dict[str, np.ndarray | tuple[np.ndarray, np.ndarray]]:
    """
    c~_i = (c_i - m_i) / ||c_i - m_i|| over the frames, 0 where the norm is 0 and in the padding, the stats (m_i,
    ||c_i - m_i||, sum of c~_i, sum of c_i) and max_abs, max |c_i|, for each signal i, a workgroup each. The scale of
    each stat is the magnitude of its f32 rounding: the sum of |c_i| (over T for the mean), the norm, and for the sum of
    c~_i, about 0, the sum of |c~_i| and T |m_i| / ||c_i - m_i||, the shift of all of c~_i by the rounding of m_i
    """
    n_frames, n4 = inputs.constants["n_frames"], inputs.constants["n4"]
    n_signals = inputs.grid[0]
    c = get_rows(inputs.before["c"], 4 * n4, n_signals)[:, :n_frames]
    sums = c.sum(axis=1)
    mean = sums / n_frames
    norm = np.sqrt(((c - mean[:, None]) ** 2).sum(axis=1))
    c_tilde = np.zeros((n_signals, 4 * n4))
    with np.errstate(divide="ignore", invalid="ignore"):
        c_tilde[:, :n_frames] = np.where(norm[:, None] > 0, (c - mean[:, None]) / norm[:, None], 0)
        mean_shifts = np.where(norm > 0, n_frames * np.abs(mean) / norm, 0)
    magnitudes = np.abs(c).sum(axis=1)

    expected = {name: inputs.before[name].astype(np.float64) for name in ("c_tilde", "stats", "max_abs")}
    expected["c_tilde"][: c_tilde.size] = c_tilde.ravel()
    expected["stats"][: 4 * n_signals] = np.stack([mean, norm, c_tilde.sum(axis=1), sums], axis=1).ravel()
    expected["max_abs"][:n_signals] = np.abs(c).max(axis=1)
    stats_scales = np.ones(expected["stats"].size)
    stats_scales[: 4 * n_signals] = np.stack(
        [magnitudes / n_frames, norm, np.abs(c_tilde).sum(axis=1) + mean_shifts, magnitudes], axis=1
    ).ravel()
    return {**expected, "stats": (expected["stats"], stats_scales)}


def get_residual_pixel_products(inputs: KernelInputs) -> dict[str, np.ndarray]:
    """u_p^T v' of each pixel p, and x_i = u_p^T W'_i of each entry (p, i) of a, at the index of the entry"""
    u = get_spatial_matrix(inputs)
    n_pixels, rank = u.shape
    w = get_rows(inputs.before["w"], int(inputs.before["sizes"][0]), rank)
    uv_sums = inputs.before["uv_sums"].astype(np.float64)
    uv_sums[:n_pixels] = u @ inputs.before["v_sums"][:rank].astype(np.float64)

    pixel_ptr = inputs.before["pixel_ptr"][: n_pixels + 1].astype(np.int64)
    pixels = np.repeat(np.arange(n_pixels), np.diff(pixel_ptr))
    signals = inputs.before["pixel_signals"][: pixels.size]
    x_entries = inputs.before["x_entries"].astype(np.float64)
    x_entries[inputs.before["pixel_entries"][: pixels.size]] = get_entry_products(u, w, pixels, signals)
    return {"uv_sums": uv_sums, "x_entries": x_entries}


def get_residual_pixels(inputs: KernelInputs) -> dict[str, np.ndarray | tuple[np.ndarray, np.ndarray]]:
    """
    the mean_p, norm2_p and normalizer_p of residual_pixels.wgsl for each pixel p, with (m, n, S) of the stats of
    standardize.wgsl, the x_i of the entries of a and u_p^T v' of residual_pixels_x. norm2_p is a sum of terms that
    cancel, up to 140 times larger than itself in the captures: the scale of its f32 rounding is the magnitude of the
    products that it adds, and that of normalizer_p this magnitude / (2 normalizer_p), plus normalizer_p for its square
    root
    """
    n_frames = inputs.constants["n_frames"]
    n_pixels = inputs.grid[0] * inputs.constants["cell_size"] ** 2
    words = inputs.before["sizes"]
    noise_term = float(words[1:2].view(np.float32)[0])
    y = inputs.before["uv_sums"][:n_pixels].astype(np.float64)
    pixel_ptr = inputs.before["pixel_ptr"][: n_pixels + 1].astype(np.int64)
    pixels = np.repeat(np.arange(n_pixels), np.diff(pixel_ptr))
    entries = inputs.before["pixel_entries"][: pixels.size]
    signals = inputs.before["pixel_signals"][: pixels.size]
    a = inputs.before["a_values"][entries].astype(np.float64)
    means, norms, _, sums = get_rows(inputs.before["stats"], 4).T
    x = inputs.before["x_entries"][entries].astype(np.float64)

    mean = y / n_frames - np.bincount(pixels, a * means[signals], minlength=n_pixels)
    a_sum = np.bincount(pixels, a * sums[signals], minlength=n_pixels)
    cross_terms = np.stack([norms[signals] * x, means[signals] * y[pixels]])
    cross = np.bincount(pixels, a * cross_terms.sum(axis=0), minlength=n_pixels)
    quadratic = np.zeros(n_pixels)
    magnitude = np.zeros(n_pixels)
    for p in np.flatnonzero(np.diff(pixel_ptr)):
        pixel_entries = slice(pixel_ptr[p], pixel_ptr[p + 1])
        for a_i, i in zip(a[pixel_entries], signals[pixel_entries]):
            products = look_up_trace_products(inputs, i, signals[pixel_entries])
            terms = np.stack([norms[i] * products, means[i] * sums[signals[pixel_entries]]])
            quadratic[p] += a_i * (a[pixel_entries] @ terms.sum(axis=0))
            magnitude[p] += abs(a_i) * (np.abs(a[pixel_entries]) @ np.abs(terms).sum(axis=0))
    uv_norms2 = inputs.before["uv_norms"][:n_pixels].astype(np.float64) ** 2
    norm2 = -2 * y * mean + 2 * a_sum * mean + n_frames * mean**2 - 2 * cross + quadratic + uv_norms2
    magnitude += 2 * np.abs(y * mean) + n_frames * mean**2 + uv_norms2
    magnitude += 2 * np.bincount(pixels, np.abs(a * sums[signals]), minlength=n_pixels) * np.abs(mean)
    magnitude += 2 * np.bincount(pixels, np.abs(a) * np.abs(cross_terms).sum(axis=0), minlength=n_pixels)
    normalizer = np.sqrt(np.maximum(norm2 + noise_term, 0))
    radicand_magnitude = magnitude + abs(noise_term)
    # a radicand that is not positive gives 0: the scale is the normalizer of a radicand of its magnitude
    normalizer_scales = np.sqrt(radicand_magnitude)
    np.divide(radicand_magnitude, 2 * normalizer, out=normalizer_scales, where=normalizer > 0)
    normalizer_scales += normalizer

    expected = {name: inputs.before[name].astype(np.float64) for name in ("uv_mean", "norm2", "normalizer")}
    scales = {name: np.ones(expected[name].size) for name in ("norm2", "normalizer")}
    expected["uv_mean"][:n_pixels] = y / n_frames
    expected["norm2"][:n_pixels] = norm2
    scales["norm2"][:n_pixels] = magnitude
    expected["normalizer"][:n_pixels] = normalizer
    scales["normalizer"][:n_pixels] = normalizer_scales
    return {
        "uv_mean": expected["uv_mean"],
        "norm2": (expected["norm2"], scales["norm2"]),
        "normalizer": (expected["normalizer"], scales["normalizer"]),
    }


def get_coordinates(inputs: KernelInputs) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """the signal, the pixel and the index of the entry of a of each coordinate of residual_image_values.wgsl"""
    entry_ptr = inputs.before["entry_ptr"][: int(inputs.before["sizes"][0]) + 1].astype(np.int64)
    signals = np.repeat(np.arange(entry_ptr.size - 1), np.diff(entry_ptr))
    return signals, inputs.before["entry_pixels"][: signals.size], inputs.before["a_entries"][: signals.size]


def get_residual_image_products(inputs: KernelInputs) -> dict[str, np.ndarray]:
    """u_p^T W'_i of each coordinate (p, i) where a has no entry"""
    u = get_spatial_matrix(inputs)
    w = get_rows(inputs.before["w"], int(inputs.before["sizes"][1]), u.shape[1])
    signals, pixels, a_entries = get_coordinates(inputs)
    without = a_entries == NO_INDEX
    x_values = inputs.before["x_values"].astype(np.float64)
    x_values[: signals.size][without] = get_entry_products(u, w, pixels[without], signals[without])
    return {"x_values": x_values}


def get_residual_image_values(inputs: KernelInputs) -> dict[str, np.ndarray]:
    """
    the residual correlation image of each signal i at its coordinates p: the support value of the entry of a at
    (p, i) if a has one, else (u_p^T W'_i - sum_s a_ps c_s . c~_i) / normalizer_p, 0 where normalizer_p is 0
    """
    signals, pixels, a_entries = get_coordinates(inputs)
    pixel_ptr = inputs.before["pixel_ptr"].astype(np.int64)
    normalizer = inputs.before["normalizer"].astype(np.float64)
    values = inputs.before["values"].astype(np.float64)
    with_entry = a_entries != NO_INDEX
    values[: signals.size][with_entry] = inputs.before["support_values"][a_entries[with_entry]]
    for e in np.flatnonzero(~with_entry):
        p = pixels[e]
        others = slice(pixel_ptr[p], pixel_ptr[p + 1])
        a = inputs.before["a_values"][inputs.before["pixel_entries"][others]].astype(np.float64)
        a_c = a @ look_up_trace_products(inputs, signals[e], inputs.before["pixel_signals"][others])
        values[e] = (inputs.before["x_values"][e] - a_c) / normalizer[p] if normalizer[p] > 0 else 0
    return {"values": values}


def get_residual_support_values(inputs: KernelInputs) -> dict[str, np.ndarray | tuple[np.ndarray, np.ndarray]]:
    """
    the correlation of c_i with the residual with signal i added back at each entry (p, i) of a, of
    residual_support_values.wgsl, and for each signal (the max of its values, 0 without entries, max |a_i| max |c_i|):
    the scale of the max is that of the values, the scale of the brightness, a product of two inputs, itself
    """
    words = inputs.before["sizes"]
    n_signals = int(words[0])
    noise_term = float(words[1:2].view(np.float32)[0])
    a_ptr = inputs.before["a_ptr"].astype(np.int64)
    pixel_ptr = inputs.before["pixel_ptr"].astype(np.int64)
    a_values = inputs.before["a_values"].astype(np.float64)
    means, norms, tilde_sums, _ = get_rows(inputs.before["stats"], 4).T
    support_values = inputs.before["support_values"].astype(np.float64)
    signal_maxima = get_rows(inputs.before["signal_maxima"], 2)
    for i in range(n_signals):
        entries = np.arange(a_ptr[i], a_ptr[i + 1])
        for e in entries:
            p = inputs.before["a_pixels"][e]
            others = slice(pixel_ptr[p], pixel_ptr[p + 1])
            other_signals = inputs.before["pixel_signals"][others]
            products = look_up_trace_products(inputs, i, other_signals) - means[other_signals] * tilde_sums[i]
            r = inputs.before["x_entries"][e] - a_values[inputs.before["pixel_entries"][others]] @ products
            a_i = a_values[e]
            d2 = inputs.before["norm2"][p] + (a_i * norms[i]) ** 2 + 2 * norms[i] * r * a_i + noise_term
            support_values[e] = (r + a_i * norms[i]) / np.sqrt(d2) if d2 > 0 else 0
        value_max = support_values[entries].max() if entries.size else 0
        a_max = np.abs(a_values[entries]).max() if entries.size else 0
        signal_maxima[i] = value_max, a_max * inputs.before["max_abs"][i]
    maxima_scales = np.ones_like(signal_maxima)
    maxima_scales[:n_signals, 0] = np.abs(support_values[: a_ptr[n_signals]]).max(initial=0)
    maxima_scales[:n_signals, 1] = np.abs(signal_maxima[:n_signals, 1])
    return {"support_values": support_values, "signal_maxima": (signal_maxima, maxima_scales)}


def get_bitmask_overlaps(inputs: KernelInputs) -> dict[str, np.ndarray]:
    """the bits set in the rows of both signals of each pair"""
    n_pairs = int(inputs.before["n_pairs"][0])
    n_row_words = inputs.constants["n_row_words"]
    bits = inputs.before["bits"]
    rows = bits[: bits.size // n_row_words * n_row_words].reshape(-1, n_row_words)
    pairs = inputs.before["pairs"][: 2 * n_pairs].reshape(n_pairs, 2)
    out = inputs.before["out"].copy()
    out[:n_pairs] = np.bitwise_count(rows[pairs[:, 0]] & rows[pairs[:, 1]]).sum(axis=1)
    return {"out": out}


def get_assembled_columns(inputs: KernelInputs) -> dict[str, np.ndarray]:
    """out [n_rows, out_stride]: the columns of x at columns, then the first n_y columns of y, then zeros"""
    x_stride, y_stride, out_stride, n_gathered, n_y = (int(n) for n in inputs.before["sizes"][:5])
    n_rows = inputs.constants["n_rows"]
    rows = np.zeros((n_rows, out_stride))
    rows[:, :n_gathered] = get_rows(inputs.before["x"], x_stride, n_rows)[:, inputs.before["columns"][:n_gathered]]
    if n_y > 0:
        rows[:, n_gathered : n_gathered + n_y] = get_rows(inputs.before["y"], y_stride, n_rows)[:, :n_y]
    out = inputs.before["out"].astype(np.float64)
    out[: rows.size] = rows.ravel()
    return {"out": out}


def get_trace_products(inputs: KernelInputs) -> dict[str, np.ndarray]:
    """c_s . c~_i for each edge (i, s) of the graph, and c_i . c~_i if compute_self_products"""
    n_signals = int(inputs.before["n_signals"][0])
    length = 4 * inputs.constants["n4"]
    c = get_rows(inputs.before["c"], length)
    c_tilde = get_rows(inputs.before["c_tilde"], length)
    neighbor_ptr = inputs.before["neighbor_ptr"][: n_signals + 1].astype(np.int64)
    signals = np.repeat(np.arange(n_signals), np.diff(neighbor_ptr))
    neighbors = inputs.before["neighbors"][: signals.size]
    expected = {"products": inputs.before["products"].astype(np.float64)}
    expected["products"][: signals.size] = (c[neighbors] * c_tilde[signals]).sum(axis=1)
    if inputs.constants["compute_self_products"]:
        expected["self_products"] = inputs.before["self_products"].astype(np.float64)
        expected["self_products"][:n_signals] = (c[:n_signals] * c_tilde[:n_signals]).sum(axis=1)
    return expected


def get_rank_1_nmf_fits(inputs: KernelInputs) -> dict[str, np.ndarray]:
    """masknmf's rank_1_NMF_fit of the members of each component: s and its mask over its union pixels, t"""
    n_frames, n4 = inputs.constants["n_frames"], inputs.constants["n4"]
    member_ptr, union_ptr, entry_ptr = (
        inputs.before[name].astype(np.int64) for name in ("member_ptr", "union_ptr", "entry_ptr")
    )
    c = get_rows(inputs.before["c"], 4 * n4)
    expected = {name: inputs.before[name].astype(np.float64) for name in ("s", "mask", "t_out")}
    t_out = expected["t_out"][: inputs.grid[0] * 4 * n4].reshape(-1, 4 * n4)
    # masknmf creates its first vectors in the default dtype
    default_dtype = torch.get_default_dtype()
    torch.set_default_dtype(torch.float64)
    try:
        for g in range(inputs.grid[0]):
            members = inputs.before["members"][member_ptr[g] : member_ptr[g + 1]].astype(np.int64)
            union = slice(union_ptr[g], union_ptr[g + 1])
            n_union = union.stop - union.start
            entries = inputs.before["entries"][entry_ptr[g] : entry_ptr[g] + n_union * members.size]
            entries = entries.reshape(n_union, members.size)
            rows, cols = np.nonzero(entries != NO_INDEX)
            a = np.zeros((n_union, members.size))
            a[rows, cols] = inputs.before["a_values"][entries[rows, cols]]
            a_merge = torch.from_numpy(a).to_sparse()
            spatial, temporal = rank_1_NMF_fit(a_merge, torch.from_numpy(c[members, :n_frames].T.copy()))
            expected["s"][union] = spatial[:, 0].numpy()
            expected["mask"][union] = a.mean(axis=1) > 0
            t_out[g] = 0
            t_out[g, :n_frames] = temporal[:, 0].numpy()
    finally:
        torch.set_default_dtype(default_dtype)
    return expected


def get_scattered_values(inputs: KernelInputs) -> dict[str, np.ndarray]:
    """out[indices[i]] = x[i] for each i < n whose index is not no_index"""
    n = int(inputs.before["sizes"][0])
    indices = inputs.before["indices"][:n]
    targets = indices != NO_INDEX
    out = inputs.before["out"].copy()
    out[indices[targets]] = inputs.before["x"][:n][targets]
    return {"out": out}


def get_image_view(values: np.ndarray, width: int) -> View:
    """the rows of width values that values fills, as an image"""
    return View("image", (values.size // width, width))


def get_lines_view(values: np.ndarray, length: int) -> View:
    """the lines of length values that values fills"""
    return View("lines", (values.size // length, length))


def get_tiles_view(inputs: KernelInputs) -> View:
    """the tile columns of U, an image of a cell each"""
    cell_size = inputs.constants["cell_size"]
    return View("images", (int(inputs.before["cell_col_ptr"][-1]), cell_size, cell_size))


def get_width(inputs: KernelInputs) -> int:
    """the width of the field of view"""
    return inputs.constants["n_cells_x"] * inputs.constants["cell_size"]


def get_quadratic_form_views(inputs: KernelInputs) -> dict[str, View]:
    views = {
        "tiles": get_tiles_view(inputs),
        "out0": get_image_view(inputs.before["out0"], get_width(inputs)),
        "noise_term": View("values", (4,)),
    }
    if inputs.constants["epilogue"] == 0:
        views["out1"] = get_image_view(inputs.before["out1"], get_width(inputs))
    return views


def get_standard_image_bitmask_views(inputs: KernelInputs) -> dict[str, View]:
    width = get_width(inputs)
    return {
        "tiles": get_tiles_view(inputs),
        "w": get_image_view(inputs.before["w"], int(inputs.before["sizes"][1])),
        "mean": get_image_view(inputs.before["mean"], width),
        "normalizer": get_image_view(inputs.before["normalizer"], width),
        "stats": get_image_view(inputs.before["stats"], 4),
        "bits": get_image_view(inputs.before["bits"], inputs.constants["row_words"]),
        "sizes": View("values", (4,)),
    }


def get_standardized_trace_views(inputs: KernelInputs) -> dict[str, View]:
    length = 4 * inputs.constants["n4"]
    return {
        "c": get_lines_view(inputs.before["c"], length),
        "c_tilde": get_lines_view(inputs.before["c_tilde"], length),
        "stats": get_image_view(inputs.before["stats"], 4),
    }


def get_residual_pixel_views(inputs: KernelInputs) -> dict[str, View]:
    width = get_width(inputs)
    images = ("uv_sums", "uv_mean", "normalizer", "norm2", "uv_norms")
    views = {name: get_image_view(inputs.before[name], width) for name in images if name in inputs.before}
    if "tiles" in inputs.before:
        views["tiles"] = get_tiles_view(inputs)
        views["w"] = get_image_view(inputs.before["w"], int(inputs.before["sizes"][0]))
    if "stats" in inputs.before:
        views["stats"] = get_image_view(inputs.before["stats"], 4)
    views["sizes"] = View("values", (4,))
    return views


def get_residual_image_value_views(inputs: KernelInputs) -> dict[str, View]:
    views = {"sizes": View("values", (4,))}
    if "tiles" in inputs.before:
        views["tiles"] = get_tiles_view(inputs)
        views["w"] = get_image_view(inputs.before["w"], int(inputs.before["sizes"][1]))
    if "normalizer" in inputs.before:
        views["normalizer"] = get_image_view(inputs.before["normalizer"], get_width(inputs))
    return views


def get_residual_support_value_views(inputs: KernelInputs) -> dict[str, View]:
    return {
        "stats": get_image_view(inputs.before["stats"], 4),
        "signal_maxima": get_image_view(inputs.before["signal_maxima"], 2),
        "sizes": View("values", (4,)),
    }


def get_bitmask_overlap_views(inputs: KernelInputs) -> dict[str, View]:
    return {
        "bits": get_image_view(inputs.before["bits"], inputs.constants["n_row_words"]),
        "pairs": get_image_view(inputs.before["pairs"], 2),
        "n_pairs": View("values", (4,)),
    }


def get_assembled_column_views(inputs: KernelInputs) -> dict[str, View]:
    x_stride, y_stride, out_stride = (int(n) for n in inputs.before["sizes"][:3])
    views = {
        "x": get_image_view(inputs.before["x"], x_stride),
        "out": get_image_view(inputs.before["out"], out_stride),
        "sizes": View("values", (8,)),
    }
    if y_stride > 0:
        views["y"] = get_image_view(inputs.before["y"], y_stride)
    return views


def get_trace_product_views(inputs: KernelInputs) -> dict[str, View]:
    length = 4 * inputs.constants["n4"]
    return {
        "c": get_lines_view(inputs.before["c"], length),
        "c_tilde": get_lines_view(inputs.before["c_tilde"], length),
        "n_signals": View("values", (4,)),
    }


def get_rank_1_nmf_fit_views(inputs: KernelInputs) -> dict[str, View]:
    length = 4 * inputs.constants["n4"]
    return {
        "c": get_lines_view(inputs.before["c"], length),
        "t_out": get_lines_view(inputs.before["t_out"], length),
    }


def get_scattered_value_views(inputs: KernelInputs) -> dict[str, View]:
    return {"sizes": View("values", (4,))}


REFERENCES = {
    "cell_quadratic_form.cell_quadratic_form": Reference(get_quadratic_forms, 1e-6),
    "standard_image_bitmasks.standard_image_bitmasks": Reference(get_standard_image_bitmasks, 0),
    "standardize.standardize": Reference(get_standardized_traces, 1e-6),
    "residual_pixels.residual_pixels_x": Reference(get_residual_pixel_products, 1e-6),
    "residual_pixels.residual_pixels": Reference(get_residual_pixels, 1e-6),
    "residual_image_values.residual_image_values_x": Reference(get_residual_image_products, 1e-6),
    "residual_image_values.residual_image_values": Reference(get_residual_image_values, 1e-6),
    "residual_support_values.residual_support_values": Reference(get_residual_support_values, 1e-6),
    "bitmask_overlaps.bitmask_overlaps": Reference(get_bitmask_overlaps, 0),
    "assemble_columns.assemble_columns": Reference(get_assembled_columns, 0),
    "trace_products.trace_products": Reference(get_trace_products, 1e-6),
    "rank_1_nmf_fit.rank_1_nmf_fit": Reference(get_rank_1_nmf_fits, 1e-6),
    "scatter.scatter": Reference(get_scattered_values, 0),
}
VIEWS = {
    "cell_quadratic_form.cell_quadratic_form": get_quadratic_form_views,
    "standard_image_bitmasks.standard_image_bitmasks": get_standard_image_bitmask_views,
    "standardize.standardize": get_standardized_trace_views,
    "residual_pixels.residual_pixels_x": get_residual_pixel_views,
    "residual_pixels.residual_pixels": get_residual_pixel_views,
    "residual_image_values.residual_image_values_x": get_residual_image_value_views,
    "residual_image_values.residual_image_values": get_residual_image_value_views,
    "residual_support_values.residual_support_values": get_residual_support_value_views,
    "bitmask_overlaps.bitmask_overlaps": get_bitmask_overlap_views,
    "assemble_columns.assemble_columns": get_assembled_column_views,
    "trace_products.trace_products": get_trace_product_views,
    "rank_1_nmf_fit.rank_1_nmf_fit": get_rank_1_nmf_fit_views,
    "scatter.scatter": get_scattered_value_views,
}
