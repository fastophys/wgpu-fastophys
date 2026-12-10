"""
The references and the views of the kernels of the ring model of the background (demix/_background.py), of the sums
of the spatial footprints (demix/_demixer.py), and of the frames of the demixing view (demix/_viz.py).
"""

import numpy as np
import scipy.sparse
from masknmf.demixing.background_estimation import RingModel

from references.common import KernelInputs, Reference, View
from references.local_correlation import get_cell_pixels, multiply_a, multiply_u, reshape_rows


def get_a_spmm_t(inputs: KernelInputs) -> dict[str, np.ndarray]:
    """out[i, j] = the sum over the entries e of signal i of a_values[e] x[j, a_pixels[e]]: a^T x^T"""
    before = inputs.before
    n_pixels, n_j = inputs.constants["n_pixels"], inputs.constants["n_j"]
    n_signals = int(before["n_signals"][0])
    a_ptr = before["a_ptr"][: n_signals + 1].astype(np.int64)
    a_values = before["a_values"].view(np.float32)[: a_ptr[-1]].astype(np.float64)
    a_t = scipy.sparse.csr_matrix((a_values, before["a_pixels"][: a_ptr[-1]], a_ptr), shape=(n_signals, n_pixels))
    x = reshape_rows(before["x"].view(np.float32), n_pixels)[:n_j].astype(np.float64)
    out = before["out"].astype(np.float64)
    out[: n_signals * n_j] = (a_t @ x.T).ravel()
    return {"out": out}


def get_a_spmm_t_views(inputs: KernelInputs) -> dict[str, View]:
    n_pixels, n_j = inputs.constants["n_pixels"], inputs.constants["n_j"]
    n_signals = int(inputs.before["n_signals"][0])
    if n_j == 1:
        return {"x": View("line", (n_pixels,)), "out": View("line", (n_signals,)), "n_signals": View("values", (4,))}
    return {
        "x": View("lines", (n_j, n_pixels)),
        "out": View("image", (n_signals, n_j)),
        "n_signals": View("values", (4,)),
    }


def get_a_spmv(inputs: KernelInputs) -> dict[str, np.ndarray]:
    """out[p] = x[p] - the sum over the entries of a at p of a_ps sums[s] / n_frames: x minus a times the trace means"""
    before = inputs.before
    n_pixels, n_frames = inputs.constants["n_pixels"], inputs.constants["n_frames"]
    means = before["sums"].view(np.float32).astype(np.float64)[:, None] / n_frames
    a_view = (before[name] for name in ("pixel_ptr", "pixel_entries", "pixel_signals"))
    a_means = multiply_a(*a_view, before["a_values"].view(np.float32), np.arange(n_pixels), means)[:, 0]
    out = before["out"].astype(np.float64)
    out[:n_pixels] = before["x"].view(np.float32)[:n_pixels] - a_means
    return {"out": out}


def get_a_spmv_views(inputs: KernelInputs) -> dict[str, View]:
    n_pixels = inputs.constants["n_pixels"]
    return {"x": View("line", (n_pixels,)), "out": View("line", (n_pixels,))}


def get_a_downsample(inputs: KernelInputs) -> dict[str, np.ndarray]:
    """
    values[q] = scale times the sum of a_values[entries[e]] over e in entry_ptr[q]:entry_ptr[q + 1], for the n_pairs
    (bin, signal) pairs q: masknmf's downsample_sparse of a, negated for a scale of -1 / factor^2
    """
    before = inputs.before
    n_pairs = int(before["n_pairs"][0])
    entry_ptr = before["entry_ptr"][: n_pairs + 1].astype(np.int64)
    entries = before["entries"][entry_ptr[0] : entry_ptr[-1]]
    a_values = before["a_values"].view(np.float32)[entries].astype(np.float64)
    pairs = np.repeat(np.arange(n_pairs), np.diff(entry_ptr))
    values = before["values"].astype(np.float64)
    values[:n_pairs] = inputs.constants["scale"] * np.bincount(pairs, weights=a_values, minlength=n_pairs)
    return {"values": values}


def get_a_downsample_views(inputs: KernelInputs) -> dict[str, View]:
    return {"values": View("line", (int(inputs.before["n_pairs"][0]),)), "n_pairs": View("values", (4,))}


def get_ring_weights(inputs: KernelInputs) -> dict[str, np.ndarray]:
    """
    weights[p] = sum_j wx[j, p] x[j, p] / sum_j wx[j, p]^2, 0 where the denominator is 0: masknmf's weights of
    lowrank_ring_update
    """
    before = inputs.before
    n_pixels, n_j = inputs.constants["n_pixels"], inputs.constants["n_j"]
    x = reshape_rows(before["x"].view(np.float32), n_pixels)[:n_j].astype(np.float64)
    wx = reshape_rows(before["wx"].view(np.float32), n_pixels)[:n_j].astype(np.float64)
    numerator = (wx * x).sum(axis=0)
    denominator = (wx * wx).sum(axis=0)
    weights = before["weights"].astype(np.float64)
    weights[:n_pixels] = np.divide(numerator, denominator, out=np.zeros(n_pixels), where=denominator != 0)
    return {"weights": weights}


def get_ring_weights_views(inputs: KernelInputs) -> dict[str, View]:
    n_pixels, n_j = inputs.constants["n_pixels"], inputs.constants["n_j"]
    return {
        "x": View("lines", (n_j, n_pixels)),
        "wx": View("lines", (n_j, n_pixels)),
        "weights": View("line", (n_pixels,)),
    }


def get_ring(inputs: KernelInputs) -> dict[str, np.ndarray]:
    """
    wx[j] = the sum of the image x[j] over the ring of masknmf's RingModel around each pixel, with unit weights and
    support, 0 outside the field of view, for the images j of workgroup z
    """
    height, width = inputs.constants["height"], inputs.constants["width"]
    radius = inputs.dispatch.kernel["generator"]["radius"]
    n_images = inputs.grid[2]
    ring = RingModel(height, width, radius).kernel.numpy()
    x = reshape_rows(inputs.before["x"].view(np.float32), height * width)[:n_images]
    padded = np.pad(x.reshape(n_images, height, width).astype(np.float64), ((0, 0), (radius, radius), (radius, radius)))
    sums = np.zeros((n_images, height, width))
    for dy, dx in np.argwhere(ring):
        sums += padded[:, dy : dy + height, dx : dx + width]
    wx = inputs.before["wx"].astype(np.float64)
    wx[: sums.size] = sums.ravel()
    return {"wx": wx}


def get_ring_views(inputs: KernelInputs) -> dict[str, View]:
    shape = (inputs.grid[2], inputs.constants["height"], inputs.constants["width"])
    return {"x": View("images", shape), "wx": View("images", shape)}


def get_cell_spmm_t(inputs: KernelInputs) -> dict[str, np.ndarray]:
    """
    partial[c, j] = the sum over the pixels p of the cell of tile column c of U[p, col(c)] scale[p] x[j, p], U in a
    dense tile per cell (compress/_buffers.py)
    """
    constants, before = inputs.constants, inputs.before
    cell_size, n_cells_x, n_j = constants["cell_size"], constants["n_cells_x"], constants["n_j"]
    n_cells = n_cells_x * constants["n_cells_y"]
    n_cell_pixels = cell_size**2
    cell_col_ptr = before["cell_col_ptr"][: n_cells + 1].astype(np.int64)
    tiles = before["tiles"].view(np.float32)
    pixels = get_cell_pixels(cell_size, n_cells_x, np.arange(n_cells))
    x = reshape_rows(before["x"].view(np.float32), pixels.size)[:n_j].astype(np.float64)
    scale = before["scale"].view(np.float32)[: pixels.size].astype(np.float64)
    partial = before["partial"].astype(np.float64)
    rows = partial[: cell_col_ptr[-1] * n_j].reshape(-1, n_j)
    for cell in range(n_cells):
        start, end = cell_col_ptr[cell], cell_col_ptr[cell + 1]
        tile = tiles[start * n_cell_pixels : end * n_cell_pixels].reshape(end - start, n_cell_pixels)
        rows[start:end] = (tile * scale[pixels[cell]]) @ x[:, pixels[cell]].T
    return {"partial": partial}


def get_cell_spmm_t_views(inputs: KernelInputs) -> dict[str, View]:
    constants = inputs.constants
    cell_size, n_j = constants["cell_size"], constants["n_j"]
    height, width = constants["n_cells_y"] * cell_size, constants["n_cells_x"] * cell_size
    n_tile_cols = int(inputs.before["cell_col_ptr"][constants["n_cells_x"] * constants["n_cells_y"]])
    return {
        "x": View("images", (n_j, height, width)),
        "scale": View("image", (height, width)),
        "partial": View("image", (n_tile_cols, n_j)),
    }


def get_ring_frame(inputs: KernelInputs) -> dict[str, np.ndarray]:
    """x[k] = q0[k] q1[:, t], the ring term of the frame t on the columns k of U"""
    before = inputs.before
    rank = inputs.constants["rank"]
    t, ring_rank4 = (int(word) for word in before["frame"][:2])
    q0 = before["q0"].view(np.float32)[: rank * 4 * ring_rank4].reshape(rank, 4 * ring_rank4).astype(np.float64)
    q1_t = reshape_rows(before["q1_t"].view(np.float32), 4 * ring_rank4)[t].astype(np.float64)
    x = before["x"].astype(np.float64)
    x[:rank] = q0 @ q1_t
    return {"x": x}


def get_ring_frame_views(inputs: KernelInputs) -> dict[str, View]:
    rank = inputs.constants["rank"]
    ring_rank4 = int(inputs.before["frame"][1])
    return {
        "q0": View("image", (rank, 4 * ring_rank4)),
        "q1_t": View("image", (inputs.before["q1_t"].size // (4 * ring_rank4), 4 * ring_rank4)),
        "frame": View("values", (2,)),
        "x": View("line", (rank,)),
    }


def get_demixing_frames(inputs: KernelInputs) -> dict[str, np.ndarray]:
    """
    frame t of masknmf's PMD, AC and residual arrays: U V[:, t], a c[t] and U V[:, t] - U x - a c[t] - b, with x the
    ring term of the frame on the columns of U (ring_frame.wgsl)
    """
    constants, before = inputs.constants, inputs.before
    cell_size, n_cells_x, n_frames_padded = constants["cell_size"], constants["n_cells_x"], constants["n_frames_padded"]
    cells = np.arange(n_cells_x * inputs.grid[1])
    t = int(before["t"][0])
    v = reshape_rows(before["temporal_compressed"].view(np.float32), n_frames_padded)[:, t]
    columns = np.stack([v, before["x"].view(np.float32)[: v.size]], axis=1).astype(np.float64)
    tiles = before["tiles"].view(np.float32)
    products = multiply_u(before["cell_col_ptr"], before["cell_cols"], tiles, cell_size**2, cells, columns)
    pixels = get_cell_pixels(cell_size, n_cells_x, cells).ravel()
    uv, ux = np.empty(pixels.size), np.empty(pixels.size)
    uv[pixels], ux[pixels] = products.reshape(-1, 2).T
    c = reshape_rows(before["temporal_demixed"].view(np.float32), n_frames_padded)[:, t : t + 1].astype(np.float64)
    a_view = (before[name] for name in ("pixel_ptr", "pixel_entries", "pixel_signals"))
    ac = multiply_a(*a_view, before["a_values"].view(np.float32), np.arange(pixels.size), c)[:, 0]
    residual = uv - ux - ac - before["b"].view(np.float32)[: pixels.size]
    return {"pmd_texture": uv, "ac_texture": ac, "residual_texture": residual}


def get_demixing_frames_views(inputs: KernelInputs) -> dict[str, View]:
    constants = inputs.constants
    n_frames_padded = constants["n_frames_padded"]
    rank = inputs.before["temporal_compressed"].size // n_frames_padded
    shape = (inputs.grid[1] * constants["cell_size"], constants["n_cells_x"] * constants["cell_size"])
    return {
        "temporal_compressed": View("lines", (rank, n_frames_padded)),
        "t": View("values", (1,)),
        "x": View("line", (rank,)),
        "b": View("image", shape),
        "pmd_texture": View("image", shape),
        "ac_texture": View("image", shape),
        "residual_texture": View("image", shape),
    }


REFERENCES = {
    "a_spmm_t.a_spmm_t": Reference(get_a_spmm_t, 1e-6),
    "a_spmv.a_spmv": Reference(get_a_spmv, 1e-6),
    "a_downsample.a_downsample": Reference(get_a_downsample, 1e-6),
    # the sums of the numerators cancel: 1.04e-6 in the set "full" of the 2p crop
    "ring_weights.ring_weights": Reference(get_ring_weights, 1e-5),
    "generated.ring": Reference(get_ring, 1e-6),
    "cell_spmm_t.cell_spmm_t": Reference(get_cell_spmm_t, 1e-6),
    "ring_frame.ring_frame": Reference(get_ring_frame, 1e-6),
    "demixing_frames.demixing_frames": Reference(get_demixing_frames, 1e-6),
}
VIEWS = {
    "a_spmm_t.a_spmm_t": get_a_spmm_t_views,
    "a_spmv.a_spmv": get_a_spmv_views,
    "a_downsample.a_downsample": get_a_downsample_views,
    "ring_weights.ring_weights": get_ring_weights_views,
    "generated.ring": get_ring_views,
    "cell_spmm_t.cell_spmm_t": get_cell_spmm_t_views,
    "ring_frame.ring_frame": get_ring_frame_views,
    "demixing_frames.demixing_frames": get_demixing_frames_views,
}
