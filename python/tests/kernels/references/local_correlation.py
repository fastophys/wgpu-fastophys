"""
The references and the views of the kernels of the local correlation image (demix/_local_correlation.py) and of the
local peaks of the superpixels.
"""

import numpy as np
import scipy.sparse
import torch
from masknmf.demixing.signal_demixer import find_local_peaks_2d

from references.common import KernelInputs, Reference, View

# the signs of trace_statistics.wgsl and neighbor_correlations.wgsl: the frames above the median, or below it
POSITIVE, NEGATIVE = 1, 2
# the square root of the sum of squares below which the normalizer of a trace is 0, masknmf's tol
NORMALIZER_TOLERANCE = 1e-6


def reshape_rows(values: np.ndarray, length: int) -> np.ndarray:
    """the rows of length values of a flat buffer, without the padding of its last 16 bytes"""
    return values[: values.size // length * length].reshape(-1, length)


def get_cell_pixels(cell_size: int, n_cells_x: int, cells: np.ndarray) -> np.ndarray:
    """[cells, cell_size^2] the pixels of cells, row-major in the field of view and in each cell"""
    width = n_cells_x * cell_size
    rows, cols = np.divmod(np.arange(cell_size * cell_size), cell_size)
    first_rows = cells // n_cells_x * cell_size
    first_cols = cells % n_cells_x * cell_size
    return (first_rows[:, None] + rows) * width + first_cols[:, None] + cols


def multiply_u(
    cell_col_ptr: np.ndarray, cell_cols: np.ndarray, tiles: np.ndarray, n_cell_pixels: int, cells, values: np.ndarray
) -> np.ndarray:
    """
    [cells, n_cell_pixels, m] U values at the pixels of cells for values [rank, m], U in a dense tile per cell
    (compress/_buffers.py): the tile columns of a cell, n_cell_pixels values each, and their columns of U in cell_cols
    """
    products = np.empty((len(cells), n_cell_pixels, values.shape[1]))
    for i, cell in enumerate(cells):
        start, end = int(cell_col_ptr[cell]), int(cell_col_ptr[cell + 1])
        tile = tiles[start * n_cell_pixels : end * n_cell_pixels].reshape(end - start, n_cell_pixels)
        products[i] = tile.T.astype(np.float64) @ values[cell_cols[start:end]]
    return products


def multiply_a(
    pixel_ptr: np.ndarray,
    pixel_entries: np.ndarray,
    pixel_signals: np.ndarray,
    a_values: np.ndarray,
    pixels: np.ndarray,
    values: np.ndarray,
) -> np.ndarray:
    """[pixels, m] a values at pixels for values [n_signals, m], from the pixel-major view of a (_buffers.py)"""
    starts = pixel_ptr[pixels].astype(np.int64)
    counts = pixel_ptr[pixels + 1].astype(np.int64) - starts
    entries = np.repeat(starts - np.cumsum(counts) + counts, counts) + np.arange(counts.sum())
    rows = np.repeat(np.arange(len(pixels)), counts)
    a = scipy.sparse.csr_matrix(
        (a_values[pixel_entries[entries]].astype(np.float64), (rows, pixel_signals[entries])),
        shape=(len(pixels), values.shape[0]),
    )
    return a @ values


def get_residual_traces(inputs: KernelInputs) -> dict[str, np.ndarray]:
    """traces[q, t] = u_p^T V'[:, t] - sum_s a_ps c_s(t) for the pixels p of the band, q their index in the band"""
    constants, before = inputs.constants, inputs.before
    cell_size, n_cells_x, n4 = constants["cell_size"], constants["n_cells_x"], constants["n4"]
    band = int(before["band"][0])
    width = n_cells_x * cell_size
    cells = band * n_cells_x + np.arange(n_cells_x)
    v = reshape_rows(before["v"].view(np.float32), 4 * n4).astype(np.float64)
    tiles = before["tiles"].view(np.float32)
    uv = multiply_u(before["cell_col_ptr"], before["cell_cols"], tiles, cell_size**2, cells, v)
    pixels = get_cell_pixels(cell_size, n_cells_x, cells).ravel()
    c = reshape_rows(before["c"].view(np.float32), 4 * n4).astype(np.float64)
    a_view = (before[name] for name in ("pixel_ptr", "pixel_entries", "pixel_signals"))
    ac = multiply_a(*a_view, before["a_values"].view(np.float32), pixels, c)
    traces = before["traces"].astype(np.float64)
    reshape_rows(traces, 4 * n4)[pixels - band * cell_size * width] = uv.reshape(-1, 4 * n4) - ac
    return {"traces": traces}


def get_residual_traces_views(inputs: KernelInputs) -> dict[str, View]:
    constants = inputs.constants
    n4 = constants["n4"]
    n_band_pixels = constants["n_cells_x"] * constants["cell_size"] ** 2
    return {
        "v": View("lines", (inputs.before["v"].size // (4 * n4), 4 * n4)),
        "c": View("lines", (inputs.before["c"].size // (4 * n4), 4 * n4)),
        "traces": View("lines", (n_band_pixels, 4 * n4)),
        "band": View("values", (4,)),
    }


def get_subtract_ring(inputs: KernelInputs) -> dict[str, np.ndarray]:
    """out = V - q0 q1"""
    constants, before = inputs.constants, inputs.before
    rank, n4, ring_rank_padded = constants["rank"], constants["n4"], constants["ring_rank_padded"]
    v = before["v"][: rank * 4 * n4].reshape(rank, 4 * n4).astype(np.float64)
    q0 = before["q0"][: rank * ring_rank_padded].reshape(rank, ring_rank_padded).astype(np.float64)
    q1 = before["q1"][: ring_rank_padded * 4 * n4].reshape(ring_rank_padded, 4 * n4).astype(np.float64)
    out = before["out"].astype(np.float64)
    out[: rank * 4 * n4] = (v - q0 @ q1).ravel()
    return {"out": out}


def get_subtract_ring_views(inputs: KernelInputs) -> dict[str, View]:
    constants = inputs.constants
    rank, n4, ring_rank_padded = constants["rank"], constants["n4"], constants["ring_rank_padded"]
    return {
        "v": View("lines", (rank, 4 * n4)),
        "q0": View("image", (rank, ring_rank_padded)),
        "q1": View("lines", (ring_rank_padded, 4 * n4)),
        "out": View("lines", (rank, 4 * n4)),
    }


def get_kept_frames(traces: np.ndarray, median: np.ndarray, threshold: np.ndarray, sign: int) -> np.ndarray:
    """
    the frames of each trace r of traces [n, T] that masknmf's threshold_data_inplace keeps: |r - m| >= threshold, and
    r > m or r < m for the signs positive and negative, |r - m| in float32 as in masknmf
    """
    keep = np.abs(traces - median[:, None]) >= threshold[:, None]
    if sign == POSITIVE:
        keep &= traces > median[:, None]
    elif sign == NEGATIVE:
        keep &= traces < median[:, None]
    return keep


def get_trace_statistics(inputs: KernelInputs) -> dict[str, np.ndarray]:
    """
    stats[q] = (m, threshold, mean, inv) of each trace r: m and MAD the lower medians of r and |r - m| (torch.median),
    threshold = mad_threshold MAD, the frames of get_kept_frames, their mean and inv = 1 / sqrt(sum of their
    (r - mean)^2 + noise_term), 0 below masknmf's tol (neighbor_correlations); all frames for a mad_threshold of 0
    """
    constants, before = inputs.constants, inputs.before
    n4, n_frames = constants["n4"], constants["n_frames"]
    mad_threshold = np.float32(constants["mad_threshold"])
    n_traces = int(before["sizes"][0])
    noise_term = float(before["sizes"][1:2].view(np.float32)[0])
    traces = reshape_rows(before["traces"].view(np.float32), 4 * n4)[:n_traces, :n_frames]
    median = threshold = np.zeros(n_traces, dtype=np.float32)
    keep = np.ones(traces.shape, dtype=bool)
    if mad_threshold != 0:
        k = (n_frames - 1) // 2
        median = np.partition(traces, k, axis=1)[:, k]
        threshold = np.partition(np.abs(traces - median[:, None]), k, axis=1)[:, k] * mad_threshold
        keep = get_kept_frames(traces, median, threshold, constants["sign"])
    n_kept = keep.sum(axis=1)
    sums = np.where(keep, traces.astype(np.float64), 0.0).sum(axis=1)
    mean = np.divide(sums, n_kept, out=np.zeros(n_traces), where=n_kept > 0)
    squares = np.where(keep, (traces - mean[:, None]) ** 2, 0.0).sum(axis=1)
    divisor = np.sqrt(squares + noise_term)
    inv = np.divide(1.0, divisor, out=np.zeros(n_traces), where=divisor >= NORMALIZER_TOLERANCE)
    stats = before["stats"].astype(np.float64)
    reshape_rows(stats, 4)[:n_traces] = np.stack([median, threshold, mean, inv], axis=1)
    return {"stats": stats}


def get_trace_statistics_views(inputs: KernelInputs) -> dict[str, View]:
    n_traces = int(inputs.before["sizes"][0])
    n4 = inputs.constants["n4"]
    return {
        "traces": View("lines", (n_traces, 4 * n4)),
        "stats": View("image", (n_traces, 4)),
        "sizes": View("values", (4,)),
    }


def normalize_traces(traces: np.ndarray, stats: np.ndarray, n_frames: int, sign: int) -> np.ndarray:
    """
    [n, T] y = (r - mean) inv on the frames of get_kept_frames of each trace r of traces with its stats
    (m, threshold, mean, inv), 0 on the other frames and beyond the frames of the movie
    """
    median, threshold, mean, inv = stats.T
    frames = traces[:, :n_frames]
    keep = get_kept_frames(frames, median, threshold, sign)
    y = np.zeros(traces.shape)
    y[:, :n_frames] = np.where(keep, (frames - mean[:, None].astype(np.float64)) * inv[:, None], 0.0)
    return y


def get_neighbor_correlations(inputs: KernelInputs) -> dict[str, np.ndarray]:
    """
    partial[g, p] = the sums over the frames of group g of y_p y_q for the neighbors q of p to the left, above, above
    left and above right (normalize_traces), 0 outside the field of view, for the pixels p of the band; the row above
    the band from carry_traces and carry_stats
    """
    constants, before = inputs.constants, inputs.before
    cell_size, n_cells_x, n4 = constants["cell_size"], constants["n_cells_x"], constants["n4"]
    n_frames, group4, sign = constants["n_frames"], constants["group4"], constants["sign"]
    band, has_row_above = (int(word) for word in before["band"][:2])
    width = n_cells_x * cell_size
    n_pixels = width * constants["n_cells_y"] * cell_size
    n_groups = inputs.grid[0]

    # y of the band, of the row above it in row 0 and of the columns beside it, 0 outside the field of view
    y = np.zeros((cell_size + 1, width + 2, 4 * n4))
    traces = reshape_rows(before["traces"].view(np.float32), 4 * n4)[: cell_size * width]
    stats = reshape_rows(before["stats"].view(np.float32), 4)[: cell_size * width]
    y[1:, 1:-1] = normalize_traces(traces, stats, n_frames, sign).reshape(cell_size, width, 4 * n4)
    if has_row_above:
        carry_traces = reshape_rows(before["carry_traces"].view(np.float32), 4 * n4)[:width]
        carry_stats = reshape_rows(before["carry_stats"].view(np.float32), 4)[:width]
        y[0, 1:-1] = normalize_traces(carry_traces, carry_stats, n_frames, sign)
    center = y[1:, 1:-1]
    neighbors = (y[1:, :-2], y[:-1, 1:-1], y[:-1, :-2], y[:-1, 2:])

    partial = before["partial"].astype(np.float64)
    groups = reshape_rows(partial, 4)[: n_groups * n_pixels].reshape(n_groups, n_pixels, 4)
    first_pixel = band * cell_size * width
    for g in range(n_groups):
        frames = slice(4 * g * group4, 4 * min((g + 1) * group4, n4))
        sums = [np.sum(center[..., frames] * neighbor[..., frames], axis=-1) for neighbor in neighbors]
        groups[g, first_pixel : first_pixel + cell_size * width] = np.stack(sums, axis=-1).reshape(-1, 4)
    return {"partial": partial}


def get_neighbor_correlations_views(inputs: KernelInputs) -> dict[str, View]:
    constants = inputs.constants
    cell_size, n4 = constants["cell_size"], constants["n4"]
    width = constants["n_cells_x"] * cell_size
    height = constants["n_cells_y"] * cell_size
    return {
        "traces": View("lines", (cell_size * width, 4 * n4)),
        "carry_traces": View("lines", (width, 4 * n4)),
        "stats": View("image", (cell_size * width, 4)),
        "carry_stats": View("image", (width, 4)),
        # (left, up, up left, up right) of each pixel, side by side
        "partial": View("images", (inputs.grid[0], height, 4 * width)),
        "band": View("values", (4,)),
    }


def get_neighbor_average(inputs: KernelInputs) -> dict[str, np.ndarray]:
    """
    image[p] = the mean over the adjacent pixels q of p of the correlations of the pairs (p, q), summed over the groups
    of partial, each pair at its later pixel in row-major order (masknmf's local_mad_correlation_mat)
    """
    constants, before = inputs.constants, inputs.before
    height, width, n_groups = constants["height"], constants["width"], constants["n_groups"]
    partial = reshape_rows(before["partial"].view(np.float32), 4)[: n_groups * height * width]
    correlations = partial.astype(np.float64).reshape(n_groups, height, width, 4).sum(axis=0)
    left, up, up_left, up_right = np.moveaxis(correlations, -1, 0)
    sums = np.zeros((height, width))
    counts = np.zeros((height, width))
    # the correlations of each direction at the later pixels of their pairs, and the earlier pixels
    pairs = (
        (left[:, 1:], np.s_[:, 1:], np.s_[:, :-1]),
        (up[1:, :], np.s_[1:, :], np.s_[:-1, :]),
        (up_left[1:, 1:], np.s_[1:, 1:], np.s_[:-1, :-1]),
        (up_right[1:, :-1], np.s_[1:, :-1], np.s_[:-1, 1:]),
    )
    for values, later, earlier in pairs:
        for pixels in (later, earlier):
            sums[pixels] += values
            counts[pixels] += 1
    image = before["image"].astype(np.float64)
    image[: height * width] = (sums / counts).ravel()
    return {"image": image}


def get_neighbor_average_views(inputs: KernelInputs) -> dict[str, View]:
    constants = inputs.constants
    height, width = constants["height"], constants["width"]
    return {
        "partial": View("images", (constants["n_groups"], height, 4 * width)),
        "image": View("image", (height, width)),
    }


def get_local_peaks(inputs: KernelInputs) -> dict[str, np.ndarray]:
    """peaks[p] = 1 at masknmf's peaks of the image (find_local_peaks_2d, the border excluded), 0 elsewhere"""
    constants, before = inputs.constants, inputs.before
    height, width = constants["height"], constants["width"]
    image = torch.from_numpy(before["image"][: height * width].view(np.float32).reshape(height, width).copy())
    coordinates, _ = find_local_peaks_2d(
        image, kernel_radius=constants["radius"], correlation_cutoff=constants["threshold"]
    )
    peaks = before["peaks"].copy()
    peaks[: height * width] = 0
    peaks[coordinates[:, 0].numpy() * width + coordinates[:, 1].numpy()] = 1
    return {"peaks": peaks}


def get_local_peaks_views(inputs: KernelInputs) -> dict[str, View]:
    shape = (inputs.constants["height"], inputs.constants["width"])
    return {"image": View("image", shape), "peaks": View("image", shape)}


REFERENCES = {
    "residual_traces.residual_traces": Reference(get_residual_traces, 1e-6),
    "subtract_ring.subtract_ring": Reference(get_subtract_ring, 1e-6),
    "trace_statistics.trace_statistics": Reference(get_trace_statistics, 1e-6),
    "trace_statistics_workgroup.trace_statistics_workgroup": Reference(get_trace_statistics, 1e-6),
    "neighbor_correlations.neighbor_correlations": Reference(get_neighbor_correlations, 1e-6),
    "neighbor_average.neighbor_average": Reference(get_neighbor_average, 1e-6),
    "local_peaks.local_peaks": Reference(get_local_peaks, 0),
}
VIEWS = {
    "residual_traces.residual_traces": get_residual_traces_views,
    "subtract_ring.subtract_ring": get_subtract_ring_views,
    "trace_statistics.trace_statistics": get_trace_statistics_views,
    "trace_statistics_workgroup.trace_statistics_workgroup": get_trace_statistics_views,
    "neighbor_correlations.neighbor_correlations": get_neighbor_correlations_views,
    "neighbor_average.neighbor_average": get_neighbor_average_views,
    "local_peaks.local_peaks": get_local_peaks_views,
}
