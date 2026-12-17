"""
The references and the views of the kernels of the detrender (core/_detrend.py).
"""

import numpy as np
import scipy.linalg
from scipy.ndimage import correlate1d, maximum_filter1d, minimum_filter1d

from w_fastophys.core._tiles import TILE_WIDTH

from references.common import KernelInputs, Reference, View

# the traces of a step of compute_maximin, to bound its memory
CHUNK_TRACES = 4096
# the unit roundoff of float32
UNIT_ROUNDOFF = 2.0**-24


def get_call(inputs: KernelInputs) -> tuple[int, int]:
    """the traces of the call and its first trace, from the uniform sizes"""
    sizes = inputs.before["sizes"]
    return int(sizes[0]), int(sizes[1])


def get_tile_indices(inputs: KernelInputs) -> tuple[np.ndarray, np.ndarray]:
    """the tile and the column in its tile of each column of a row of the tiled movie (see TILE_WIDTH)"""
    columns = np.arange(inputs.constants["width"])
    return columns // TILE_WIDTH, columns % TILE_WIDTH


def get_tiles(inputs: KernelInputs, values: np.ndarray) -> np.ndarray:
    """values of the tiled movie in memory order as [rows, tiles, n_frames, TILE_WIDTH], a view"""
    n_tiles, n_frames = inputs.constants["n_tiles"], inputs.constants["n_frames"]
    row_size = n_tiles * n_frames * TILE_WIDTH
    return values[: values.size // row_size * row_size].reshape(-1, n_tiles, n_frames, TILE_WIDTH)


def get_trace_values(inputs: KernelInputs) -> np.ndarray:
    """the values of the binding traces in memory order: float32, or with int16_values the int16 values plus offset"""
    words = inputs.before["traces"]
    if inputs.constants.get("int16_values", False):
        return words.view(np.int16).astype(np.float32) + np.float32(inputs.constants["offset"])
    return words.view(np.float32)


def read_traces(inputs: KernelInputs, values: np.ndarray, first: int, n: int) -> np.ndarray:
    """
    [n, n_frames] the traces first:first + n of values, the binding traces in memory order: in rows [n_traces,
    n_frames_padded], or with tiled the pixels in row-major order of the rows of the tiled movie
    """
    constants = inputs.constants
    if not constants.get("tiled", False):
        return values.reshape(-1, constants["n_frames_padded"])[first : first + n, : constants["n_frames"]]
    width = constants["width"]
    tiles, columns = get_tile_indices(inputs)
    first_row = first // width
    rows = get_tiles(inputs, values)[first_row : -(-(first + n) // width), tiles, :, columns]
    traces = rows.transpose(1, 0, 2).reshape(-1, constants["n_frames"])
    return traces[first - first_row * width : first - first_row * width + n]


def write_traces(inputs: KernelInputs, values: np.ndarray, first: int, traces: np.ndarray):
    """
    writes traces [n, n_frames] to the traces first:first + n of values, the binding traces in memory order (see
    read_traces), whole rows of the tiled movie; with int16_values a column beyond the width in the u32 of the last
    column is 0
    """
    constants = inputs.constants
    n, n_frames = traces.shape
    if not constants["tiled"]:
        values.reshape(-1, constants["n_frames_padded"])[first : first + n, :n_frames] = traces
        return
    width, n_tiles = constants["width"], constants["n_tiles"]
    tiles, columns = get_tile_indices(inputs)
    rows = get_tiles(inputs, values)[first // width : (first + n) // width]
    rows[:, tiles, :, columns] = traces.reshape(-1, width, n_frames).transpose(1, 0, 2)
    if constants["int16_values"] and width % 2 == 1:
        rows[:, n_tiles - 1, :, width % TILE_WIDTH] = 0


def compute_envelopes(inputs: KernelInputs, traces: np.ndarray) -> np.ndarray:
    """
    masknmf's lower envelopes of MaximinSplineDetrend (_maximin) of traces [n, n_frames], with the Gaussian weights
    and the line weights anchor of the inputs: the smoothed trace, its rolling min and the rolling max of that. With
    mirrored edges each step pads with torch's reflect padding (scipy's mode "mirror"); with "line" edges the trace is
    padded once by point reflection about the lines through its first and its last n_anchor frames
    """
    constants = inputs.constants
    radius, half_window = constants["radius"], constants["half_window"]
    weights = inputs.before["weights"][: 2 * radius + 1].astype(np.float64)
    window = 2 * half_window + 1
    n_frames = traces.shape[1]
    if not constants["line_edges"]:
        smoothed = correlate1d(traces, weights, axis=1, mode="mirror")
        rolling_min = minimum_filter1d(smoothed, window, axis=1, mode="mirror")
        return maximum_filter1d(rolling_min, window, axis=1, mode="mirror")
    padding = constants["padding"]
    anchor = inputs.before["anchor"][: constants["n_anchor"]].astype(np.float64)
    a0 = traces[:, : anchor.size] @ anchor
    a1 = traces[:, ::-1][:, : anchor.size] @ anchor
    left = 2 * a0[:, None] - traces[:, padding:0:-1]
    right = 2 * a1[:, None] - traces[:, -2 : -padding - 2 : -1]
    padded = np.concatenate([left, traces, right], axis=1)
    # the stages without padding: n_frames + 4 half_window, n_frames + 2 half_window, then n_frames frames
    n_smoothed = n_frames + 4 * half_window
    smoothed = correlate1d(padded, weights, axis=1)[:, radius : radius + n_smoothed]
    rolling_min = minimum_filter1d(smoothed, window, axis=1)[:, half_window : n_smoothed - half_window]
    return maximum_filter1d(rolling_min, window, axis=1)[:, half_window : half_window + n_frames]


def compute_maximin(inputs: KernelInputs) -> dict[str, np.ndarray]:
    """the envelopes of the traces of the call in its rows of envelope, 0 beyond n_frames"""
    n, first = get_call(inputs)
    n_frames, n_frames_padded = inputs.constants["n_frames"], inputs.constants["n_frames_padded"]
    values = get_trace_values(inputs)
    envelope = inputs.before["envelope"].astype(np.float64)
    rows = envelope[: envelope.size // n_frames_padded * n_frames_padded].reshape(-1, n_frames_padded)
    for start in range(0, n, CHUNK_TRACES):
        stop = min(n, start + CHUNK_TRACES)
        traces = read_traces(inputs, values, first + start, stop - start).astype(np.float64)
        rows[start:stop, :n_frames] = compute_envelopes(inputs, traces)
        rows[start:stop, n_frames:] = 0
    return {"envelope": envelope}


def get_basis(inputs: KernelInputs, n_columns: int) -> np.ndarray:
    """
    [n_frames, n_columns] the basis B from its values at each frame in the vec4 groups of frame_groups, the functions
    first(t):first(t) + 4 of frame t, 0 beyond them
    """
    n_frames = inputs.constants["n_frames"]
    groups = inputs.before["frame_groups"][: 2 * n_frames].reshape(n_frames, 2).astype(np.int64)
    values = inputs.before["basis"][: 8 * n_frames].reshape(n_frames, 8).astype(np.float64)
    slots = np.arange(8)
    used = slots < 4 * (groups[:, 1:] - groups[:, :1])
    columns = 4 * groups[:, :1] + slots
    frames = np.broadcast_to(np.arange(n_frames)[:, None], used.shape)
    basis = np.zeros((n_frames, max(n_columns, int(columns.max()) + 1)))
    basis[frames[used], columns[used]] = values[used]
    return basis[:, :n_columns]


def compute_trends(inputs: KernelInputs, n: int) -> tuple[np.ndarray, np.ndarray]:
    """[n, n_frames] the trends c . B[t] of the n traces of the call, and the sums of the magnitudes of their terms"""
    n_columns = 4 * inputs.constants["n_vec4"]
    coefficients = inputs.before["coefficients"][: n * n_columns].reshape(n, n_columns).astype(np.float64)
    basis = get_basis(inputs, n_columns)
    return coefficients @ basis.T, np.abs(coefficients) @ np.abs(basis).T


def compute_subtract_trend(inputs: KernelInputs) -> dict[str, np.ndarray]:
    """
    the traces of the call minus their trends: float32 values, or with int16_values int16 values rounded half to even
    and clamped, the two of a u32 written together. A value closer to a half integer than the error of the float32
    sums of the kernel rounds either way: its rounding, one of the two integers next to it, comes from the kernel
    """
    n, first = get_call(inputs)
    values = get_trace_values(inputs)
    traces = read_traces(inputs, values, first, n).astype(np.float64)
    trends, magnitudes = compute_trends(inputs, n)
    detrended = traces - trends
    if not inputs.constants["int16_values"]:
        expected = values.copy()
        write_traces(inputs, expected, first, detrended.astype(np.float32))
        return {"traces": expected}
    # the bound of the error of the float32 sum of the kernel, of the value and the 8 products of the trend at most
    bound = 10 * UNIT_ROUNDOFF * (np.abs(traces) + magnitudes)
    lower = np.floor(detrended)
    tie = np.abs(detrended - lower - 0.5) <= bound
    kernel = read_traces(inputs, inputs.after["traces"].view(np.int16), first, n)
    rounded = np.where(tie & ((kernel == lower) | (kernel == lower + 1)), kernel, np.round(detrended))
    expected = inputs.before["traces"].copy()
    write_traces(inputs, expected.view(np.int16), first, np.clip(rounded, -32768, 32767).astype(np.int16))
    return {"traces": expected}


def compute_subtract_trend_rows(inputs: KernelInputs) -> dict[str, np.ndarray]:
    """
    the traces of the call in rows minus their trends; the scales are the sums of the magnitudes of the value and of
    the terms of its trend, which cancel for the residuals y - B c of the envelopes
    """
    n, first = get_call(inputs)
    n_frames, n_frames_padded = inputs.constants["n_frames"], inputs.constants["n_frames_padded"]
    trends, magnitudes = compute_trends(inputs, n)
    traces = inputs.before["traces"].astype(np.float64)
    scales = np.zeros(traces.size)
    rows = traces.reshape(-1, n_frames_padded)[first : first + n, :n_frames]
    scales.reshape(-1, n_frames_padded)[first : first + n, :n_frames] = np.abs(rows) + magnitudes
    rows -= trends
    return {"traces": (traces, scales)}


def compute_block_products(inputs: KernelInputs) -> dict[str, np.ndarray]:
    """
    partials[trace, b, k] = the sum of B[t, i] y[t] over the frames t of block b of 64 frames, of the envelopes y of
    the call, i = 4 frame_groups[64 b].x + k, 0 for i >= rank; the scales are the sums of the magnitudes of the
    products, which cancel for the residuals y - B c
    """
    constants = inputs.constants
    n, _ = get_call(inputs)
    n_frames, n_frames_padded = constants["n_frames"], constants["n_frames_padded"]
    rank, n_slots, n_blocks = constants["rank"], constants["n_slots"], constants["n_blocks"]
    envelopes = inputs.before["envelope"][: n * n_frames_padded].reshape(n, n_frames_padded).astype(np.float64)
    basis = np.zeros((n_frames, rank + n_slots))
    basis[:, :rank] = get_basis(inputs, rank)
    first_functions = 4 * inputs.before["frame_groups"][: 2 * n_frames : 2].astype(np.int64)
    partials = inputs.before["partials"].astype(np.float64)
    scales = np.zeros(partials.size)
    blocks = partials[: n * n_blocks * n_slots].reshape(n, n_blocks, n_slots)
    block_scales = scales[: n * n_blocks * n_slots].reshape(n, n_blocks, n_slots)
    for b in range(n_blocks):
        frames = slice(64 * b, min(64 * b + 64, n_frames))
        i = first_functions[64 * b]
        blocks[:, b] = envelopes[:, frames] @ basis[frames, i : i + n_slots]
        block_scales[:, b] = np.abs(envelopes[:, frames]) @ np.abs(basis[frames, i : i + n_slots])
    return {"partials": (partials, scales)}


def compute_block_sums(inputs: KernelInputs) -> dict[str, np.ndarray]:
    """
    rows[trace, i] = the sum of the partial sums of function i over the blocks of its support, 0 for rank <= i <
    rank4; the scales are the sums of the magnitudes of the partial sums, which cancel for the residuals y - B c
    """
    constants = inputs.constants
    n, _ = get_call(inputs)
    n_frames, rank, rank4 = constants["n_frames"], constants["rank"], constants["rank4"]
    n_slots, n_blocks = constants["n_slots"], constants["n_blocks"]
    supports = inputs.before["supports"][: 2 * rank].reshape(rank, 2).astype(np.int64)
    first_functions = 4 * inputs.before["frame_groups"][: 2 * n_frames : 2].astype(np.int64)
    partials = inputs.before["partials"][: n * n_blocks * n_slots].reshape(n, n_blocks, n_slots).astype(np.float64)
    rows = inputs.before["rows"].astype(np.float64)
    scales = np.zeros(rows.size)
    sums = rows[: n * rank4].reshape(n, rank4)
    magnitudes = scales[: n * rank4].reshape(n, rank4)
    sums[:] = 0
    for i, (start, end) in enumerate(supports):
        for b in range(start // 64, (end - 1) // 64 + 1):
            k = i - first_functions[64 * b]
            if 0 <= k < n_slots:
                sums[:, i] += partials[:, b, k]
                magnitudes[:, i] += np.abs(partials[:, b, k])
    return {"rows": (rows, scales)}


def get_band_matrix(band: np.ndarray, rank: int) -> np.ndarray:
    """[rank, rank] the lower triangle of a band matrix from the rows of its band [rank, 4]: [i][i], [i][i - 1], ..."""
    matrix = np.zeros((rank, rank))
    for d in range(4):
        rows = np.arange(d, rank)
        matrix[rows, rows - d] = band[d:, d]
    return matrix


def get_band(matrix: np.ndarray) -> np.ndarray:
    """[rank, 4] the rows of the band of a lower band matrix of 3 subdiagonals: [i][i], [i][i - 1], ..."""
    rank = matrix.shape[0]
    band = np.zeros((rank, 4))
    for d in range(4):
        rows = np.arange(d, rank)
        band[d:, d] = matrix[rows, rows - d]
    return band


def compute_band_cholesky(inputs: KernelInputs) -> dict[str, np.ndarray]:
    """factor = the band of L, B^T B = L L^T, numpy's Cholesky factor of the symmetric matrix of gram_band"""
    rank = inputs.constants["rank"]
    lower = get_band_matrix(inputs.before["gram_band"][: 4 * rank].reshape(rank, 4).astype(np.float64), rank)
    factor = inputs.before["factor"].astype(np.float64)
    factor[: 4 * rank] = get_band(np.linalg.cholesky(lower + np.tril(lower, -1).T)).ravel()
    return {"factor": factor}


def solve_rows(inputs: KernelInputs) -> tuple[np.ndarray, np.ndarray]:
    """
    the binding rows with the right-hand sides r of the call replaced by the solutions c of L L^T c = r (scipy's
    cho_solve), L from the band of factor, and the solutions
    """
    constants = inputs.constants
    n, _ = get_call(inputs)
    rank, rank4 = constants["rank"], constants["rank4"]
    factor = get_band_matrix(inputs.before["factor"][: 4 * rank].reshape(rank, 4).astype(np.float64), rank)
    rows = inputs.before["rows"].astype(np.float64)
    right_sides = rows[: n * rank4].reshape(n, rank4)[:, :rank]
    solutions = scipy.linalg.cho_solve((factor, True), right_sides.T).T
    right_sides[:] = solutions
    return rows, solutions


def compute_band_solve_traces(inputs: KernelInputs) -> dict[str, np.ndarray]:
    """rows[trace] = (L L^T)^-1 rows[trace] for the traces of the call"""
    return {"rows": solve_rows(inputs)[0]}


def compute_band_solve_corrections(inputs: KernelInputs) -> dict[str, np.ndarray]:
    """rows[trace] = d = (L L^T)^-1 rows[trace] and coefficients[trace] += d for the traces of the call"""
    constants = inputs.constants
    n, _ = get_call(inputs)
    rank, rank4 = constants["rank"], constants["rank4"]
    rows, solutions = solve_rows(inputs)
    coefficients = inputs.before["coefficients"].astype(np.float64)
    coefficients[: n * rank4].reshape(n, rank4)[:, :rank] += solutions
    return {"rows": rows, "coefficients": coefficients}


def view_rows(values: np.ndarray, length: int, layout: str = "lines") -> View:
    """the rows of length values of a binding, without the padding after the last row"""
    return View(layout, (values.size // length, length))


def view_traces(inputs: KernelInputs) -> dict[str, View]:
    """
    the view of the binding traces: its rows, or in tiles the TILE_WIDTH traces of each tile of each row of the
    movie, frame by frame; with int16_values of the int16 values, two per u32, else of the float32 values, which
    maximin.wgsl and subtract_trend.wgsl bind as an array<u32>
    """
    constants = inputs.constants
    words = inputs.before["traces"]
    if constants.get("int16_values", False):
        dtype, n_values = "int16", 2 * words.size
    else:
        dtype, n_values = ("float32" if words.dtype == np.uint32 else None), words.size
    if not constants.get("tiled", False):
        length = constants["n_frames_padded"]
        return {"traces": View("lines", (n_values // length, length), dtype=dtype)}
    n_frames = constants["n_frames"]
    return {"traces": View("images", (n_values // (n_frames * TILE_WIDTH), n_frames, TILE_WIDTH), dtype=dtype)}


def get_maximin_views(inputs: KernelInputs) -> dict[str, View]:
    constants = inputs.constants
    views = {
        "weights": View("line", (2 * constants["radius"] + 1,)),
        "envelope": view_rows(inputs.before["envelope"], constants["n_frames_padded"]),
        "sizes": View("values", (4,)),
        **view_traces(inputs),
    }
    if constants["line_edges"]:
        views["anchor"] = View("line", (constants["n_anchor"],))
    return views


def get_subtract_trend_views(inputs: KernelInputs) -> dict[str, View]:
    constants = inputs.constants
    return {
        "coefficients": view_rows(inputs.before["coefficients"], 4 * constants["n_vec4"], "image"),
        "basis": View("image", (constants["n_frames"], 8)),
        "frame_groups": View("image", (constants["n_frames"], 2)),
        "sizes": View("values", (4,)),
        **view_traces(inputs),
    }


def get_spline_coefficients_views(inputs: KernelInputs) -> dict[str, View]:
    constants = inputs.constants
    n_frames, n_blocks, n_slots = constants["n_frames"], constants["n_blocks"], constants["n_slots"]
    partials = inputs.before["partials"]
    views = {
        "frame_groups": View("image", (n_frames, 2)),
        "partials": View("images", (partials.size // (n_blocks * n_slots), n_blocks, n_slots)),
        "sizes": View("values", (4,)),
    }
    if "envelope" in inputs.before:
        views["envelope"] = view_rows(inputs.before["envelope"], constants["n_frames_padded"])
        views["basis"] = View("image", (n_frames, 8))
    if "rows" in inputs.before:
        views["rows"] = view_rows(inputs.before["rows"], constants["rank4"], "image")
        views["supports"] = View("image", (constants["rank"], 2))
    return views


def get_spline_solve_views(inputs: KernelInputs) -> dict[str, View]:
    constants = inputs.constants
    views = {"factor": View("image", (constants["rank"], 4))}
    if "gram_band" in inputs.before:
        views["gram_band"] = View("image", (constants["rank"], 4))
    for name in ("rows", "coefficients"):
        if name in inputs.before:
            views[name] = view_rows(inputs.before[name], constants["rank4"], "image")
    if "sizes" in inputs.before:
        views["sizes"] = View("values", (4,))
    return views


REFERENCES = {
    "maximin.maximin": Reference(compute_maximin, 1e-5),
    "subtract_trend.subtract_trend": Reference(compute_subtract_trend, 0),
    "subtract_trend_rows.subtract_trend_rows": Reference(compute_subtract_trend_rows, 1e-6),
    "spline_coefficients.block_products": Reference(compute_block_products, 1e-6),
    "spline_coefficients.block_sums": Reference(compute_block_sums, 1e-6),
    "spline_solve.band_cholesky": Reference(compute_band_cholesky, 1e-6),
    # the first dispatch of the 1p crop on the 780M differed by 1.3e-6: the solve of a band factor in float32
    "spline_solve.band_solve_traces": Reference(compute_band_solve_traces, 1e-5),
    "spline_solve.band_solve_corrections": Reference(compute_band_solve_corrections, 1e-6),
}
VIEWS = {
    "maximin.maximin": get_maximin_views,
    "subtract_trend.subtract_trend": get_subtract_trend_views,
    "subtract_trend_rows.subtract_trend_rows": get_subtract_trend_views,
    "spline_coefficients.block_products": get_spline_coefficients_views,
    "spline_coefficients.block_sums": get_spline_coefficients_views,
    "spline_solve.band_cholesky": get_spline_solve_views,
    "spline_solve.band_solve_traces": get_spline_solve_views,
    "spline_solve.band_solve_corrections": get_spline_solve_views,
}
