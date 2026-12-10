"""
The references and the views of the kernels of the motion correction (motion_correct/), the frame texture of its view,
and the test kernel of fft.wgsl.

The motion correction is masknmf's: the shifts of each frame from the maximum of the cross-correlation of the frame
with the template, real(ifft2(fft2(frame) conj(fft2(template)))), at integer shifts and then on masknmf's subpixel
grids, applied by masknmf's apply_rigid_shifts or apply_pwrigid_shifts. The kernels split these steps into FFTs of
rows and of columns, so the references compute each step with numpy's FFTs in float64, from the inputs of the kernel.
"""

import numpy as np
import scipy.signal
import torch
import torch.nn.functional as F
from masknmf.motion_correction.registration_methods import _valid_pixel_identifier

from references.common import KernelInputs, Reference, View

# the columns of a tile of the frames in tiles (apply_rigid_shifts.wgsl, chunk_mean.wgsl, tile_frames.wgsl)
TILE_WIDTH = 16
# the lowest f32, the maximum of a row of cross_correlation_peaks.wgsl without valid columns
LOWEST = np.finfo(np.float32).min
# a column or a position of cross_correlation_peaks.wgsl and integer_shifts.wgsl without a valid one
NO_POSITION = 0xFFFFFFFF
# the 32-bit words of a peak of cross_correlation_peaks.wgsl and patch_shifts.wgsl: the maximum of the row or patch, the
# maximum of its valid positions as f32 bits, the first valid position with it, 0
PEAK = np.dtype([("maximum", "<f4"), ("valid_maximum", "<f4"), ("position", "<u4"), ("zero", "<u4")])
# the sums of subpixel_shifts.wgsl per frame and column: Q_a for the 13 points a of a grid at most, then C
N_SUMS = 14
# the distance to a half integer, relative to the largest magnitude of the values, within which the float32 values of
# a kernel can round to int16 the other way: the tolerance of the float32 values of apply_rigid_shifts.wgsl, and that
# of the bicubic interpolation of apply_pwrigid_shifts.wgsl
ROUNDING_TOLERANCE = 1e-6
PWRIGID_TOLERANCE = 1e-5
# the difference from the largest cross-correlation, relative to the largest magnitude of the cross-correlations of
# the dispatch, within which float32 rounding decides the position of the maximum (choose_positions)
PEAK_TOLERANCE = 1e-5
# the same for the differences D(a, b) of the points of a subpixel grid to its center, relative to the largest of them
SUBPIXEL_TOLERANCE = 1e-3
# the frames of a step of the reference of highpass_frames.wgsl, to bound its memory
HIGHPASS_FRAMES = 50


def get_raw_values(words: np.ndarray, bits: int, signed: bool) -> np.ndarray:
    """the values of frames in u32 words: float32 for 0 bits, else integers of bits bits each from the low bits on"""
    if bits == 0:
        return words.view(np.float32)
    return words.view(np.dtype(f"{'i' if signed else 'u'}{bits // 8}"))


def get_frames(values: np.ndarray, height: int, width: int) -> np.ndarray:
    """[frames, height, width] float64 of the whole frames of values"""
    n_frames = values.size // (height * width)
    return values[: n_frames * height * width].reshape(n_frames, height, width).astype(np.float64)


def get_shift_frames(inputs: KernelInputs) -> np.ndarray:
    """
    [chunk.x, height, width] the raw frames chunk.w: of apply_rigid_shifts.wgsl and apply_pwrigid_shifts.wgsl, the
    rows that raw does not hold 0
    """
    constants = inputs.constants
    height, width = constants["height"], constants["width"]
    raw_first_row, raw_rows = constants["raw_first_row"], constants["raw_rows"]
    bits = 0 if constants["raw_float"] else constants["raw_bits"]
    raw = get_frames(get_raw_values(inputs.before["raw"], bits, not constants["raw_unsigned"]), raw_rows, width)
    n, first = int(inputs.before["chunk"][0]), int(inputs.before["chunk"][3])
    frames = np.zeros((n, height, width))
    frames[:, raw_first_row : raw_first_row + raw_rows] = raw[first : first + n]
    return frames


def as_complex(values: np.ndarray) -> np.ndarray:
    """complex128 values of float32 (real, imaginary) pairs"""
    return values.view(np.complex64).astype(np.complex128)


def as_pairs(values: np.ndarray) -> np.ndarray:
    """float64 (real, imaginary) pairs of complex values"""
    return np.ascontiguousarray(values, dtype=np.complex128).ravel().view(np.float64)


def get_full_spectrum(half: np.ndarray, width: int) -> np.ndarray:
    """the DFT [..., height, width] of real frames from its first width // 2 + 1 columns, by Hermitian symmetry"""
    height, n_half = half.shape[-2:]
    rows = -np.arange(height) % height
    mirrored = np.conj(half[..., rows, :][..., width - np.arange(n_half, width)])
    return np.concatenate([half, mirrored], axis=-1)


def get_valid_shifts(n: int, max_shift: int) -> np.ndarray:
    """whether each shift of an axis of n positions is valid: at most max_shift from 0 or from n - 1"""
    positions = np.arange(n)
    return (positions <= max_shift) | (positions + 1 + max_shift >= n)


def get_tile_indices(n_rows: int, width: int, n_layout_frames: int, frames: np.ndarray) -> np.ndarray:
    """
    [frames, n_rows, width] the index of each pixel of frames in tiles of TILE_WIDTH columns, the n_layout_frames
    frames of each tile of a row contiguous
    """
    n_tiles = -(-width // TILE_WIDTH)
    rows, columns = np.arange(n_rows)[:, None], np.arange(width)
    tiles = (rows * n_tiles + columns // TILE_WIDTH) * n_layout_frames
    return (tiles + frames[:, None, None]) * TILE_WIDTH + columns % TILE_WIDTH


def get_raw_dtype(bits: int, signed: bool) -> str:
    """the dtype of the values of frames in u32 words (get_raw_values)"""
    return "float32" if bits == 0 else f"{'int' if signed else 'uint'}{bits}"


def view_raw_frames(words: np.ndarray, bits: int, signed: bool, rows: int, width: int) -> View:
    """the view of the whole frames [frames, rows, width] of frames in u32 words (get_raw_values)"""
    n_values = words.size * 32 // (bits or 32)
    return View("images", (n_values // (rows * width), rows, width), dtype=get_raw_dtype(bits, signed))


def view_tiles(n_images: int, n_frames: int, dtype: str | None = None) -> View:
    """
    the view of frames in tiles of TILE_WIDTH columns (get_tile_indices), which no reshape makes frames: an image per
    tile of each row, its n_frames frames by its TILE_WIDTH columns
    """
    return View("images", (n_images, n_frames, TILE_WIDTH), dtype=dtype)


def view_corrected_frames(inputs: KernelInputs) -> View:
    """
    the view of out of apply_rigid_shifts.wgsl and apply_pwrigid_shifts.wgsl: with int16_rows its frames of int16
    rows, else its float32 frames in tiles (view_tiles)
    """
    constants = inputs.constants
    n_rows, n_frames = constants["n_rows"], constants["n_out_frames"]
    if constants["int16_rows"]:
        return View("images", (n_frames, n_rows, 2 * constants["words_per_row"]), dtype="int16")
    return view_tiles(n_rows * constants["n_tiles"], n_frames, "float32")


def choose_positions(values: np.ndarray, captured: np.ndarray, tolerance: float) -> np.ndarray:
    """
    the first position of the maximum along the last axis of values, or the position of the kernel, captured, where
    its value is within tolerance times the largest finite magnitude of values of the maximum: float32 rounding
    decides which of values that close is the largest
    """
    first = np.argmax(values, axis=-1)
    maximum = np.take_along_axis(values, first[..., None], -1)[..., 0]
    in_range = captured < values.shape[-1]
    chosen = np.take_along_axis(values, np.where(in_range, captured, 0)[..., None].astype(np.int64), -1)[..., 0]
    scale = np.abs(values[np.isfinite(values)]).max()
    return np.where(in_range & (maximum - chosen <= tolerance * scale), captured, first)


def round_to_int16(values: np.ndarray, offset: float, captured: np.ndarray, tolerance: float) -> np.ndarray:
    """
    values rounded to int16 minus offset, as tile_frames.wgsl rounds them (to the nearest, ties to even, clamped);
    within tolerance times the largest magnitude of values of a half integer, the value of the kernel, captured, if it
    is one of the two: the float32 values of the kernel can round the other way there
    """
    lower, rounded, upper = (np.clip(f(values) - offset, -32768, 32767) for f in (np.floor, np.round, np.ceil))
    near_half = np.abs(values - np.floor(values) - 0.5) < tolerance * np.abs(values).max()
    return np.where(near_half & ((captured == lower) | (captured == upper)), captured, rounded).astype(np.int16)


def get_transform_rows(inputs: KernelInputs) -> dict[str, np.ndarray]:
    """the DFT of each row of n complex values of x, of one row per workgroup; inverse without 1 / n if inverse"""
    n = inputs.constants["n"]
    n_rows = inputs.grid[0]
    x = as_complex(inputs.before["x"])[: n_rows * n].reshape(n_rows, n)
    spectrum = as_complex(inputs.before["spectrum"])
    transform = np.fft.ifft(x, axis=1) * n if inputs.constants["inverse"] else np.fft.fft(x, axis=1)
    spectrum[: n_rows * n] = transform.ravel()
    return {"spectrum": as_pairs(spectrum)}


def get_transform_rows_views(inputs: KernelInputs) -> dict[str, View]:
    shape = (inputs.grid[0], inputs.constants["n"], 2)
    return {"x": View("image", shape, complex=True), "spectrum": View("image", shape, complex=True)}


def get_real_fft_rows(inputs: KernelInputs) -> dict[str, np.ndarray]:
    """
    the first n_half values of the DFT of each row of each window of the frames frames.x:, the rows and columns beyond
    the frame copies of its last row and column: of the values, their squares, w^2 times the values or w^2 for the
    weightings 0 to 3, w the pixel weighting
    """
    constants, before = inputs.constants, inputs.before
    height, width = constants["height"], constants["width"]
    padded_height, padded_width = constants["padded_height"], constants["padded_width"]
    n_windows, n_half, weighting = constants["n_windows"], constants["n_half"], constants["weighting"]
    values = get_raw_values(before["input"], constants["raw_bits"], constants["raw_signed"])
    frames = get_frames(values, height, width)
    squared_weights = get_frames(before["weights"], height, width)[0] ** 2 if weighting >= 2 else None
    origins = before["windows"][: 2 * n_windows].reshape(n_windows, 2)
    first_frame = int(before["frames"][0])
    n_spectra = inputs.grid[1]
    spectra = np.empty((n_spectra, padded_height, n_half), dtype=np.complex128)
    for s in range(n_spectra):
        first_row, first_column = origins[s % n_windows]
        rows = np.minimum(first_row + np.arange(padded_height), height - 1)[:, None]
        columns = np.minimum(first_column + np.arange(padded_width), width - 1)
        window = frames[first_frame + s // n_windows][rows, columns]
        if weighting == 1:
            window = window**2
        elif weighting >= 2:
            window = squared_weights[rows, columns] * (window if weighting == 2 else 1.0)
        spectra[s] = np.fft.rfft(window, axis=1)
    spectrum = as_complex(before["spectrum"])
    spectrum[: spectra.size] = spectra.ravel()
    return {"spectrum": as_pairs(spectrum)}


def get_real_fft_rows_views(inputs: KernelInputs) -> dict[str, View]:
    constants = inputs.constants
    height, width = constants["height"], constants["width"]
    views = {
        "input": view_raw_frames(inputs.before["input"], constants["raw_bits"], constants["raw_signed"], height, width),
        "spectrum": View("images", (inputs.grid[1], constants["padded_height"], constants["n_half"], 2), complex=True),
    }
    if constants["weighting"] >= 2:
        views["weights"] = View("image", (height, width))
    return views


def get_fft_columns(inputs: KernelInputs) -> dict[str, np.ndarray]:
    """
    the DFT of each column of the half spectra of the frames of the dispatch, in place: masknmf's fft2 of the frames;
    times the conjugate of the spectrum of the window of the template with multiply_template, fft2(frames)
    conj(fft2(template)), or with weighted 2 conj(fft2(w^2 template)) fft2(frames) - conj(fft2(w^2)) fft2(frames^2)
    """
    constants, before = inputs.constants, inputs.before
    height, n_half, n_windows = constants["height"], constants["n_half"], constants["n_windows"]
    n = inputs.grid[1]
    spectrum = as_complex(before["spectrum"])
    result = np.fft.fft(spectrum[: n * height * n_half].reshape(n, height, n_half), axis=1)
    if constants["multiply_template"]:
        template = as_complex(before["template_spectrum"])
        windows = np.arange(n) % n_windows
        weighted_template = template[: n_windows * height * n_half].reshape(n_windows, height, n_half)
        result *= np.conj(weighted_template[windows])
        if constants["weighted"]:
            squared = as_complex(before["squared_spectrum"])[: n * height * n_half].reshape(n, height, n_half)
            squared_weights = template[n_windows * height * n_half : 2 * n_windows * height * n_half]
            result = 2 * result - squared * np.conj(squared_weights.reshape(n_windows, height, n_half)[windows])
    spectrum[: result.size] = result.ravel()
    return {"spectrum": as_pairs(spectrum)}


def get_fft_columns_views(inputs: KernelInputs) -> dict[str, View]:
    constants = inputs.constants
    shape = (constants["height"], constants["n_half"], 2)
    views = {"spectrum": View("images", (inputs.grid[1], *shape), complex=True)}
    if constants["multiply_template"]:
        n_templates = (2 if constants["weighted"] else 1) * constants["n_windows"]
        views["template_spectrum"] = View("images", (n_templates, *shape), complex=True)
    return views


def get_ifft_columns(inputs: KernelInputs) -> dict[str, np.ndarray]:
    """the inverse DFTs, without the factor 1 / height, of the columns of the frames frames.y: of spectrum into out"""
    constants, before = inputs.constants, inputs.before
    height, n_half = constants["height"], constants["n_half"]
    n, first = inputs.grid[1], int(before["frames"][1])
    frame_size = height * n_half
    spectrum = as_complex(before["spectrum"])[first * frame_size : (first + n) * frame_size]
    out = as_complex(before["out"])
    out[: n * frame_size] = (np.fft.ifft(spectrum.reshape(n, height, n_half), axis=1) * height).ravel()
    return {"out": as_pairs(out)}


def get_ifft_columns_views(inputs: KernelInputs) -> dict[str, View]:
    constants, before = inputs.constants, inputs.before
    shape = (constants["height"], constants["n_half"], 2)
    n_frames = before["spectrum"].size // (2 * constants["height"] * constants["n_half"])
    return {
        "spectrum": View("images", (n_frames, *shape), complex=True),
        "out": View("images", (inputs.grid[1], *shape), complex=True),
        "frames": View("values", (4,)),
    }


def get_cross_correlation_peaks(inputs: KernelInputs) -> dict[str, np.ndarray]:
    """
    per row of the cross-correlations, the real inverse DFTs (without the factor 1 / width) of the Hermitian rows of
    columns: its maximum, the maximum of its valid columns and the first valid column with it, for a row that is not a
    valid shift the lowest f32 and NO_POSITION
    """
    constants, before = inputs.constants, inputs.before
    height, width, n_half = constants["height"], constants["width"], constants["n_half"]
    n, first = inputs.grid[1], int(before["frames"][1])
    columns = as_complex(before["columns"])[: n * height * n_half].reshape(n, height, n_half)
    rows = np.fft.irfft(columns, n=width, axis=2) * width
    valid_rows = get_valid_shifts(height, constants["max_shift_rows"])
    valid_values = np.where(get_valid_shifts(width, constants["max_shift_cols"]), rows, -np.inf)
    captured = inputs.after["peaks"].view(PEAK)[first * height : (first + n) * height].reshape(n, height)
    valid_columns = choose_positions(valid_values, captured["position"], PEAK_TOLERANCE)
    peaks = before["peaks"].view(PEAK).copy()
    expected = peaks[first * height : (first + n) * height].reshape(n, height)
    expected["maximum"] = rows.max(axis=2)
    expected["valid_maximum"] = np.where(valid_rows, valid_values.max(axis=2), LOWEST)
    expected["position"] = np.where(valid_rows, valid_columns, NO_POSITION)
    expected["zero"] = 0
    # the scale of the maxima, also of the lowest f32 of the rows that are not valid shifts: the largest magnitude of
    # the cross-correlations
    scales = np.zeros_like(peaks)
    scales["maximum"] = scales["valid_maximum"] = np.abs(rows).max()
    return {"peaks": (peaks, scales)}


def get_cross_correlation_peaks_views(inputs: KernelInputs) -> dict[str, View]:
    constants = inputs.constants
    n_frames = inputs.before["columns"].size // (2 * constants["height"] * constants["n_half"])
    return {
        "columns": View("images", (n_frames, constants["height"], constants["n_half"], 2), complex=True),
        "frames": View("values", (4,)),
    }


def get_integer_shifts(inputs: KernelInputs) -> dict[str, np.ndarray]:
    """
    masknmf's integer shifts of estimate_rigid_shifts from the peaks of the rows: per frame the first position in
    row-major order of the maximum of its cross-correlation, the invalid shifts set to -|amax|, amax the maximum of all
    frames of the batch, as (row, column)
    """
    constants, before = inputs.constants, inputs.before
    height, width, first_invalid = constants["height"], constants["width"], constants["first_invalid"]
    n = int(before["frames"][0])
    peaks = before["peaks"].view(PEAK)[: n * height].reshape(n, height)
    invalid_value = -abs(peaks["maximum"].max())
    row_maxima = np.where(get_valid_shifts(height, constants["max_shift_rows"]), peaks["valid_maximum"], -np.inf)
    best_rows = np.argmax(row_maxima, axis=1)
    best = row_maxima[np.arange(n), best_rows]
    positions = best_rows * width + peaks["position"][np.arange(n), best_rows]
    if first_invalid != NO_POSITION:
        tied = np.minimum(positions, first_invalid)
        positions = np.where(best < invalid_value, first_invalid, np.where(best == invalid_value, tied, positions))
    shifts = before["shifts"].astype(np.float64)
    shifts[: 2 * n] = np.stack(np.divmod(positions, width), axis=1).ravel()
    return {"shifts": shifts}


def get_integer_shifts_views(inputs: KernelInputs) -> dict[str, View]:
    return {"shifts": View("image", (int(inputs.before["frames"][0]), 2)), "frames": View("values", (4,))}


def get_subpixel_points(inputs: KernelInputs, axis: int) -> tuple[np.ndarray, int]:
    """
    [n, n_spread] the points of the grid of the round around the shifts of the frames of the batch along axis (0 the
    rows, 1 the columns) as masknmf computes them in float32, h + spread[a], and the index of the center of the grid
    """
    words = inputs.before["step"]
    round_index, n_spread, center = (int(word) for word in words[:3])
    n, first = int(words[4]), int(words[6])
    grid = inputs.before["grids"].reshape(-1, 16)[round_index, :n_spread]
    shifts = inputs.before["shifts"].reshape(-1, 2)[first : first + n, axis]
    return shifts[:, None] + grid[None, :], center


def get_subpixel_sums(inputs: KernelInputs) -> dict[str, np.ndarray]:
    """
    C[l] = sum_k F[k, l] E0h[k] and Q_a[l] = sum_k F[k, l] E0h[k] alpha_a[k] of each frame of the batch, F the full
    spectrum of its half spectrum, E0h[k] = exp(2 pi i h0 f_k), alpha_a[k] = exp(2 pi i (h_a - h0) f_k) - 1 for the
    points h_a of the grid of the round around the row shift of the frame and its center h0, f_k torch's float32
    fftfreq
    """
    constants, before = inputs.constants, inputs.before
    height, width, n_half = constants["height"], constants["width"], constants["n_half"]
    points, center = get_subpixel_points(inputs, 0)
    n, n_spread = points.shape
    frequencies = before["row_frequencies"].reshape(-1, 2)[:height, 0].astype(np.float64)
    half = as_complex(before["spectrum"])[: n * height * n_half].reshape(n, height, n_half)
    sums = np.zeros((n, N_SUMS, width), dtype=np.complex128)
    for t in range(n):
        h0 = np.float64(points[t, center])
        weighted = get_full_spectrum(half[t], width) * np.exp(2j * np.pi * h0 * frequencies)[:, None]
        alpha = np.expm1(2j * np.pi * (points[t] - points[t, center]).astype(np.float64)[:, None] * frequencies)
        sums[t, :n_spread] = alpha @ weighted
        sums[t, N_SUMS - 1] = weighted.sum(axis=0)
    expected = as_complex(before["sums"])
    expected[: sums.size] = sums.ravel()
    return {"sums": as_pairs(expected)}


def get_subpixel_sums_views(inputs: KernelInputs) -> dict[str, View]:
    constants = inputs.constants
    n = inputs.grid[1]
    return {
        "spectrum": View("images", (n, constants["height"], constants["n_half"], 2), complex=True),
        "sums": View("images", (n, N_SUMS, constants["width"], 2), complex=True),
        "step": View("values", (8,)),
    }


def get_subpixel_step(inputs: KernelInputs) -> dict[str, np.ndarray]:
    """
    the shift of each frame of the batch moved to the point (h_a, w_b) of the grid of the round with the largest
    cross-correlation cc(h_a, w_b) = Re sum_l (Q_a[l] + C[l]) exp(2 pi i w_b g_l), from the sums of subpixel_sums and
    torch's float32 fftfreq g_l, in masknmf's choice (the first maximum in row-major order, then the center row and the
    center column if as large); after the last round wrapped, clipped to the maximum shifts and negated into out
    """
    constants, before = inputs.constants, inputs.before
    height, width = constants["height"], constants["width"]
    words = before["step"]
    first_out, first = int(words[5]), int(words[6])
    row_points, center = get_subpixel_points(inputs, 0)
    column_points, _ = get_subpixel_points(inputs, 1)
    n, n_spread = row_points.shape
    frequencies = before["column_frequencies"].reshape(-1, 2)[:width, 0].astype(np.float64)
    sums = as_complex(before["sums"])[: n * N_SUMS * width].reshape(n, N_SUMS, width)
    phases = np.exp(2j * np.pi * frequencies[:, None] * column_points.astype(np.float64)[:, None, :])
    cross_correlations = np.real((sums[:, :n_spread] + sums[:, N_SUMS - 1 :]) @ phases).reshape(n, -1)
    deviations = cross_correlations - cross_correlations[:, [center * n_spread + center]]
    best = choose_positions(deviations, get_subpixel_choices(inputs, row_points, column_points), SUBPIXEL_TOLERANCE)
    best_rows, best_columns = np.divmod(best, n_spread)
    frames = np.arange(n)
    maxima = deviations[frames, best]
    best_rows = np.where(deviations[frames, center * n_spread + best_columns] >= maxima, center, best_rows)
    best_columns = np.where(deviations[frames, best_rows * n_spread + center] >= maxima, center, best_columns)
    new_shifts = np.stack([row_points[frames, best_rows], column_points[frames, best_columns]], axis=1)
    shifts = before["shifts"].astype(np.float64).reshape(-1, 2)
    out = before["out"].astype(np.float64).reshape(-1, 2)
    if words[3] == 0:
        shifts[first : first + n] = new_shifts
        return {"shifts": shifts, "out": out}
    sizes = np.array([height, width], dtype=np.float32)
    new_shifts = np.where(np.abs(sizes - new_shifts) <= np.abs(new_shifts), new_shifts - sizes, new_shifts)
    max_shifts = np.array([constants["max_shift_rows"], constants["max_shift_cols"]], dtype=np.float32)
    out[first_out : first_out + n] = -np.clip(new_shifts, -max_shifts, max_shifts)
    return {"shifts": shifts, "out": out}


def get_subpixel_choices(inputs: KernelInputs, row_points: np.ndarray, column_points: np.ndarray) -> np.ndarray:
    """
    the point a n_spread + b of the grid of each frame that subpixel_step chose, from the new shift of the frame, for
    choose_positions; none (n_spread^2) after the last round, which moves, clips and negates the shifts
    """
    n, n_spread = row_points.shape
    words = inputs.before["step"]
    if words[3] == 1:
        return np.full(n, n_spread * n_spread)
    captured = inputs.after["shifts"].reshape(-1, 2)[int(words[6]) : int(words[6]) + n]
    rows, columns = row_points == captured[:, :1], column_points == captured[:, 1:]
    found = rows.any(axis=1) & columns.any(axis=1)
    return np.where(found, np.argmax(rows, axis=1) * n_spread + np.argmax(columns, axis=1), n_spread * n_spread)


def get_subpixel_step_views(inputs: KernelInputs) -> dict[str, View]:
    n = int(inputs.before["step"][4])
    return {
        "sums": View("images", (n, N_SUMS, inputs.constants["width"], 2), complex=True),
        "shifts": View("image", (inputs.before["shifts"].size // 2, 2)),
        "out": View("image", (inputs.before["out"].size // 2, 2)),
        "step": View("values", (8,)),
    }


def get_shifted_columns(inputs: KernelInputs) -> np.ndarray:
    """
    [chunk.x, n_window_rows, width] the DFT of each column of the window of each frame of the chunk, the rows beyond the
    frame copies of its edge rows, times the row ramp of the frame
    """
    constants = inputs.constants
    height, n_window_rows = constants["height"], constants["n_window_rows"]
    rows = np.clip(constants["window_first_row"] + np.arange(n_window_rows), 0, height - 1)
    frames = get_shift_frames(inputs)
    n, first_ramp = frames.shape[0], int(inputs.before["chunk"][1])
    ramps = get_ramps(inputs)[first_ramp : first_ramp + n, :n_window_rows]
    return np.fft.fft(frames[:, rows], axis=1) * ramps[:, :, None]


def get_ramps(inputs: KernelInputs) -> np.ndarray:
    """[frames, n_window_rows + n_window_cols] the row ramp and the column ramp of each frame"""
    n_ramp = inputs.constants["n_window_rows"] + inputs.constants["n_window_cols"]
    ramps = as_complex(inputs.before["ramps"])
    return ramps[: ramps.size // n_ramp * n_ramp].reshape(-1, n_ramp)


def get_window_rows(inputs: KernelInputs, spectra: np.ndarray) -> np.ndarray:
    """
    [frames, n_rows, width] the rows of window_rows, the rows first_row: of the frame, of the inverse DFTs (without
    1 / n_window_rows) of spectra [frames, n_window_rows, width] along the rows
    """
    constants = inputs.constants
    rows = constants["first_row"] - constants["window_first_row"] + np.arange(constants["n_rows"])
    return (np.fft.ifft(spectra, axis=1) * constants["n_window_rows"])[:, rows]


def get_row_spectra(inputs: KernelInputs, window_rows: np.ndarray) -> np.ndarray:
    """
    [frames, n_rows, n_window_cols] the DFT of each row of the window of window_rows [frames, n_rows, width], the
    columns beyond the frame copies of its edge columns
    """
    constants = inputs.constants
    columns = np.clip(np.arange(constants["n_window_cols"]) - constants["col_offset"], 0, constants["width"] - 1)
    return np.fft.fft(window_rows[:, :, columns], axis=2)


def get_shifted_rows(inputs: KernelInputs, spectra: np.ndarray) -> np.ndarray:
    """
    [frames, n_rows, width] the real parts at the columns of the frame of the inverse DFTs (without 1 / n_window_cols)
    of spectra [frames, n_rows, n_window_cols] times the column ramps of the frames of the chunk
    """
    constants = inputs.constants
    n_window_rows, n_window_cols = constants["n_window_rows"], constants["n_window_cols"]
    n, first_ramp = spectra.shape[0], int(inputs.before["chunk"][1])
    ramps = get_ramps(inputs)[first_ramp : first_ramp + n, n_window_rows:]
    rows = np.real(np.fft.ifft(spectra * ramps[:, None, :], axis=2)) * n_window_cols
    return rows[:, :, constants["col_offset"] : constants["col_offset"] + constants["width"]]


def store_rows(
    inputs: KernelInputs, values: np.ndarray, first: int, n_layout_frames: int, tolerance: float = ROUNDING_TOLERANCE
) -> np.ndarray:
    """
    out with the values [frames, n_rows, width] of the frames first:: as float32 in tiles, or with int16_rows rounded to
    int16 minus offset (round_to_int16 with tolerance), row by row, two per u32, each row from a new u32
    """
    constants = inputs.constants
    n, n_rows, width = values.shape
    if not constants["int16_rows"]:
        out = inputs.before["out"].view(np.float32).astype(np.float64)
        out[get_tile_indices(n_rows, width, n_layout_frames, first + np.arange(n))] = values
        return out
    row_values = 2 * constants["words_per_row"]
    region = slice(first * n_rows * row_values, (first + n) * n_rows * row_values)
    out = inputs.before["out"].view(np.int16).copy()
    rows = out[region].reshape(n, n_rows, row_values)
    captured = inputs.after["out"].view(np.int16)[region].reshape(n, n_rows, row_values)[:, :, :width]
    rows[:, :, :width] = round_to_int16(values, constants["offset"], captured, tolerance)
    rows[:, :, width:] = 0
    return out.view(np.uint32)


def get_shift_columns(inputs: KernelInputs) -> dict[str, np.ndarray]:
    """
    masknmf's apply_rigid_shifts along the columns of the window of each frame of the chunk: the inverse DFT of the DFT
    times the row ramp, the rows first_row: of the frame into window_rows [chunk.x, n_rows, width]
    """
    window_rows = get_window_rows(inputs, get_shifted_columns(inputs))
    expected = as_complex(inputs.before["window_rows"])
    expected[: window_rows.size] = window_rows.ravel()
    return {"window_rows": as_pairs(expected)}


def get_shift_columns_forward(inputs: KernelInputs) -> dict[str, np.ndarray]:
    """the DFTs of the columns of shift_columns times the row ramp, into spectra [chunk.x, width, n_window_rows]"""
    spectra = get_shifted_columns(inputs).transpose(0, 2, 1)
    expected = as_complex(inputs.before["spectra"])
    expected[: spectra.size] = spectra.ravel()
    return {"spectra": as_pairs(expected)}


def get_shift_columns_inverse(inputs: KernelInputs) -> dict[str, np.ndarray]:
    """the inverse DFTs of the columns of spectra [chunk.x, width, n_window_rows] of shift_columns_forward"""
    constants = inputs.constants
    n, width, n_window_rows = int(inputs.before["chunk"][0]), constants["width"], constants["n_window_rows"]
    spectra = as_complex(inputs.before["spectra"])[: n * width * n_window_rows].reshape(n, width, n_window_rows)
    window_rows = get_window_rows(inputs, spectra.transpose(0, 2, 1))
    expected = as_complex(inputs.before["window_rows"])
    expected[: window_rows.size] = window_rows.ravel()
    return {"window_rows": as_pairs(expected)}


def get_window_rows_input(inputs: KernelInputs) -> np.ndarray:
    """[chunk.x, n_rows, width] the complex rows of window_rows"""
    constants = inputs.constants
    n, n_rows, width = int(inputs.before["chunk"][0]), constants["n_rows"], constants["width"]
    return as_complex(inputs.before["window_rows"])[: n * n_rows * width].reshape(n, n_rows, width)


def get_shift_rows(inputs: KernelInputs) -> dict[str, np.ndarray]:
    """
    masknmf's apply_rigid_shifts along the rows of window_rows: the real part of the inverse DFT of the DFT of each row
    of the window times the column ramp, at the columns of the frame, into out
    """
    values = get_shifted_rows(inputs, get_row_spectra(inputs, get_window_rows_input(inputs)))
    chunk = inputs.before["chunk"]
    return {"out": store_rows(inputs, values, int(chunk[2]), inputs.constants["n_out_frames"])}


def get_shift_rows_forward(inputs: KernelInputs) -> dict[str, np.ndarray]:
    """the DFTs of the rows of the window of window_rows into spectra [chunk.x, n_rows, n_window_cols]"""
    spectra = get_row_spectra(inputs, get_window_rows_input(inputs))
    expected = as_complex(inputs.before["spectra"])
    expected[: spectra.size] = spectra.ravel()
    return {"spectra": as_pairs(expected)}


def get_shift_rows_inverse(inputs: KernelInputs) -> dict[str, np.ndarray]:
    """the rows of shift_rows from the spectra [chunk.x, n_rows, n_window_cols] of shift_rows_forward, into out"""
    constants = inputs.constants
    chunk = inputs.before["chunk"]
    n, n_rows, n_window_cols = int(chunk[0]), constants["n_rows"], constants["n_window_cols"]
    spectra = as_complex(inputs.before["spectra"])[: n * n_rows * n_window_cols].reshape(n, n_rows, n_window_cols)
    values = get_shifted_rows(inputs, spectra)
    return {"out": store_rows(inputs, values, int(chunk[2]), constants["n_out_frames"])}


def get_apply_rigid_shifts_views(inputs: KernelInputs) -> dict[str, View]:
    constants, before = inputs.constants, inputs.before
    n, n_rows, width = int(before["chunk"][0]), constants["n_rows"], constants["width"]
    n_window_rows, n_window_cols = constants["n_window_rows"], constants["n_window_cols"]
    views = {"chunk": View("values", (4,))}
    if "ramps" in before:
        views["ramps"] = View("lines", (get_ramps(inputs).shape[0], n_window_rows + n_window_cols, 2), complex=True)
    if "raw" in before:
        bits = 0 if constants["raw_float"] else constants["raw_bits"]
        views["raw"] = view_raw_frames(before["raw"], bits, not constants["raw_unsigned"], constants["raw_rows"], width)
    if "window_rows" in before:
        views["window_rows"] = View("images", (n, n_rows, width, 2), complex=True)
    if "spectra" in before:
        columns = inputs.dispatch.kernel["entry_point"].startswith("shift_columns")
        shape = (n, width, n_window_rows) if columns else (n, n_rows, n_window_cols)
        views["spectra"] = View("images", (*shape, 2), complex=True)
    if "out" in before:
        views["out"] = view_corrected_frames(inputs)
    return views


def get_apply_pwrigid_shifts(inputs: KernelInputs) -> dict[str, np.ndarray]:
    """
    masknmf's apply_pwrigid_shifts on the rows first_row:first_row + n_rows of the frames of the chunk: the shifts of
    the patches interpolated at the normalized pixel centers grid_y, grid_x (grid_sample bilinear, align_corners False,
    border padding), each frame sampled at the pixels minus their shifts (grid_sample bicubic, align_corners False,
    border padding), into out
    """
    constants, before = inputs.constants, inputs.before
    height, width, first_row, n_rows = (constants[name] for name in ("height", "width", "first_row", "n_rows"))
    n_patch_rows, n_patch_cols = constants["n_patch_rows"], constants["n_patch_cols"]
    chunk = before["chunk"]
    frames = torch.from_numpy(get_shift_frames(inputs))
    n, first_shift = frames.shape[0], int(chunk[1])
    shifts = before["shifts"].reshape(-1, n_patch_rows, n_patch_cols, 2)[first_shift : first_shift + n]
    field = torch.from_numpy(shifts.transpose(0, 3, 1, 2).astype(np.float64))
    grid_y = before["grid_y"][first_row : first_row + n_rows, None]
    centers = np.stack(np.broadcast_arrays(before["grid_x"][:width], grid_y), axis=-1)
    centers = torch.from_numpy(centers.astype(np.float64)).expand(n, -1, -1, -1)
    pixel_shifts = F.grid_sample(field, centers, mode="bilinear", padding_mode="border", align_corners=False)
    rows = torch.arange(first_row, first_row + n_rows, dtype=torch.float64)[:, None] - pixel_shifts[:, 0]
    columns = torch.arange(width, dtype=torch.float64) - pixel_shifts[:, 1]
    coordinates = torch.stack([(2 * columns + 1) / width - 1, (2 * rows + 1) / height - 1], dim=-1)
    corrected = F.grid_sample(frames[:, None], coordinates, mode="bicubic", padding_mode="border", align_corners=False)
    out = store_rows(inputs, corrected[:, 0].numpy(), int(chunk[2]), constants["n_out_frames"], PWRIGID_TOLERANCE)
    return {"out": out}


def get_apply_pwrigid_shifts_views(inputs: KernelInputs) -> dict[str, View]:
    constants = inputs.constants
    width = constants["width"]
    bits = 0 if constants["raw_float"] else constants["raw_bits"]
    return {
        "raw": view_raw_frames(inputs.before["raw"], bits, not constants["raw_unsigned"], constants["raw_rows"], width),
        "grid_y": View("line", (constants["height"],)),
        "grid_x": View("line", (width,)),
        "out": view_corrected_frames(inputs),
        "chunk": View("values", (4,)),
    }


def get_chunk_mean(inputs: KernelInputs) -> dict[str, np.ndarray]:
    """
    masknmf's interpolate_to_border of the corrected frames of the part, in tiles, with their shifts, and their sum,
    added to sums after the first part; after the last part the sums divided by the frames of the chunk into means
    """
    constants, before = inputs.constants, inputs.before
    height, width, n_chunk = constants["height"], constants["width"], constants["n_chunk"]
    n, first, last_part, first_mean = (int(word) for word in before["part"])
    tiles = before["tiles"].astype(np.float64)
    frames = tiles[get_tile_indices(height, width, constants["tile_frames"], np.arange(n))]
    if constants["interpolate_to_border"]:
        shifts = before["shifts"].reshape(-1, 2)[first : first + n]
        frames = interpolate_to_border(frames, shifts)
    total = frames.sum(axis=0).ravel()
    if first > 0:
        total += before["sums"][: height * width]
    sums, means = before["sums"].astype(np.float64), before["means"].astype(np.float64)
    if last_part:
        means[first_mean : first_mean + height * width] = total / n_chunk
    else:
        sums[: height * width] = total
    return {"sums": sums, "means": means}


def interpolate_to_border(frames: np.ndarray, shifts: np.ndarray) -> np.ndarray:
    """
    masknmf's interpolate_to_border of frames [n, height, width] with their float32 shifts [n, 2]: the rows that a shift
    s moves in from beyond the frame (y <= s for s > 0, y >= s + height for s < 0) copies of row fix(s + sign(s)) (from
    the end if negative), then the columns likewise, a row copied with its columns as they were
    """
    n, height, width = frames.shape
    bordered = frames.copy()
    for t in range(n):
        rows, source_row = get_border(shifts[t, 0], height)
        columns, source_column = get_border(shifts[t, 1], width)
        # the columns first, then the rows over them, copies of the rows of the frame
        if columns.any():
            bordered[t][:, columns] = frames[t][:, source_column, None]
        if rows.any():
            bordered[t][rows] = frames[t][source_row]
    return bordered


def get_border(shift: np.float32, n: int) -> tuple[np.ndarray, int]:
    """
    whether the float32 shift moves each position of an axis of n pixels in from beyond the frame, and the position
    that they copy, fix(shift + sign(shift)), from the end if negative
    """
    positions = np.arange(n, dtype=np.float32)
    border = ((shift >= positions) & (shift > 0)) | ((shift + np.float32(n) <= positions) & (shift < 0))
    source = int(np.trunc(shift + np.sign(shift)))
    return border, source + n if source < 0 else source


def get_chunk_mean_views(inputs: KernelInputs) -> dict[str, View]:
    constants = inputs.constants
    height, width = constants["height"], constants["width"]
    return {
        "tiles": view_tiles(height * constants["n_tiles"], constants["tile_frames"]),
        "shifts": View("image", (inputs.before["shifts"].size // 2, 2)),
        "sums": View("image", (height, width)),
        "means": View("images", (inputs.before["means"].size // (height * width), height, width)),
        "part": View("values", (4,)),
    }


def get_pixel_median(inputs: KernelInputs) -> dict[str, np.ndarray]:
    """
    the median of each pixel over n_frames frames: torch.quantile(frames, 0.5, dim=0) (masknmf's first template), or
    np.median with numpy_median
    """
    constants, before = inputs.constants, inputs.before
    n_frames = constants["n_frames"]
    n_pixels, first = int(before["pixels"][0]), int(before["pixels"][1])
    values = get_raw_values(before["input"], constants["raw_bits"], constants["raw_signed"])
    frames = values[: n_frames * n_pixels].reshape(n_frames, n_pixels).astype(np.float32)
    medians = before["medians"].copy()
    if constants["numpy_median"]:
        medians[first : first + n_pixels] = np.median(frames, axis=0)
        return {"medians": medians}
    # torch.quantile takes at most 2^24 values at once
    pixels_per_quantile = (1 << 24) // n_frames
    for start in range(0, n_pixels, pixels_per_quantile):
        stop = min(start + pixels_per_quantile, n_pixels)
        quantiles = torch.quantile(torch.from_numpy(frames[:, start:stop]), 0.5, dim=0)
        medians[first + start : first + stop] = quantiles.numpy()
    return {"medians": medians}


def get_pixel_median_views(inputs: KernelInputs) -> dict[str, View]:
    constants = inputs.constants
    # the input holds the pixels of a band of rows of the frames, of a width that the dispatch does not give
    dtype = get_raw_dtype(constants["raw_bits"], constants["raw_signed"])
    return {
        "input": View("image", (constants["n_frames"], int(inputs.before["pixels"][0])), dtype=dtype),
        "medians": View("line", (inputs.before["medians"].size,)),
        "pixels": View("values", (4,)),
    }


def get_frame_texture(inputs: KernelInputs) -> dict[str, np.ndarray]:
    """the texels of the texture, the values of the frame at the same row and column, rows stride values apart"""
    width, height, _ = inputs.dispatch.bindings[1].texture_size
    frame = inputs.before["frame"]
    rows = np.arange(height)[:, None] * inputs.constants["stride"]
    return {"texture": frame[rows + np.arange(width)].ravel()}


def get_frame_texture_views(inputs: KernelInputs) -> dict[str, View]:
    width, height, _ = inputs.dispatch.bindings[1].texture_size
    stride = inputs.constants["stride"]
    return {
        "frame": View("image", (inputs.before["frame"].size // stride, stride)),
        "texture": View("image", (height, width)),
    }


def get_highpass_frames(inputs: KernelInputs) -> dict[str, np.ndarray]:
    """
    masknmf's _highpass_relu of the raw frames with the kernel of the taps, of the rows rows.y:rows.y + rows.z: the
    frames with torch's reflect padding (numpy's reflect) correlated with the kernel, here by FFTs, the values below 0
    set to 0
    """
    constants, before = inputs.constants, inputs.before
    height, width, radius = constants["height"], constants["width"], constants["radius"]
    raw_first_row, raw_rows = constants["raw_first_row"], constants["raw_rows"]
    n, first_row, n_rows = (int(word) for word in before["rows"][:3])
    raw_values = get_raw_values(before["raw"], constants["raw_bits"], not constants["raw_unsigned"])
    raw = get_frames(raw_values, raw_rows, width)
    taps = before["taps"].reshape(-1, 4)[: constants["n_taps"]]
    kernel = np.zeros((1, 2 * radius + 1, 2 * radius + 1))
    kernel[0, taps[:, 0].astype(int) + radius, taps[:, 1].astype(int) + radius] = taps[:, 2]
    out = before["out"].astype(np.float64)
    rows = out[: n * n_rows * width].reshape(n, n_rows, width)
    for first in range(0, n, HIGHPASS_FRAMES):
        frames = np.zeros((min(HIGHPASS_FRAMES, n - first), height, width))
        frames[:, raw_first_row : raw_first_row + raw_rows] = raw[first : first + frames.shape[0]]
        padded = np.pad(frames, ((0, 0), (radius, radius), (radius, radius)), mode="reflect")
        highpassed = scipy.signal.fftconvolve(padded, kernel[:, ::-1, ::-1], mode="valid", axes=(1, 2))
        rows[first : first + frames.shape[0]] = np.maximum(highpassed[:, first_row : first_row + n_rows], 0)
    return {"out": out}


def get_highpass_frames_views(inputs: KernelInputs) -> dict[str, View]:
    constants = inputs.constants
    width, raw_rows, signed = constants["width"], constants["raw_rows"], not constants["raw_unsigned"]
    n, _, n_rows = (int(word) for word in inputs.before["rows"][:3])
    return {
        "raw": view_raw_frames(inputs.before["raw"], constants["raw_bits"], signed, raw_rows, width),
        "taps": View("image", (constants["n_taps"], 4)),
        "out": View("images", (n, n_rows, width)),
        "rows": View("values", (4,)),
    }


def get_patch_windows(inputs: KernelInputs, frames: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """
    masknmf's _valid_pixel_identifier of the frames of the batch with the rigid shifts s: [frames, patch_height] and
    [frames, patch_width], the positions within max_deviation of -s, the bounds in float32 as masknmf computes them
    """
    constants = inputs.constants
    rigid_shifts = torch.from_numpy(inputs.before["rigid_shifts"].reshape(-1, 2)[frames])
    deviations = torch.tensor([constants["max_deviation_rows"], constants["max_deviation_cols"]])
    lower, upper = -1 * rigid_shifts - deviations, -1 * rigid_shifts + deviations
    rows, columns = _valid_pixel_identifier(lower, upper, constants["patch_height"], constants["patch_width"])
    return rows.numpy(), columns.numpy()


def get_patch_peaks(inputs: KernelInputs) -> dict[str, np.ndarray]:
    """
    per patch of the dispatch, the cross-correlation with its patch of the template, the real inverse DFTs (without
    1 / patch_width) of the Hermitian rows of columns: its maximum, the maximum of the positions in the window of its
    frame (get_patch_windows) and the first of them in row-major order with it, the lowest f32 and patch_height
    patch_width for none
    """
    constants, before = inputs.constants, inputs.before
    patch_height, patch_width, n_patches = constants["patch_height"], constants["patch_width"], constants["n_patches"]
    n_half = constants["n_half"]
    n, first = inputs.grid[0], int(before["spectra"][1])
    columns = as_complex(before["columns"])[: n * patch_height * n_half].reshape(n, patch_height, n_half)
    cross_correlations = np.fft.irfft(columns, n=patch_width, axis=2) * patch_width
    rows, window_columns = get_patch_windows(inputs, (first + np.arange(n)) // n_patches)
    window = rows[:, :, None] & window_columns[:, None, :]
    values = np.where(window, cross_correlations, -np.inf).reshape(n, -1)
    captured = inputs.after["peaks"].view(PEAK)[first : first + n]["position"]
    positions = choose_positions(values, captured, PEAK_TOLERANCE)
    peaks = before["peaks"].view(PEAK).copy()
    expected = peaks[first : first + n]
    expected["maximum"] = cross_correlations.reshape(n, -1).max(axis=1)
    has_window = window.reshape(n, -1).any(axis=1)
    expected["valid_maximum"] = np.where(has_window, values.max(axis=1), LOWEST)
    expected["position"] = np.where(has_window, positions, patch_height * patch_width)
    expected["zero"] = 0
    # the scale of the maxima, also of the lowest f32 of the patches without a window: the largest magnitude of the
    # cross-correlations
    scales = np.zeros_like(peaks)
    scales["maximum"] = scales["valid_maximum"] = np.abs(cross_correlations).max()
    return {"peaks": (peaks, scales)}


def get_patch_peaks_views(inputs: KernelInputs) -> dict[str, View]:
    constants = inputs.constants
    n_values = 2 * constants["patch_height"] * constants["n_half"]
    shape = (inputs.before["columns"].size // n_values, constants["patch_height"], constants["n_half"], 2)
    return {
        "columns": View("images", shape, complex=True),
        "rigid_shifts": View("image", (inputs.before["rigid_shifts"].size // 2, 2)),
        "spectra": View("values", (4,)),
    }


def get_patch_integer_shifts(inputs: KernelInputs) -> dict[str, np.ndarray]:
    """
    masknmf's integer shifts of the patches of _estimate_patchwise_rigid_shifts from their peaks: the first position
    in row-major order of the maximum of the cross-correlation of each patch, the positions outside the window of its
    frame set to -|amax|, amax the maximum of all patches of the batch, as (row, column)
    """
    constants, before = inputs.constants, inputs.before
    patch_height, patch_width = constants["patch_height"], constants["patch_width"]
    n = int(before["spectra"][0])
    peaks = before["peaks"].view(PEAK)[:n]
    invalid_value = -abs(peaks["maximum"].max())
    rows, columns = get_patch_windows(inputs, np.arange(n) // constants["n_patches"])
    outside = ~(rows[:, :, None] & columns[:, None, :]).reshape(n, patch_height * patch_width)
    first_invalid = np.where(outside.any(axis=1), np.argmax(outside, axis=1), NO_POSITION)
    best, positions = peaks["valid_maximum"], peaks["position"].astype(np.int64)
    replaced = (first_invalid != NO_POSITION) & (best <= invalid_value)
    replacement = np.where(best == invalid_value, np.minimum(positions, first_invalid), first_invalid)
    positions = np.where(replaced, replacement, positions)
    shifts = before["shifts"].astype(np.float64)
    shifts[: 2 * n] = np.stack(np.divmod(positions, patch_width), axis=1).ravel()
    return {"shifts": shifts}


def get_patch_integer_shifts_views(inputs: KernelInputs) -> dict[str, View]:
    n = int(inputs.before["spectra"][0])
    return {
        "rigid_shifts": View("image", (inputs.before["rigid_shifts"].size // 2, 2)),
        "shifts": View("image", (n, 2)),
        "spectra": View("values", (4,)),
    }


def get_tile_frames(inputs: KernelInputs) -> dict[str, np.ndarray]:
    """
    the columns first_column:first_column + width of the rows source_first_row:source_first_row + n_rows of the frames
    of the chunk into the rows first_row: of movie in tiles, 0 beyond the chunk: float32 values, or with int16_values
    int16 values two per u32, rounded minus offset unless the chunk holds them in int16 rows
    """
    constants, before = inputs.constants, inputs.before
    width, source_width, first_column = constants["width"], constants["source_width"], constants["first_column"]
    n_rows, source_rows, source_first_row = constants["n_rows"], constants["source_rows"], constants["source_first_row"]
    int16_values, int16_rows = constants["int16_values"], constants["int16_rows"]
    n, first_frame = int(before["chunk"][0]), int(before["chunk"][1])
    n_columns = constants["words_per_row"] * constants["values_per_word"]
    copied = max(0, min(width, source_width - first_column))
    source = before["frames"].view(np.int16 if int16_rows else np.float32)
    row_values = 2 * constants["source_words_per_row"] if int16_rows else source_width
    rows = source[: n * source_rows * row_values].reshape(n, source_rows, row_values)[:, source_first_row:]
    values = np.zeros((n, n_rows, n_columns))
    values[:, :, :copied] = rows[:, :n_rows, first_column : first_column + copied]
    indices = get_tile_indices(n_rows, n_columns, constants["n_frames"], first_frame + np.arange(n))
    indices += constants["first_row"] * -(-width // TILE_WIDTH) * constants["n_frames"] * TILE_WIDTH
    if not int16_values:
        movie = before["movie"].view(np.float32).astype(np.float64)
        movie[indices] = values
        return {"movie": movie}
    movie = before["movie"].view(np.int16).copy()
    rounded = np.clip(np.round(values) - constants["offset"], -32768, 32767)
    movie[indices] = rounded if not int16_rows else np.where(np.arange(n_columns) < copied, values, rounded)
    return {"movie": movie.view(np.uint32)}


def get_tile_frames_views(inputs: KernelInputs) -> dict[str, View]:
    constants, before = inputs.constants, inputs.before
    source_rows, n_frames = constants["source_rows"], constants["n_frames"]
    if constants["int16_rows"]:
        frames = view_raw_frames(before["frames"], 16, True, source_rows, 2 * constants["source_words_per_row"])
    else:
        frames = view_raw_frames(before["frames"], 0, True, source_rows, constants["source_width"])
    n_values = before["movie"].size * constants["values_per_word"]
    dtype = "int16" if constants["int16_values"] else "float32"
    return {
        "frames": frames,
        "movie": view_tiles(n_values // (n_frames * TILE_WIDTH), n_frames, dtype),
        "chunk": View("values", (4,)),
    }


REFERENCES = {
    "fft_test.transform_rows": Reference(get_transform_rows, 1e-6),
    "real_fft_rows.real_fft_rows": Reference(get_real_fft_rows, 1e-6),
    "fft_columns.fft_columns": Reference(get_fft_columns, 1e-6),
    "fft_columns.ifft_columns": Reference(get_ifft_columns, 1e-6),
    "cross_correlation_peaks.cross_correlation_peaks": Reference(get_cross_correlation_peaks, 1e-6),
    "integer_shifts.integer_shifts": Reference(get_integer_shifts, 0),
    "subpixel_shifts.subpixel_sums": Reference(get_subpixel_sums, 1e-5),
    "subpixel_shifts.subpixel_step": Reference(get_subpixel_step, 0),
    "apply_rigid_shifts.shift_columns": Reference(get_shift_columns, 1e-6),
    "apply_rigid_shifts.shift_columns_forward": Reference(get_shift_columns_forward, 1e-6),
    "apply_rigid_shifts.shift_columns_inverse": Reference(get_shift_columns_inverse, 1e-6),
    "apply_rigid_shifts.shift_rows": Reference(get_shift_rows, 1e-6),
    "apply_rigid_shifts.shift_rows_forward": Reference(get_shift_rows_forward, 1e-6),
    "apply_rigid_shifts.shift_rows_inverse": Reference(get_shift_rows_inverse, 1e-6),
    "apply_pwrigid_shifts.apply_pwrigid_shifts": Reference(get_apply_pwrigid_shifts, PWRIGID_TOLERANCE),
    "chunk_mean.chunk_mean": Reference(get_chunk_mean, 1e-6),
    "pixel_median.pixel_median": Reference(get_pixel_median, 0),
    "frame_texture.frame_texture": Reference(get_frame_texture, 0),
    "highpass_frames.highpass_frames": Reference(get_highpass_frames, 1e-5),
    "patch_shifts.patch_peaks": Reference(get_patch_peaks, 1e-6),
    "patch_shifts.patch_integer_shifts": Reference(get_patch_integer_shifts, 0),
    "tile_frames.tile_frames": Reference(get_tile_frames, 0),
}
VIEWS = {
    "fft_test.transform_rows": get_transform_rows_views,
    "real_fft_rows.real_fft_rows": get_real_fft_rows_views,
    "fft_columns.fft_columns": get_fft_columns_views,
    "fft_columns.ifft_columns": get_ifft_columns_views,
    "cross_correlation_peaks.cross_correlation_peaks": get_cross_correlation_peaks_views,
    "integer_shifts.integer_shifts": get_integer_shifts_views,
    "subpixel_shifts.subpixel_sums": get_subpixel_sums_views,
    "subpixel_shifts.subpixel_step": get_subpixel_step_views,
    **{
        f"apply_rigid_shifts.{entry_point}": get_apply_rigid_shifts_views
        for entry_point in (
            "shift_columns",
            "shift_columns_forward",
            "shift_columns_inverse",
            "shift_rows",
            "shift_rows_forward",
            "shift_rows_inverse",
        )
    },
    "apply_pwrigid_shifts.apply_pwrigid_shifts": get_apply_pwrigid_shifts_views,
    "chunk_mean.chunk_mean": get_chunk_mean_views,
    "pixel_median.pixel_median": get_pixel_median_views,
    "frame_texture.frame_texture": get_frame_texture_views,
    "highpass_frames.highpass_frames": get_highpass_frames_views,
    "patch_shifts.patch_peaks": get_patch_peaks_views,
    "patch_shifts.patch_integer_shifts": get_patch_integer_shifts_views,
    "tile_frames.tile_frames": get_tile_frames_views,
}
