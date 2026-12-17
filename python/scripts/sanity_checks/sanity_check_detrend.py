"""
Compare the WGSL maximin spline detrending (SplineDetrender) against masknmf's MaximinSplineDetrend on the CPU, on the
traces of small_movie.tif: the raw traces of its pixels, in rows and in the compressor's tiles (see TILE_WIDTH), the
traces of U V of its compression by the Compressor, the raw traces of 256 pixels repeated to 10000 frames, and the
first 30 frames of the raw traces, too short for the windows. maximin.wgsl computes the 2000 frames in two segments
and the 10000 frames in seven. With the detrenders of masknmf's pipelines (spline_detrender) at 11 frames per second,
sigma 0.3 s: the 2p compression (a window of 40 s, a knot every 25 s) and demixing (20 s, 20 s), with mirrored edges;
the 1p compression (15 s, 10 s) and demixing (15 s, 10 s, the knots dense at the start from 0.5 s on), with "line"
edges.

The detrended traces and the coefficients of WGSL and of masknmf (float32) are compared to the same steps in float64
from the same traces with the same Gaussian and basis: with mirrored edges numpy's reflect padding and scipy's
minimum_filter1d and maximum_filter1d in mirror mode, which is torch's reflect padding; with "line" edges the point
reflection about the lines through the first and the last frames, then the stages without padding; and the solve
matrix in float64. The WGSL errors must be at most 2x masknmf's, relative to the max of the float64 values, and the
tiles must give the values of the rows. With sigma 0.1 the Gaussian rounds to the identity in float32 (its tails are
2e-22 and the traces are at least 21), so the envelope must equal scipy's min and max filters of the float32 traces
exactly.
"""

import warnings

import numpy as np
import pandas as pd
import pygfx
import tifffile
import torch
from scipy.ndimage import maximum_filter1d, minimum_filter1d

import fastplotlib as fpl
from masknmf.compression.preprocessing import MaximinSplineDetrend, geometric_knot_positions

from w_fastophys.core import select_adapter, SplineDetrender
from w_fastophys.core._gpu import create_buffer, read_buffer, round_up
from w_fastophys.core._tiles import TILE_WIDTH, get_tiled_width, untile_movie
from w_fastophys.compress import get_compression, Compressor

adapter = fpl.enumerate_adapters()[0]
print(adapter.info.device)
select_adapter(adapter)
torch.set_num_threads(16)
device = pygfx.renderers.wgpu.get_shared().device

frame_rate = 11.0
# masknmf's spline_detrender of its pipelines, sigma 0.3 s: the window and the seconds per knot, the edge mode, and
# the first knot of the knots dense at the start (growth 1.5) or None
pipeline_detrenders = {
    "2p compression": (40, 25, "mirror", None),
    "2p demixing": (20, 20, "mirror", None),
    "1p compression": (15, 10, "line", None),
    "1p demixing": (15, 10, "line", 0.5),
}

movie = tifffile.imread("./data/small_movie.tif").astype(np.float32)
n_frames, height, width = movie.shape
raw = np.ascontiguousarray(movie.reshape(n_frames, -1).T)
compression = get_compression(Compressor().compress(movie))
uv = torch.sparse.mm(compression["u"].coalesce(), compression["v"]).numpy()
long_raw = np.tile(raw[:: raw.shape[0] // 256][:256], 5)
short_raw = np.ascontiguousarray(raw[:, :30])


def get_parameters(name: str, n: int) -> dict:
    """masknmf's spline_detrender of a pipeline for n frames"""
    window_seconds, knot_seconds, edge_mode, first_seconds = pipeline_detrenders[name]
    num_knots = max(4, int(n / frame_rate / knot_seconds))
    knot_positions = None
    if first_seconds is not None:
        positions = geometric_knot_positions(n, frame_rate, first_seconds, 1.5, knot_seconds)
        if positions:
            knot_positions, num_knots = positions, len(positions)
    return {
        "num_knots": num_knots,
        "knot_positions": knot_positions,
        "window": int(window_seconds * frame_rate),
        "sigma": max(2.0, 0.3 * frame_rate),
        "edge_mode": edge_mode,
    }


def detrend_wgsl(traces: np.ndarray, parameters: dict) -> tuple[np.ndarray, np.ndarray, SplineDetrender]:
    """the detrended traces and the coefficients [n, rank] of SplineDetrender, traces in rows"""
    n, n_t = traces.shape
    detrender = SplineDetrender(n_t, **parameters)
    padded = np.zeros((n, round_up(n_t, 4)), dtype=np.float32)
    padded[:, :n_t] = traces
    buffer = create_buffer(device, padded)
    rank4 = round_up(detrender.spline_rank, 4)
    coefficients = create_buffer(device, np.zeros((n, rank4), dtype=np.float32))
    encoder = device.create_command_encoder()
    detrender.encode(encoder, buffer, n, coefficients=coefficients)
    device.queue.submit([encoder.finish()])
    detrended = read_buffer(buffer, np.float32, padded.shape)[:, :n_t].copy()
    return detrended, read_buffer(coefficients, np.float32, (n, rank4))[:, : detrender.spline_rank].copy(), detrender


def detrend_wgsl_tiled(parameters: dict) -> tuple[np.ndarray, np.ndarray]:
    """the detrended raw traces and their coefficients from the movie in tiles"""
    n_tiles = get_tiled_width(width) // TILE_WIDTH
    tiles = np.zeros((height, n_tiles * TILE_WIDTH, n_frames), dtype=np.float32)
    tiles[:, :width] = movie.transpose(1, 2, 0)
    tiles = tiles.reshape(height, n_tiles, TILE_WIDTH, n_frames).transpose(0, 1, 3, 2)
    buffer = create_buffer(device, np.ascontiguousarray(tiles))
    detrender = SplineDetrender(n_frames, **parameters)
    rank4 = round_up(detrender.spline_rank, 4)
    coefficients = create_buffer(device, np.zeros((height * width, rank4), dtype=np.float32))
    encoder = device.create_command_encoder()
    detrender.encode(encoder, buffer, height * width, tiled_width=width, coefficients=coefficients)
    device.queue.submit([encoder.finish()])
    values = read_buffer(buffer, np.float32, (tiles.size,))
    detrended = untile_movie(values, n_frames, width).reshape(n_frames, -1).T
    return detrended, read_buffer(coefficients, np.float32, (height * width, rank4))[:, : detrender.spline_rank]


def detrend_float64(
    traces: np.ndarray, masknmf_detrender: MaximinSplineDetrend, knot_positions: list[float] | None
) -> tuple[np.ndarray, np.ndarray]:
    """masknmf's steps in float64 with its Gaussian and window, the basis in float64 and its solve matrix"""
    weights = masknmf_detrender.gaussian_kernel.view(-1).numpy().astype(np.float64)
    radius = (weights.size - 1) // 2
    window = masknmf_detrender.window
    half = window // 2
    n_t = traces.shape[1]
    x = traces.astype(np.float64)
    if masknmf_detrender.edge_mode == "line":
        # the point reflection about the lines through the first and the last n frames, then no more padding
        padding = 2 * half + radius
        n = max(1, min(max(2, half), n_t))
        s = np.arange(n, dtype=np.float64)
        fit = np.ones(1) if n == 1 else (s @ s - s * s.sum()) / (n * (s @ s) - s.sum() ** 2)
        a0 = x[:, :n] @ fit
        a1 = x[:, ::-1][:, :n] @ fit
        left = 2 * a0[:, None] - x[:, 1 : padding + 1][:, ::-1]
        right = 2 * a1[:, None] - x[:, -padding - 1 : -1][:, ::-1]
        padded = np.concatenate([left, x, right], axis=1)
        n_smoothed = n_t + 4 * half
        smoothed = sum(weights[k] * padded[:, k : k + n_smoothed] for k in range(weights.size))
        rolling_min = minimum_filter1d(smoothed, window, axis=1)[:, half : n_smoothed - half]
        envelope = maximum_filter1d(rolling_min, window, axis=1)[:, half : half + n_t]
    else:
        padded = np.pad(x, ((0, 0), (radius, radius)), mode="reflect")
        smoothed = sum(weights[k] * padded[:, k : k + n_t] for k in range(weights.size))
        envelope = minimum_filter1d(smoothed, window, axis=1, mode="mirror")
        envelope = maximum_filter1d(envelope, window, axis=1, mode="mirror")
    num_knots = masknmf_detrender.basis.shape[1] - 4
    basis = MaximinSplineDetrend._build_basis(
        n_t, MaximinSplineDetrend._resolve_interior_knots(num_knots, knot_positions), 3
    )
    coefficients = envelope @ np.linalg.solve(basis.T @ basis, basis.T).T
    return x - coefficients @ basis.T, coefficients


def relative_error(x: np.ndarray, reference: np.ndarray) -> float:
    """max error relative to the max of the reference"""
    return float(np.abs(x.astype(np.float64) - reference).max() / np.abs(reference).max())


results = []
cases = [("raw", raw), ("U V", uv), ("raw, 10000 frames", long_raw), ("raw, 30 frames", short_raw)]
for (case, traces), name in ((c, n) for c in cases for n in pipeline_detrenders):
    parameters = get_parameters(name, traces.shape[1])
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        detrended, coefficients, detrender = detrend_wgsl(traces, parameters)
        masknmf_detrender = MaximinSplineDetrend(traces.shape[1], **parameters)
    detrended_masknmf, coefficients_masknmf = masknmf_detrender(torch.from_numpy(traces.T.copy()))
    detrended64, coefficients64 = detrend_float64(traces, masknmf_detrender, parameters["knot_positions"])
    row = {
        "traces": case,
        "detrender": name,
        "window": detrender.window,
        "masknmf window": masknmf_detrender.window,
        "warnings": len(caught),
    }
    for quantity, wgsl, masknmf_value, reference in (
        ("detrended", detrended, detrended_masknmf.numpy().T, detrended64),
        ("coefficients", coefficients, coefficients_masknmf.numpy().T, coefficients64),
    ):
        row[f"{quantity} wgsl"] = relative_error(wgsl, reference)
        row[f"{quantity} torch_float32"] = relative_error(masknmf_value, reference)
    if case == "raw":
        detrended_tiled, coefficients_tiled = detrend_wgsl_tiled(parameters)
        row["tiles = rows"] = np.array_equal(detrended_tiled, detrended) and np.array_equal(
            coefficients_tiled, coefficients
        )
    results.append(row)
    print(row)

# the envelope with the Gaussian of sigma 0.1, the identity in float32, from encode_maximin: encode replaces it with
# its residuals
parameters = {**get_parameters("2p demixing", n_frames), "sigma": 0.1}
detrender = SplineDetrender(n_frames, **parameters)
padded = np.zeros((raw.shape[0], round_up(n_frames, 4)), dtype=np.float32)
padded[:, :n_frames] = raw
encoder = device.create_command_encoder()
detrender.encode_maximin(encoder, create_buffer(device, padded), raw.shape[0])
device.queue.submit([encoder.finish()])
envelope = read_buffer(detrender.envelope, np.float32, padded.shape)[:, :n_frames]
window = detrender.window
expected = maximum_filter1d(minimum_filter1d(raw, window, axis=1, mode="mirror"), window, axis=1, mode="mirror")
exact_envelope = np.array_equal(envelope, expected)
print(f"envelope with sigma 0.1 equal to scipy's min and max filters: {exact_envelope}")

table = pd.DataFrame(results)
print("errors relative to the max of the float64 values")
print(table.to_string(index=False, float_format="%.2e"))
passed = (
    (table["window"] == table["masknmf window"]).all()
    and (table["detrended wgsl"] <= 2 * table["detrended torch_float32"]).all()
    and (table["coefficients wgsl"] <= 2 * table["coefficients torch_float32"]).all()
    and table["tiles = rows"].dropna().astype(bool).all()
    and exact_envelope
)
if not passed:
    raise AssertionError("the WGSL detrending differs from masknmf's")
print("passed")
