"""
Compare the WGSL filters of a compression (CompressionFilters) against masknmf's on the CPU, on the compression of
small_movie.tif by the Compressor, with the 1p pipeline's parameters: filter_global_signal_compression_array with rank
20 and 5 oversamples, the random matrix of the WGSL filter handed to masknmf (torch.randn patched), then
spatial_filter_compressed_array with filter_sigma 5 on the WGSL output of the first, so that each filter starts from the
same compression.

The filtered movies U V and the mean images of WGSL and of masknmf (float32) are compared to the same steps in float64
from the same inputs: the QR, the SVD and the projections in float64, the highpass as the separable Gaussian of
masknmf's kernel in float64 with scipy's mirror mode, which is torch's reflect padding. The WGSL errors must be at most
2x masknmf's, those of the movies relative to the max of the float64 values. The mean image of the global filter is
near 0, the rows of the compression's V sum nearly to 0: the errors of the mean images are relative to the size of the
terms they sum, |U| |V| 1 / T, and errors below one float32 spacing of that count as one spacing, as in
sanity_check_correlation.py. The global filter keeps the noise image, the highpass sets it to ones, exactly.
"""

import contextlib
import io
import time
from unittest import mock

import numpy as np
import pandas as pd
import scipy.sparse as sp
import tifffile
import torch
from scipy.ndimage import correlate1d

import fastplotlib as fpl
from masknmf.compression import CompressionArray
from masknmf.demixing.filters import filter_global_signal_compression_array, spatial_filter_compressed_array

from project import select_adapter, get_compression, CompressionBuffers
from project._compressor import Compressor
from project._filters import CompressionFilters

adapter = fpl.enumerate_adapters()[0]
print(adapter.info.device)
select_adapter(adapter)
torch.set_num_threads(16)

rank = 20
num_oversamples = 5
filter_sigma = 5.0

compression = get_compression(Compressor().compress(tifffile.imread("./small_movie.tif")))
n_frames, height, width = compression["shape"]
n_pixels = height * width
gpu_compression = CompressionBuffers(compression)
filters = CompressionFilters()
omega = np.random.default_rng(3).standard_normal((n_frames, rank + num_oversamples)).astype(np.float32)


def get_array(results: dict) -> CompressionArray:
    """masknmf's CompressionArray of compression results"""
    return CompressionArray.from_tensors(
        results["shape"],
        results["u"],
        results["v"],
        results["mean_img"],
        results["var_img"],
        spatial_compressed_local_projector=results["u_local_projector"],
    )


def get_csr64(x: torch.Tensor) -> sp.csr_matrix:
    """a sparse COO tensor [n_pixels, rank] in float64"""
    x = x.coalesce()
    return sp.csr_matrix((x.values().numpy().astype(np.float64), x.indices().numpy()), shape=tuple(x.shape))


u64 = get_csr64(compression["u"])
projector64 = get_csr64(compression["u_local_projector"])


def movie64(results: dict) -> np.ndarray:
    """U V [n_pixels, n_frames] in float64 of compression results"""
    return u64 @ results["v"].numpy().astype(np.float64)


def get_mean_scale(v: np.ndarray) -> float:
    """the size of the terms of the mean image U v 1 / T, max of |U| |v| 1 / T"""
    return float((abs(u64) @ (np.abs(v).sum(axis=1) / n_frames)).max())


def relative_error(x: np.ndarray, reference: np.ndarray) -> float:
    """max error relative to the max of the reference"""
    return float(np.abs(x - reference).max() / np.abs(reference).max())


def compare(
    name: str, wgsl: dict, masknmf_array: CompressionArray, v64: np.ndarray, mean64: np.ndarray, mean_scale: float
) -> list[dict]:
    """the filtered movies of WGSL and masknmf against float64 relative to their max, and the mean images relative to
    mean_scale, below one float32 spacing of it counted as one spacing"""
    reference = u64 @ v64
    masknmf_v = masknmf_array.temporal_compressed.numpy().astype(np.float64)
    return [
        {
            "filter": name,
            "quantity": "U V",
            "wgsl": relative_error(movie64(wgsl), reference),
            "torch_float32": relative_error(u64 @ masknmf_v, reference),
            "floor": 0.0,
        },
        {
            "filter": name,
            "quantity": "mean image",
            "wgsl": float(np.abs(wgsl["mean_img"].numpy().ravel() - mean64).max() / mean_scale),
            "torch_float32": float(np.abs(masknmf_array.mean_image.numpy().ravel() - mean64).max() / mean_scale),
            "floor": float(np.spacing(np.float32(mean_scale)) / mean_scale),
        },
    ]


results = []

# the global filter
start = time.perf_counter()
gpu_global, global_results = filters.filter_global_signal(
    gpu_compression, compression, rank, num_oversamples, omega=omega
)
seconds_global = time.perf_counter() - start
with mock.patch("torch.randn", lambda *args, **kwargs: torch.from_numpy(omega)):
    masknmf_global = filter_global_signal_compression_array(get_array(compression), rank, num_oversamples)
v = compression["v"].numpy().astype(np.float64)
q, _ = np.linalg.qr(u64 @ (v @ omega.astype(np.float64)))
left, s, right = np.linalg.svd((u64.T @ q).T @ v, full_matrices=False)
v_global = v - (projector64.T @ ((q @ left[:, :rank]) * s[:rank])) @ right[:rank]
means = v_global.mean(axis=1)
results += compare(
    "global signal", global_results, masknmf_global, v_global - means[:, None], u64 @ means, get_mean_scale(v_global)
)
same_noise_global = torch.equal(global_results["var_img"], compression["var_img"])

# the spatial highpass of the WGSL output of the global filter
start = time.perf_counter()
_, highpass_results = filters.filter_spatial_highpass(gpu_global, global_results, filter_sigma)
seconds_highpass = time.perf_counter() - start
with contextlib.redirect_stderr(io.StringIO()):
    masknmf_highpass = spatial_filter_compressed_array(get_array(global_results), filter_sigma=filter_sigma)
radius = int(3 * filter_sigma)
coordinates = torch.arange(-radius, radius + 1, dtype=torch.float32)
gauss = torch.exp(-0.5 * (coordinates**2) / (filter_sigma**2)).numpy().astype(np.float64)
gauss /= gauss.sum()
frames = movie64(global_results) * global_results["var_img"].numpy().astype(np.float64).reshape(-1, 1)
frames += global_results["mean_img"].numpy().astype(np.float64).reshape(-1, 1)
frames = frames.T.reshape(n_frames, height, width)
blurred = correlate1d(correlate1d(frames, gauss, axis=2, mode="mirror"), gauss, axis=1, mode="mirror")
v_highpass = projector64.T @ np.maximum(frames - blurred, 0.0).reshape(n_frames, -1).T
means = v_highpass.mean(axis=1)
results += compare(
    "spatial highpass",
    highpass_results,
    masknmf_highpass,
    v_highpass - means[:, None],
    u64 @ means,
    get_mean_scale(v_highpass),
)
ones_noise_highpass = bool(torch.all(highpass_results["var_img"] == 1))

table = pd.DataFrame(results)
print(f"global signal filter {seconds_global:.3f} s, spatial highpass {seconds_highpass:.3f} s")
print(
    f"global signal filter keeps the noise image: {same_noise_global}, highpass noise image ones: "
    f"{ones_noise_highpass}"
)
print("errors relative to the max of the float64 values, of the mean images to |U| |V| 1 / T")
print(table.to_string(index=False, float_format="%.2e"))
passed = (table["wgsl"] <= 2 * np.maximum(table["torch_float32"], table["floor"])).all()
if not (passed and same_noise_global and ones_noise_highpass):
    raise AssertionError("the WGSL filters differ from masknmf's")
print("passed")
