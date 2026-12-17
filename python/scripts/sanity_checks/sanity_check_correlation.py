"""
Compare the per-dataset parts of the WGSL correlation images (CorrelationImages) against masknmf, with the
compression of small_movie.tif by the Compressor: the robust noise term (DemixingState._sketch_robust_variance_term)
and the mean and normalizer of the standard correlation images (_compute_standard_correlation_image) with it.

Each quantity is compared to masknmf in float32 and to the same formulas in float64, computed from the Gram matrices
of the rows of V for the columns of U of each cell. The WGSL values must be at least as close to the float64 values
as masknmf's float32 values are, within a factor of 2. The robust noise term is a single float32 value, errors below
one float32 spacing at it count as one spacing. The mean is close to 0 where the rows of V sum almost to 0, its errors
are relative to the size of the terms it sums, |U| |V| 1 / T, and errors below one float32 spacing of that count as
one spacing, as in sanity_check_residual.py.
"""

import types

import numpy as np
import pandas as pd
import scipy.sparse as sp
import tifffile
import torch

import fastplotlib as fpl
from masknmf.demixing.signal_demixer import (
    DemixingState,
    _compute_standard_correlation_image,
    pixel_batch_size_from_frame_batch_size,
)

from w_fastophys.core import select_adapter
from w_fastophys.compress import get_compression, CompressionBuffers, Compressor
from w_fastophys.compress._buffers import compute_cell_tiles
from w_fastophys.demix import CorrelationImages

adapter = fpl.enumerate_adapters()[0]
print(adapter.info.device)
select_adapter(adapter)
torch.set_num_threads(16)

compression = get_compression(Compressor().compress(tifffile.imread("./data/small_movie.tif")))
u = compression["u"].coalesce()
v = compression["v"]
n_frames, height, width = compression["shape"]
n_pixels = height * width

gpu_compression = CompressionBuffers(compression)
correlation = CorrelationImages(gpu_compression)

# float64 references from the Gram matrices of the cells
cell_size, cell_col_ptr, cell_cols, tiles = compute_cell_tiles(u, (height, width))
n_cells_x = width // cell_size
tiles = tiles.astype(np.float64)
v64 = v.numpy().astype(np.float64)


def cell_forms(vv: np.ndarray, w: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """per pixel u_p^T (vv vv^T) u_p and u_p^T vv w, vv [rank, n]"""
    x = np.zeros(n_pixels)
    y = np.zeros(n_pixels)
    for c in range(cell_col_ptr.size - 1):
        cols = cell_cols[cell_col_ptr[c] : cell_col_ptr[c + 1]]
        uc = tiles[cell_col_ptr[c] * cell_size**2 : cell_col_ptr[c + 1] * cell_size**2].reshape(cols.size, -1).T
        rows = (c // n_cells_x) * cell_size + np.arange(cell_size)[:, None]
        pixels = (rows * width + (c % n_cells_x) * cell_size + np.arange(cell_size)[None, :]).ravel()
        vc = vv[cols]
        x[pixels] = np.einsum("pk,kl,pl->p", uc, vc @ vc.T, uc)
        y[pixels] = uc @ (vc @ w)
    return x, y


def relative_error(x: np.ndarray, reference: np.ndarray, scale: float) -> float:
    """max error relative to scale"""
    return float(np.abs(x - reference).max() / scale)


results = []
d64, uv_sum64 = cell_forms(v64, np.ones(n_frames))
noise64 = float(np.quantile(np.sqrt(np.maximum(d64 / n_frames - (uv_sum64 / n_frames) ** 2, 0.0)), 0.1))

# DemixingState._sketch_robust_variance_term on the attributes it reads, with the pixel batch size of SignalDemixer's
# frame_batch_size, and the standard correlation images with its noise term and pixelwise norms, as
# DemixingState.initialize_standard_correlation_image computes them
u_csr = u.to_sparse_csr()
state = types.SimpleNamespace(
    spatial_compressed=u_csr,
    temporal_compressed=v,
    pixel_batch_size=pixel_batch_size_from_frame_batch_size(height, width, n_frames, 5000),
    device="cpu",
    factorized_ring_term=None,
    num_frames=n_frames,
    fov_height=height,
    fov_width=width,
)
noise_image, pixelwise_norms = DemixingState._sketch_robust_variance_term(state)
noise_masknmf = float(noise_image.flatten()[0])
results.append(
    {
        "quantity": "robust noise",
        "wgsl": abs(correlation.robust_noise - noise64) / noise64,
        "torch_float32": abs(noise_masknmf - noise64) / noise64,
        "floor": np.spacing(np.float32(noise64)) / noise64,
    }
)
print(results[-1])

# the standard correlation images with each implementation's own noise term
mean64 = uv_sum64 / n_frames
normalizer64 = np.sqrt(np.maximum(d64 - n_frames * mean64**2 + n_frames * noise64**2, 0.0))
standard = _compute_standard_correlation_image(
    u_csr,
    v,
    torch.zeros(n_frames, 1),
    (height, width),
    noise_std=noise_image,
    compression_pixelwise_norms=pixelwise_norms.reshape(-1),
)
# the size of the terms of the mean, |U| |V| 1 / T
u_abs = sp.csr_matrix(
    (np.abs(u.values().numpy()).astype(np.float64), u.indices().numpy()), shape=(n_pixels, v64.shape[0])
)
mean_scale = (u_abs @ (np.abs(v64).sum(axis=1) / n_frames)).max()
results.append(
    {
        "quantity": "std_corr_img_mean",
        "wgsl": relative_error(correlation.get_std_corr_img_mean(), mean64, mean_scale),
        "torch_float32": relative_error(standard.standard_correlation_image_mean.numpy(), mean64, mean_scale),
        "floor": np.spacing(np.float32(mean_scale)) / mean_scale,
    }
)
print(results[-1])
normalizer_scale = np.abs(normalizer64).max()
results.append(
    {
        "quantity": "std_corr_img_normalizer",
        "wgsl": relative_error(correlation.get_std_corr_img_normalizer(), normalizer64, normalizer_scale),
        "torch_float32": relative_error(
            standard.standard_correlation_image_normalizer.numpy(), normalizer64, normalizer_scale
        ),
        "floor": 0.0,
    }
)
print(results[-1])

df = pd.DataFrame(results)
print("errors relative to the same formulas in float64, the mean's relative to |U| |V| 1 / T")
print(df.to_string(index=False, float_format="%.2e"))

if not (df["wgsl"] <= 2 * np.maximum(df["torch_float32"], df["floor"])).all():
    raise AssertionError("WGSL correlation image normalizers differ from masknmf")
print("passed")
