"""
Compare the WGSL residual correlation images (CorrelationImages.update_residual) against masknmf's
_compute_residual_correlation_image: the mean of U V' and the normalizer of the residual at each pixel and the values
of each signal's image on its support. With the compression of small_movie.tif by the Compressor and the signals of
sanity_check_merge.py scaled to its field of view, after the WGSL merge: without a ring term, W carried over from the
merge test, and with a ring term from the WGSL fluctuating background update of the merged signals, W reused. The
uv_norms are computed with the ring term of each case, as masknmf computes its terms for the current ring term. Both
use the same robust noise term and HALS groups.

Each quantity is compared to masknmf in float32 and to masknmf's formulas in float64. The WGSL values must be at least
as close to the float64 values as masknmf's float32 values are, within a factor of 2. The mean is close to 0 where the
rows of V' sum almost to 0, its errors are relative to the size of the terms it sums, |U| |V'| 1 / T, and errors below
one float32 spacing of that count as one spacing.
"""

import numpy as np
import pandas as pd
import scipy.sparse as sp
import tifffile
import torch

import fastplotlib as fpl
from masknmf.demixing.signal_demixer import _compute_hals_schedule, _compute_residual_correlation_image

from project import select_adapter, get_compression, CompressionBuffers
from project._compression import compute_cell_tiles
from project._compressor import Compressor
from project._hals import SignalBuffers, read_buffer
from project._background import FluctuatingBaseline
from project._correlation import CorrelationImages
from project._merge import SignalMerger

adapter = fpl.enumerate_adapters()[0]
print(adapter.info.device)
select_adapter(adapter)
torch.set_num_threads(16)

n_signals = 40

compression = get_compression(Compressor().compress(tifffile.imread("./small_movie.tif")))
u = compression["u"].coalesce()
v = compression["v"]
n_frames, height, width = compression["shape"]
rank = v.shape[0]
n_pixels = height * width

gpu_compression = CompressionBuffers(compression)
correlation = CorrelationImages(gpu_compression)
noise = correlation.robust_noise

# the signals of sanity_check_merge.py
rng = np.random.default_rng(1)
rows, cols = np.mgrid[:height, :width]
entries = []
centers = []
for i in range(n_signals):
    if i % 4 == 1:
        r0, c0 = centers[-1][0] + rng.uniform(-1.5, 1.5), centers[-1][1] + rng.uniform(-1.5, 1.5)
    else:
        r0, c0 = rng.uniform(12, height - 12), rng.uniform(12, width - 12)
    centers.append((r0, c0))
    radius = rng.uniform(3, 7)
    d2 = (rows - r0) ** 2 + (cols - c0) ** 2
    mask = d2 <= radius**2
    pixels = (rows[mask] * width + cols[mask]).astype(np.int64)
    entries.append((pixels, np.full(pixels.size, i), np.exp(-d2[mask] / (2 * (radius / 2) ** 2))))
pixels, signal_indices, values = (np.concatenate(x) for x in zip(*entries))
a = torch.sparse_coo_tensor(
    np.stack([pixels, signal_indices]), values.astype(np.float32), (n_pixels, n_signals)
).coalesce()
u_csr = sp.csr_matrix((u.values().numpy().astype(np.float64), u.indices().numpy()), shape=(n_pixels, rank))
a_csr = sp.csr_matrix((values, (pixels, signal_indices)), shape=(n_pixels, n_signals))
weights = np.asarray((a_csr.T @ u_csr).todense()) / np.asarray(a_csr.sum(axis=0)).T
c = (torch.from_numpy(weights.astype(np.float32)) @ v).numpy().T.copy()
signals = SignalBuffers(gpu_compression, a, c, np.zeros(n_pixels, dtype=np.float32))
merged, preserved = SignalMerger(gpu_compression).merge(signals, correlation.get_merge_pairs(signals))
print(f"{merged.n_signals} signals after the merge")

# diag(U V V^T U^T) in float64 from the Gram matrices of the cells, for uv_norms
V = v.numpy().astype(np.float64)
cell_size, cell_col_ptr, cell_cols, tiles = compute_cell_tiles(u, (height, width))
tiles = tiles.astype(np.float64)
n_cells_x = width // cell_size
uv_sq_norms = np.zeros(n_pixels)
for cell in range(cell_col_ptr.size - 1):
    columns = cell_cols[cell_col_ptr[cell] : cell_col_ptr[cell + 1]]
    uc = tiles[cell_col_ptr[cell] * cell_size**2 : cell_col_ptr[cell + 1] * cell_size**2].reshape(columns.size, -1).T
    cell_rows = (cell // n_cells_x) * cell_size + np.arange(cell_size)[:, None]
    cell_pixels = (cell_rows * width + (cell % n_cells_x) * cell_size + np.arange(cell_size)[None, :]).ravel()
    uv_sq_norms[cell_pixels] = np.einsum("pk,kl,pl->p", uc, V[columns] @ V[columns].T, uc)


def residual_float64(a_merged: torch.Tensor, c_merged: np.ndarray, ring_term, blocks) -> tuple:
    """masknmf's _compute_residual_correlation_image in float64: the mean of U V', normalizer, support values
    [n_entries] in the order of the entries sorted by (signal, pixel), and |U| |V'| 1 / T, the size of the terms of the
    mean of U V'. mean is the mean of the residual at each pixel"""
    n = c_merged.shape[1]
    A = sp.csr_matrix(
        (a_merged.values().numpy().astype(np.float64), a_merged.indices().numpy()), shape=(n_pixels, n)
    )
    C = c_merged.astype(np.float64)
    if ring_term is None:
        L, R = np.zeros((rank, 1)), np.zeros((1, n_frames))
    else:
        L, R = (q.astype(np.float64) for q in ring_term)
    v_new_sum = V.sum(axis=1) - L @ R.sum(axis=1)
    c_mean = C.mean(axis=0)
    c_bar = C - c_mean
    c_norm = np.linalg.norm(c_bar, axis=0)
    with np.errstate(invalid="ignore", divide="ignore"):
        c_tilde = np.nan_to_num(c_bar / c_norm, nan=0.0, posinf=0.0, neginf=0.0)

    uv_mean = u_csr @ (v_new_sum / n_frames)
    uv_mean_scale = abs(u_csr) @ (np.abs(V - L @ R).sum(axis=1) / n_frames)
    mean = uv_mean - A @ c_mean
    norms = -2 * (u_csr @ v_new_sum) * mean + 2 * (A @ C.sum(axis=0)) * mean + n_frames * mean**2
    v_new_c = V @ C - L @ (R @ C)
    norms += -2 * np.asarray(A.multiply(u_csr @ v_new_c).sum(axis=1)).ravel()
    norms += np.asarray(A.multiply(A @ (C.T @ C)).sum(axis=1)).ravel()
    left, right = u_csr @ L, u_csr @ (V @ R.T)
    norms += uv_sq_norms - 2 * np.sum(left * right, axis=1) + np.sum((left @ (R @ R.T)) * left, axis=1)
    normalizer = np.sqrt(norms + n_frames * np.float64(noise) ** 2)

    cumulator = u_csr @ (v_new_c - np.outer(v_new_sum, c_mean)) - A @ (C.T @ c_bar) - np.outer(mean, c_bar.sum(axis=0))
    A_coo = A.tocoo()
    keys = np.sort(A_coo.col.astype(np.int64) * n_pixels + A_coo.row)
    support = np.zeros(keys.size)
    for block in blocks:
        block = block.numpy()
        a_block = A[:, block].tocoo()
        p, j = a_block.row, a_block.col
        i = block[j]
        denominator = np.sqrt(
            norms[p] + a_block.data**2 * c_norm[i] ** 2 + 2 * cumulator[p, i] * a_block.data + n_frames * noise**2
        )
        with np.errstate(invalid="ignore", divide="ignore"):
            numerator = np.nan_to_num(cumulator[p, i] / c_norm[i], nan=0.0)
        numerator += np.asarray((A[:, block] @ (c_bar[:, block].T @ c_tilde[:, block]))[p, j]).ravel()
        support[np.searchsorted(keys, i * n_pixels + p)] = numerator / denominator
    return uv_mean, normalizer, support, uv_mean_scale


def relative_error(x: np.ndarray, reference: np.ndarray, scale: float) -> float:
    """max error relative to scale"""
    return float(np.abs(x - reference).max() / scale)


results = []
# downsampled by 5, the default of 20 leaves 3 x 4 bins of this field of view
background = FluctuatingBaseline(gpu_compression, u, downsampling_factor=5)
ring_rank = 0
for case in ("no ring term, W carried over", "ring rank 10, W reused"):
    if case.startswith("ring"):
        background.set_signals(merged)
        ring_rank = background.update(10)
    correlation.set_uv_norms(merged)
    correlation.update_residual(merged, preserved if case.startswith("no ring") else None)

    rrp = merged.ring_rank_padded
    ring_term = None
    if rrp > 0:
        ring_term = (
            read_buffer(merged.buffers["ring_left"], np.float32, (rank, rrp))[:, :ring_rank].copy(),
            read_buffer(merged.buffers["ring_right"], np.float32, (rrp, gpu_compression.n_frames_padded))[
                :ring_rank, :n_frames
            ].copy(),
        )
    a_merged = merged.get_a()
    c_merged = merged.get_c()
    blocks = _compute_hals_schedule(a_merged, "cpu", frame_batch_size=10**9)
    residual = _compute_residual_correlation_image(
        u.to_sparse_csr(),
        v,
        None if ring_term is None else tuple(torch.from_numpy(q) for q in ring_term),
        a_merged.to_sparse_csr(),
        torch.from_numpy(c_merged),
        (height, width),
        blocks=blocks,
        noise_std=torch.full((n_pixels,), noise),
    )
    # masknmf's support values in (pixel, signal) order, the WGSL ones in (signal, pixel) order
    support_masknmf = residual.residual_correlation_image_support_values.coalesce()
    masknmf_rows, masknmf_cols = support_masknmf.indices().numpy()
    order = np.argsort(masknmf_cols * n_pixels + masknmf_rows)
    support_masknmf = support_masknmf.values().numpy()[order]

    mean64, normalizer64, support64, mean_scale64 = residual_float64(a_merged, c_merged, ring_term, blocks)
    for name, wgsl, masknmf_value, reference, scale in (
        (
            "mean",
            correlation.get_resid_corr_img_mean(),
            residual.residual_correlation_image_mean.numpy(),
            mean64,
            mean_scale64.max(),
        ),
        (
            "normalizer",
            correlation.get_resid_corr_img_normalizer(),
            residual.residual_correlation_image_normalizer.numpy(),
            normalizer64,
            np.abs(normalizer64).max(),
        ),
        (
            "support values",
            correlation.get_resid_corr_img_support_values(),
            support_masknmf,
            support64,
            np.abs(support64).max(),
        ),
    ):
        results.append(
            {
                "case": case,
                "quantity": name,
                "wgsl": relative_error(wgsl, reference, scale),
                "torch_float32": relative_error(masknmf_value, reference, scale),
                "floor": np.spacing(np.float32(scale)) / scale if name == "mean" else 0.0,
            }
        )
        print(results[-1])

df = pd.DataFrame(results)
print("errors relative to masknmf's formulas in float64, the mean's relative to |U| |V'| 1 / T")
print(df.to_string(index=False, float_format="%.2e"))

if not (df["wgsl"] <= 2 * np.maximum(df["torch_float32"], df["floor"])).all():
    raise AssertionError("WGSL residual correlation images differ from masknmf")
print("passed")
