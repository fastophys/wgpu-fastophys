"""
Compare the WGSL reassignment of the background to the signals (FluctuatingBaseline.reassign_background_to_signal)
against masknmf's DemixingState.reassign_background_to_signal on the CPU, with the compression of small_movie.tif by
the Compressor, the signals of sanity_check_merge.py with the ring terms of ranks 40 and 9 from the WGSL fluctuating
background update of them (as sanity_check_background_images.py), the Laplacian offset of masknmf's demix,
max(1, ring_radius // 2), and c_nonneg False and True.

c after the reassignment is compared to masknmf's and to the same formulas in float64 from the same inputs, with the
Laplacian built as a sparse matrix D - adjacency: c + ((a^T L a)^-1 a^T L U q0 q1)^T, clipped at 0 with c_nonneg. The
error of each signal is its contribution ||a_i|| max |c_i - c64_i|, relative to the max contribution of the change of c
in float64. Then q0 after FluctuatingBaseline.apply_reassignment_background_term is compared to masknmf's
DemixingState.apply_reassignment_background_term and to q0 - P^T a (c_diff^T q1^T) in float64, P U's local projector
and c_diff the change of c: the max error relative to the max of the change of q0 in float64. The WGSL errors must be at
most 2x masknmf's, and the frames beyond n_frames and the columns of q0 beyond the ring rank must stay 0.
"""

import types

import numpy as np
import pandas as pd
import pygfx
import scipy.sparse as sp
import tifffile
import torch

import fastplotlib as fpl
from masknmf.demixing.signal_demixer import DemixingState

from w_fastophys.core import select_adapter
from w_fastophys.core._gpu import read_buffer
from w_fastophys.compress import get_compression, CompressionBuffers, Compressor
from w_fastophys.demix import SignalBuffers, FluctuatingBaseline

adapter = fpl.enumerate_adapters()[0]
print(adapter.info.device)
select_adapter(adapter)
torch.set_num_threads(16)
device = pygfx.renderers.wgpu.get_shared().device

n_signals = 40
ring_radius = 10
laplacian_offset = max(1, ring_radius // 2)
# masknmf's default of SignalDemixer, U q0 in one block of rows here
frame_batch_size = 5000

compression = get_compression(Compressor().compress(tifffile.imread("./data/small_movie.tif")))
u = compression["u"].coalesce()
v = compression["v"]
n_frames, height, width = compression["shape"]
rank = v.shape[0]
n_pixels = height * width

gpu_compression = CompressionBuffers(compression)
n_frames_padded = gpu_compression.n_frames_padded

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
u64 = sp.csr_matrix((u.values().numpy().astype(np.float64), u.indices().numpy()), shape=(n_pixels, rank))
a_csr = sp.csr_matrix((values, (pixels, signal_indices)), shape=(n_pixels, n_signals))
weights = np.asarray((a_csr.T @ u64).todense()) / np.asarray(a_csr.sum(axis=0)).T
c = (torch.from_numpy(weights.astype(np.float32)) @ v).numpy().T.copy()
signals = SignalBuffers(gpu_compression, a, c, np.zeros(n_pixels, dtype=np.float32))
c_padded = read_buffer(signals.buffers["temporal_demixed"], np.float32, (n_signals, n_frames_padded)).copy()
# downsampled by 5, the default of 20 leaves 3 x 4 bins of this field of view
background = FluctuatingBaseline(gpu_compression, u, downsampling_factor=5, ring_radius=ring_radius)
background.set_signals(signals)

# float64: the Laplacian, D - adjacency of the 8 neighbors at laplacian_offset rows and columns, and a
flat_rows, flat_cols = rows.ravel(), cols.ravel()
neighbors = []
for dy in (-1, 0, 1):
    for dx in (-1, 0, 1):
        if (dy, dx) == (0, 0):
            continue
        neighbor_rows, neighbor_cols = flat_rows + dy * laplacian_offset, flat_cols + dx * laplacian_offset
        inside = (neighbor_rows >= 0) & (neighbor_rows < height) & (neighbor_cols >= 0) & (neighbor_cols < width)
        neighbors.append((np.flatnonzero(inside), (neighbor_rows * width + neighbor_cols)[inside]))
adjacency_rows, adjacency_cols = (np.concatenate(x) for x in zip(*neighbors))
adjacency = sp.csr_matrix(
    (np.ones(adjacency_rows.size), (adjacency_rows, adjacency_cols)), shape=(n_pixels, n_pixels)
)
laplacian = sp.diags(np.asarray(adjacency.sum(axis=1)).ravel()) - adjacency
a_wgsl = signals.get_a()
a64 = sp.csr_matrix(
    (a_wgsl.values().numpy().astype(np.float64), a_wgsl.indices().numpy()), shape=(n_pixels, n_signals)
)
atl64 = (a64.T @ laplacian).tocsr()
atla64 = (atl64 @ a64).toarray()
norms = np.sqrt(np.asarray(a64.multiply(a64).sum(axis=0)).ravel())


def contribution_error(c_after: np.ndarray, reference: np.ndarray, scale: float) -> float:
    """max over the signals of ||a_i|| max |c_i - c64_i|, relative to scale"""
    return float((norms * np.abs(c_after.astype(np.float64) - reference).max(axis=0)).max() / scale)


projector = compression["u_local_projector"].coalesce()
p64 = sp.csr_matrix(
    (projector.values().numpy().astype(np.float64), projector.indices().numpy()), shape=(n_pixels, rank)
)
results = []
for ring_rank in (40, 9):
    device.queue.write_buffer(signals.buffers["temporal_demixed"], 0, c_padded)
    background.update(ring_rank)
    q0, q1 = signals.get_factorized_ring_term()
    q0_padded = read_buffer(signals.buffers["ring_left"], np.float32, (rank, signals.ring_rank_padded)).copy()
    x64 = np.linalg.solve(atla64, atl64 @ (u64 @ q0.astype(np.float64)))
    change64 = (x64 @ q1.astype(np.float64)).T
    scale = (norms * np.abs(change64).max(axis=0)).max()
    q0_change64 = -(p64.T @ (a64 @ (change64.T @ q1.T.astype(np.float64))))
    q0_64 = q0.astype(np.float64) + q0_change64
    q0_scale = np.abs(q0_change64).max()

    for c_nonneg in (False, True):
        device.queue.write_buffer(signals.buffers["temporal_demixed"], 0, c_padded)
        device.queue.write_buffer(signals.buffers["ring_left"], 0, q0_padded)
        x_q1 = background.reassign_background_to_signal(laplacian_offset, c_nonneg)
        c_wgsl = read_buffer(signals.buffers["temporal_demixed"], np.float32, (n_signals, n_frames_padded))
        background.apply_reassignment_background_term(x_q1)
        q0_wgsl = read_buffer(signals.buffers["ring_left"], np.float32, (rank, signals.ring_rank_padded))

        # masknmf's methods on the attributes they read
        state = types.SimpleNamespace(
            fov_height=height,
            fov_width=width,
            factorized_ring_term=(torch.from_numpy(q0), torch.from_numpy(q1)),
            a=a_wgsl.to_sparse_csr(),
            spatial_compressed=u.to_sparse_csr(),
            spatial_compressed_local_projector=projector.t().to_sparse_csr(),
            frame_batch_size=frame_batch_size,
            c=torch.from_numpy(c.copy()),
        )
        _, c_diff = DemixingState.reassign_background_to_signal(state, laplacian_offset, c_nonneg=c_nonneg)
        q0_torch, _ = DemixingState.apply_reassignment_background_term(state, c_diff)

        c64 = c.astype(np.float64) + change64
        if c_nonneg:
            c64 = np.maximum(c64, 0.0)
        results.append(
            {
                "ring_rank": ring_rank,
                "c_nonneg": c_nonneg,
                "condition_atla": np.linalg.cond(atla64),
                "change_scale": scale,
                "wgsl": contribution_error(c_wgsl[:, :n_frames].T, c64, scale),
                "torch_float32": contribution_error(state.c.numpy(), c64, scale),
                "q0_change_scale": q0_scale,
                "q0 wgsl": np.abs(q0_wgsl[:, :ring_rank] - q0_64).max() / q0_scale,
                "q0 torch_float32": np.abs(q0_torch.numpy() - q0_64).max() / q0_scale,
                "padding_zero": not c_wgsl[:, n_frames:].any() and not q0_wgsl[:, ring_rank:].any(),
            }
        )
        print(results[-1])

df = pd.DataFrame(results)
print("errors of c relative to the max contribution of the change of c in float64, and of q0 to its change")
print(df.to_string(index=False, float_format="%.2e"))

if not (
    (df["wgsl"] <= 2 * df["torch_float32"]).all()
    and (df["q0 wgsl"] <= 2 * df["q0 torch_float32"]).all()
    and df["padding_zero"].all()
):
    raise AssertionError("the WGSL reassignment of the background differs from masknmf's")
print("passed")
