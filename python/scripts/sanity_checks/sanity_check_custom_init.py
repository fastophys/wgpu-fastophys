"""
Compare the WGSL custom initialization (Demixer.initialize_signals_custom) against masknmf's process_custom_signals on
the CPU, with the compression of small_movie.tif by the Compressor and the signals of sanity_check_merge.py with two
more: signal 40, whose trace is minus the projection of the movie on its footprint, so that its scale is clipped to 0
and it is dropped, and signal 41, whose trace is 0.

The scaled traces of WGSL (its affine fit in float64, with a GEMM for V c^T) and of masknmf
(alternating_least_squares_affine_fit in float32) are compared to masknmf's 25 iterations written out in float64 from
the same inputs with masknmf's groups, by the contribution ||a_i|| max |c_i - c64_i| of each signal, relative to the max
contribution in float64. The WGSL error must be at most 2x masknmf's, the dropped signals must be masknmf's, among them
40 and 41, and the signals returned must have masknmf's a and the scaled traces. After a demix pass from them, the signals returned
must start with the signals of the pass, unchanged and without their ring term, followed by the same custom signals.
"""

import contextlib
import io
import time

import numpy as np
import pandas as pd
import scipy.sparse as sp
import tifffile
import torch

import fastplotlib as fpl
from masknmf.demixing.demixing_utils import color_and_get_tensors, construct_graph_from_sparse_tensor
from masknmf.demixing.regression_update import alternating_least_squares_affine_fit
from masknmf.demixing.signal_demixer import process_custom_signals

from w_fastophys.core import select_adapter
from w_fastophys.compress import get_compression, CompressionBuffers, Compressor
from w_fastophys.demix import Demixer

adapter = fpl.enumerate_adapters()[0]
print(adapter.info.device)
select_adapter(adapter)
torch.set_num_threads(16)

n_signals = 40
n_iterations = 25

compression = get_compression(Compressor().compress(tifffile.imread("./data/small_movie.tif")))
u = compression["u"].coalesce()
v = compression["v"]
n_frames, height, width = compression["shape"]
rank = v.shape[0]
n_pixels = height * width
gpu_compression = CompressionBuffers(compression)


def quiet():
    """masknmf's prints and progress bars"""
    stack = contextlib.ExitStack()
    stack.enter_context(contextlib.redirect_stdout(io.StringIO()))
    stack.enter_context(contextlib.redirect_stderr(io.StringIO()))
    return stack


# the signals of sanity_check_merge.py, then signal 40 with minus its projection as trace and signal 41 with trace 0
rng = np.random.default_rng(1)
rows, cols = np.mgrid[:height, :width]
entries = []
centers = []
for i in range(n_signals + 2):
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
n = n_signals + 2
a = torch.sparse_coo_tensor(np.stack([pixels, signal_indices]), values.astype(np.float32), (n_pixels, n)).coalesce()
u64 = sp.csr_matrix((u.values().numpy().astype(np.float64), u.indices().numpy()), shape=(n_pixels, rank))
a_csr = sp.csr_matrix((values, (pixels, signal_indices)), shape=(n_pixels, n))
weights = np.asarray((a_csr.T @ u64).todense()) / np.asarray(a_csr.sum(axis=0)).T
c = (torch.from_numpy(weights.astype(np.float32)) @ v).numpy().T.copy()
c[:, n_signals] *= -1
c[:, n_signals + 1] = 0

# masknmf: its affine fit and process_custom_signals
u_csr = u.to_sparse_csr()
with quiet():
    c_masknmf, _ = alternating_least_squares_affine_fit(u_csr, v, a, torch.from_numpy(c.copy()), scale_nonneg=True)
    init_masknmf = process_custom_signals(a, u_csr, v, c=torch.from_numpy(c.copy()), c_nonneg=True)
c_masknmf = c_masknmf.numpy()

# float64: masknmf's iterations written out, with its groups
a64 = sp.csr_matrix((a.values().numpy().astype(np.float64), a.indices().numpy()), shape=(n_pixels, n))
c64 = c.astype(np.float64)
v64 = v.numpy().astype(np.float64)
a_torch_csr = a.to_sparse_csr()
blocks = [
    block.numpy()
    for block in color_and_get_tensors(
        construct_graph_from_sparse_tensor(torch.sparse.mm(a_torch_csr.t(), a_torch_csr)), "cpu"
    )
]
ctauv = np.sum(c64 * ((a64.T @ u64) @ v64).T, axis=0)
ata = (a64.T @ a64).toarray()
ata_diag = np.diag(ata)
c_sq = np.sum(c64 * c64, axis=0)
uv_mean = u64 @ v64.mean(axis=1)
c_mean = c64.mean(axis=0)
m64 = np.ones(n)
b = np.ones(n_pixels)
for _ in range(n_iterations):
    catb_one = (a64.T @ b) * c64.sum(axis=0)
    for block in blocks:
        aitam = ata[block] @ (m64[:, None] * c64.T)
        ciaitam = np.sum(c64[:, block] * aitam.T, axis=0)
        with np.errstate(divide="ignore", invalid="ignore"):
            step = (ctauv[block] - catb_one[block] - ciaitam) / (c_sq[block] * ata_diag[block])
        m64[block] = np.maximum(m64[block] + np.nan_to_num(step, nan=0.0), 0.0)
    b = uv_mean - a64 @ (m64 * c_mean)
c_reference = c64 * m64

# WGSL: the scales and the signals returned
demixer = Demixer(gpu_compression, compression)
m_wgsl = demixer._fit_affine_scales(a, c, True)
c_wgsl = c * m_wgsl.astype(np.float32)
start = time.perf_counter()
initialized = demixer.initialize_signals_custom(a, c, c_nonneg=True)
seconds = time.perf_counter() - start
a_returned = initialized.get_a()
c_returned = initialized.get_c()

norms = np.sqrt(np.asarray(a64.multiply(a64).sum(axis=0)).ravel())
scale = (norms * np.abs(c_reference).max(axis=0)).max()


def contribution_error(c_after: np.ndarray) -> float:
    """max over the signals of ||a_i|| max |c_i - c64_i|, relative to the max of ||a_i|| max |c64_i|"""
    return float((norms * np.abs(c_after.astype(np.float64) - c_reference).max(axis=0)).max() / scale)


dropped_wgsl = np.flatnonzero(np.linalg.norm(c_wgsl, axis=0) == 0)
dropped_masknmf = np.flatnonzero(np.linalg.norm(c_masknmf, axis=0) == 0)
kept = np.setdiff1d(np.arange(n), dropped_wgsl)
a_masknmf = init_masknmf.spatial_demixed.to_sparse_coo().coalesce()
results = {
    "wgsl": contribution_error(c_wgsl),
    "torch_float32": contribution_error(c_masknmf),
    "m_wgsl": float(np.abs(m_wgsl - m64).max() / np.abs(m64).max()),
    "dropped_wgsl": dropped_wgsl.tolist(),
    "dropped_masknmf": dropped_masknmf.tolist(),
    "same_a": torch.equal(a_returned.indices(), a_masknmf.indices())
    and torch.equal(a_returned.values(), a_masknmf.values()),
    "same_c": np.array_equal(c_returned, c_wgsl[:, kept]),
    "no_ring_term": initialized.ring_rank == 0,
}
print(f"initialize_signals_custom: {seconds * 1000:.0f} ms, {initialized.n_signals} of {n} signals")
print(results)

# after a pass of 2 iterations: the signals of the pass, unchanged and without their ring term, then the custom ones
for _ in demixer.demix(initialized, maxiter=2, background_downsampling_factor=5):
    pass
signals_pass = demixer.signals
n_pass = signals_pass.n_signals
a_pass = signals_pass.get_a()
appended = demixer.initialize_signals_custom(a, c, c_nonneg=True)
a_appended = appended.get_a()
c_appended = appended.get_c()
first = torch.index_select(a_appended, 1, torch.arange(n_pass)).coalesce()
rest = torch.index_select(a_appended, 1, torch.arange(n_pass, appended.n_signals)).coalesce()
appended_results = {
    "pass_has_ring_term": signals_pass.ring_rank > 0,
    "no_ring_term": appended.ring_rank == 0,
    "same_signals_of_the_pass": torch.equal(first.indices(), a_pass.indices())
    and torch.equal(first.values(), a_pass.values())
    and np.array_equal(c_appended[:, :n_pass], signals_pass.get_c()),
    "same_custom_signals": torch.equal(rest.indices(), a_returned.indices())
    and torch.equal(rest.values(), a_returned.values())
    and np.array_equal(c_appended[:, n_pass:], c_returned),
}
print(f"after a pass, {n_pass} signals: {appended_results}")

table = pd.DataFrame([{k: results[k] for k in ("wgsl", "torch_float32", "m_wgsl")}])
print("errors of the scaled traces relative to the max contribution in float64, of m relative to its max")
print(table.to_string(index=False, float_format="%.2e"))
if not (
    results["wgsl"] <= 2 * results["torch_float32"]
    and results["dropped_wgsl"] == results["dropped_masknmf"]
    and {n_signals, n_signals + 1} <= set(results["dropped_wgsl"])
    and results["same_a"]
    and results["same_c"]
    and results["no_ring_term"]
    and all(appended_results.values())
):
    raise AssertionError("the WGSL custom initialization differs from masknmf's")
print("passed")
