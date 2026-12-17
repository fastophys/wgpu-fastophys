"""
Compare the WGSL HALS updates and their groups against masknmf's regression_update and _compute_hals_schedule, with
the compression of small_movie.tif by the Compressor and synthetic spatial footprints (gaussian discs). The temporal
traces are fitted to the footprints and the movie by masknmf's temporal update in float64, so the updates start from
a consistent state.

The groups must be masknmf's blocks. Each case is compared to masknmf in float32 and float64. The WGSL result must be
at least as close to the float64 result as masknmf's float32 result is, within a factor of 2.
"""

import numpy as np
import pandas as pd
import tifffile
import torch

import fastplotlib as fpl
from masknmf.demixing import regression_update
from masknmf.demixing.signal_demixer import _compute_hals_schedule

from w_fastophys.core import select_adapter
from w_fastophys.compress import get_compression, CompressionBuffers, Compressor
from w_fastophys.demix import SignalBuffers, HALS

adapter = fpl.enumerate_adapters()[0]
print(adapter.info.device)
select_adapter(adapter)

compression = get_compression(Compressor().compress(tifffile.imread("./data/small_movie.tif")))
u = compression["u"].coalesce()
v = compression["v"]
n_frames, height, width = compression["shape"]
rank = v.shape[0]

gpu_compression = CompressionBuffers(compression)

# n_clustered signals are placed in a 20 x 20 pixel region: many signals per block and many color groups.
# superblock_size is the side of the superblocks of the temporal partial products, in blocks of U.
# frame_batch_size splits the colors into groups.
cases = pd.DataFrame(
    [
        {
            "name": "sparse",
            "n_signals": 20,
            "n_clustered": 0,
            "zero_fraction": 0.0,
            "superblock_size": 1,
            "c_nonneg": True,
            "frame_batch_size": None,
        },
        {
            "name": "dense",
            "n_signals": 120,
            "n_clustered": 60,
            "zero_fraction": 0.05,
            "superblock_size": 3,
            "c_nonneg": True,
            "frame_batch_size": None,
        },
        {
            "name": "dense, c unconstrained",
            "n_signals": 120,
            "n_clustered": 60,
            "zero_fraction": 0.05,
            "superblock_size": 2,
            "c_nonneg": False,
            "frame_batch_size": None,
        },
        {
            "name": "dense, groups of at most 8 signals",
            "n_signals": 120,
            "n_clustered": 60,
            "zero_fraction": 0.05,
            "superblock_size": 4,
            "c_nonneg": True,
            "frame_batch_size": 8,
        },
    ]
)


def make_footprints(
    rng: np.random.Generator, n_signals: int, n_clustered: int, zero_fraction: float
) -> torch.Tensor:
    """gaussian discs, a zero_fraction of the entries of each disc are explicit zeros"""
    rows, cols = np.mgrid[:height, :width]
    entries = []
    for i in range(n_signals):
        if i < n_clustered:
            r0, c0 = rng.uniform(height / 2 - 10, height / 2 + 10), rng.uniform(width / 2 - 10, width / 2 + 10)
        else:
            r0, c0 = rng.uniform(12, height - 12), rng.uniform(12, width - 12)
        radius = rng.uniform(3, 7)
        d2 = (rows - r0) ** 2 + (cols - c0) ** 2
        mask = d2 <= radius**2
        pixels = (rows[mask] * width + cols[mask]).astype(np.int64)
        values = np.exp(-d2[mask] / (2 * (radius / 2) ** 2)).astype(np.float32)
        values[rng.random(values.size) < zero_fraction] = 0.0
        entries.append((pixels, np.full(pixels.size, i), values))

    pixels, signals, values = (np.concatenate(x) for x in zip(*entries))
    return torch.sparse_coo_tensor(
        np.stack([pixels, signals]), values, (height * width, n_signals)
    ).coalesce()


def masknmf_update(a, c, b, q, blocks, c_nonneg, dtype):
    """one spatial and temporal update with masknmf, returns the values of a and c"""
    # copies: to(), coalesce() and from_numpy() can share memory with the inputs, which spatial_update_hals
    # and temporal_update_hals update in place. Both take U and a as CSR tensors
    a_ref = a.clone().to(dtype).coalesce().to_sparse_csr()
    c_ref = torch.from_numpy(c.copy()).to(dtype)
    b_ref = torch.from_numpy(b).to(dtype)[:, None]
    q_ref = tuple(torch.from_numpy(x).to(dtype) for x in q)
    u_ref, v_ref = u.to(dtype).to_sparse_csr(), v.to(dtype)

    a_ref = regression_update.spatial_update_hals(
        u_ref, v_ref, a_ref, c_ref, b_ref, q=q_ref, blocks=blocks, frame_batch_size=10**9
    )
    c_ref = regression_update.temporal_update_hals(
        u_ref, v_ref, a_ref, c_ref, b_ref, q=q_ref, c_nonneg=c_nonneg, blocks=blocks
    )
    return a_ref.to_sparse_coo().coalesce().values().numpy(), c_ref.numpy()


results = []
for case in cases.itertuples():
    rng = np.random.default_rng(0)
    a = make_footprints(rng, case.n_signals, case.n_clustered, case.zero_fraction)
    b = (0.1 * rng.standard_normal(height * width)).astype(np.float32)
    ring_rank = 6
    q = (
        (0.01 * rng.standard_normal((rank, ring_rank))).astype(np.float32),
        rng.standard_normal((ring_rank, n_frames)).astype(np.float32),
    )

    # pandas stores the missing frame_batch_size as nan
    frame_batch_size = None if pd.isna(case.frame_batch_size) else int(case.frame_batch_size)

    def masknmf_blocks():
        return _compute_hals_schedule(a, "cpu", frame_batch_size=frame_batch_size or 10**9)

    blocks = masknmf_blocks()

    # consistent starting state: c fitted to a and the movie by temporal updates in float64
    c = torch.zeros(n_frames, case.n_signals, dtype=torch.float64)
    for _ in range(3):
        c = regression_update.temporal_update_hals(
            u.double().to_sparse_csr(),
            v.double(),
            a.double().coalesce(),
            c,
            torch.from_numpy(b).double()[:, None],
            q=tuple(torch.from_numpy(x).double() for x in q),
            c_nonneg=case.c_nonneg,
            blocks=blocks,
        )
    c = c.numpy().astype(np.float32)

    # masknmf's demixing loop deletes signals whose temporal trace is zero ("zero c!"), drop them here too,
    # the updates divide by ||c_i||^2
    keep = np.flatnonzero(np.abs(c).sum(axis=0) > 0)
    n_dropped = case.n_signals - keep.size
    if n_dropped > 0:
        a = torch.index_select(a, 1, torch.from_numpy(keep)).coalesce()
        c = np.ascontiguousarray(c[:, keep])
        blocks = masknmf_blocks()

    gpu_signals = SignalBuffers(
        gpu_compression,
        a,
        c,
        b,
        factorized_ring_term=q,
        frame_batch_size=frame_batch_size,
    )
    hals = HALS(
        gpu_compression, gpu_signals, tuning={"partials_superblock_size": case.superblock_size}
    )

    # the groups must match masknmf's blocks, the order of the updates
    s = gpu_signals.structures
    groups = [
        s["group_signals"][s["group_ptr"][g] : s["group_ptr"][g + 1]].tolist()
        for g in range(s["group_ptr"].size - 1)
    ]
    assert groups == [blk.tolist() for blk in blocks], "groups do not match masknmf blocks"

    a32, c32 = masknmf_update(a, c, b, q, blocks, case.c_nonneg, torch.float32)
    a64, c64 = masknmf_update(a, c, b, q, blocks, case.c_nonneg, torch.float64)

    hals.spatial_update()
    a_gpu = gpu_signals.get_a()
    hals.temporal_update(c_nonneg=case.c_nonneg)
    c_gpu = gpu_signals.get_c()
    assert torch.equal(a.indices(), a_gpu.indices())

    # max abs error relative to the max abs value of the float64 result
    scale_a, scale_c = np.abs(a64).max(), np.abs(c64).max()
    results.append(
        {
            "case": case.name,
            "dropped_signals": n_dropped,
            "groups": len(groups),
            "largest_group": max(len(group) for group in groups),
            "max_superblock_signals": hals.diff_structures["max_superblock_signals"],
            "superblock_size": case.superblock_size,
            "partial_rows": hals.superblock_structures["n_partial_rows"],
            "a_wgsl": np.abs(a_gpu.values().numpy() - a64).max() / scale_a,
            "a_torch_float32": np.abs(a32 - a64).max() / scale_a,
            "c_wgsl": np.abs(c_gpu - c64).max() / scale_c,
            "c_torch_float32": np.abs(c32 - c64).max() / scale_c,
        }
    )

df = pd.DataFrame(results)
print("errors relative to masknmf in float64")
print(df.to_string(index=False, float_format="%.2e"))

assert np.all(df["a_wgsl"] <= 2 * df["a_torch_float32"]), "a: WGSL error larger than 2x masknmf float32 error"
assert np.all(df["c_wgsl"] <= 2 * df["c_torch_float32"]), "c: WGSL error larger than 2x masknmf float32 error"
print("passed")
