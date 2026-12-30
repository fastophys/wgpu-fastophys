"""
masknmf's fluctuating_baseline_update on the GPU: the ring model of the fluctuating background, the factorized ring
term (q0, q1) of the background U q0 q1 that HALS reads, and its reassignment to the signals, see FluctuatingBaseline
"""

import numpy as np
import pygfx
import scipy.sparse as sp
import torch
import wgpu
from threadpoolctl import ThreadpoolController

from ..core._shader import ComputeShader
from ..core._gpu import (
    set_constants_and_resources,
    create_buffer,
    create_empty_buffer,
    read_buffer,
    dispatch_grid,
    round_up,
)
from ..core._gemm import Gram
from ..core._kernel_config import get_kernel_config
from ..core._computation import GPUComputation
from ..compress._buffers import CompressionBuffers
from ._buffers import SignalBuffers

# a decorator that runs the CPU factorizations and products of the ring model, of matrices of at most 305 x 305 and
# 305 x n_bins, on one BLAS thread: with the 24 threads of OpenBLAS on a shared computer, an eigh of 100 x 100 took
# 51 ms instead of 0.6 ms, the threads waiting for each other. The controller sees the BLAS of numpy, imported above
one_blas_thread = ThreadpoolController().wrap(limits=1, user_api="blas")


def ring_taps(radius: int) -> np.ndarray:
    """[n_taps, 2] int32 (dy, dx) of masknmf's ring kernel, the pixels at distance radius +- 0.5"""
    r = np.arange(-radius, radius + 1)
    dy, dx = np.meshgrid(r, r, indexing="ij")
    dist = np.sqrt(dx.astype(np.float32) ** 2 + dy.astype(np.float32) ** 2)
    ring = (dist >= radius - 0.5) & (dist <= radius + 0.5)
    return np.stack([dy[ring], dx[ring]], axis=1).astype(np.int32)


def ring_wgsl(radius: int, tile: tuple[int, int]) -> str:
    """
    WGSL of masknmf's ring model with unit weights and support (RingModel.forward) for the taps of ring_taps(radius):
    wx[j, p] is the sum of x[j] over the ring of pixels around p, zero outside the field of view, for x and wx
    [n_j, height * width], a row-major image per row.

    One workgroup per tile of tile = (columns, rows) of image j = workgroup z (the kernel config's ring_tile), each
    invocation the pixels of one column. The rows of x that the rings of the tile cross, the tile's columns and radius
    columns on each side, zero outside the field of view, are staged one at a time through two alternating buffers of
    workgroup memory, from which each pixel whose ring crosses the row adds its taps, in the order of the taps (by dy,
    then dx), so that each tile gives the same values. The statements are generated per row and tap, with the taps at
    constant offsets: in a loop over the taps most of the instructions load the taps and run the loop. A loop over j
    would keep the masks and addresses of all the rows in registers, the weights of lowrank_ring_update are computed by
    ring_weights.wgsl. The default tile, 64 x 16, is a single wave of an AMD GPU; on an Apple M4 the time grew with the
    statements of a tile in the browser version, and 32 x 2 was 4 times as fast, so the tuner chooses the tile
    (tune_ring in tuning.py).
    """
    tile_width, tile_height = tile
    taps = ring_taps(radius)
    # the staged columns from x0 - radius: the tile's columns and radius on each side, n_loads per invocation
    n_loads = -(-(tile_width + 2 * radius) // tile_width)
    span = tile_width * n_loads

    lines = []
    for i in range(n_loads):
        lines += [
            f"let xx_{i} = i32(x0 + l) + {tile_width * i - radius};",
            f"let col_ok_{i} = u32(xx_{i}) < width;",
        ]
    lines += [f"var s_{m} = 0.0;" for m in range(tile_height)]
    for k in range(tile_height + 2 * radius):
        buffer = (k % 2) * span
        block = [
            f"let yy = i32(y0) + {k - radius};",
            "let base = image + u32(yy) * width;",
            "let row_ok = u32(yy) < height;",
        ]
        block += [
            f"rows[{buffer + tile_width * i}u + l] = select(0.0, x[base + u32(xx_{i})], row_ok && col_ok_{i});"
            for i in range(n_loads)
        ]
        block.append("workgroupBarrier();")
        # pixel row m of the tile crosses the row at dy = k - radius - m
        for m in range(tile_height):
            block += [f"s_{m} += rows[{buffer + radius + dx}u + l];" for dx in taps[taps[:, 0] == k - radius - m, 1]]
        lines += ["{", *(f"    {s}" for s in block), "}"]
    for m in range(tile_height):
        lines += [
            f"if (y0 + {m}u < height && col < width) {{",
            f"    wx[image + (y0 + {m}u) * width + col] = s_{m};",
            "}",
        ]
    body = "\n".join(f"    {line}" for line in lines)
    return f"""@group(0) @binding(0)
var<storage, read> x: array<f32>;
@group(0) @binding(1)
var<storage, read_write> wx: array<f32>;

override height: u32;
override width: u32;

// two buffers of one staged row
var<workgroup> rows: array<f32, {2 * span}>;

@compute @workgroup_size({tile_width})
fn ring(@builtin(workgroup_id) wid: vec3u, @builtin(local_invocation_index) l: u32) {{
    let image = wid.z * height * width;
    let x0 = wid.x * {tile_width}u;
    let y0 = wid.y * {tile_height}u;
    let col = x0 + l;
{body}
}}
"""


def downsample_bins(pixels: np.ndarray, fov_shape: tuple[int, int], factor: int) -> np.ndarray:
    """bin of each pixel of masknmf's spatial downsampling by factor x factor bins, -1 beyond the last full bin"""
    height, width = fov_shape
    rows, cols = pixels // width, pixels % width
    w = width // factor
    inside = (rows // factor < height // factor) & (cols // factor < w)
    return np.where(inside, (rows // factor) * w + cols // factor, -1)


def apply_laplacian(a_t: sp.csr_matrix, fov_shape: tuple[int, int], offset: int) -> sp.csr_matrix:
    """
    masknmf's _sparse_transpose_times_laplacian: a^T L [n_signals, n_pixels] for a^T [n_signals, n_pixels], with L the
    graph Laplacian of the 8 neighbors of each pixel at offset rows and columns in the fov: (a^T L)[k, p] is
    deg_p a[p, k] minus the sum of a[q, k] over the neighbors q of p. Duplicate entries summed, pixels sorted.
    """
    height, width = fov_shape
    a_t = a_t.tocoo()
    rows, cols = a_t.col // width, a_t.col % width
    degree = np.zeros(a_t.nnz)
    signals, pixels, values = [], [], []
    # masknmf's order of the neighbors
    for dy, dx in ((0, 1), (1, 0), (-1, 0), (0, -1), (-1, -1), (-1, 1), (1, -1), (1, 1)):
        neighbor_rows, neighbor_cols = rows + dy * offset, cols + dx * offset
        inside = (neighbor_rows >= 0) & (neighbor_rows < height) & (neighbor_cols >= 0) & (neighbor_cols < width)
        degree += inside
        signals.append(a_t.row[inside])
        pixels.append((neighbor_rows * width + neighbor_cols)[inside])
        values.append(-a_t.data[inside])
    signals.append(a_t.row)
    pixels.append(a_t.col)
    values.append(degree * a_t.data)
    return sp.csr_matrix(
        (np.concatenate(values), (np.concatenate(signals), np.concatenate(pixels))), shape=a_t.shape
    )


class FluctuatingBaseline(GPUComputation):
    """
    masknmf's fluctuating_baseline_update: a randomized SVD of the downsampled residual UV - a c^T (b is 0 in
    masknmf's demix loop) gives a temporal basis of the background, the residual projected onto it at full resolution
    gives the spatial part, which the ring model (the sum over a ring of pixels around each pixel, with per-pixel
    weights) turns into the factorized ring term, projected onto the spatial basis with U's local projector.

    The downsampled movie of U V is computed once. The QR and the SVDs of masknmf's lowrank_background_svd are
    computed from Gram matrices on the GPU and factorizations of (rank + 5) x (rank + 5) matrices on the CPU.

    Parameters
    ----------
    compression: CompressionBuffers

    u: torch.Tensor
        sparse COO [n_pixels, rank], U, pixels in row-major order

    downsampling_factor, ring_radius, background_sketch:
        masknmf's parameters of the same names
    """

    def __init__(
        self,
        compression: CompressionBuffers,
        u: torch.Tensor,
        downsampling_factor: int = 20,
        ring_radius: int = 10,
        background_sketch: int = 300,
    ):
        super().__init__()
        device = pygfx.renderers.wgpu.get_shared().device
        self._compression = compression
        self._factor = downsampling_factor
        self._background_sketch = background_sketch

        height, width = compression.fov_shape
        self._n_bins = (height // downsampling_factor) * (width // downsampling_factor)
        # rows of the downsampled movie, a multiple of 4 so that they can be the reduction dimension of a GEMM
        self._n_bins4 = round_up(self._n_bins, 4)
        self._n4 = compression.n_frames_padded // 4

        # U downsampled as masknmf's downsample_sparse, CSR over the bins: the indicator of the pixels of each bin
        # times U / factor^2, whose coalesced entries are sorted by pixel, then column. Sums that are exactly 0 are
        # dropped
        n_pixels = height * width
        pixel_bins = downsample_bins(np.arange(n_pixels), compression.fov_shape, downsampling_factor)
        in_bins = np.flatnonzero(pixel_bins >= 0)
        indicator = sp.csr_matrix(
            (np.ones(in_bins.size), (pixel_bins[in_bins], in_bins)), shape=(self._n_bins4, n_pixels)
        )
        u = u.coalesce()
        pixels, cols = u.indices().cpu().numpy()
        values = u.values().cpu().numpy().astype(np.float64)
        u_scaled = sp.csr_matrix(
            (values / downsampling_factor**2, cols, np.searchsorted(pixels, np.arange(n_pixels + 1))),
            shape=(n_pixels, compression.rank),
        )
        u_ds = indicator @ u_scaled
        u_ds.sort_indices()

        # the downsampled movie of U V, [n_bins4, n_frames_padded], U downsampled as rows_combination.wgsl reads it
        self._movie_ds = create_empty_buffer(device, 16 * self._n_bins4 * self._n4)
        self._u_ds = {
            0: create_buffer(device, u_ds.indptr.astype(np.uint32)),
            1: create_buffer(device, u_ds.indices.astype(np.uint32)),
            2: create_buffer(device, u_ds.data.astype(np.float32)),
        }
        self._zeros_ds = create_empty_buffer(device, 16 * self._n_bins4 * self._n4)
        encoder = self._new_encoder()
        self._encode_downsampled_movie(encoder)
        self._submit(encoder)

        # the tile columns of each column of U, for col_reduce
        _, cell_cols = compression.get_cell_structure()
        col_tiles = np.argsort(cell_cols, kind="stable")
        col_tile_ptr = np.searchsorted(cell_cols[col_tiles], np.arange(compression.rank + 1))
        self._col_tiles = create_buffer(device, col_tiles.astype(np.uint32))
        self._col_tile_ptr = create_buffer(device, col_tile_ptr.astype(np.uint32))
        self._n_tile_cols = cell_cols.size

        # the tile of the ring kernel, (columns, rows), see ring_wgsl
        self._ring_tile = get_kernel_config().ring_tile
        self._ring = ComputeShader(ring_wgsl(ring_radius, self._ring_tile), entry_point="ring", label="ring")

        self._ones = create_buffer(device, np.ones(height * width, dtype=np.float32))
        self._seed = device.create_buffer(size=16, usage=wgpu.BufferUsage.UNIFORM | wgpu.BufferUsage.COPY_DST)

        # the factorized ring term, reallocated when the padded background rank changes
        self._ring_rank_padded = None
        self._ring_term = None
        self._signals = None

    def _encode_downsampled_movie(self, encoder: wgpu.GPUCommandEncoder):
        """the downsampled movie of U V into _movie_ds, U downsampled times V (rows_combination.wgsl)"""
        shader = self._shader("rows_combination", "downsampled")
        set_constants_and_resources(
            shader,
            {"n4": self._n4},
            {**self._u_ds, 3: self._compression.temporal_compressed, 4: self._zeros_ds, 5: self._movie_ds},
        )
        shader.encode(encoder, -(-self._n4 // 256), self._n_bins4)

    def set_signals(self, signals: SignalBuffers):
        """the (bin, signal) pairs of the downsampled footprints, recomputed when the support of a changes"""
        device = pygfx.renderers.wgpu.get_shared().device
        s = signals.structures
        a_pixels = s["a_pixels"].astype(np.int64)
        a_signals = np.repeat(np.arange(signals.n_signals), np.diff(s["a_ptr"]))
        bins = downsample_bins(a_pixels, self._compression.fov_shape, self._factor)
        entries = np.flatnonzero(bins >= 0)
        keys = bins[entries] * signals.n_signals + a_signals[entries]
        order = np.argsort(keys, kind="stable")
        pair_keys, entry_ptr = np.unique(keys[order], return_index=True)
        self._n_pairs = pair_keys.size
        self._pair_buffers = {
            "entry_ptr": create_buffer(device, np.append(entry_ptr, order.size).astype(np.uint32)),
            "entries": create_buffer(device, entries[order].astype(np.uint32)),
            "bin_ptr": create_buffer(
                device,
                np.searchsorted(pair_keys // signals.n_signals, np.arange(self._n_bins4 + 1)).astype(np.uint32),
            ),
            "pair_signals": create_buffer(device, (pair_keys % signals.n_signals).astype(np.uint32)),
            "pair_values": create_empty_buffer(device, 4 * self._n_pairs),
        }
        self._signals = signals

    def _encode_movie(self, encoder: wgpu.GPUCommandEncoder):
        """the downsampled residual M = ds(U V) - ds(a) c^T and its transpose"""
        signals = self._signals
        p = self._pair_buffers
        shader = self._shader("a_downsample")
        set_constants_and_resources(
            shader,
            {"scale": -1.0 / self._factor**2},
            {0: p["entry_ptr"], 1: p["entries"], 2: signals.buffers["a_values"], 3: p["pair_values"]},
        )
        shader.set_uniform(4, np.array([self._n_pairs, 0, 0, 0], dtype=np.uint32))
        shader.encode(encoder, *dispatch_grid(max(-(-self._n_pairs // 256), 1)))

        movie = self._buffer("movie", 16 * self._n_bins4 * self._n4)
        shader = self._shader("rows_combination", "residual")
        set_constants_and_resources(
            shader,
            {"n4": self._n4},
            {
                0: p["bin_ptr"],
                1: p["pair_signals"],
                2: p["pair_values"],
                3: signals.buffers["temporal_demixed"],
                4: self._movie_ds,
                5: movie,
            },
        )
        shader.encode(encoder, -(-self._n4 // 256), self._n_bins4)

        movie_t = self._buffer("movie_t", 16 * self._n_bins4 * self._n4)
        self._encode_transpose(encoder, "movie", movie, self._n_bins4, 4 * self._n4, movie_t, self._n_bins4)

    def _encode_gram(
        self, name: str, x: wgpu.GPUBuffer, n_rows: int, n_cols: int, encoder: wgpu.GPUCommandEncoder
    ) -> wgpu.GPUBuffer:
        """the Gram matrix [n_rows, n_rows] of x [n_rows, n_cols] into the buffer that it returns"""
        gram = self._buffer(f"{name}_gram", 4 * n_rows * n_rows)
        if Gram.supports(n_rows):
            g = self._gram(f"{name}_gram", n_rows)
            g.set_arguments(x, gram, n_rows, n_cols)
        else:
            g = self._gemm(f"{name}_gram")
            g.set_arguments(x, x, gram, n_rows, n_rows, n_cols)
        g.encode(encoder)
        return gram

    def _gram_eig(
        self, name: str, x: wgpu.GPUBuffer, n_rows: int, n_cols: int, k: int, encoder: wgpu.GPUCommandEncoder
    ) -> tuple[np.ndarray, np.ndarray]:
        """eigenvalues (descending) and eigenvectors of the Gram matrix of the first k rows of x [n_rows, n_cols],
        submits the encoder"""
        gram = self._encode_gram(name, x, n_rows, n_cols, encoder)
        self._submit(encoder)
        h = read_buffer(gram, np.float32, (n_rows, n_rows))[:k, :k].astype(np.float64)
        eigenvalues, eigenvectors = np.linalg.eigh((h + h.T) / 2)
        return eigenvalues[::-1], eigenvectors[:, ::-1]

    def _encode_omega(
        self, encoder: wgpu.GPUCommandEncoder, k: int, k8: int, omega: np.ndarray | None, seed: int
    ) -> wgpu.GPUBuffer:
        """the random matrix Omega^T [k8, n_frames_padded], zero beyond k and the frames: standard normal on the GPU
        from seed, or omega [n_frames, k]"""
        device = pygfx.renderers.wgpu.get_shared().device
        comp = self._compression
        n_frames_padded = comp.n_frames_padded
        omega_t = self._buffer("omega_t", 4 * k8 * n_frames_padded)
        if omega is None:
            device.queue.write_buffer(self._seed, 0, np.array([seed, 0, 0, 0], dtype=np.uint32))
            shader = self._shader("normal", k8, random=True)
            set_constants_and_resources(
                shader,
                {"n_rows": k8, "n_cols": n_frames_padded, "n_used": k, "n_cols_used": comp.n_frames},
                {0: omega_t, 1: self._seed},
            )
            shader.encode(encoder, *dispatch_grid(-(-k8 * n_frames_padded // 256)))
        else:
            padded = np.zeros((k8, n_frames_padded), dtype=np.float32)
            padded[:k, : comp.n_frames] = omega.T
            device.queue.write_buffer(omega_t, 0, padded)
        return omega_t

    def _svd(self, k: int, omega: np.ndarray | None, seed: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """
        masknmf's lowrank_background_svd with k = rank + oversamples random columns, up to the SVD of the residual
        projected onto the temporal basis v_bkgd, L = (U V - a c^T) v_bkgd^T, whose transpose is left in the buffer
        "left_t", [k8 = k rounded up to 8, n_pixels].

        Returns the squared singular values of L (descending), its right singular vectors W [k, k] and G'
        [k8, n_bins4] with v_bkgd = G' M
        """
        device = pygfx.renderers.wgpu.get_shared().device
        comp = self._compression
        signals = self._signals
        n_frames_padded = comp.n_frames_padded
        k8 = round_up(k, 8)

        encoder = self._new_encoder()
        omega_t = self._encode_omega(encoder, k, k8, omega, seed)

        # Y = M Omega and its QR on the CPU
        y = self._buffer("y", 4 * self._n_bins4 * k8)
        g = self._gemm("y")
        g.set_arguments(self._buffers["movie"], omega_t, y, self._n_bins4, k8, n_frames_padded)
        g.encode(encoder)
        self._submit(encoder)
        q, _ = np.linalg.qr(read_buffer(y, np.float32, (self._n_bins4, k8))[: self._n_bins, :k].astype(np.float64))
        k_used = q.shape[1]
        q_t = np.zeros((k8, self._n_bins4), dtype=np.float32)
        q_t[:k_used, : self._n_bins] = q.T
        q_t_buffer = self._buffer("q_t", q_t.nbytes)
        device.queue.write_buffer(q_t_buffer, 0, q_t)

        # the right term Q^T M and its Gram matrix: v_bkgd = S^-1 W^T Q^T M = G' M. Directions that a float32 Gram
        # matrix cannot resolve are dropped
        encoder = self._new_encoder()
        right = self._buffer("right", 4 * k8 * n_frames_padded)
        g = self._gemm("right")
        g.set_arguments(q_t_buffer, self._buffers["movie_t"], right, k8, n_frames_padded, self._n_bins4)
        g.encode(encoder)
        eigenvalues, w = self._gram_eig("right", right, k8, n_frames_padded, k_used, encoder)
        resolved = eigenvalues > eigenvalues[0] * np.finfo(np.float32).eps
        inv_s = np.where(resolved, 1.0 / np.sqrt(np.where(resolved, eigenvalues, 1.0)), 0.0)
        g_prime = np.zeros((k8, self._n_bins4), dtype=np.float32)
        g_prime[:k_used, : self._n_bins] = (inv_s[:, None] * w.T) @ q.T
        g_prime_buffer = self._buffer("g_prime", g_prime.nbytes)
        device.queue.write_buffer(g_prime_buffer, 0, g_prime)

        # v_bkgd, phi = V v_bkgd^T, psi = c v_bkgd^T, L^T = (U phi - a psi)^T and its Gram matrix
        encoder = self._new_encoder()
        v_bkgd = self._buffer("v_bkgd", 4 * k8 * n_frames_padded)
        g = self._gemm("v_bkgd")
        g.set_arguments(g_prime_buffer, self._buffers["movie_t"], v_bkgd, k8, n_frames_padded, self._n_bins4)
        g.encode(encoder)
        phi = self._buffer("phi", 4 * comp.rank * k8)
        g = self._gemm("phi")
        g.set_arguments(comp.temporal_compressed, v_bkgd, phi, comp.rank, k8, n_frames_padded)
        g.encode(encoder)
        psi = self._buffer("psi", 4 * signals.n_signals * k8)
        g = self._gemm("psi")
        g.set_arguments(signals.buffers["temporal_demixed"], v_bkgd, psi, signals.n_signals, k8, n_frames_padded)
        g.encode(encoder)
        n_pixels = comp.fov_shape[0] * comp.fov_shape[1]
        left_t = self._buffer("left_t", 4 * k8 * n_pixels)
        self._encode_cell_spmm(encoder, phi, psi, left_t, k8, with_signals=True)
        eigenvalues, w = self._gram_eig("left", left_t, k8, n_pixels, k_used, encoder)
        return eigenvalues, w, g_prime

    def _encode_cell_spmm(self, encoder, phi, psi, out, n_j: int, with_signals: bool):
        """out [n_j, n_pixels] = (U phi - a psi)^T, the a term only if with_signals"""
        comp = self._compression
        tiles = comp.spatial_compressed
        s = self._signals.buffers
        shader = self._shader("cell_spmm", (n_j, with_signals))
        set_constants_and_resources(
            shader,
            {
                "cell_size": comp.cell_size,
                "n_cells_x": comp.n_cells[1],
                "n_cells_y": comp.n_cells[0],
                "max_cell_cols": comp.max_cell_cols,
                "n_j": n_j,
                "with_signals": with_signals,
            },
            {
                0: tiles.cell_col_ptr,
                1: tiles.cell_cols,
                2: tiles.tiles,
                3: phi,
                4: s["pixel_ptr"],
                5: s["pixel_entries"],
                6: s["pixel_signals"],
                7: s["a_values"],
                8: psi,
                9: out,
            },
        )
        shader.encode(encoder, n_j // 8, comp.n_cells[0] * comp.n_cells[1])

    def _encode_projection(self, encoder, tiles, x, scale, n_j: int, n_out: int, out_stride: int, out, name: str):
        """out [rank, out_stride] = T^T (scale * x^T) in columns :n_out, 0 in the others, x is [n_j, n_pixels] and T
        U or its local projector, whose cell tiles are tiles"""
        comp = self._compression
        partial = self._buffer(f"{name}_partial", 4 * self._n_tile_cols * n_j)
        shader = self._shader("cell_spmm_t", n_j)
        set_constants_and_resources(
            shader,
            {"cell_size": comp.cell_size, "n_cells_x": comp.n_cells[1], "n_cells_y": comp.n_cells[0], "n_j": n_j},
            {0: tiles.cell_col_ptr, 1: tiles.tiles, 2: x, 3: scale, 4: partial},
        )
        shader.encode(encoder, -(-n_j // 64), comp.n_cells[0] * comp.n_cells[1])
        shader = self._shader("col_reduce", (n_j, n_out, out_stride))
        set_constants_and_resources(
            shader,
            {"rank": comp.rank, "n_j": n_j, "n_out": n_out, "out_stride": out_stride},
            {0: self._col_tile_ptr, 1: self._col_tiles, 2: partial, 3: out},
        )
        shader.encode(encoder, *dispatch_grid(-(-comp.rank * out_stride // 256)))

    @one_blas_thread
    def update(self, background_rank: int | None, seed: int = 0, omegas: list[np.ndarray] | None = None) -> int:
        """
        masknmf's fluctuating_baseline_update for the signals of ``set_signals``, sets their factorized ring term
        (see ``SignalBuffers.set_ring_term_buffers``): a HALS that uses them needs ``HALS.set_signals`` when their
        ``ring_rank_padded`` changed. The buffers are reused while it does not change.

        background_rank None estimates it first from background_sketch + 5 columns, as masknmf does at the start
        and after each support update. The random matrices are drawn on the GPU from seed, or given as omegas
        [n_frames, k], one per SVD, for comparisons with masknmf.

        Returns the background rank.
        """
        encoder = self._new_encoder()
        self._encode_movie(encoder)
        self._submit(encoder)
        r = self._update_ring_left(background_rank, seed, None if omegas is None else list(omegas))
        encoder = self._new_encoder()
        self._encode_ring_right(encoder)
        self._submit(encoder)
        self._signals.set_ring_term_buffers(*self._ring_term, r)
        return r

    def _update_ring_left(self, background_rank: int | None, seed: int, omegas: list[np.ndarray] | None) -> int:
        """
        masknmf's lowrank_background_svd and its ring model up to q0 for ``update``: the background rank, estimated
        first if None, q0 in the buffers of the ring term, which are reallocated when the padded rank changes, and
        B^T G' [ring_rank_padded, n_bins4] in the buffer "bg", for q1 = (B^T G') M. Returns the background rank.
        """
        device = pygfx.renderers.wgpu.get_shared().device
        comp = self._compression

        if background_rank is None:
            eigenvalues, _, _ = self._svd(self._background_sketch + 5, None if omegas is None else omegas.pop(0), seed)
            s2 = np.maximum(eigenvalues[: self._background_sketch], 0.0)
            background_rank = int(np.argmax(np.cumsum(s2) / np.sum(s2) >= 0.99)) + 1
            seed += 1

        r = background_rank
        eigenvalues, w, g_prime = self._svd(r + 5, None if omegas is None else omegas.pop(0), seed)
        k_used = w.shape[0]
        k8 = round_up(r + 5, 8)
        rrp = round_up(r, 4)
        r8 = round_up(r, 8)
        # B = W[:, :r]: u_bkgd s_bkgd = L B and q1 = B^T v_bkgd = (B^T G') M
        b_t = np.zeros((r8, k8), dtype=np.float32)
        b_t[:r, :k_used] = w[:, :r].T
        b_t_buffer = self._buffer("b_t", b_t.nbytes)
        device.queue.write_buffer(b_t_buffer, 0, b_t)
        bg = np.zeros((rrp, self._n_bins4), dtype=np.float32)
        bg[:r] = w[:, :r].T @ g_prime[:k_used].astype(np.float64)
        bg_buffer = self._buffer("bg", bg.nbytes)
        device.queue.write_buffer(bg_buffer, 0, bg)

        if rrp != self._ring_rank_padded:
            self._ring_term = (
                create_empty_buffer(device, 4 * comp.rank * rrp),
                create_empty_buffer(device, 4 * rrp * comp.n_frames_padded),
                create_empty_buffer(device, 4 * rrp * comp.n_frames_padded),
            )
            self._ring_rank_padded = rrp
        q0 = self._ring_term[0]

        encoder = self._new_encoder()
        n_pixels = comp.fov_shape[0] * comp.fov_shape[1]
        # Z = U_proj^T L B, masknmf's projection of u_bkgd * s_bkgd onto the spatial basis
        p1 = self._buffer("p1", 4 * comp.rank * k8)
        projector = comp.spatial_compressed_local_projector
        self._encode_projection(encoder, projector, self._buffers["left_t"], self._ones, k8, k8, k8, p1, "p1")
        z = self._buffer("z", 4 * comp.rank * r8)
        g = self._gemm("z")
        g.set_arguments(p1, b_t_buffer, z, comp.rank, r8, k8)
        g.encode(encoder)
        # X^T = (U Z)^T, the ring model and its weights, q0 = U_proj^T (weights * wx)
        x_t = self._buffer("x_t", 4 * r8 * n_pixels)
        self._encode_cell_spmm(encoder, z, z, x_t, r8, with_signals=False)
        wx_t = self._buffer("wx_t", 4 * r8 * n_pixels)
        weights = self._buffer("weights", 4 * n_pixels)
        height, width = comp.fov_shape
        set_constants_and_resources(self._ring, {"height": height, "width": width}, {0: x_t, 1: wx_t})
        tile_width, tile_height = self._ring_tile
        self._ring.encode(encoder, -(-width // tile_width), -(-height // tile_height), r8)
        shader = self._shader("ring_weights", r8)
        set_constants_and_resources(shader, {"n_pixels": n_pixels, "n_j": r8}, {0: x_t, 1: wx_t, 2: weights})
        shader.encode(encoder, *dispatch_grid(-(-n_pixels // 256)))
        self._encode_projection(encoder, projector, wx_t, weights, r8, r, rrp, q0, "q0")
        self._submit(encoder)
        return r

    def _encode_ring_right(self, encoder: wgpu.GPUCommandEncoder):
        """q1 = (B^T G') M and its transpose into the buffers of the ring term, B^T G' in the buffer "bg" of
        _update_ring_left"""
        comp = self._compression
        _, q1, q1_t = self._ring_term
        rrp = self._ring_rank_padded
        bg = self._buffers["bg"]
        g = self._gemm("q1")
        g.set_arguments(bg, self._buffers["movie_t"], q1, rrp, comp.n_frames_padded, self._n_bins4)
        g.encode(encoder)
        g = self._gemm("q1_t")
        g.set_arguments(self._buffers["movie_t"], bg, q1_t, comp.n_frames_padded, rrp, self._n_bins4)
        g.encode(encoder)

    @one_blas_thread
    def reassign_background_to_signal(self, laplacian_offset: int, c_nonneg: bool = True) -> wgpu.GPUBuffer:
        """
        masknmf's reassign_background_to_signal for the signals of ``set_signals`` and their ring term: the part of the
        background U q0 q1 that the Laplacian L of ``apply_laplacian`` attributes to the signals is moved into c,
        c += (X q1)^T with X = (a^T L a)^-1 a^T L U q0, clipped at 0 if c_nonneg. a^T L and a^T L a are computed in
        float64 on the CPU, (U q0)^T and a^T L U q0 on the GPU, X in float64 on the CPU (masknmf solves in float32),
        and c on the GPU.

        Returns X q1 [n_signals, n_frames_padded], masknmf's c_diff transposed.
        """
        device = pygfx.renderers.wgpu.get_shared().device
        comp = self._compression
        b = self._signals.buffers
        n = self._signals.n_signals
        rrp = self._signals.ring_rank_padded
        n_frames_padded = comp.n_frames_padded
        x = self.get_reassignment(laplacian_offset)
        x_buffer = self._buffer("reassign_x", x.nbytes)
        device.queue.write_buffer(x_buffer, 0, x)
        encoder = self._new_encoder()
        x_q1 = self._buffer("reassign_x_q1", 4 * n * n_frames_padded)
        g = self._gemm("reassign_x_q1")
        g.set_arguments(x_buffer, b["ring_right_t"], x_q1, n, n_frames_padded, rrp)
        g.encode(encoder)
        shader = self._shader("x_add_y", c_nonneg)
        set_constants_and_resources(shader, {"nonneg": c_nonneg}, {0: b["temporal_demixed"], 1: x_q1})
        shader.set_uniform(2, np.array([n * n_frames_padded, 0, 0, 0], dtype=np.uint32))
        shader.encode(encoder, *dispatch_grid(-(-n * n_frames_padded // 256)))
        self._submit(encoder)
        return x_q1

    @one_blas_thread
    def get_reassignment(self, laplacian_offset: int) -> np.ndarray:
        """X = (a^T L a)^-1 a^T L U q0 of ``reassign_background_to_signal`` [n_signals, ring_rank_padded], float32, 0
        beyond the ring rank"""
        device = pygfx.renderers.wgpu.get_shared().device
        comp = self._compression
        signals = self._signals
        s = signals.structures
        b = signals.buffers
        n = signals.n_signals
        r = signals.ring_rank
        rrp = signals.ring_rank_padded
        r8 = round_up(r, 8)
        n_pixels = comp.fov_shape[0] * comp.fov_shape[1]

        # a^T L and a^T L a
        a_values = read_buffer(b["a_values"], np.float32, (s["a_pixels"].size,)).astype(np.float64)
        a_t = sp.csr_matrix((a_values, s["a_pixels"], s["a_ptr"]), shape=(n, n_pixels))
        atl = apply_laplacian(a_t, comp.fov_shape, laplacian_offset)
        atla = (atl @ a_t.T).toarray()

        # a^T L U q0: q0 in r8 columns for cell_spmm, (U q0)^T [r8, n_pixels] in the buffer of X^T of update
        encoder = self._new_encoder()
        q0_padded = self._buffer("reassign_q0", 4 * comp.rank * r8)
        shader = self._shader("gather_columns", "reassign_q0")
        set_constants_and_resources(
            shader,
            {"n_rows": comp.rank, "x_stride": rrp, "n_columns": r, "n_out_cols": r8},
            {0: b["ring_left"], 1: create_buffer(device, np.arange(r, dtype=np.uint32)), 2: q0_padded},
        )
        shader.encode(encoder, -(-r8 // 256), *dispatch_grid(comp.rank))
        u_q0_t = self._buffer("x_t", 4 * r8 * n_pixels)
        self._encode_cell_spmm(encoder, q0_padded, q0_padded, u_q0_t, r8, with_signals=False)
        atl_u_q0 = self._buffer("reassign_atl_u_q0", 4 * n * r8)
        shader = self._shader("a_spmm_t", "reassign")
        set_constants_and_resources(
            shader,
            {"n_pixels": n_pixels, "n_j": r8},
            {
                0: create_buffer(device, atl.indptr.astype(np.uint32)),
                1: create_buffer(device, atl.indices.astype(np.uint32)),
                2: create_buffer(device, atl.data.astype(np.float32)),
                3: u_q0_t,
                4: atl_u_q0,
            },
        )
        shader.set_uniform(5, np.array([n, 0, 0, 0], dtype=np.uint32))
        shader.encode(encoder, -(-r8 // 256), n)
        self._submit(encoder)

        # X, in the columns of q0
        atl_u_q0 = read_buffer(atl_u_q0, np.float32, (n, r8))[:, :r].astype(np.float64)
        x = np.zeros((n, rrp), dtype=np.float32)
        x[:, :r] = np.linalg.lstsq(atla, atl_u_q0, rcond=None)[0]
        return x

    def apply_reassignment_background_term(self, x_q1: wgpu.GPUBuffer):
        """
        masknmf's apply_reassignment_background_term after ``reassign_background_to_signal``, whose X q1 [n_signals,
        n_frames_padded] is x_q1: the part of the background that it moved into c leaves the ring term,
        q0 -= P^T a (X q1) q1^T with P U's local projector. On the GPU, P^T (a C) with C = (X q1) q1^T, where masknmf
        computes (P^T a) C.
        """
        comp = self._compression
        signals = self._signals
        n = signals.n_signals
        rrp = signals.ring_rank_padded
        encoder = self._new_encoder()
        c = self._buffer("reassign_c", 4 * n * rrp)
        g = self._gemm("reassign_c")
        g.set_arguments(x_q1, signals.buffers["ring_right"], c, n, rrp, comp.n_frames_padded)
        g.encode(encoder)
        self._encode_reassigned_q0(encoder, c)
        self._submit(encoder)

    def _encode_reassigned_q0(self, encoder: wgpu.GPUCommandEncoder, c: wgpu.GPUBuffer):
        """q0 -= P^T (a C) of ``apply_reassignment_background_term``, C [n_signals, ring_rank_padded] in c"""
        device = pygfx.renderers.wgpu.get_shared().device
        comp = self._compression
        signals = self._signals
        b = signals.buffers
        n = signals.n_signals
        r = signals.ring_rank
        rrp = signals.ring_rank_padded
        r8 = round_up(r, 8)
        n_pixels = comp.fov_shape[0] * comp.fov_shape[1]

        # C in r8 columns for cell_spmm
        c_padded = self._buffer("reassign_c_padded", 4 * n * r8)
        shader = self._shader("gather_columns", "reassign_c")
        set_constants_and_resources(
            shader,
            {"n_rows": n, "x_stride": rrp, "n_columns": r, "n_out_cols": r8},
            {0: c, 1: create_buffer(device, np.arange(r, dtype=np.uint32)), 2: c_padded},
        )
        shader.encode(encoder, -(-r8 // 256), *dispatch_grid(n))
        # (0 - a C)^T [r8, n_pixels] in the buffer of X^T of update, then q0 += P^T (0 - a C)
        zeros = self._buffer("reassign_zeros", 4 * comp.rank * r8)
        encoder.clear_buffer(zeros)
        a_c_t = self._buffer("x_t", 4 * r8 * n_pixels)
        self._encode_cell_spmm(encoder, zeros, c_padded, a_c_t, r8, with_signals=True)
        q0_change = self._buffer("reassign_q0_change", 4 * comp.rank * rrp)
        projector = comp.spatial_compressed_local_projector
        self._encode_projection(encoder, projector, a_c_t, self._ones, r8, r, rrp, q0_change, "reassign_q0_change")
        shader = self._shader("x_add_y", "reassign_q0")
        set_constants_and_resources(shader, {"nonneg": False}, {0: b["ring_left"], 1: q0_change})
        shader.set_uniform(2, np.array([comp.rank * rrp, 0, 0, 0], dtype=np.uint32))
        shader.encode(encoder, *dispatch_grid(-(-comp.rank * rrp // 256)))
