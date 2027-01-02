"""
masknmf's fluctuating_baseline_update of an out-of-core compression, the ring model over all frames with V and c
read in chunks of frames: OutOfCoreFluctuatingBaseline
"""

from collections.abc import Callable, Iterator

import numpy as np
import pygfx
import torch
import wgpu

from ..compress._buffers import CompressionBuffers
from ..core._gpu import dispatch_grid, round_up, set_constants_and_resources
from ..demix._background import FluctuatingBaseline, downsample_bins, one_blas_thread
from ..demix._buffers import SignalBuffers
from ._sums import add_to_sums


class OutOfCoreFluctuatingBaseline(FluctuatingBaseline):
    """
    The FluctuatingBaseline of OutOfCoreDemixer, on its movie of chunk_frames frames whose V and c each chunk
    overwrites, over all n_frames frames: read_in_chunks(encode_chunk, add_chunk) writes V and c of the current signals
    of each chunk into the buffers of the movie and of the signals, encode_chunk(encoder, first, last) encodes the work
    of the chunk and returns the reads (buffer, dtype, shape) of its results, and add_chunk(values, first, last) adds
    their values, chunk after chunk (OutOfCoreDemixer._read_in_chunks). M of a chunk, the downsampled residual, is that
    of the FluctuatingBaseline for a movie of the chunk's frames.

    ``update`` computes the SVDs of masknmf's lowrank_background_svd in two reads each: Y = M Omega with the random
    matrices of the FluctuatingBaseline (normal_frames.wgsl), unless a read of the demixer computed it (``encode_y``,
    ``set_next_y``), then with Q of the QR of Y the Gram matrix of Q^T M, V (Q^T M)^T, c (Q^T M)^T and Q^T M itself,
    from which phi = V v_bkgd^T and psi = c v_bkgd^T, as v_bkgd = S^-1 W^T Q^T M. Then q0 as the FluctuatingBaseline
    computes it. q1 = B^T v_bkgd and its sums over all frames come from the sums of the last SVD
    (``write_ring_right``), or q1 of each chunk from a read (``encode_ring_right``).

    Parameters
    ----------
    compression: CompressionBuffers
        the movie of a chunk of frames

    u, downsampling_factor, ring_radius:
        see FluctuatingBaseline

    n_frames: int
        the frames of the out-of-core compression

    read_in_chunks: callable
        a read of V and c in chunks of frames, see above
    """

    def __init__(
        self,
        compression: CompressionBuffers,
        u: torch.Tensor,
        downsampling_factor: int,
        ring_radius: int,
        n_frames: int,
        read_in_chunks: Callable[[Callable, Callable], None],
    ):
        super().__init__(compression, u, downsampling_factor, ring_radius)
        device = pygfx.renderers.wgpu.get_shared().device
        self._all_frames = n_frames
        self._read_in_chunks = read_in_chunks
        # the seed, the first frame and the frames of a chunk of normal_frames.wgsl, for each of the two random matrices
        # of a read (encode_y)
        self._chunks = [
            device.create_buffer(size=16, usage=wgpu.BufferUsage.UNIFORM | wgpu.BufferUsage.COPY_DST) for _ in range(2)
        ]
        # Y by (columns, seed) of the next SVDs from a read of the demixer (set_next_y) or of the first SVD, and the
        # sums over all frames of the last SVD (write_ring_right)
        self._next_y = {}
        self._last_svd = None

    def _encode_chunk_movie(self, encoder: wgpu.GPUCommandEncoder):
        """M of the chunk of frames in the buffers of V and c, and its transpose"""
        self._encode_downsampled_movie(encoder)
        self._encode_movie(encoder)

    def get_y_requests(self, background_rank: int | None, seed: int) -> list[tuple[int, int]]:
        """
        The (columns, seed) of the random matrices of the SVDs of ``update`` with background_rank and seed, for Y from
        one read (encode_y): of the first SVD, and when the background rank is estimated also of the second one, then
        with background_sketch + 5 columns, as many as the first: the columns of a random matrix of normal_frames.wgsl
        do not depend on their number, so its first columns are those of the second SVD
        """
        k = self._background_sketch + 5
        if background_rank is None:
            return [(k, seed), (k, seed + 1)]
        return [(background_rank + 5, seed)]

    def encode_y(
        self, encoder: wgpu.GPUCommandEncoder, requests: list[tuple[int, int]], first: int, last: int
    ) -> list[tuple[wgpu.GPUBuffer, tuple[int, int]]]:
        """
        Y = M Omega of the chunk of frames first:last in the buffers of V and c for each (columns k, seed) of requests,
        at most 2, as the first read of ``_svd`` computes it: the buffers of Y with their shapes, [n_bins4, k rounded up
        to 8]. The uniforms of the chunk hold the values given last at the submission.
        """
        n_padded = self._compression.n_frames_padded
        self._encode_chunk_movie(encoder)
        outputs = []
        for slot, (k, seed) in enumerate(requests):
            k8 = round_up(k, 8)
            omega_t = self._encode_omega(encoder, slot, k, seed, first, last)
            y_chunk = self._buffer(f"y_{slot}", 4 * self._n_bins4 * k8)
            g = self._gemm(f"y_{slot}")
            g.set_arguments(self._buffers["movie"], omega_t, y_chunk, self._n_bins4, k8, n_padded)
            g.encode(encoder)
            outputs.append((y_chunk, (self._n_bins4, k8)))
        return outputs

    def encode_omega_products(
        self,
        encoder: wgpu.GPUCommandEncoder,
        requests: list[tuple[int, int]],
        x: wgpu.GPUBuffer,
        n_rows4: int,
        first: int,
        last: int,
        with_omega: bool = True,
    ) -> list[tuple[wgpu.GPUBuffer, tuple[int, int]]]:
        """
        x Omega of the chunk of frames first:last for each (columns k, seed) of requests, x [n_rows4, chunk_frames
        rounded up to 4] traces of the chunk and Omega its random matrix of encode_y, which with_omega encodes first,
        else the encode_y of this encoder: the buffers of the products with their shapes, [n_rows4, k rounded up to 8]
        """
        n_padded = self._compression.n_frames_padded
        outputs = []
        for slot, (k, seed) in enumerate(requests):
            k8 = round_up(k, 8)
            if with_omega:
                omega_t = self._encode_omega(encoder, slot, k, seed, first, last)
            else:
                omega_t = self._buffers[f"omega_t_{slot}"]
            products = self._buffer(f"x_omega_{slot}", 4 * n_rows4 * k8)
            g = self._gemm(f"x_omega_{slot}")
            g.set_arguments(x, omega_t, products, n_rows4, k8, n_padded)
            g.encode(encoder)
            outputs.append((products, (n_rows4, k8)))
        return outputs

    def _encode_omega(
        self, encoder: wgpu.GPUCommandEncoder, slot: int, k: int, seed: int, first: int, last: int
    ) -> wgpu.GPUBuffer:
        """the random matrix of k columns and seed of the chunk of frames first:last (normal_frames.wgsl), transposed,
        into the buffer of slot that it returns, [k rounded up to 8, chunk_frames rounded up to 4]"""
        device = pygfx.renderers.wgpu.get_shared().device
        n_padded = self._compression.n_frames_padded
        k8 = round_up(k, 8)
        omega_t = self._buffer(f"omega_t_{slot}", 4 * k8 * n_padded)
        shader = self._shader("out_of_core/normal_frames", (k8, k, slot), random=True)
        set_constants_and_resources(
            shader,
            {"n_rows": k8, "n_cols": n_padded, "n_used": k, "n_frames_padded": round_up(self._all_frames, 4)},
            {0: omega_t, 1: self._chunks[slot]},
        )
        device.queue.write_buffer(self._chunks[slot], 0, np.array([seed, first, last - first, 0], dtype=np.uint32))
        shader.encode(encoder, *dispatch_grid(-(-k8 * n_padded // 256)))
        return omega_t

    def get_downsampled_footprints(self, signals: SignalBuffers, a_values: np.ndarray) -> np.ndarray:
        """the downsampled footprints of signals with the values a_values of their entries, [n_bins4, n_signals]
        float64, as _encode_movie sums them on the GPU: the values of each bin of factor x factor pixels / factor^2"""
        s = signals.structures
        a_pixels = s["a_pixels"].astype(np.int64)
        a_signals = np.repeat(np.arange(signals.n_signals), np.diff(s["a_ptr"]))
        bins = downsample_bins(a_pixels, self._compression.fov_shape, self._factor)
        entries = np.flatnonzero(bins >= 0)
        footprints = np.zeros((self._n_bins4, signals.n_signals))
        values = a_values[entries].astype(np.float64) / self._factor**2
        np.add.at(footprints, (bins[entries], a_signals[entries]), values)
        return footprints

    def set_next_y(self, ys: dict[tuple[int, int], np.ndarray]):
        """Y [n_bins4, k rounded up to 8] over all frames by (columns k, seed) from the reads of encode_y, which the
        next SVDs use instead of their first read"""
        self._next_y = dict(ys)

    def correct_next_y(self, old: tuple[np.ndarray, dict], new: tuple[np.ndarray, dict]):
        """
        Y of set_next_y after a change of the signals, without a read: M = ds(U V) - ds(a) c^T, so Y + ds(a_old)
        (c_old Omega) - ds(a_new) (c_new Omega), float64, with old and new (the downsampled footprints of
        get_downsampled_footprints [n_bins4, n], {(columns, seed): c Omega [n, k rounded up to 8]})
        """
        old_footprints, old_products = old
        new_footprints, new_products = new
        for key, y in self._next_y.items():
            self._next_y[key] = y + old_footprints @ old_products[key] - new_footprints @ new_products[key]

    def _take_y(self, k: int, seed: int) -> np.ndarray | None:
        """Y of an SVD with k columns and seed from set_next_y or the first SVD, from the first k columns of Y of
        background_sketch + 5 columns of the same seed, else None"""
        if (k, seed) in self._next_y:
            return self._next_y.pop((k, seed))
        wide = self._background_sketch + 5
        if k < wide and (wide, seed) in self._next_y:
            y_wide = self._next_y.pop((wide, seed))
            y = np.zeros((self._n_bins4, round_up(k, 8)))
            y[:, :k] = y_wide[:, :k]
            return y
        return None

    def _svd(self, k: int, omega: np.ndarray | None, seed: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """FluctuatingBaseline._svd over all frames in two reads, the random matrix drawn from seed"""
        device = pygfx.renderers.wgpu.get_shared().device
        comp = self._compression
        signals = self._signals
        n_padded = comp.n_frames_padded
        n_bins, n_bins4 = self._n_bins, self._n_bins4
        k8 = round_up(k, 8)

        # Y = M Omega, from set_next_y, from the read of the first SVD, or from a read: with background_sketch + 5
        # columns, those of the first SVD of an estimate of the background rank, the read also computes Y of the second
        # SVD (get_y_requests). And its QR on the CPU
        y = self._take_y(k, seed)
        if y is None:
            requests = [(k, seed)] + ([(k, seed + 1)] if k == self._background_sketch + 5 else [])
            ys = []

            def encode_y_chunk(encoder: wgpu.GPUCommandEncoder, first: int, last: int) -> list:
                outputs = self.encode_y(encoder, requests, first, last)
                if not ys:
                    ys.extend(np.zeros(shape) for _, shape in outputs)
                return [(buffer, np.float32, shape) for buffer, shape in outputs]

            def add_y(values: Iterator[np.ndarray], first: int, last: int):
                for y_sum in ys:
                    add_to_sums(y_sum, next(values))

            self._read_in_chunks(encode_y_chunk, add_y)
            y = ys[0]
            self._next_y = dict(zip(requests[1:], ys[1:]))
        q, _ = np.linalg.qr(y[:n_bins, :k])
        k_used = q.shape[1]
        q_t = np.zeros((k8, n_bins4), dtype=np.float32)
        q_t[:k_used, :n_bins] = q.T
        q_t_buffer = self._buffer("q_t", q_t.nbytes)
        device.queue.write_buffer(q_t_buffer, 0, q_t)

        # the right term Q^T M: its Gram matrix, V (Q^T M)^T and c (Q^T M)^T. v_bkgd = S^-1 W^T Q^T M = G' M.
        # Directions that a float32 Gram matrix cannot resolve are dropped
        right = self._buffer("right", 4 * k8 * n_padded)
        v_right = self._buffer("v_right", 4 * comp.rank * k8)
        c_right = self._buffer("c_right", 4 * signals.n_signals * k8)
        gram = np.zeros((k8, k8))
        v_right_sums = np.zeros((comp.rank, k8))
        c_right_sums = np.zeros((signals.n_signals, k8))
        # Q^T M of all frames, a frame per row, and its sums over the frames, for write_ring_right
        right_t = np.zeros((self._all_frames, k8), dtype=np.float32)
        right_sums = np.zeros(k8)

        def encode_right(encoder: wgpu.GPUCommandEncoder, first: int, last: int) -> list:
            """Q^T M of the chunk, its Gram matrix, V (Q^T M)^T and c (Q^T M)^T, and their reads"""
            self._encode_chunk_movie(encoder)
            g = self._gemm("right")
            g.set_arguments(q_t_buffer, self._buffers["movie_t"], right, k8, n_padded, n_bins4)
            g.encode(encoder)
            gram_chunk = self._encode_gram("right", right, k8, n_padded, encoder)
            g = self._gemm("v_right")
            g.set_arguments(comp.temporal_compressed, right, v_right, comp.rank, k8, n_padded)
            g.encode(encoder)
            g = self._gemm("c_right")
            g.set_arguments(signals.buffers["temporal_demixed"], right, c_right, signals.n_signals, k8, n_padded)
            g.encode(encoder)
            return [
                (right, np.float32, (k8, n_padded)),
                (gram_chunk, np.float32, (k8, k8)),
                (v_right, np.float32, (comp.rank, k8)),
                (c_right, np.float32, (signals.n_signals, k8)),
            ]

        def accumulate(values: Iterator[np.ndarray], first: int, last: int):
            """the values of the chunk first:last into Q^T M and the sums"""
            right_values, gram_values, v_right_values, c_right_values = values
            right_t[first:last] = right_values[:, : last - first].T
            np.add(right_sums, right_values[:, : last - first].sum(axis=1, dtype=np.float64), out=right_sums)
            add_to_sums(gram, gram_values)
            add_to_sums(v_right_sums, v_right_values)
            add_to_sums(c_right_sums, c_right_values)

        self._read_in_chunks(encode_right, accumulate)
        h = gram[:k_used, :k_used]
        eigenvalues, w = np.linalg.eigh((h + h.T) / 2)
        eigenvalues, w = eigenvalues[::-1], w[:, ::-1]
        resolved = eigenvalues > eigenvalues[0] * np.finfo(np.float32).eps
        inv_s = np.where(resolved, 1.0 / np.sqrt(np.where(resolved, eigenvalues, 1.0)), 0.0)
        g_prime = np.zeros((k8, n_bins4), dtype=np.float32)
        g_prime[:k_used, :n_bins] = (inv_s[:, None] * w.T) @ q.T

        # phi = V v_bkgd^T = V (Q^T M)^T W S^-1, psi = c v_bkgd^T, L^T = (U phi - a psi)^T and its Gram matrix
        phi = np.zeros((comp.rank, k8), dtype=np.float32)
        phi[:, :k_used] = v_right_sums[:, :k_used] @ (w * inv_s)
        psi = np.zeros((signals.n_signals, k8), dtype=np.float32)
        psi[:, :k_used] = c_right_sums[:, :k_used] @ (w * inv_s)
        phi_buffer = self._buffer("phi", phi.nbytes)
        device.queue.write_buffer(phi_buffer, 0, phi)
        psi_buffer = self._buffer("psi", psi.nbytes)
        device.queue.write_buffer(psi_buffer, 0, psi)
        n_pixels = comp.fov_shape[0] * comp.fov_shape[1]
        left_t = self._buffer("left_t", 4 * k8 * n_pixels)
        encoder = self._new_encoder()
        self._encode_cell_spmm(encoder, phi_buffer, psi_buffer, left_t, k8, with_signals=True)
        s_inv_w_t = inv_s[:, None] * w.T
        eigenvalues, w = self._gram_eig("left", left_t, k8, n_pixels, k_used, encoder)
        self._last_svd = {
            "k_used": k_used,
            "right_t": right_t,
            "right_sums": right_sums,
            "gram": gram,
            "v_right": v_right_sums,
            "c_right": c_right_sums,
            "s_inv_w_t": s_inv_w_t,
            "w_left": w,
        }
        return eigenvalues, w, g_prime

    def write_ring_right(self, q1: np.ndarray, r: int) -> tuple[dict, np.ndarray]:
        """
        q1 = B^T v_bkgd = A Q^T M of the last ``update`` over all frames into q1 [n_frames, ring_rank_padded], a frame
        per row, from the sums of its last SVD instead of a read: A = B^T S^-1 W^T, B the first r columns of W of the
        ring model. Returns the sums of q1 for the correlation images, float64, padded to ring_rank_padded: V q1^T
        (v_q1), q1 q1^T (q1_gram) and q1 1 (q1_sums), and c q1^T [n_signals, ring_rank_padded].
        """
        svd = self._last_svd
        k = svd["k_used"]
        a = np.zeros((q1.shape[1], k))
        a[:r] = svd["w_left"][:, :r].T @ svd["s_inv_w_t"]
        chunk = self._compression.n_frames_padded
        for first in range(0, q1.shape[0], chunk):
            q1[first : first + chunk] = svd["right_t"][first : first + chunk, :k] @ a.T
        sums = {
            "v_q1": svd["v_right"][:, :k] @ a.T,
            "q1_gram": a @ svd["gram"][:k, :k] @ a.T,
            "q1_sums": a @ svd["right_sums"][:k],
        }
        return sums, svd["c_right"][:, :k] @ a.T

    @one_blas_thread
    def update(self, background_rank: int | None, seed: int = 0, omegas: list[np.ndarray] | None = None) -> int:
        """FluctuatingBaseline.update over all frames, without q1, which ``write_ring_right`` or ``encode_ring_right``
        computes. The random matrices are drawn from seed, omegas is not supported."""
        if omegas is not None:
            raise ValueError("the out-of-core ring model draws its random matrices on the GPU")
        r = self._update_ring_left(background_rank, seed, None)
        # Y of the SVDs of this update that they did not use
        self._next_y = {}
        self._signals.set_ring_term_buffers(*self._ring_term, r)
        return r

    def encode_ring_right(self, encoder: wgpu.GPUCommandEncoder):
        """q1 = (B^T G') M of the chunk of frames in the buffers of V and c, and its transpose, into the buffers of
        the ring term, B^T G' of the last ``update``"""
        self._encode_chunk_movie(encoder)
        self._encode_ring_right(encoder)

    def apply_reassignment(self, c: np.ndarray):
        """q0 -= P^T (a C) of apply_reassignment_background_term, C = (X q1) q1^T [n_signals, ring_rank_padded]"""
        device = pygfx.renderers.wgpu.get_shared().device
        buffer = self._buffer("reassign_c", 4 * c.size)
        device.queue.write_buffer(buffer, 0, np.ascontiguousarray(c, dtype=np.float32))
        encoder = self._new_encoder()
        self._encode_reassigned_q0(encoder, buffer)
        self._submit(encoder)
