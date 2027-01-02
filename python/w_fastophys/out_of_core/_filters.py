"""
masknmf's filters of an out-of-core compression (docs/out_of_core/out_of_core_svd.pdf), see OutOfCoreFilters
"""

from pathlib import Path

import numpy as np
import pygfx
import torch

from ..compress._buffers import CompressionBuffers
from ..compress._filters import MAX_FRAMES_BYTES, CompressionFilters
from ..core._gpu import create_buffer, read_buffer, round_up
from ._compressor import OutOfCoreCompression, get_sparse_tensor


def get_spatial_buffers(compression: OutOfCoreCompression) -> CompressionBuffers:
    """U, its local projector and the mean and noise std images of compression on the GPU, without V"""
    return CompressionBuffers(
        {
            "shape": compression.shape,
            "u": get_sparse_tensor(compression.u),
            "v": None,
            "mean_img": torch.from_numpy(compression.mean_image),
            "var_img": torch.from_numpy(compression.noise_std_image),
            "u_local_projector": get_sparse_tensor(compression.u_local_projector),
            "spatial_trend_basis": None,
            "temporal_trend_basis": None,
        }
    )


class OutOfCoreFilters(CompressionFilters):
    """
    masknmf's filters of an out-of-core compression (OutOfCoreCompression), as CompressionFilters computes them in the
    GPU memory, with V read from the file of the compression in chunks of its streaming_chunk_frames frames:
    filter_global_signal (filter_global_signal_compression_array) and filter_spatial_highpass
    (spatial_filter_compressed_array). The products with U run on the GPU with the kernels of CompressionFilters, U
    and its local projector in the GPU memory without V (get_spatial_buffers). Each filter writes its V to a file of
    its own and returns the filtered compression, which shares U and its local projector, without a trend.
    """

    def filter_global_signal(
        self,
        compression: OutOfCoreCompression,
        v_path: str | Path,
        rank: int = 3,
        num_oversamples: int = 5,
        seed: int = 0,
    ) -> OutOfCoreCompression:
        """
        masknmf's filter_global_signal_compression_array, see CompressionFilters.filter_global_signal: the top rank
        components G s R of a randomized SVD of U V with rank + num_oversamples random columns are subtracted from V
        after the projection of G s onto the spatial basis with U's local projector, V' = V - U_proj^T (G s) R, and V'
        is centered over the frames into the file v_path [n_frames, rank]. Three reads of V: V Omega and the sums of V,
        B = Q^T U V, then V'. The random matrix is drawn on the GPU from seed, as CompressionFilters draws it; the
        products with V are on the CPU in float64.
        """
        device = pygfx.renderers.wgpu.get_shared().device
        spatial = get_spatial_buffers(compression)
        n_frames, height, width = compression.shape
        n_pixels = height * width
        n_columns = compression.rank
        chunk = compression.streaming_chunk_frames
        k = rank + num_oversamples
        k8 = round_up(k, 8)
        r8 = round_up(rank, 8)

        # Omega [n_frames, k], then the first read: V Omega [n_columns, k] and the sums of V
        encoder = self._new_encoder()
        omega_t = self._encode_omega(encoder, spatial, k, k8, None, seed)
        self._submit(encoder)
        omega = read_buffer(omega_t, np.float32, (k8, spatial.n_frames_padded))[:k, :n_frames].T.astype(np.float64)
        v_omega = np.zeros((n_columns, k))
        v_sums = np.zeros(n_columns)
        for start in range(0, n_frames, chunk):
            v = compression.read_v(start, start + chunk).astype(np.float64)
            v_omega += v.T @ omega[start : start + len(v)]
            v_sums += v.sum(axis=0)

        # Y^T = (U V Omega)^T [k8, n_pixels] and its QR
        phi = np.zeros((n_columns, k8), dtype=np.float32)
        phi[:, :k] = v_omega
        y_t = self._buffer("global_y_t", 4 * k8 * n_pixels)
        encoder = self._new_encoder()
        self._encode_cell_spmm(encoder, spatial, create_buffer(device, phi), y_t, k8)
        self._submit(encoder)
        q, _ = np.linalg.qr(read_buffer(y_t, np.float32, (k8, n_pixels))[:k].T.astype(np.float64))

        # U^T Q [n_columns, k], then the second read: B = (U^T Q)^T V [k, n_frames], and its SVD
        q_t = np.zeros((k8, n_pixels), dtype=np.float32)
        q_t[:k] = q.T
        u_q = self._buffer("global_u_q", 4 * n_columns * k8)
        encoder = self._new_encoder()
        self._encode_projection(encoder, spatial, spatial.spatial_compressed, create_buffer(device, q_t), k8, k8, u_q)
        self._submit(encoder)
        u_q = read_buffer(u_q, np.float32, (n_columns, k8))[:, :k].astype(np.float64)
        b = np.empty((k, n_frames))
        for start in range(0, n_frames, chunk):
            v = compression.read_v(start, start + chunk).astype(np.float64)
            b[:, start : start + len(v)] = (v @ u_q).T
        left, s, right = np.linalg.svd(b, full_matrices=False)

        # P = U_proj^T (G s) [n_columns, rank] with G = Q L, and the means of V - P R from the sums of V
        gs_t = np.zeros((r8, n_pixels), dtype=np.float32)
        gs_t[:rank] = ((q @ left[:, :rank]) * s[:rank]).T
        p = self._buffer("global_p", 4 * n_columns * r8)
        encoder = self._new_encoder()
        projector = spatial.spatial_compressed_local_projector
        self._encode_projection(encoder, spatial, projector, create_buffer(device, gs_t), r8, rank, p)
        self._submit(encoder)
        p = read_buffer(p, np.float32, (n_columns, r8))[:, :rank].astype(np.float64)
        means = v_sums / n_frames - p @ right[:rank].mean(axis=1)

        # the third read: V' = V - P R - means 1^T into the file v_path
        filtered = np.memmap(v_path, dtype=np.float32, mode="w+", shape=(n_frames, n_columns))
        for start in range(0, n_frames, chunk):
            v = compression.read_v(start, start + chunk).astype(np.float64)
            filtered[start : start + len(v)] = v - right[:rank, start : start + len(v)].T @ p.T - means
        filtered.flush()
        del filtered
        return self._get_filtered_compression(spatial, compression, v_path, None, means, compression.noise_std_image)

    def filter_spatial_highpass(
        self, compression: OutOfCoreCompression, v_path: str | Path, filter_sigma: float = 3
    ) -> OutOfCoreCompression:
        """
        masknmf's spatial_filter_compressed_array, see CompressionFilters.filter_spatial_highpass: one read of V, in
        batches of frames whose highpassed frames are projected onto the spatial basis into the file v_path [n_frames,
        rank]. The means of its columns over the frames are subtracted where V is read (v_offsets of the filtered
        compression), and its noise image is ones.
        """
        device = pygfx.renderers.wgpu.get_shared().device
        spatial = get_spatial_buffers(compression)
        n_frames, height, width = compression.shape
        n_columns = compression.rank
        chunk = compression.streaming_chunk_frames
        radius, weights = self._get_highpass_weights(filter_sigma)
        batch = max(8, min(round_up(n_frames, 8), MAX_FRAMES_BYTES // (4 * height * width) // 8 * 8))
        phi = self._buffer("highpass_phi", 4 * n_columns * batch)
        projection = self._buffer("highpass_projection", 4 * n_columns * batch)
        filtered = np.memmap(v_path, dtype=np.float32, mode="w+", shape=(n_frames, n_columns))
        sums = np.zeros(n_columns)
        for start in range(0, n_frames, chunk):
            v = compression.read_v(start, start + chunk)
            for first in range(0, len(v), batch):
                n = min(batch, len(v) - first)
                values = np.zeros((n_columns, batch), dtype=np.float32)
                values[:, :n] = v[first : first + n].T
                device.queue.write_buffer(phi, 0, values)
                encoder = self._new_encoder()
                self._encode_highpass(encoder, spatial, phi, n, batch, radius, weights, projection)
                self._submit(encoder)
                projected = read_buffer(projection, np.float32, (n_columns, batch))[:, :n]
                filtered[start + first : start + first + n] = projected.T
                sums += projected.sum(axis=1, dtype=np.float64)
        filtered.flush()
        del filtered
        means = sums / n_frames
        noise = np.ones((height, width), dtype=np.float32)
        return self._get_filtered_compression(spatial, compression, v_path, means.astype(np.float32), means, noise)

    def _get_filtered_compression(
        self,
        spatial: CompressionBuffers,
        compression: OutOfCoreCompression,
        v_path: str | Path,
        v_offsets: np.ndarray | None,
        means: np.ndarray,
        noise_std_image: np.ndarray,
    ) -> OutOfCoreCompression:
        """
        the filtered compression of compression with the V of the file v_path [n_frames, rank] less v_offsets, the
        mean image U means, as CompressionFilters computes it, and noise_std_image
        """
        device = pygfx.renderers.wgpu.get_shared().device
        _, height, width = compression.shape
        phi = np.zeros((compression.rank, 8), dtype=np.float32)
        phi[:, 0] = means
        mean_image = self._buffer("mean_image", 4 * 8 * height * width)
        encoder = self._new_encoder()
        self._encode_cell_spmm(encoder, spatial, create_buffer(device, phi), mean_image, 8)
        self._submit(encoder)
        return OutOfCoreCompression(
            shape=compression.shape,
            u=compression.u,
            u_local_projector=compression.u_local_projector,
            v_path=Path(v_path),
            v_file_columns=compression.rank,
            v_columns=np.arange(compression.rank),
            mean_image=read_buffer(mean_image, np.float32, (8, height, width))[0].copy(),
            noise_std_image=noise_std_image,
            streaming_chunk_frames=compression.streaming_chunk_frames,
            v_offsets=v_offsets,
        )
