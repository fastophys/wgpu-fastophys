"""
masknmf's filters of a compression (masknmf.demixing.filters) on the GPU, see CompressionFilters
"""

import numpy as np
import pygfx
import torch
import wgpu

from ..core._gpu import (
    create_buffer,
    create_empty_buffer,
    dispatch_grid,
    load_shader,
    read_buffer,
    round_up,
    set_constants_and_resources,
)
from ..core._computation import GPUComputation
from ._buffers import CompressionBuffers

# the max size of the frames of a batch of the spatial highpass
MAX_FRAMES_BYTES = 1 << 28


class CompressionFilters(GPUComputation):
    """
    masknmf's filters of a compression on the GPU: ``filter_global_signal`` (filter_global_signal_compression_array)
    and ``filter_spatial_highpass`` (spatial_filter_compressed_array). Each takes a compression as its
    CompressionBuffers and its results (see load_compression), and returns the filtered compression, which shares U and
    its local projector, the same way.
    """

    def __init__(self):
        super().__init__()
        device = pygfx.renderers.wgpu.get_shared().device
        self._seed = device.create_buffer(size=16, usage=wgpu.BufferUsage.UNIFORM | wgpu.BufferUsage.COPY_DST)
        # the signal bindings of cell_spmm.wgsl, which it does not read without signals
        self._unused = create_empty_buffer(device, 16)
        # the scale of cell_spmm_t.wgsl, ones, per number of pixels
        self._ones = {}

    def filter_global_signal(
        self,
        compression: CompressionBuffers,
        compression_results: dict,
        rank: int = 3,
        num_oversamples: int = 5,
        seed: int = 0,
        omega: np.ndarray | None = None,
    ) -> tuple[CompressionBuffers, dict]:
        """
        masknmf's filter_global_signal_compression_array: the top rank components G s R of a randomized SVD of U V with
        rank + num_oversamples random columns (truncated_random_svd_compressed_array) are subtracted from V after the
        projection of G s onto the spatial basis with U's local projector, V' = V - U_proj^T (G s) R, then V' is
        centered over the frames, the mean image is U times its means and the noise image is kept. The random matrix is
        drawn on the GPU from seed, or given as omega [n_frames, rank + num_oversamples]. The QR of Y = U V Omega and
        the SVD of B = Q^T U V are computed on the CPU in float64.
        """
        device = pygfx.renderers.wgpu.get_shared().device
        n_frames, n_frames_padded = compression.n_frames, compression.n_frames_padded
        n_pixels = compression.fov_shape[0] * compression.fov_shape[1]
        n_columns = compression.rank
        k = rank + num_oversamples
        k8 = round_up(k, 8)
        r8 = round_up(rank, 8)
        columns4 = round_up(n_columns, 4)
        v = compression.temporal_compressed

        # Y^T = (U V Omega)^T [k8, n_pixels] and its QR
        encoder = self._new_encoder()
        omega_t = self._encode_omega(encoder, compression, k, k8, omega, seed)
        v_omega = self._buffer("global_v_omega", 4 * n_columns * k8)
        g = self._gemm("global_v_omega")
        g.set_arguments(v, omega_t, v_omega, n_columns, k8, n_frames_padded)
        g.encode(encoder)
        y_t = self._buffer("global_y_t", 4 * k8 * n_pixels)
        self._encode_cell_spmm(encoder, compression, v_omega, y_t, k8)
        self._submit(encoder)
        q, _ = np.linalg.qr(read_buffer(y_t, np.float32, (k8, n_pixels))[:k].T.astype(np.float64))

        # B = (U^T Q)^T V [k, n_frames], a GEMM of (U^T Q)^T and V^T, and its SVD
        q_t = np.zeros((k8, n_pixels), dtype=np.float32)
        q_t[:k] = q.T
        q_t_buffer = self._buffer("global_q_t", q_t.nbytes)
        device.queue.write_buffer(q_t_buffer, 0, q_t)
        encoder = self._new_encoder()
        u_q = self._buffer("global_u_q", 4 * n_columns * k8)
        self._encode_projection(encoder, compression, compression.spatial_compressed, q_t_buffer, k8, k8, u_q)
        u_q_t = self._buffer("global_u_q_t", 4 * k8 * columns4)
        encoder.clear_buffer(u_q_t)
        self._encode_transpose(encoder, "global_u_q", u_q, n_columns, k8, u_q_t, columns4)
        v_t = create_empty_buffer(device, 4 * n_frames_padded * columns4)
        self._encode_transpose(encoder, "v", v, n_columns, n_frames_padded, v_t, columns4)
        b = self._buffer("global_b", 4 * k8 * n_frames_padded)
        # the shortest splits of the columns of U that the GEMM takes, for accuracy over large ranks
        g = self._gemm("global_b", n_splits=columns4 // 256, accumulate_splits=True)
        g.set_arguments(u_q_t, v_t, b, k8, n_frames_padded, columns4)
        g.encode(encoder)
        self._submit(encoder)
        del v_t
        b = read_buffer(b, np.float32, (k8, n_frames_padded))[:k, :n_frames].astype(np.float64)
        left, s, right = np.linalg.svd(b, full_matrices=False)

        # P = U_proj^T (G s) [n_columns, rank] with G = Q L, and the means of V - P R from the sums of V
        gs_t = np.zeros((r8, n_pixels), dtype=np.float32)
        gs_t[:rank] = ((q @ left[:, :rank]) * s[:rank]).T
        gs_t_buffer = self._buffer("global_gs_t", gs_t.nbytes)
        device.queue.write_buffer(gs_t_buffer, 0, gs_t)
        encoder = self._new_encoder()
        p = self._buffer("global_p", 4 * n_columns * r8)
        projector = compression.spatial_compressed_local_projector
        self._encode_projection(encoder, compression, projector, gs_t_buffer, r8, rank, p)
        v_sums = self._buffer("global_v_sums", 4 * n_columns)
        self._encode_row_sums(encoder, "global_v", v, n_frames_padded, 0, n_frames, v_sums, n_columns)
        self._submit(encoder)
        p = read_buffer(p, np.float32, (n_columns, r8))[:, :rank]
        means = read_buffer(v_sums, np.float32, (n_columns,)).astype(np.float64) / n_frames
        means -= p.astype(np.float64) @ right[:rank].mean(axis=1)

        # V' = V - P R - means 1^T and the mean image U means
        rows = np.zeros((rank + 1, n_frames_padded), dtype=np.float32)
        rows[:rank, :n_frames] = right[:rank]
        rows[rank, :n_frames] = 1.0
        coefficients = -np.concatenate([p, means[:, None].astype(np.float32)], axis=1)
        v_filtered = self._encode_rows_subtraction(compression, v, coefficients, rows)
        return self._get_filtered(compression, compression_results, v_filtered, means, compression_results["var_img"])

    def filter_spatial_highpass(
        self, compression: CompressionBuffers, compression_results: dict, filter_sigma: float = 3
    ) -> tuple[CompressionBuffers, dict]:
        """
        masknmf's spatial_filter_compressed_array: each frame of U V rescaled, frame * noise + mean, filtered with
        masknmf's highpass kernel I - G of a Gaussian of width filter_sigma (construct_gaussian_highpass_filter_kernel)
        with torch's reflect padding (image_filter), clipped at 0 and projected onto the spatial basis with U's local
        projector gives the new V, which is centered over the frames, the mean image is U times its means and the
        noise image ones. In batches of frames, with the separable Gaussian of highpass.wgsl; the projections of a
        batch are written to the rows of the new V^T, which is transposed at the end.
        """
        device = pygfx.renderers.wgpu.get_shared().device
        height, width = compression.fov_shape
        n_pixels = height * width
        n_frames, n_frames_padded = compression.n_frames, compression.n_frames_padded
        n_columns = compression.rank
        columns4 = round_up(n_columns, 4)
        radius, weights = self._get_highpass_weights(filter_sigma)

        batch = max(8, min(round_up(n_frames, 8), MAX_FRAMES_BYTES // (4 * n_pixels) // 8 * 8))
        phi = self._buffer("highpass_phi", 4 * n_columns * batch)
        projection = self._buffer("highpass_projection", 4 * n_columns * batch)
        projection_t = self._buffer("highpass_projection_t", 4 * batch * columns4)
        v_new_t = create_empty_buffer(device, 4 * n_frames_padded * columns4)
        for first in range(0, n_frames, batch):
            n = min(batch, n_frames - first)
            encoder = self._new_encoder()
            gather = self._shader("gather_columns", "highpass")
            set_constants_and_resources(
                gather,
                {"n_rows": n_columns, "x_stride": n_frames_padded, "n_columns": n, "n_out_cols": batch},
                {
                    0: compression.temporal_compressed,
                    1: create_buffer(device, np.arange(first, first + n, dtype=np.uint32)),
                    2: phi,
                },
            )
            gather.encode(encoder, -(-batch // 256), *dispatch_grid(n_columns))
            self._encode_highpass(encoder, compression, phi, n, batch, radius, weights, projection)
            self._encode_transpose(encoder, "highpass_projection", projection, n_columns, batch, projection_t, columns4)
            encoder.copy_buffer_to_buffer(projection_t, 0, v_new_t, 4 * first * columns4, 4 * n * columns4)
            self._submit(encoder)

        # V [columns4, n_frames_padded], its means and the centered V
        v_new = create_empty_buffer(device, 4 * columns4 * n_frames_padded)
        sums = self._buffer("highpass_sums", 4 * n_columns)
        encoder = self._new_encoder()
        self._encode_transpose(encoder, "highpass_v", v_new_t, n_frames_padded, columns4, v_new, n_frames_padded)
        self._encode_row_sums(encoder, "highpass_v", v_new, n_frames_padded, 0, n_frames, sums, n_columns)
        self._submit(encoder)
        del v_new_t
        means = read_buffer(sums, np.float32, (n_columns,)).astype(np.float64) / n_frames
        rows = np.zeros((1, n_frames_padded), dtype=np.float32)
        rows[0, :n_frames] = 1.0
        v_filtered = self._encode_rows_subtraction(compression, v_new, -means[:, None].astype(np.float32), rows)
        noise = torch.ones((height, width), dtype=torch.float32)
        return self._get_filtered(compression, compression_results, v_filtered, means, noise)

    def _get_highpass_weights(self, filter_sigma: float) -> tuple[int, wgpu.GPUBuffer]:
        """the radius of masknmf's Gaussian of width filter_sigma, and its weights, as torch computes them in float32,
        normalized along each axis"""
        device = pygfx.renderers.wgpu.get_shared().device
        radius = int(3 * filter_sigma)
        coordinates = torch.arange(-radius, radius + 1, dtype=torch.float32)
        gauss = torch.exp(-0.5 * (coordinates**2) / (filter_sigma**2))
        return radius, create_buffer(device, (gauss / gauss.sum()).numpy())

    def _encode_highpass(
        self,
        encoder: wgpu.GPUCommandEncoder,
        compression: CompressionBuffers,
        phi: wgpu.GPUBuffer,
        n: int,
        batch: int,
        radius: int,
        weights: wgpu.GPUBuffer,
        projection: wgpu.GPUBuffer,
    ):
        """
        projection [n_columns, batch] = U_proj^T x^T of the frames x of U phi, phi [n_columns, batch], rescaled
        (frame * noise + mean), filtered with masknmf's highpass kernel of the Gaussian of radius and weights
        (_get_highpass_weights) and clipped at 0, see filter_spatial_highpass; its first n columns are those of n
        frames
        """
        height, width = compression.fov_shape
        n_pixels = height * width
        frames = self._buffer("highpass_frames", 4 * batch * n_pixels)
        blurred = self._buffer("highpass_blurred", 4 * batch * n_pixels)
        self._encode_cell_spmm(encoder, compression, phi, frames, batch)
        for entry_point in ("blur_rows", "highpass"):
            if ("highpass", entry_point) not in self._shaders:
                self._shaders[("highpass", entry_point)] = load_shader("highpass.wgsl", entry_point)
            shader = self._shaders[("highpass", entry_point)]
            set_constants_and_resources(
                shader,
                {"height": height, "width": width, "radius": radius},
                {
                    0: frames,
                    1: compression.mean_image,
                    2: compression.noise_variance_image,
                    3: weights,
                    4: blurred,
                },
            )
            shader.set_uniform(5, np.array([n, 0, 0, 0], dtype=np.uint32))
            shader.encode(encoder, *dispatch_grid(-(-n * n_pixels // 256)))
        projector = compression.spatial_compressed_local_projector
        self._encode_projection(encoder, compression, projector, frames, batch, batch, projection)

    def _get_filtered(
        self,
        compression: CompressionBuffers,
        compression_results: dict,
        v_filtered: wgpu.GPUBuffer,
        means: np.ndarray,
        noise: torch.Tensor,
    ) -> tuple[CompressionBuffers, dict]:
        """the filtered compression of V v_filtered [n_columns, n_frames_padded], the mean image U means and noise"""
        device = pygfx.renderers.wgpu.get_shared().device
        height, width = compression.fov_shape
        n_columns = compression.rank
        phi = np.zeros((n_columns, 8), dtype=np.float32)
        phi[:, 0] = means
        phi_buffer = create_buffer(device, phi)
        mean_image = self._buffer("mean_image", 4 * 8 * height * width)
        encoder = self._new_encoder()
        self._encode_cell_spmm(encoder, compression, phi_buffer, mean_image, 8)
        self._submit(encoder)
        mean_image = read_buffer(mean_image, np.float32, (8, height, width))[0].copy()
        v = read_buffer(v_filtered, np.float32, (n_columns, compression.n_frames_padded))[:, : compression.n_frames]
        results = {
            **compression_results,
            "v": torch.from_numpy(v.copy()),
            "mean_img": torch.from_numpy(mean_image),
            "var_img": noise,
            # masknmf's filtered CompressionArrays have no trend
            "spatial_trend_basis": None,
            "temporal_trend_basis": None,
        }
        return compression.with_temporal(v_filtered, mean_image, noise.numpy()), results

    def _encode_rows_subtraction(
        self, compression: CompressionBuffers, v: wgpu.GPUBuffer, coefficients: np.ndarray, rows: np.ndarray
    ) -> wgpu.GPUBuffer:
        """V + coefficients rows, coefficients [n_columns, m] float32, rows [m, n_frames_padded], with
        rows_combination.wgsl, in a new buffer [n_columns, n_frames_padded]"""
        device = pygfx.renderers.wgpu.get_shared().device
        n_columns, m = coefficients.shape
        n4 = compression.n_frames_padded // 4
        out = create_empty_buffer(device, 16 * n_columns * n4)
        shader = self._shader("rows_combination", "subtraction")
        set_constants_and_resources(
            shader,
            {"n4": n4, "n_rows": n_columns},
            {
                0: create_buffer(device, np.arange(0, m * n_columns + 1, m, dtype=np.uint32)),
                1: create_buffer(device, np.tile(np.arange(m, dtype=np.uint32), n_columns)),
                2: create_buffer(device, np.ascontiguousarray(coefficients, dtype=np.float32)),
                3: create_buffer(device, rows),
                4: v,
                5: out,
            },
        )
        encoder = self._new_encoder()
        shader.encode(encoder, -(-n4 // 256), *dispatch_grid(n_columns))
        self._submit(encoder)
        return out

    def _encode_omega(
        self,
        encoder: wgpu.GPUCommandEncoder,
        compression: CompressionBuffers,
        k: int,
        k8: int,
        omega: np.ndarray | None,
        seed: int,
    ) -> wgpu.GPUBuffer:
        """the random matrix Omega^T [k8, n_frames_padded], zero beyond k and the frames: standard normal on the GPU
        from seed, or omega [n_frames, k]"""
        device = pygfx.renderers.wgpu.get_shared().device
        n_frames, n_frames_padded = compression.n_frames, compression.n_frames_padded
        omega_t = self._buffer("omega_t", 4 * k8 * n_frames_padded)
        if omega is None:
            device.queue.write_buffer(self._seed, 0, np.array([seed, 0, 0, 0], dtype=np.uint32))
            shader = self._shader("normal", k8, random=True)
            set_constants_and_resources(
                shader,
                {"n_rows": k8, "n_cols": n_frames_padded, "n_used": k, "n_cols_used": n_frames},
                {0: omega_t, 1: self._seed},
            )
            shader.encode(encoder, *dispatch_grid(-(-k8 * n_frames_padded // 256)))
        else:
            padded = np.zeros((k8, n_frames_padded), dtype=np.float32)
            padded[:k, :n_frames] = omega.T
            device.queue.write_buffer(omega_t, 0, padded)
        return omega_t

    def _encode_cell_spmm(
        self, encoder: wgpu.GPUCommandEncoder, compression: CompressionBuffers, phi, out, n_j: int
    ):
        """out [n_j, n_pixels] = (U phi)^T for phi [n_columns, n_j], n_j a multiple of 8, see cell_spmm.wgsl"""
        tiles = compression.spatial_compressed
        shader = self._shader("cell_spmm", n_j)
        set_constants_and_resources(
            shader,
            {
                "cell_size": compression.cell_size,
                "n_cells_x": compression.n_cells[1],
                "n_cells_y": compression.n_cells[0],
                "max_cell_cols": compression.max_cell_cols,
                "n_j": n_j,
                "with_signals": False,
            },
            {
                0: tiles.cell_col_ptr,
                1: tiles.cell_cols,
                2: tiles.tiles,
                3: phi,
                4: self._unused,
                5: self._unused,
                6: self._unused,
                7: self._unused,
                8: self._unused,
                9: out,
            },
        )
        shader.encode(encoder, n_j // 8, compression.n_cells[0] * compression.n_cells[1])

    def _encode_projection(
        self, encoder: wgpu.GPUCommandEncoder, compression: CompressionBuffers, tiles, x, n_j: int, n_out: int, out
    ):
        """out [n_columns, n_j] = T^T x^T in columns :n_out, 0 in the others, x [n_j, n_pixels] and T U or its local
        projector, whose cell tiles are tiles, see cell_spmm_t.wgsl and col_reduce.wgsl"""
        device = pygfx.renderers.wgpu.get_shared().device
        height, width = compression.fov_shape
        _, cell_cols = compression.get_cell_structure()
        col_tiles = np.argsort(cell_cols, kind="stable")
        col_tile_ptr = np.searchsorted(cell_cols[col_tiles], np.arange(compression.rank + 1))
        partial = self._buffer("partial", 4 * cell_cols.size * n_j)
        if height * width not in self._ones:
            self._ones[height * width] = create_buffer(device, np.ones(height * width, dtype=np.float32))
        shader = self._shader("cell_spmm_t", n_j)
        set_constants_and_resources(
            shader,
            {
                "cell_size": compression.cell_size,
                "n_cells_x": compression.n_cells[1],
                "n_cells_y": compression.n_cells[0],
                "n_j": n_j,
            },
            {
                0: tiles.cell_col_ptr,
                1: tiles.tiles,
                2: x,
                3: self._ones[height * width],
                4: partial,
            },
        )
        shader.encode(encoder, -(-n_j // 64), compression.n_cells[0] * compression.n_cells[1])
        shader = self._shader("col_reduce", (n_j, n_out))
        set_constants_and_resources(
            shader,
            {"rank": compression.rank, "n_j": n_j, "n_out": n_out, "out_stride": n_j},
            {
                0: create_buffer(device, col_tile_ptr.astype(np.uint32)),
                1: create_buffer(device, col_tiles.astype(np.uint32)),
                2: partial,
                3: out,
            },
        )
        shader.encode(encoder, *dispatch_grid(-(-compression.rank * n_j // 256)))
