"""
masknmf's decompositions of the blocks of the out-of-core compression from the sums of the first read, on the GPU in
float32 (docs/out_of_core/out_of_core_svd.pdf), see GramDecomposition
"""

import numpy as np
import pygfx
import wgpu

from ..compress._compressor import N_OVERSAMPLES, N_POWER_ITERATIONS
from ..core._computation import GPUComputation
from ..core._gpu import create_buffer, dispatch_grid, get_fitting_constant, read_buffer, set_constants_and_resources
from ._first_read import TILE, FirstRead

# the most columns of the start sketches of gram_qr.wgsl and the most rows of tb of gram_svd.wgsl
MAX_COLUMNS = 32
MAX_RANK = 24
# the values of each block in the dots of gram_qr.wgsl
DOTS_PER_BLOCK = 32


class GramDecomposition(GPUComputation):
    """
    masknmf's blockwise_decomposition_singlepass of the blocks of a FirstRead, without averaging, frame weighting and
    denoisers, on the GPU in float32 from their Gram matrices: the decompositions of decompose_block, which computes
    them in float64 on the CPU. With the values Y of a block, its mean, noise std and pixel weights, the weighted
    normalized values are X = A (Y - mean 1^T), A the diagonal of the weights over the noise std, and C is the Gram
    matrix of the values less their means over the frames (FirstRead.finalize_grams):

    - the QR of the start sketch X Omega, then masknmf's power iterations Q = QR(X X^T Q) with X X^T Q = A C A Q +
      A d (A d)^T Q / n_frames, d the sum of Y - mean over the frames (gram_product.wgsl, gram_qr.wgsl);
    - B B^T and B 1 for B = Q^T X, from which masknmf's SVD of B and PCA of its temporal projection give the temporal
      basis tb (gram_qr.wgsl's projections, gram_pca.wgsl);
    - the spatial basis S = Z tb^T, Z the unweighted normalized values, and masknmf's orthonormal basis of the weighted
      S with its final projection (gram_tail.wgsl's spatial_basis, gram_svd.wgsl);
    - the temporal components V_b = E_b Z_b - c_b 1^T, E_b and c_b from the coefficients of tb (gram_tail.wgsl's
      temporal_rows).

    The blocks of each part of the Gram matrices of the FirstRead go through these kernels together.
    """

    def decompose(
        self,
        first: FirstRead,
        sketches: np.ndarray,
        omega_sums: np.ndarray,
        block_sums: np.ndarray,
        means: np.ndarray,
        noise_stds: np.ndarray,
        weights: np.ndarray,
        n_frames: int,
        rank: int,
    ) -> tuple[list[np.ndarray], list[np.ndarray], list[np.ndarray]]:
        """
        The decompositions of all blocks of first, after its last frame, from the sums of read_sketches, sketches
        [n_blocks, n_pixels, columns], and of read_omega_sums, omega_sums [n_blocks, columns], and for the pixels of
        each block [n_blocks, n_pixels]: the sums of the values less the offset, the means less the offset, the noise
        stds and the pixel weights. Finalizes the Gram matrices of first. Returns for each block, as decompose_block in
        float64, U_b [n_pixels, r_b], E_b [r_b, n_pixels] and c_b [r_b].
        """
        n_blocks, n_pixels = means.shape
        n_rows = first.n_tiles * TILE
        n_sketch = rank + N_OVERSAMPLES
        kp = 4 * -(-n_sketch // 4)
        if rank > MAX_RANK or kp > min(MAX_COLUMNS, first.n_columns) or n_rows > 1024:
            raise ValueError(
                f"the GPU decomposition takes ranks of at most {MAX_RANK}, {first.n_columns} columns of the sketches "
                f"and blocks of at most 1024 pixels, not rank {rank} and {n_pixels} pixels"
            )

        def padded(values: np.ndarray, dtype=np.float32) -> np.ndarray:
            """values [n_blocks, n_pixels, ...] with rows of zeros to n_rows rows"""
            out = np.zeros((len(values), n_rows, *values.shape[2:]), dtype=dtype)
            out[:, :n_pixels] = values
            return out

        # the vectors of the rows of each block, and the start sketch X Omega = A (K - mean omega_sum^T)
        inverse_std = 1.0 / noise_stds
        scale = weights * inverse_std
        rows = {
            "scale": padded(scale),
            "scaled_d": padded(scale * (block_sums - n_frames * means)),
            "inverse_std": padded(inverse_std),
            "weights": padded(weights),
        }
        sketch = padded(scale[:, :, None] * (sketches[:, :, :kp] - means[:, :, None] * omega_sums[:, None, :kp]))
        parts = first.finalize_grams(padded(block_sums / np.sqrt(n_frames), np.float64))
        weighted = not np.all(weights == 1)
        decompositions = [[], [], []]
        for part in parts:
            blocks = slice(part.first, part.first + part.n_blocks)
            part_rows = {name: values[blocks] for name, values in rows.items()}
            counts, spatial, e, c = self._decompose_part(
                part.gram, part.n_blocks, first.n_tiles, sketch[blocks], part_rows, weighted, n_frames, rank
            )
            for block, k in enumerate(counts.tolist()):
                decompositions[0].append(spatial[block, :n_pixels, :k].astype(np.float64))
                decompositions[1].append(e[block, :k, :n_pixels].astype(np.float64))
                decompositions[2].append(c[block, :k].astype(np.float64))
        self.destroy()
        return tuple(decompositions)

    def _decompose_part(
        self,
        gram: wgpu.GPUBuffer,
        n_blocks: int,
        n_tiles: int,
        sketch: np.ndarray,
        rows: dict[str, np.ndarray],
        weighted: bool,
        n_frames: int,
        rank: int,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """
        The decompositions of the n_blocks blocks of a part of the Gram matrices, gram, from the start sketch
        [n_blocks, n_rows, kp] and the vectors of the rows of each block [n_blocks, n_rows]: the number of components of
        each block, U [n_blocks, n_rows, rp], E [n_blocks, rp, n_rows] and c [n_blocks, rp]
        """
        device = pygfx.renderers.wgpu.get_shared().device
        n_rows = n_tiles * TILE
        n_sketch = rank + N_OVERSAMPLES
        n_columns4 = -(-n_sketch // 4)
        kp = 4 * n_columns4
        rp = 4 * -(-rank // 4)
        buffers = {name: create_buffer(device, values) for name, values in rows.items()}
        x_sketch = create_buffer(device, sketch)
        matrix_bytes = 4 * n_blocks * n_rows * kp
        q = self._buffer("q", matrix_bytes)
        products = self._buffer("products", matrix_bytes)
        dots = self._buffer("dots", 4 * n_blocks * DOTS_PER_BLOCK)

        encoder = self._new_encoder()
        qr_constants = {"n_rows": n_rows, "n_columns": n_sketch, "n_columns4": n_columns4, "n_frames": n_frames}
        qr_resources = {2: buffers["scale"], 3: buffers["scaled_d"], 4: dots}
        sketch_qr = self._shader("out_of_core/gram_qr", entry_point="sketch_qr")
        set_constants_and_resources(sketch_qr, qr_constants, {0: x_sketch, 1: q, **qr_resources})
        sketch_qr.encode(encoder, *dispatch_grid(n_blocks))
        product = self._shader("out_of_core/gram_product")
        set_constants_and_resources(
            product,
            {"n_tiles": n_tiles, "n_columns4": n_columns4},
            {0: gram, 1: q, 2: buffers["scale"], 3: products},
        )
        product_qr = self._shader("out_of_core/gram_qr", entry_point="product_qr")
        set_constants_and_resources(product_qr, qr_constants, {0: products, 1: q, **qr_resources})
        for _ in range(N_POWER_ITERATIONS):
            product.encode(encoder, n_tiles, n_blocks)
            product_qr.encode(encoder, *dispatch_grid(n_blocks))
        product.encode(encoder, n_tiles, n_blocks)

        # B B^T and B 1, masknmf's SVD of B and PCA of its temporal projection
        gram_b = self._buffer("gram_b", 4 * n_blocks * kp * kp)
        sums_b = self._buffer("sums_b", 4 * n_blocks * kp)
        projections = self._shader("out_of_core/gram_qr", entry_point="projections")
        set_constants_and_resources(
            projections, qr_constants, {0: products, 1: q, **qr_resources, 5: gram_b, 6: sums_b}
        )
        projections.encode(encoder, *dispatch_grid(n_blocks))
        values_tb = self._buffer("values_tb", 4 * n_blocks * rp * (kp + 1))
        rows_tb = self._buffer("rows_tb", 4 * n_blocks)
        pca = self._shader("out_of_core/gram_pca")
        set_constants_and_resources(
            pca,
            {"n_sketch": n_sketch, "n_rows_in": kp, "rank": rank, "n_rows_out": rp, "n_frames": n_frames},
            {0: gram_b, 1: sums_b, 2: values_tb, 3: rows_tb},
        )
        pca.encode(encoder, *dispatch_grid(n_blocks))

        # the spatial basis and its orthonormal basis, then the rows of the temporal components
        tail_constants = {"n_rows": n_rows, "n_rows_in": kp, "n_columns4": n_columns4, "n_rows_out": rp}
        s = self._buffer("s", 4 * n_blocks * n_rows * rp)
        spatial_basis = self._shader("out_of_core/gram_tail", entry_point="spatial_basis")
        set_constants_and_resources(
            spatial_basis, tail_constants, {0: products, 1: values_tb, 2: buffers["inverse_std"], 3: s}
        )
        spatial_basis.encode(encoder, -(-n_rows // 256), n_blocks)
        spatial = self._buffer("spatial", 4 * n_blocks * n_rows * rp)
        values_svd = self._buffer("values_svd", 4 * n_blocks * rp * rp)
        n_components = self._buffer("n_components", 4 * n_blocks)
        svd = self._shader("out_of_core/gram_svd")
        svd_constants = {"n_pixels": n_rows, "n_rows": rp}
        svd_constants["pair_batch"] = get_fitting_constant(
            "out_of_core/gram_svd.wgsl", svd_constants, "pair_batch", range(12, 0, -1)
        )
        svd_constants["weighted"] = weighted
        set_constants_and_resources(
            svd,
            svd_constants,
            {0: s, 1: rows_tb, 2: spatial, 3: values_svd, 4: n_components, 5: buffers["weights"]},
        )
        svd.encode(encoder, *dispatch_grid(n_blocks))
        e = self._buffer("e", 4 * n_blocks * rp * n_rows)
        c = self._buffer("c", 4 * n_blocks * rp)
        temporal_rows = self._shader("out_of_core/gram_tail", entry_point="temporal_rows")
        set_constants_and_resources(
            temporal_rows,
            tail_constants,
            {0: q, 1: values_tb, 2: buffers["weights"], 4: values_svd, 5: e, 6: c},
        )
        temporal_rows.encode(encoder, -(-n_rows // 256), n_blocks)
        self._submit(encoder)

        results = (
            read_buffer(n_components, np.uint32, (n_blocks,)),
            read_buffer(spatial, np.float32, (n_blocks, n_rows, rp)),
            read_buffer(e, np.float32, (n_blocks, rp, n_rows)),
            read_buffer(c, np.float32, (n_blocks, rp)),
        )
        for buffer in [*buffers.values(), x_sketch]:
            buffer.destroy()
        return results
