"""
masknmf's decomposition of the blocks of the out-of-core compression from the sums of the first read
(docs/out_of_core/out_of_core_svd.pdf), in float64 on the CPU: get_mean_and_noise_std and decompose_block
"""

import numpy as np

from ..compress._compressor import N_OVERSAMPLES, N_POWER_ITERATIONS


def get_mean_and_noise_std(
    pixel_sums: np.ndarray, first_frame: np.ndarray, last_frame: np.ndarray, n_frames: int
) -> tuple[np.ndarray, np.ndarray]:
    """
    masknmf's mean and noise std of each pixel from the sums of FirstRead.read_pixel_sums [3, ...] of the values y less
    the offset, of y^2 and of (y[t] - y[t - 1])^2: the mean less the offset, and the noise std of the centered values
    c, the square root of sum c[t]^2 / n_frames - sum c[t] c[t - 1] / (n_frames - 1), 0 below 1e-8 and then 1 below
    1e-8. first_frame and last_frame are the first and the last frame less the offset. With the differences, sum c[t]
    c[t - 1] = sum c[t]^2 - (sum (c[t] - c[t - 1])^2 + c[0]^2 + c[-1]^2) / 2, and the variance is
    (sum (c[t] - c[t - 1])^2 + c[0]^2 + c[-1]^2) / (2 (n_frames - 1)) - sum c[t]^2 / (n_frames (n_frames - 1)): the
    sum of c[t]^2, whose rounding grows with a trend, has a weight of 1 / n_frames of the first term.
    """
    total, squares, differences = pixel_sums
    mean = total / n_frames
    centered_squares = squares - n_frames * mean**2
    ends = (first_frame - mean) ** 2 + (last_frame - mean) ** 2
    variance = (differences + ends) / (2 * (n_frames - 1)) - centered_squares / (n_frames * (n_frames - 1))
    variance[variance < 1e-8] = 0.0
    noise_std = np.sqrt(variance)
    noise_std[noise_std < 1e-8] = 1.0
    return mean, noise_std


def get_descending_eigh(matrix: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """the eigenvalues of a symmetric matrix, descending, and their eigenvectors"""
    values, vectors = np.linalg.eigh(matrix)
    return values[::-1], vectors[:, ::-1]


def get_pca_cutoff(squared_values: np.ndarray) -> int:
    """
    the components that masknmf's PCA with explained_var_cutoff 1.0 keeps: until the float32 cumulative sum of the
    squared singular values, descending, reaches their float32 sum (numpy's pairwise sum), as block_pca.wgsl
    """
    values = squared_values.astype(np.float32)
    reached = np.flatnonzero(np.cumsum(values) / np.sum(values) >= np.float32(1.0))
    return len(values) if reached.size == 0 else int(reached[0]) + 1


def decompose_block(
    gram: np.ndarray,
    sketch: np.ndarray,
    omega_sum: np.ndarray,
    block_sum: np.ndarray,
    mean: np.ndarray,
    noise_std: np.ndarray,
    weights: np.ndarray,
    n_frames: int,
    rank: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    masknmf's blockwise_decomposition_singlepass of a block, without averaging, frame weighting and denoisers, from the
    sums of the first read of its values y less the offset: gram, the sum of y y^T [p, p], sketch, the sum of y omega^T
    with the rows omega of masknmf's random matrix [p, columns], omega_sum, the sum of the rows omega, and block_sum,
    the sum of y. mean is the mean less the offset, noise_std the noise std and weights the pixel weights of its pixels.

    Returns the spatial components U_b [p, r_b], and the matrix E_b [r_b, p] and the offsets c_b [r_b] of the temporal
    components V_b = E_b Z_b - c_b 1^T, where Z_b holds the normalized frames (y - mean) / noise_std; [p, 0], [0, p]
    and [0] for a block without components. masknmf's PCA of the temporal projection removes the mean of each row over
    the frames, so V_b has rows of mean 0: c_b = E_b Z_b 1 / n_frames. For the blocks of a movie, the mean is that of
    its frames and Z_b 1 = 0. For masknmf's simulated noise, the mean is 0 and the noise std 1 (threshold_heuristic).
    """
    n_pixels = len(mean)
    empty = np.zeros((n_pixels, 0)), np.zeros((0, n_pixels)), np.zeros(0)
    inverse_std = 1.0 / noise_std
    # Z Z^T, and X X^T for the weighted frames X = W Z
    centered = gram - np.outer(block_sum, mean) - np.outer(mean, block_sum) + n_frames * np.outer(mean, mean)
    z_gram = centered * np.outer(inverse_std, inverse_std)
    x_gram = z_gram * np.outer(weights, weights)
    # Z C Z^T and X C X^T, C the centering over the frames I - 1 1^T / n_frames, from the sums of the frames Z 1
    z_sum = (block_sum - n_frames * mean) * inverse_std
    z_gram_centered = z_gram - np.outer(z_sum, z_sum) / n_frames
    x_gram_centered = z_gram_centered * np.outer(weights, weights)

    # masknmf's truncated_random_svd of X: the start sketch X omega, the power iterations with X X^T, then the left
    # singular vectors and the singular values of B = Q^T X from B B^T = Q^T X X^T Q
    n_sketch = min(rank + N_OVERSAMPLES, n_pixels, n_frames)
    x_sketch = (weights * inverse_std)[:, None] * (sketch - np.outer(mean, omega_sum))
    q = np.linalg.qr(x_sketch[:, :n_sketch])[0]
    for _ in range(N_POWER_ITERATIONS):
        q = np.linalg.qr(x_gram @ q)[0]
    squared, u = get_descending_eigh(q.T @ x_gram @ q)
    left = (q @ u)[:, :rank]
    if np.count_nonzero(squared[:rank] > 0) == 0:
        return empty

    # the temporal projection P = L^T X with the means of its rows removed, P C: its Gram matrix, the rows of std 0
    # dropped, and the PCA of masknmf, Theta = M L^T X C
    projection_gram = left.T @ x_gram_centered @ left
    rows = np.diag(projection_gram) > 0
    if not rows.any():
        return empty
    left = left[:, rows]
    squared_p, vectors_p = get_descending_eigh(projection_gram[np.ix_(rows, rows)])
    squared_p = np.maximum(squared_p, 0.0)
    n_kept = get_pca_cutoff(squared_p)
    m = vectors_p[:, :n_kept].T / np.sqrt(squared_p[:n_kept])[:, None]

    # the spatial basis S = X Theta^T = X C X^T L M^T and its orthonormal basis O
    spatial_basis = x_gram_centered @ left @ m.T
    o, singular, _ = np.linalg.svd(spatial_basis, full_matrices=False)
    o = o[:, singular > 0]
    if o.shape[1] == 0:
        return empty

    # the final projection F = O^T Z Theta^T Theta = K Theta, K = O^T Z C X^T L M^T = O^T Z C Z^T W L M^T, and its SVD
    # from F F^T = K K^T, since the rows of Theta are orthonormal
    k = o.T @ (z_gram_centered * weights[None, :]) @ left @ m.T
    squared_f, left_f = get_descending_eigh(k @ k.T)
    components = squared_f > 0
    left_f = left_f[:, components]
    spatial = o @ left_f
    # V_b = left_f^T F = left_f^T K M L^T W Z C
    projection = (left_f.T @ k @ m @ left.T) * weights[None, :]
    return spatial, projection, projection @ z_sum / n_frames
