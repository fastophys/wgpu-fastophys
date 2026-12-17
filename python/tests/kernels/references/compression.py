"""
The references and the views of the kernels of the block decompositions of the compression (compress/_compressor.py,
core/_computation.py), and the test kernels of random.wgsl and reductions.wgsl.

The decompositions are masknmf's blockwise_decomposition_singlepass. Its functions of these steps draw their own random
matrices (truncated_random_svd) or take the temporal projection itself (_temporal_basis_pca), which no kernel binds, so
the references compute each step with numpy in float64, from the inputs of its kernel.
"""

import numpy as np
import scipy.sparse

from w_fastophys.core._tiles import TILE_WIDTH

from references.common import KernelInputs, Reference, View

# the pixels of a chunk of block_sketch, 2 wg_size, and the frames of a split of its sums
CHUNK_PIXELS = 512
SPLIT_FRAMES = 1024
# the machine epsilon of float32
EPS = float(np.finfo(np.float32).eps)
# the tolerances of block_svd and block_pca, which also set the gaps of their clusters (get_clusters): outside a
# cluster, float32 gives a singular vector (an eigenvector) to an angle of about EPS times the largest value over the
# gap, below the tolerance. The last rows of block_pca also depend on the truncation of G to rank eigenvectors, whose
# eigenvalues rank and rank + 1 can be as close: 3.5e-4 of the largest value of the 1p captures
SVD_TOLERANCE = 1e-4
PCA_TOLERANCE = 1e-3


def reshape_blocks(values: np.ndarray, *shape: int) -> np.ndarray:
    """values as [-1, *shape], without the values after the last whole block, a view"""
    size = int(np.prod(shape))
    return values[: values.size // size * size].reshape(-1, *shape)


def insert_values(buffer: np.ndarray, first: int, values: np.ndarray, scales: np.ndarray):
    """
    (expected, scales) of a binding: buffer with values from index first on, and the scales of the comparison, 0 where
    the kernel writes nothing
    """
    expected = buffer.astype(np.float64)
    expected[first : first + values.size] = np.ravel(values)
    expected_scales = np.zeros(expected.size)
    expected_scales[first : first + values.size] = np.ravel(scales)
    return expected, expected_scales


def hash_pcg(values: np.ndarray) -> np.ndarray:
    """the PCG hash of random.wgsl of uint32 values (Jarzynski and Olano 2020)"""
    state = values * np.uint32(747796405) + np.uint32(2891336453)
    word = ((state >> ((state >> np.uint32(28)) + np.uint32(4))) ^ state) * np.uint32(277803737)
    return (word >> np.uint32(22)) ^ word


def get_unit_interval(hashes: np.ndarray) -> np.ndarray:
    """the uniform values in (0, 1] of the upper 24 bits of hashes"""
    return ((hashes >> np.uint32(8)).astype(np.float64) + 1.0) / 16777216.0


def get_standard_normals(seed: int, first: int, count: int) -> np.ndarray:
    """
    the standard normals of random.wgsl of the indices first:first + count from seed: those of the indices 2 i and
    2 i + 1 the Box-Muller transform of the uniforms of the PCG hash of seed and i, and of its hash
    """
    pairs = np.arange(first // 2, (first + count + 1) // 2, dtype=np.uint32)
    hashes = hash_pcg(np.uint32(seed) ^ hash_pcg(pairs))
    radius = np.sqrt(-2.0 * np.log(get_unit_interval(hashes)))
    angle = 2.0 * np.pi * get_unit_interval(hash_pcg(hashes))
    values = np.stack([radius * np.cos(angle), radius * np.sin(angle)], axis=1).ravel()
    return values[first % 2 : first % 2 + count]


def get_tiled_frames(words: np.ndarray, n_rows: int, width: int, n_frames: int, int16_values: bool, offset: float):
    """
    [n_frames, n_rows, width] the values of a movie in tiles of TILE_WIDTH columns (the frames of each tile of a row
    contiguous) as the kernels read them: float32 values, or int16 values two per word plus offset, in float32
    """
    n_tiles = -(-width // TILE_WIDTH)
    values = words.view(np.int16) if int16_values else words.view(np.float32)
    tiles = values[: n_rows * n_tiles * n_frames * TILE_WIDTH].reshape(n_rows, n_tiles, n_frames, TILE_WIDTH)
    frames = tiles.transpose(2, 0, 1, 3).reshape(n_frames, n_rows, n_tiles * TILE_WIDTH)[:, :, :width]
    if int16_values:
        return frames.astype(np.float32) + np.float32(offset)
    return frames


def get_pixel_statistics(inputs: KernelInputs) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    """
    the mean of each pixel over the frames and, with compute_normalizer, the noise std of masknmf's
    blockwise_decomposition_singlepass: the square root of sum c[t]^2 / T - sum c[t] c[t - 1] / (T - 1), c the values
    minus the mean, of 0 below 1e-8 and then 1 below 1e-8, otherwise 1
    """
    constants, before = inputs.constants, inputs.before
    n_rows, width, n_frames = constants["n_rows"], constants["width"], constants["n_frames"]
    n_pixels = n_rows * width
    frames = get_tiled_frames(before["movie"], n_rows, width, n_frames, constants["int16_values"], constants["offset"])
    frames = frames.reshape(n_frames, n_pixels)
    mean, mean_magnitude = np.empty(n_pixels), np.empty(n_pixels)
    noise_std, centered_rms = np.ones(n_pixels), np.zeros(n_pixels)
    for start in range(0, n_pixels, 8192):
        pixels = slice(start, start + 8192)
        values = frames[:, pixels].astype(np.float64)
        mean[pixels] = values.mean(axis=0)
        mean_magnitude[pixels] = np.abs(values).mean(axis=0)
        if constants["compute_normalizer"]:
            centered = values - mean[pixels]
            squares = (centered**2).sum(axis=0) / n_frames
            variance = squares - (centered[1:] * centered[:-1]).sum(axis=0) / (n_frames - 1)
            std = np.sqrt(np.where(variance < 1e-8, 0.0, variance))
            noise_std[pixels] = np.where(std < 1e-8, 1.0, std)
            centered_rms[pixels] = np.sqrt(squares)
    # the scales of the comparison: the mean magnitude of the values of each pixel, and their root mean square around
    # the mean, of which the float32 sums of the kernel have errors
    first = constants["first_pixel"]
    return {
        "pixel_mean": insert_values(before["pixel_mean"], first, mean, mean_magnitude),
        "pixel_noise_std": insert_values(before["pixel_noise_std"], first, noise_std, centered_rms),
    }


def get_pixel_statistics_views(inputs: KernelInputs) -> dict[str, View]:
    constants = inputs.constants
    image = View("image", (constants["n_rows"], constants["width"]), constants["first_pixel"])
    return {"pixel_mean": image, "pixel_noise_std": image}


def get_row_roughness(inputs: KernelInputs) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    """
    out[i] = (sum of |x[t - 1] + x[t + 1] - 2 x[t]|, sum of |x[t]|, mean, sum of (x[t] - mean)^2) over the first T
    frames of each row i of x: the sums of masknmf's temporal_roughness_statistic and of the std
    """
    constants, before = inputs.constants, inputs.before
    n_rows, n_frames, n_frames_padded = constants["n_rows"], constants["n_frames"], constants["n_frames_padded"]
    x = reshape_blocks(before["x"], n_frames_padded)[:n_rows, :n_frames].astype(np.float64)
    mean = x.mean(axis=1)
    magnitudes = np.abs(x).sum(axis=1)
    second_differences = np.abs(x[:, :-2] + x[:, 2:] - 2 * x[:, 1:-1]).sum(axis=1)
    statistics = [second_differences, magnitudes, mean, ((x - mean[:, None]) ** 2).sum(axis=1)]
    # the scales of the comparison: the sum of the magnitudes of the values for the sums of the second differences,
    # whose terms cancel, and of the magnitudes, the mean magnitude for the mean, the sum of the squares for theirs
    scales = [magnitudes, magnitudes, magnitudes / n_frames, (x**2).sum(axis=1)]
    return {"out": insert_values(before["out"], 0, np.stack(statistics, axis=1), np.stack(scales, axis=1))}


def get_row_roughness_views(inputs: KernelInputs) -> dict[str, View]:
    constants = inputs.constants
    return {
        "x": View("lines", (constants["n_rows"], constants["n_frames_padded"])),
        "out": View("image", (constants["n_rows"], 4)),
    }


def get_normal(inputs: KernelInputs) -> dict[str, np.ndarray]:
    """
    out[i, t] = the standard normal of index (first_row + i) n_cols + t of random.wgsl from the seed, for i < n_used and
    t < n_cols_used, 0 elsewhere
    """
    constants, before = inputs.constants, inputs.before
    n_rows, n_cols = constants["n_rows"], constants["n_cols"]
    values = get_standard_normals(int(before["seed"][0]), constants["first_row"] * n_cols, n_rows * n_cols)
    values = values.reshape(n_rows, n_cols)
    values[constants["n_used"] :] = 0.0
    values[:, constants["n_cols_used"] :] = 0.0
    out = before["out"].astype(np.float64)
    out[: values.size] = values.ravel()
    return {"out": out}


def get_normal_views(inputs: KernelInputs) -> dict[str, View]:
    constants = inputs.constants
    return {"out": View("image", (constants["n_rows"], constants["n_cols"])), "seed": View("values", (4,))}


def get_test_normals(inputs: KernelInputs) -> dict[str, np.ndarray]:
    """out[i] = the standard normal of index i of random.wgsl from the seed, for i < n"""
    constants = inputs.constants
    out = inputs.before["out"].astype(np.float64)
    out[: constants["n"]] = get_standard_normals(constants["seed"], 0, constants["n"])
    return {"out": out}


def get_row_reductions(inputs: KernelInputs) -> dict[str, np.ndarray]:
    """the sums and the maxima of the rows of x [n_rows, n_cols], a row per workgroup"""
    n_rows, n_cols = inputs.grid[0], inputs.constants["n_cols"]
    x = inputs.before["x"][: n_rows * n_cols].reshape(n_rows, n_cols).astype(np.float64)
    outputs = {name: inputs.before[name].astype(np.float64) for name in ("sums", "maxima")}
    outputs["sums"][:n_rows] = x.sum(axis=1)
    outputs["maxima"][:n_rows] = x.max(axis=1)
    return outputs


def get_row_reductions_views(inputs: KernelInputs) -> dict[str, View]:
    return {"x": View("image", (inputs.grid[0], inputs.constants["n_cols"]))}


def get_row_sums(inputs: KernelInputs) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    """out[i] = the sum of x[i, first:last] of each row i < n_rows of x [n_rows, 4 x_stride4]"""
    constants, before = inputs.constants, inputs.before
    n_rows = int(before["n_rows"][0])
    x = reshape_blocks(before["x"], 4 * constants["x_stride4"])[:n_rows, constants["first"] : constants["last"]]
    x = x.astype(np.float64)
    # the scale of the comparison: the sum of the magnitudes of the terms, as the terms can cancel (the rows of B of
    # the compression, whose frames are centered, sum to 0 but for rounding)
    return {"out": insert_values(before["out"], 0, x.sum(axis=1), np.abs(x).sum(axis=1))}


def get_row_sums_views(inputs: KernelInputs) -> dict[str, View]:
    n_rows = int(inputs.before["n_rows"][0])
    return {"x": View("image", (n_rows, 4 * inputs.constants["x_stride4"])), "n_rows": View("values", (4,))}


def get_block_movie(inputs: KernelInputs) -> np.ndarray:
    """[n_frames, rows, frame_width] the movie of block_products.wgsl, from its parts of part_words words each"""
    constants, before = inputs.constants, inputs.before
    names = ["movie", *(f"movie{i}" for i in range(1, 8))][: constants["n_parts"]]
    words = np.concatenate([before[name][: constants["part_words"]] for name in names])
    frame_width, n_frames = constants["frame_width"], constants["n_frames"]
    n_values = words.size * (2 if constants["int16_values"] else 1)
    n_rows = n_values // (-(-frame_width // TILE_WIDTH) * TILE_WIDTH * n_frames)
    return get_tiled_frames(words, n_rows, frame_width, n_frames, constants["int16_values"], constants["offset"])


def get_block_values(inputs: KernelInputs, movie: np.ndarray | None, block: int) -> np.ndarray:
    """
    y_b [n_pixels, n_frames_padded] of block b of block_products.wgsl: the movie normalized as masknmf normalizes a
    block, (x - mean) / noise_std of each pixel, or with noise the standard normals of index p n_frames_padded + t from
    the seed of the block; 0 from frame n_frames on
    """
    constants, before = inputs.constants, inputs.before
    height, width, frame_width = constants["block_height"], constants["block_width"], constants["frame_width"]
    n_frames, n_frames_padded = constants["n_frames"], constants["n_frames_padded"]
    offset = int(before["block_offsets"][block])
    values = np.zeros((height * width, n_frames_padded))
    if constants["noise"]:
        normals = get_standard_normals(offset, 0, height * width * n_frames_padded)
        values[:, :n_frames] = normals.reshape(height * width, n_frames_padded)[:, :n_frames]
        return values
    first_row, first_col = divmod(offset, frame_width)
    rows, cols = slice(first_row, first_row + height), slice(first_col, first_col + width)
    mean = reshape_blocks(before["pixel_mean"], frame_width)[rows, cols].reshape(-1, 1).astype(np.float64)
    noise_std = reshape_blocks(before["pixel_noise_std"], frame_width)[rows, cols].reshape(-1, 1).astype(np.float64)
    values[:, :n_frames] = (movie[:, rows, cols].reshape(n_frames, -1).T - mean) / noise_std
    return values


def get_block_sketch(inputs: KernelInputs) -> dict[str, np.ndarray]:
    """
    split_sums[s, c, q] = the sum over the frames t of split s of y_b(p, t) w[b, :, t], Y_b W_b^T over each split of
    SPLIT_FRAMES frames, for the pixels p = p0 + q of block b of each chunk c = (b, p0) of the dispatch
    """
    constants, before = inputs.constants, inputs.before
    n_pixels, n_frames_padded = constants["n_pixels"], constants["n_frames_padded"]
    n_columns = 4 * constants["n_columns4"]
    n_chunks, n_splits = inputs.grid[0], inputs.grid[1]
    chunks = before["chunks"].reshape(-1, 2)[:n_chunks]
    w = reshape_blocks(before["w"], n_columns, n_frames_padded).astype(np.float64)
    movie = None if constants["noise"] else get_block_movie(inputs)
    split_sums = before["split_sums"].astype(np.float64)
    sums = split_sums[: n_splits * n_chunks * CHUNK_PIXELS * n_columns].reshape(n_splits, n_chunks, CHUNK_PIXELS, -1)
    for block in np.unique(chunks[:, 0]):
        values = get_block_values(inputs, movie, block)
        for split in range(n_splits):
            frames = slice(SPLIT_FRAMES * split, SPLIT_FRAMES * (split + 1))
            products = values[:, frames] @ w[block, :, frames].T
            for chunk in np.flatnonzero(chunks[:, 0] == block):
                first = int(chunks[chunk, 1])
                n = min(CHUNK_PIXELS, n_pixels - first)
                sums[split, chunk, :n] = products[first : first + n]
    return {"split_sums": split_sums}


def get_block_sketch_views(inputs: KernelInputs) -> dict[str, View]:
    constants, before = inputs.constants, inputs.before
    n_frames_padded, frame_width = constants["n_frames_padded"], constants["frame_width"]
    n_columns = 4 * constants["n_columns4"]
    image = View("image", (before["pixel_mean"].size // frame_width, frame_width))
    return {
        "pixel_mean": image,
        "pixel_noise_std": image,
        "w": View("images", (before["w"].size // (n_columns * n_frames_padded), n_columns, n_frames_padded)),
        "split_sums": View("images", (inputs.grid[1] * inputs.grid[0], CHUNK_PIXELS, n_columns)),
    }


def get_sketch_split_sums(inputs: KernelInputs) -> dict[str, np.ndarray]:
    """out_sketch[b, p0 + q] = the sum over the splits s of split_sums[s, c, q] for each chunk c = (b, p0)"""
    constants, before = inputs.constants, inputs.before
    n_pixels, n_columns = constants["n_pixels"], 4 * constants["n_columns4"]
    n_chunks, n_splits = inputs.grid[0], constants["n_splits"]
    chunks = before["chunks"].reshape(-1, 2)[:n_chunks]
    split_sums = before["split_sums"][: n_splits * n_chunks * CHUNK_PIXELS * n_columns].astype(np.float64)
    sums = split_sums.reshape(n_splits, n_chunks, CHUNK_PIXELS, n_columns).sum(axis=0)
    out = before["out_sketch"].astype(np.float64)
    sketch = reshape_blocks(out, n_pixels, n_columns)
    for chunk, (block, first) in enumerate(chunks):
        n = min(CHUNK_PIXELS, n_pixels - int(first))
        sketch[block, first : first + n] = sums[chunk, :n]
    return {"out_sketch": out}


def get_sketch_split_sums_views(inputs: KernelInputs) -> dict[str, View]:
    constants = inputs.constants
    n_pixels, n_columns = constants["n_pixels"], 4 * constants["n_columns4"]
    n_blocks = inputs.before["out_sketch"].size // (n_pixels * n_columns)
    return {
        "out_sketch": View("images", (n_blocks, n_pixels, n_columns)),
        "split_sums": View("images", (constants["n_splits"] * inputs.grid[0], CHUNK_PIXELS, n_columns)),
    }


def get_block_projection(inputs: KernelInputs) -> dict[str, np.ndarray]:
    """
    out_projection[b, j, t] = the sum over the pixels p of w[b, p, j] y_b(p, t), W_b^T Y_b, for the frames t < n_frames
    of each block b of the dispatch: the blocks of the movie (block_projection) or of noise (noise_projection)
    """
    constants, before = inputs.constants, inputs.before
    n_pixels, n_frames, n_frames_padded = constants["n_pixels"], constants["n_frames"], constants["n_frames_padded"]
    n_columns = 4 * constants["n_columns4"]
    n_blocks = inputs.grid[1] if constants["noise"] else inputs.grid[0]
    w = reshape_blocks(before["w"], n_pixels, n_columns)
    movie = None if constants["noise"] else get_block_movie(inputs)
    out = before["out_projection"].astype(np.float64)
    projection = reshape_blocks(out, n_columns, n_frames_padded)
    for block in range(n_blocks):
        values = get_block_values(inputs, movie, block)
        projection[block, :, :n_frames] = w[block].T.astype(np.float64) @ values[:, :n_frames]
    return {"out_projection": out}


def get_block_projection_views(inputs: KernelInputs) -> dict[str, View]:
    constants, before = inputs.constants, inputs.before
    n_pixels, n_frames_padded = constants["n_pixels"], constants["n_frames_padded"]
    n_columns = 4 * constants["n_columns4"]
    n_blocks = before["out_projection"].size // (n_columns * n_frames_padded)
    views = {
        "w": View("images", (before["w"].size // (n_pixels * n_columns), n_pixels, n_columns)),
        "out_projection": View("images", (n_blocks, n_columns, n_frames_padded)),
    }
    if not constants["noise"]:
        frame_width = constants["frame_width"]
        image = View("image", (before["pixel_mean"].size // frame_width, frame_width))
        views |= {"pixel_mean": image, "pixel_noise_std": image}
    return views


def get_block_qr(inputs: KernelInputs) -> dict[str, np.ndarray]:
    """
    q_b = the Q of the reduced QR of the first n_columns columns of z_b, by Householder reflections as LAPACK's;
    with weighted W_b Q of the QR of W_b z_b, W_b the diagonal matrix of the weights of the pixels of block b. The
    columns from n_columns on are 0
    """
    constants, before = inputs.constants, inputs.before
    n_pixels, n_columns, width = constants["n_pixels"], constants["n_columns"], 4 * constants["n_columns4"]
    n_blocks = inputs.grid[0] * inputs.grid[1]
    z = reshape_blocks(before["z"], n_pixels, width)[:n_blocks, :, :n_columns].astype(np.float64)
    weights = np.ones((n_blocks, n_pixels, 1))
    if constants["weighted"]:
        weights = reshape_blocks(before["weights"], n_pixels, 1)[:n_blocks].astype(np.float64)
    q = weights * np.linalg.qr(weights * z, mode="reduced")[0]
    # the pivot of step j is 0 where pixel j has the weight 0, and the sign of the reflection is then a free choice:
    # LAPACK takes the sign bit of -0, the kernel's alpha < 0 does not. There the sign comes from the kernel's q
    captured = reshape_blocks(inputs.after["q"], n_pixels, width)[:n_blocks, :, :n_columns]
    flipped = (weights[:, :n_columns, 0] == 0) & ((q * captured).sum(axis=1) < 0)
    out = before["q"].astype(np.float64)
    blocks = reshape_blocks(out, n_pixels, width)
    blocks[:n_blocks, :, :n_columns] = np.where(flipped[:, None, :], -q, q)
    blocks[:n_blocks, :, n_columns:] = 0.0
    return {"q": out}


def get_block_qr_views(inputs: KernelInputs) -> dict[str, View]:
    constants = inputs.constants
    n_pixels, width = constants["n_pixels"], 4 * constants["n_columns4"]
    n_blocks = inputs.grid[0] * inputs.grid[1]
    views = {"z": View("images", (n_blocks, n_pixels, width)), "q": View("images", (n_blocks, n_pixels, width))}
    if constants["weighted"]:
        views["weights"] = View("image", (n_blocks, n_pixels))
    return views


def get_leaf_frames(inputs: KernelInputs) -> list[slice]:
    """the frames of each leaf of the TSQR: leaf i from floor(i n_frames / n_leaves) on"""
    n_frames, n_leaves = inputs.constants["n_frames"], inputs.constants["n_leaves"]
    firsts = [i * n_frames // n_leaves for i in range(n_leaves + 1)]
    return [slice(firsts[i], firsts[i + 1]) for i in range(n_leaves)]


def get_bt_blocks(inputs: KernelInputs, bt: np.ndarray) -> np.ndarray:
    """[n_blocks, 4 n_columns4, n_frames_padded] B_b^T of each block, transposed, a view of bt"""
    constants = inputs.constants
    width, n_frames_padded = 4 * constants["n_columns4"], constants["n_frames_padded"]
    return reshape_blocks(bt, width, n_frames_padded)[: constants["n_blocks"]]


def get_level_entries(inputs: KernelInputs, r: np.ndarray, offset: int, n_entries: int) -> np.ndarray:
    """[n_blocks, n_entries, n_columns, 4 n_columns4] the entries of a level of r from vec4 offset, a view"""
    n_blocks, n_columns = inputs.constants["n_blocks"], inputs.constants["n_columns"]
    width = 4 * inputs.constants["n_columns4"]
    size = n_blocks * n_entries * n_columns * width
    return r[4 * offset : 4 * offset + size].reshape(n_blocks, n_entries, n_columns, width)


def get_tsqr_leaves(inputs: KernelInputs) -> dict[str, np.ndarray]:
    """each leaf of the frames of B_b^T replaced by the Q of its reduced QR, and its R stored in r"""
    constants, before = inputs.constants, inputs.before
    n_columns = constants["n_columns"]
    bt, r = before["bt"].astype(np.float64), before["r"].astype(np.float64)
    blocks = get_bt_blocks(inputs, bt)
    factors = get_level_entries(inputs, r, 0, constants["n_leaves"])
    for leaf, frames in enumerate(get_leaf_frames(inputs)):
        q, factor = np.linalg.qr(blocks[:, :n_columns, frames].transpose(0, 2, 1), mode="reduced")
        blocks[:, :n_columns, frames] = q.transpose(0, 2, 1)
        factors[:, leaf] = 0.0
        factors[:, leaf, :, :n_columns] = factor
    return {"bt": bt, "r": r}


def get_tsqr_nodes(inputs: KernelInputs) -> dict[str, np.ndarray]:
    """
    the R of the fan_in children of each parent of a level of the TSQR, stacked, replaced by the Q of the reduced QR of
    the stack, and its R stored as the parent's
    """
    constants, before = inputs.constants, inputs.before
    n_columns, n_children, fan_in = constants["n_columns"], constants["n_children"], constants["fan_in"]
    r = before["r"].astype(np.float64)
    children = get_level_entries(inputs, r, constants["children_offset"], n_children)
    parents = get_level_entries(inputs, r, constants["parents_offset"], constants["n_parents"])
    for parent in range(constants["n_parents"]):
        stacked = slice(parent * fan_in, min((parent + 1) * fan_in, n_children))
        stack = children[:, stacked, :, :n_columns]
        q, factor = np.linalg.qr(stack.reshape(stack.shape[0], -1, n_columns), mode="reduced")
        children[:, stacked, :, :n_columns] = q.reshape(stack.shape)
        parents[:, parent] = 0.0
        parents[:, parent, :, :n_columns] = factor
    return {"r": r}


def get_tsqr_apply_nodes(inputs: KernelInputs) -> dict[str, np.ndarray]:
    """the block of the Q of each child of a level of the TSQR times the block of its parent"""
    constants = inputs.constants
    r = inputs.before["r"].astype(np.float64)
    children = get_level_entries(inputs, r, constants["children_offset"], constants["n_children"])
    parents = get_level_entries(inputs, r, constants["parents_offset"], constants["n_parents"])
    child_parents = parents[:, np.arange(constants["n_children"]) // constants["fan_in"]]
    children[:] = children[:, :, :, : constants["n_columns"]] @ child_parents
    return {"r": r}


def get_tsqr_apply_leaves(inputs: KernelInputs) -> dict[str, np.ndarray]:
    """each leaf of B_b^T, the Q of its QR, times its block of the Q of the tree"""
    constants = inputs.constants
    n_columns = constants["n_columns"]
    bt = inputs.before["bt"].astype(np.float64)
    blocks = get_bt_blocks(inputs, bt)
    factors = get_level_entries(inputs, inputs.before["r"].astype(np.float64), 0, constants["n_leaves"])
    for leaf, frames in enumerate(get_leaf_frames(inputs)):
        leaves = blocks[:, :n_columns, frames].transpose(0, 2, 1)
        blocks[:, :n_columns, frames] = (leaves @ factors[:, leaf, :, :n_columns]).transpose(0, 2, 1)
    return {"bt": bt}


def get_tsqr_views(inputs: KernelInputs) -> dict[str, View]:
    constants, before = inputs.constants, inputs.before
    n_columns, width = constants["n_columns"], 4 * constants["n_columns4"]
    views = {"r": View("images", (before["r"].size // (n_columns * width), n_columns, width))}
    if "bt" in before:
        views["bt"] = View("images", (constants["n_blocks"], width, constants["n_frames_padded"]))
    return views


def get_clusters(values: np.ndarray, tolerance: float) -> list[slice]:
    """
    the clusters of consecutive values, in descending order, whose gaps are below EPS values[0] / tolerance: float32
    determines their singular vectors (or eigenvectors) to an angle of EPS values[0] / gap only (Davis and Kahan), above
    tolerance, so that any orthonormal basis of the span of a cluster is as good
    """
    if values.size == 0:
        return []
    starts = [0, *(np.flatnonzero(values[:-1] - values[1:] >= EPS * values[0] / tolerance) + 1)]
    return [slice(start, stop) for start, stop in zip(starts, [*starts[1:], values.size])]


def get_alignment(vectors: np.ndarray, captured: np.ndarray, clusters: list[slice]) -> np.ndarray:
    """
    the orthogonal matrix, block diagonal over the clusters of the columns, that brings the columns of vectors closest
    to those of captured (orthogonal Procrustes): the sign of a column alone, a rotation within the span of a cluster.
    These are the free choices of the kernel's Jacobi rotations, which the references take from the captured vectors
    """
    alignment = np.zeros((vectors.shape[1], vectors.shape[1]))
    for cluster in clusters:
        u, _, vt = np.linalg.svd(vectors[:, cluster].T @ captured[:, cluster])
        alignment[cluster, cluster] = u @ vt
    return alignment


def get_orthonormal_basis(s: np.ndarray, weights: np.ndarray | None) -> tuple[np.ndarray, np.ndarray]:
    """
    Uo [p, n] and Sigma V^T [n, k] of the SVD S = U Sigma V^T of s [p, k] for its n nonzero singular values, in
    descending order; with weights w, Uo of the SVD of diag(w) S, then Uo U_M and Sigma_M V_M^T of the SVD
    M = U_M Sigma_M V_M^T of M = Uo^T S
    """
    if s.shape[1] == 0:
        return np.zeros((s.shape[0], 0)), np.zeros((0, 0))
    u, sigma, vt = np.linalg.svd(s if weights is None else weights[:, None] * s, full_matrices=False)
    n = np.count_nonzero(sigma)
    if weights is None or n == 0:
        return u[:, :n], sigma[:n, None] * vt[:n]
    u_m, sigma_m, vt_m = np.linalg.svd(u[:, :n].T @ s, full_matrices=False)
    m = np.count_nonzero(sigma_m)
    return u[:, :n] @ u_m[:, :m], sigma_m[:m, None] * vt_m[:m]


def get_block_svd(inputs: KernelInputs) -> dict[str, np.ndarray]:
    """
    masknmf's orthonormal basis of the spatial basis S of each block and the final projection onto it: the basis in
    spatial, the coefficients of the temporal components in values and their number in n_components (see
    get_orthonormal_basis), for the rows_tb rows of tb of each block; with weighted, the weights of its pixels
    """
    constants, before = inputs.constants, inputs.before
    n_pixels, n_rows = constants["n_pixels"], constants["n_rows"]
    n_blocks = inputs.grid[0] * inputs.grid[1]
    s = reshape_blocks(before["s"], n_pixels, n_rows)
    weights = reshape_blocks(before["weights"], n_pixels) if constants["weighted"] else None
    outputs = {name: before[name].astype(np.float64) for name in ("spatial", "values")}
    outputs["n_components"] = before["n_components"].copy()
    spatial = reshape_blocks(outputs["spatial"], n_pixels, n_rows)
    values = reshape_blocks(outputs["values"], n_rows, n_rows)
    captured = reshape_blocks(inputs.after["spatial"], n_pixels, n_rows)
    for block in range(n_blocks):
        k = int(before["rows_tb"][block])
        basis, coefficients = get_orthonormal_basis(
            s[block, :, :k].astype(np.float64), None if weights is None else weights[block].astype(np.float64)
        )
        n = basis.shape[1]
        singular_values = np.sqrt((coefficients**2).sum(axis=1))
        alignment = get_alignment(basis, captured[block, :, :n], get_clusters(singular_values, SVD_TOLERANCE))
        spatial[block] = 0.0
        spatial[block, :, :n] = basis @ alignment
        values[block] = 0.0
        values[block, :n, :k] = alignment.T @ coefficients
        outputs["n_components"][block] = n
    return outputs


def get_block_svd_views(inputs: KernelInputs) -> dict[str, View]:
    constants = inputs.constants
    n_pixels, n_rows = constants["n_pixels"], constants["n_rows"]
    n_blocks = inputs.grid[0] * inputs.grid[1]
    views = {
        "s": View("images", (n_blocks, n_pixels, n_rows)),
        "spatial": View("images", (n_blocks, n_pixels, n_rows)),
        "values": View("images", (n_blocks, n_rows, n_rows)),
    }
    if constants["weighted"]:
        views["weights"] = View("image", (n_blocks, n_pixels))
    return views


def count_explained_components(singular_values: np.ndarray) -> int:
    """
    the components that masknmf's _temporal_basis_pca keeps with explained_var_cutoff 1.0: up to the first whose float32
    cumulative sum of the squared singular values, divided by their float32 sum, reaches 1
    """
    squares = singular_values.astype(np.float32) ** 2
    ratios = np.cumsum(squares, dtype=np.float32) / np.sum(squares, dtype=np.float32)
    reached = np.flatnonzero(ratios >= 1.0)
    return int(reached[0]) + 1 if reached.size else squares.size


def get_temporal_basis(gram: np.ndarray, mean_b: np.ndarray, rank: int, n_frames: int) -> tuple[np.ndarray, np.ndarray]:
    """
    [k1, n] the orthonormal rows v_p^T u_r^T and [k1] the singular values s_p of masknmf's temporal basis of a block,
    tb = A B - (A mean_b) 1^T with A = (v_p / s_p)^T u_r^T, from G = B B^T [n, n] and the mean of the rows of B: u_r
    the first rank eigenvectors of G, the rows of P = u_r^T B of nonzero std, v_p the eigenvectors of their centered
    Gram matrix up to masknmf's float32 cutoff of explained variance 1.0, k1 of them; none for a block that masknmf
    leaves empty
    """
    empty = np.zeros((0, gram.shape[0])), np.zeros(0)
    eigenvalues, eigenvectors = np.linalg.eigh(gram)
    order = np.argsort(eigenvalues)[::-1][:rank]
    if not np.any(eigenvalues[order] > 0):
        return empty
    u_r = eigenvectors[:, order]
    mean_p = u_r.T @ mean_b
    centered = u_r.T @ gram @ u_r - n_frames * np.outer(mean_p, mean_p)
    kept = np.flatnonzero(np.diag(centered) > 0)
    if kept.size == 0:
        return empty
    eigenvalues_p, v_p = np.linalg.eigh(centered[np.ix_(kept, kept)])
    order_p = np.argsort(eigenvalues_p)[::-1]
    singular_values = np.sqrt(np.maximum(eigenvalues_p[order_p], 0.0))
    k1 = count_explained_components(singular_values)
    return v_p[:, order_p[:k1]].T @ u_r[:, kept].T, singular_values[:k1]


def get_block_pca(inputs: KernelInputs) -> dict[str, np.ndarray]:
    """
    masknmf's SVD of B and PCA of its temporal projection, from the Gram matrices G = B B^T of the n_sketch rows of B
    of each block and their sums: the coefficients of its rows of tb for rows_combination.wgsl in values, A then the
    offset -(A mean_b) of each row, and their number k1 in rows_tb (see get_temporal_basis)
    """
    constants, before = inputs.constants, inputs.before
    n_sketch, n_rows_in, n_rows_out = constants["n_sketch"], constants["n_rows_in"], constants["n_rows_out"]
    n_frames = constants["n_frames"]
    n_blocks = inputs.grid[0] * inputs.grid[1]
    gram = reshape_blocks(before["gram"], n_rows_in, n_rows_in)[:, :n_sketch, :n_sketch]
    sums = reshape_blocks(before["sums"], n_rows_in)[:, :n_sketch]
    outputs = {"values": before["values"].astype(np.float64), "rows_tb": before["rows_tb"].copy()}
    values = reshape_blocks(outputs["values"], n_rows_out, n_rows_in + 1)
    captured = reshape_blocks(inputs.after["values"], n_rows_out, n_rows_in + 1)
    for block in range(n_blocks):
        mean_b = sums[block].astype(np.float64) / n_frames
        rows, singular_values = get_temporal_basis(gram[block].astype(np.float64), mean_b, constants["rank"], n_frames)
        k1 = rows.shape[0]
        # the kernel's rows v_p^T u_r^T: the rows of its A times s_p
        captured_rows = captured[block, :k1, :n_sketch] * singular_values[:, None]
        clusters = get_clusters(singular_values**2, PCA_TOLERANCE)
        alignment = get_alignment(rows.T, captured_rows.T, clusters)
        scales = np.divide(1.0, singular_values, out=np.zeros(k1), where=singular_values > 0)
        a = (alignment.T @ rows) * scales[:, None]
        values[block] = 0.0
        values[block, :k1, :n_sketch] = a
        values[block, :k1, n_rows_in] = -(a @ mean_b)
        outputs["rows_tb"][block] = k1
    return outputs


def get_block_pca_views(inputs: KernelInputs) -> dict[str, View]:
    constants = inputs.constants
    n_rows_in, n_rows_out = constants["n_rows_in"], constants["n_rows_out"]
    n_blocks = inputs.grid[0] * inputs.grid[1]
    return {
        "gram": View("images", (n_blocks, n_rows_in, n_rows_in)),
        "sums": View("image", (n_blocks, n_rows_in)),
        "values": View("images", (n_blocks, n_rows_out, n_rows_in + 1)),
    }


def get_rows_combination(inputs: KernelInputs) -> dict[str, np.ndarray]:
    """out = base + A rows, A the sparse matrix (row_ptr, cols, values) in CSR format, for the rows of the dispatch"""
    constants, before = inputs.constants, inputs.before
    length = 4 * constants["n4"]
    n_rows = min(constants["n_rows"], inputs.grid[1] * inputs.grid[2])
    row_ptr = before["row_ptr"][: n_rows + 1].astype(np.int64)
    entries = slice(row_ptr[0], row_ptr[-1])
    rows = reshape_blocks(before["rows"], length).astype(np.float64)
    matrix = scipy.sparse.csr_matrix(
        (before["values"][entries].astype(np.float64), before["cols"][entries], row_ptr - row_ptr[0]),
        shape=(n_rows, rows.shape[0]),
    )
    out = before["out"].astype(np.float64)
    out[: n_rows * length] = (before["base"][: n_rows * length].reshape(n_rows, length) + matrix @ rows).ravel()
    return {"out": out}


def get_rows_combination_views(inputs: KernelInputs) -> dict[str, View]:
    length = 4 * inputs.constants["n4"]
    return {name: View("image", (inputs.before[name].size // length, length)) for name in ("rows", "base", "out")}


def get_cell_gram(inputs: KernelInputs) -> dict[str, np.ndarray]:
    """
    out_c = alpha P_c Q_c^T, or out_c + alpha P_c Q_c^T with accumulate, for the rows of p and q of the columns of each
    cell c of the dispatch over the columns k < n_k: n_pad x n_pad at gram_ptr[c], 0 beyond n_cols
    """
    constants, before = inputs.constants, inputs.before
    stride, n_k = 4 * constants["k_stride4"], constants["n_k"]
    p = reshape_blocks(before["p"], stride)[:, :n_k].astype(np.float64)
    q = reshape_blocks(before["q"], stride)[:, :n_k].astype(np.float64)
    cell_col_ptr, gram_ptr = before["cell_col_ptr"], before["gram_ptr"]
    out = before["out"].astype(np.float64)
    for cell in range(inputs.grid[0]):
        cols = before["cell_cols"][cell_col_ptr[cell] : cell_col_ptr[cell + 1]]
        n_pad = -(-cols.size // 4) * 4
        gram = np.zeros((n_pad, n_pad))
        gram[: cols.size, : cols.size] = constants["alpha"] * p[cols] @ q[cols].T
        entries = slice(gram_ptr[cell], gram_ptr[cell] + n_pad * n_pad)
        out[entries] = gram.ravel() + (out[entries] if constants["accumulate"] else 0.0)
    return {"out": out}


def get_cell_gram_views(inputs: KernelInputs) -> dict[str, View]:
    constants, before = inputs.constants, inputs.before
    stride = 4 * constants["k_stride4"]
    n_pad = -(-constants["max_cell_cols"] // 4) * 4
    return {
        "p": View("image", (before["p"].size // stride, stride)),
        "out": View("images", (before["out"].size // (n_pad * n_pad), n_pad, n_pad)),
    }


REFERENCES = {
    "pixel_statistics.pixel_statistics": Reference(get_pixel_statistics, 1e-5),
    "row_roughness.row_roughness": Reference(get_row_roughness, 1e-6),
    # WGSL's log has an absolute error of up to 2^-21 in [0.5, 2]: near u = 1, where the radius sqrt(-2 log u) of the
    # Box-Muller transform is about 3e-4, the log of the A1000 gave radii 2e-4 off
    "normal.normal": Reference(get_normal, 1e-4),
    "random_test.standard_normals": Reference(get_test_normals, 1e-5),
    # integers whose sums stay below 2^24, which float32 adds exactly in any order
    "reductions_test.row_reductions": Reference(get_row_reductions, 0.0),
    "row_sums.row_sums": Reference(get_row_sums, 1e-6),
    "block_products.block_sketch": Reference(get_block_sketch, 1e-6),
    # exact for the one split of 1,000 frames, but the float32 sum of more splits rounds
    "block_products.sketch_split_sums": Reference(get_sketch_split_sums, 1e-6),
    "block_products.block_projection": Reference(get_block_projection, 1e-6),
    "block_products.noise_projection": Reference(get_block_projection, 1e-5),
    "block_qr.block_qr": Reference(get_block_qr, 1e-5),
    "block_qr.tsqr_leaves": Reference(get_tsqr_leaves, 1e-5),
    "block_qr.tsqr_nodes": Reference(get_tsqr_nodes, 1e-6),
    "block_qr.tsqr_apply_nodes": Reference(get_tsqr_apply_nodes, 1e-6),
    "block_qr.tsqr_apply_leaves": Reference(get_tsqr_apply_leaves, 1e-6),
    "block_svd.block_svd": Reference(get_block_svd, SVD_TOLERANCE),
    "block_pca.block_pca": Reference(get_block_pca, PCA_TOLERANCE),
    "rows_combination.rows_combination": Reference(get_rows_combination, 1e-6),
    "cell_gram.cell_gram": Reference(get_cell_gram, 1e-6),
}
VIEWS = {
    "pixel_statistics.pixel_statistics": get_pixel_statistics_views,
    "row_roughness.row_roughness": get_row_roughness_views,
    "normal.normal": get_normal_views,
    "reductions_test.row_reductions": get_row_reductions_views,
    "row_sums.row_sums": get_row_sums_views,
    "block_products.block_sketch": get_block_sketch_views,
    "block_products.sketch_split_sums": get_sketch_split_sums_views,
    "block_products.block_projection": get_block_projection_views,
    "block_products.noise_projection": get_block_projection_views,
    "block_qr.block_qr": get_block_qr_views,
    "block_qr.tsqr_leaves": get_tsqr_views,
    "block_qr.tsqr_nodes": get_tsqr_views,
    "block_qr.tsqr_apply_nodes": get_tsqr_views,
    "block_qr.tsqr_apply_leaves": get_tsqr_views,
    "block_svd.block_svd": get_block_svd_views,
    "block_pca.block_pca": get_block_pca_views,
    "rows_combination.rows_combination": get_rows_combination_views,
    "cell_gram.cell_gram": get_cell_gram_views,
}
