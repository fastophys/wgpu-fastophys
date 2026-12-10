"""
The references and the views of the kernels of the spatial filters of U and V (compress/_filters.py), the element-wise
kernels of core/_computation.py, and the frame of U V (compress/_viz.py).
"""

import numpy as np
import scipy.sparse
from scipy.ndimage import correlate1d

from references.common import KernelInputs, Reference, View


def get_spatial_components(inputs: KernelInputs, n_cells_y: int) -> scipy.sparse.csr_matrix:
    """
    U [p, r] from its dense tile per cell (compress/_buffers.py): tile column e of a cell holds column cell_cols[e] of
    U at the pixels of the cell in row-major order; the pixels of the field of view in row-major order
    """
    cell_size, n_cells_x = inputs.constants["cell_size"], inputs.constants["n_cells_x"]
    n_cells = n_cells_x * n_cells_y
    n_cell_pixels = cell_size * cell_size
    cell_col_ptr = inputs.before["cell_col_ptr"][: n_cells + 1].astype(np.int64)
    n_entries = int(cell_col_ptr[-1])
    columns = inputs.before["cell_cols"][:n_entries].astype(np.int64)
    cells = np.repeat(np.arange(n_cells), np.diff(cell_col_ptr))[:, None]
    cell_pixels = np.arange(n_cell_pixels)
    rows = cells // n_cells_x * cell_size + cell_pixels // cell_size
    cols = cells % n_cells_x * cell_size + cell_pixels % cell_size
    pixels = rows * (n_cells_x * cell_size) + cols
    values = inputs.before["tiles"][: n_entries * n_cell_pixels].astype(np.float64)
    return scipy.sparse.csr_matrix(
        (values, (pixels.ravel(), np.repeat(columns, n_cell_pixels))),
        shape=(n_cells * n_cell_pixels, int(columns.max()) + 1),
    )


def compute_cell_spmm(inputs: KernelInputs) -> dict[str, np.ndarray]:
    """
    out [n_j, p] = (U phi - a psi)^T for phi [r, n_j] and psi [k, n_j], the a term with with_signals; the scales are
    the sums of the magnitudes of the products
    """
    constants = inputs.constants
    n_j = constants["n_j"]
    u = get_spatial_components(inputs, constants["n_cells_y"])
    n_pixels, rank = u.shape
    phi = inputs.before["phi"][: rank * n_j].reshape(rank, n_j).astype(np.float64)
    products = u @ phi
    magnitudes = abs(u) @ np.abs(phi)
    if constants["with_signals"]:
        pixel_ptr = inputs.before["pixel_ptr"][: n_pixels + 1].astype(np.int64)
        signals = inputs.before["pixel_signals"][: pixel_ptr[-1]].astype(np.int64)
        values = inputs.before["a_values"][inputs.before["pixel_entries"][: pixel_ptr[-1]]].astype(np.float64)
        n_signals = int(signals.max()) + 1 if signals.size else 0
        a = scipy.sparse.csr_matrix((values, signals, pixel_ptr), shape=(n_pixels, n_signals))
        psi = inputs.before["psi"][: n_signals * n_j].reshape(n_signals, n_j).astype(np.float64)
        products -= a @ psi
        magnitudes += abs(a) @ np.abs(psi)
    out = inputs.before["out"].astype(np.float64)
    out[: n_j * n_pixels] = products.T.ravel()
    scales = np.zeros(out.size)
    scales[: n_j * n_pixels] = magnitudes.T.ravel()
    return {"out": (out, scales)}


def compute_col_reduce(inputs: KernelInputs) -> dict[str, np.ndarray]:
    """
    out[k, j] = the sum of partial[c, j] over the tile columns c of column k of U, col_tiles[col_tile_ptr[k]:
    col_tile_ptr[k + 1]], for j < n_out, 0 for n_out <= j < out_stride; the scales are the sums of the magnitudes of
    the partial sums
    """
    constants = inputs.constants
    rank, n_j, n_out, out_stride = (constants[name] for name in ("rank", "n_j", "n_out", "out_stride"))
    col_tile_ptr = inputs.before["col_tile_ptr"][: rank + 1].astype(np.int64)
    col_tiles = inputs.before["col_tiles"][: col_tile_ptr[-1]].astype(np.int64)
    partial = inputs.before["partial"][: (col_tiles.max() + 1) * n_j].reshape(-1, n_j).astype(np.float64)
    columns = np.repeat(np.arange(rank), np.diff(col_tile_ptr))
    sums = np.zeros((rank, out_stride))
    magnitudes = np.zeros((rank, out_stride))
    np.add.at(sums[:, :n_out], columns, partial[col_tiles, :n_out])
    np.add.at(magnitudes[:, :n_out], columns, np.abs(partial[col_tiles, :n_out]))
    out = inputs.before["out"].astype(np.float64)
    out[: rank * out_stride] = sums.ravel()
    scales = np.zeros(out.size)
    scales[: rank * out_stride] = magnitudes.ravel()
    return {"out": (out, scales)}


def compute_gather_columns(inputs: KernelInputs) -> dict[str, np.ndarray]:
    """out[i, f] = x[i, columns[f]] for f < n_columns, 0 for n_columns <= f < n_out_cols"""
    constants = inputs.constants
    n_rows, x_stride = constants["n_rows"], constants["x_stride"]
    n_columns, n_out_cols = constants["n_columns"], constants["n_out_cols"]
    x = inputs.before["x"][: n_rows * x_stride].reshape(n_rows, x_stride)
    gathered = np.zeros((n_rows, n_out_cols), dtype=np.float32)
    gathered[:, :n_columns] = x[:, inputs.before["columns"][:n_columns]]
    out = inputs.before["out"].copy()
    out[: n_rows * n_out_cols] = gathered.ravel()
    return {"out": out}


def get_rescaled_frames(inputs: KernelInputs) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    [n, height, width] the frames of the call rescaled as masknmf does, frame * noise + mean, the sums of the
    magnitudes of their two terms, and the Gaussian
    """
    height, width, radius = (inputs.constants[name] for name in ("height", "width", "radius"))
    n_pixels = height * width
    n = int(inputs.before["sizes"][0])
    frames = inputs.before["frames"][: n * n_pixels].reshape(n, height, width).astype(np.float64)
    noise = inputs.before["noise_image"][:n_pixels].reshape(height, width).astype(np.float64)
    mean = inputs.before["mean_image"][:n_pixels].reshape(height, width).astype(np.float64)
    weights = inputs.before["weights"][: 2 * radius + 1].astype(np.float64)
    return frames * noise + mean, np.abs(frames * noise) + np.abs(mean), weights


def compute_blur_rows(inputs: KernelInputs) -> dict[str, np.ndarray]:
    """
    blurred = the rows of the rescaled frames of the call blurred by the Gaussian, with torch's reflect padding; the
    scales are the sums of the magnitudes of the terms
    """
    rescaled, magnitudes, weights = get_rescaled_frames(inputs)
    blurred = inputs.before["blurred"].astype(np.float64)
    blurred[: rescaled.size] = correlate1d(rescaled, weights, axis=2, mode="mirror").ravel()
    scales = np.zeros(blurred.size)
    scales[: rescaled.size] = correlate1d(magnitudes, weights, axis=2, mode="mirror").ravel()
    return {"blurred": (blurred, scales)}


def compute_highpass(inputs: KernelInputs) -> dict[str, np.ndarray]:
    """
    frames = relu(x - blur) for the rescaled frames x of the call, blur the columns of blurred blurred by the
    Gaussian with torch's reflect padding: masknmf's highpass kernel I - G, G the outer product of the Gaussian. The
    scales are the sums of the magnitudes of the terms of x and of blur, which cancel
    """
    rescaled, magnitudes, weights = get_rescaled_frames(inputs)
    blurred = inputs.before["blurred"][: rescaled.size].reshape(rescaled.shape).astype(np.float64)
    frames = inputs.before["frames"].astype(np.float64)
    frames[: rescaled.size] = np.maximum(rescaled - correlate1d(blurred, weights, axis=1, mode="mirror"), 0).ravel()
    scales = np.zeros(frames.size)
    scales[: rescaled.size] = (magnitudes + correlate1d(np.abs(blurred), weights, axis=1, mode="mirror")).ravel()
    return {"frames": (frames, scales)}


def compute_transpose(inputs: KernelInputs) -> dict[str, np.ndarray]:
    """dst [n_cols, dst_stride] = src^T in its columns :n_rows, src [n_rows, n_cols]"""
    n_rows, n_cols, dst_stride = (inputs.constants[name] for name in ("n_rows", "n_cols", "dst_stride"))
    src = inputs.before["src"][: n_rows * n_cols].reshape(n_rows, n_cols)
    dst = inputs.before["dst"].copy()
    dst[: n_cols * dst_stride].reshape(n_cols, dst_stride)[:, :n_rows] = src.T
    return {"dst": dst}


def compute_x_add_y(inputs: KernelInputs) -> dict[str, np.ndarray]:
    """x[i] += y[i] for i < n, clipped at 0 with nonneg, the float32 sums"""
    n = int(inputs.before["sizes"][0])
    x = inputs.before["x"].copy()
    x[:n] += inputs.before["y"][:n]
    if inputs.constants["nonneg"]:
        x[:n] = np.maximum(x[:n], 0)
    return {"x": x}


def compute_x_sub_y(inputs: KernelInputs) -> dict[str, np.ndarray]:
    """out[i] = x[i] - y[i y_stride] for i < n, the float32 differences"""
    n, y_stride = (int(word) for word in inputs.before["sizes"][:2])
    out = inputs.before["out"].copy()
    out[:n] = inputs.before["x"][:n] - inputs.before["y"][: n * y_stride : y_stride]
    return {"out": out}


def compute_uv_frame(inputs: KernelInputs) -> dict[str, np.ndarray]:
    """
    out_tex = (U V[:, t]) noise_variance_image + mean_image, frame t of the denoised movie; the scales are the sums of
    the magnitudes of the terms
    """
    n_frames_padded = inputs.constants["n_frames_padded"]
    u = get_spatial_components(inputs, inputs.grid[1])
    v = inputs.before["temporal_compressed"][: u.shape[1] * n_frames_padded].reshape(-1, n_frames_padded)
    v_t = v[:, int(inputs.before["t"][0])].astype(np.float64)
    noise = inputs.before["noise_variance_image"][: u.shape[0]].astype(np.float64)
    mean = inputs.before["mean_image"][: u.shape[0]].astype(np.float64)
    return {"out_tex": ((u @ v_t) * noise + mean, (abs(u) @ np.abs(v_t)) * np.abs(noise) + np.abs(mean))}


def view_rows(values: np.ndarray, length: int, layout: str = "image") -> View:
    """the rows of length values of a binding, without the padding after the last row"""
    return View(layout, (values.size // length, length))


def view_tiles(inputs: KernelInputs, n_cells: int) -> View:
    """the tile columns of U, an image of the pixels of its cell each"""
    cell_size = inputs.constants["cell_size"]
    return View("images", (int(inputs.before["cell_col_ptr"][n_cells]), cell_size, cell_size))


def get_cell_spmm_views(inputs: KernelInputs) -> dict[str, View]:
    constants = inputs.constants
    cell_size, n_cells_x, n_cells_y, n_j = (constants[name] for name in ("cell_size", "n_cells_x", "n_cells_y", "n_j"))
    views = {
        "tiles": view_tiles(inputs, n_cells_x * n_cells_y),
        "phi": view_rows(inputs.before["phi"], n_j),
        "out": View("images", (n_j, n_cells_y * cell_size, n_cells_x * cell_size)),
    }
    if constants["with_signals"]:
        views["psi"] = view_rows(inputs.before["psi"], n_j)
    return views


def get_col_reduce_views(inputs: KernelInputs) -> dict[str, View]:
    constants = inputs.constants
    return {
        "partial": view_rows(inputs.before["partial"], constants["n_j"]),
        "out": View("image", (constants["rank"], constants["out_stride"])),
    }


def get_gather_columns_views(inputs: KernelInputs) -> dict[str, View]:
    constants = inputs.constants
    return {
        "x": View("image", (constants["n_rows"], constants["x_stride"])),
        "out": View("image", (constants["n_rows"], constants["n_out_cols"])),
    }


def get_highpass_views(inputs: KernelInputs) -> dict[str, View]:
    height, width, radius = (inputs.constants[name] for name in ("height", "width", "radius"))
    n_frames = inputs.before["frames"].size // (height * width)
    return {
        "frames": View("images", (n_frames, height, width)),
        "blurred": View("images", (n_frames, height, width)),
        "mean_image": View("image", (height, width)),
        "noise_image": View("image", (height, width)),
        "weights": View("line", (2 * radius + 1,)),
        "sizes": View("values", (4,)),
    }


def get_transpose_views(inputs: KernelInputs) -> dict[str, View]:
    n_rows, n_cols, dst_stride = (inputs.constants[name] for name in ("n_rows", "n_cols", "dst_stride"))
    return {"src": View("image", (n_rows, n_cols)), "dst": View("image", (n_cols, dst_stride))}


def get_element_views(inputs: KernelInputs) -> dict[str, View]:
    return {"sizes": View("values", (4,))}


def get_uv_frame_views(inputs: KernelInputs) -> dict[str, View]:
    constants = inputs.constants
    n_cells_x, n_cells_y = constants["n_cells_x"], inputs.grid[1]
    shape = (n_cells_y * constants["cell_size"], n_cells_x * constants["cell_size"])
    return {
        "tiles": view_tiles(inputs, n_cells_x * n_cells_y),
        "temporal_compressed": view_rows(inputs.before["temporal_compressed"], constants["n_frames_padded"], "lines"),
        "t": View("values", (1,)),
        "out_tex": View("image", shape),
        "noise_variance_image": View("image", shape),
        "mean_image": View("image", shape),
    }


REFERENCES = {
    "cell_spmm.cell_spmm": Reference(compute_cell_spmm, 1e-6),
    "col_reduce.col_reduce": Reference(compute_col_reduce, 1e-6),
    "gather_columns.gather_columns": Reference(compute_gather_columns, 0),
    "highpass.blur_rows": Reference(compute_blur_rows, 1e-6),
    "highpass.highpass": Reference(compute_highpass, 1e-6),
    "transpose.transpose": Reference(compute_transpose, 0),
    "x_add_y.x_add_y": Reference(compute_x_add_y, 0),
    "x_sub_y.x_sub_y": Reference(compute_x_sub_y, 0),
    "uv_frame.uv_frame": Reference(compute_uv_frame, 1e-6),
}
VIEWS = {
    "cell_spmm.cell_spmm": get_cell_spmm_views,
    "col_reduce.col_reduce": get_col_reduce_views,
    "gather_columns.gather_columns": get_gather_columns_views,
    "highpass.blur_rows": get_highpass_views,
    "highpass.highpass": get_highpass_views,
    "transpose.transpose": get_transpose_views,
    "x_add_y.x_add_y": get_element_views,
    "x_sub_y.x_sub_y": get_element_views,
    "uv_frame.uv_frame": get_uv_frame_views,
}
