"""
The references and the views of the kernels that only the browser version runs (js/tests/kernel_capture.mjs): the
traces of a region of its compression tab (region_traces.wgsl), the rolling mean of its motion correction tab
(frame_texture.wgsl), and the copies of the kernels of the cells for its cells of 16 x 16 pixels (*_bounds.wgsl).
"""

import copy
from dataclasses import dataclass, field
from typing import Callable

import numpy as np

from kernel_data import MOVIES
from references import background, compression, correlation, filters, hals, local_correlation
from references.common import KernelInputs, Reference, View


@dataclass(frozen=True)
class BoundsLayout:
    """
    the bindings of a *_bounds.wgsl kernel that the field of view of the movie indexes, where those of the kernel that
    it copies have the field of view of the cells: images, the values of each pixel in row-major order, a number of
    values per pixel by name, the images one after the other, each strides[name] values after the one before it (a
    constant), else height * width pixels after it; pointers, the pointers of the entries of each pixel; pixels, indices
    of pixels. outputs are the images that the kernel writes, 0 before it without captured values, as a texture.
    constants gives the constants of the kernel that the copy does not have, from its inputs
    """

    images: dict[str, int] = field(default_factory=dict)
    strides: dict[str, str] = field(default_factory=dict)
    pointers: tuple[str, ...] = ()
    pixels: tuple[str, ...] = ()
    outputs: tuple[str, ...] = ()
    constants: Callable[[KernelInputs], dict] | None = None
    # whether the copy has a workgroup per column and row of cells in x and y and the workgroups z of the kernel, where
    # the kernel has a workgroup per cell in x and its workgroups y
    cells_grid: bool = False
    # pointers whose buffer has zeros after the last one, up to 16 bytes, which the reference reads to the end: those
    # of the cell tiles of U in each kernel of the cells
    trimmed: tuple[str, ...] = ("cell_col_ptr",)


# the side of the cells of the browser version, for the kernels without the constant cell_size
CELL_SIZE = 16


def get_padded_shape(inputs: KernelInputs) -> tuple[int, int, int, int]:
    """
    the height and the width of the movie, and those of the field of view of the cells, which can extend past it: the
    constants height and width of the kernel, or the crop of the movie of the capture (kernel_data.py)
    """
    movie = MOVIES[inputs.dispatch.kernel["movie"]]
    height = inputs.constants.get("height", movie.rows[1] - movie.rows[0])
    width = inputs.constants.get("width", movie.cols[1] - movie.cols[0])
    cell_size = inputs.constants.get("cell_size", CELL_SIZE)
    return height, width, -(-height // cell_size) * cell_size, -(-width // cell_size) * cell_size


def trim_pointers(pointers: np.ndarray) -> np.ndarray:
    """the pointers up to the last occurrence of their largest one, without the zeros after it"""
    return pointers[: pointers.size - int(np.argmax(pointers[::-1] == pointers.max()))]


def pad_images(values: np.ndarray, shape: tuple[int, int, int, int], values_per_pixel: int, stride: int) -> np.ndarray:
    """the images [height, width] of values, stride values apart, as contiguous images of the cells, 0 outside them"""
    height, width, padded_height, padded_width = shape
    n_images = values.size // stride
    images = values[: n_images * stride].reshape(n_images, stride)[:, : height * width * values_per_pixel]
    padded = np.zeros((n_images, padded_height, padded_width, values_per_pixel), dtype=values.dtype)
    padded[:, :height, :width] = images.reshape(n_images, height, width, values_per_pixel)
    return padded.ravel()


def crop_images(
    padded: np.ndarray, before: np.ndarray, shape: tuple[int, int, int, int], values_per_pixel: int, stride: int
) -> np.ndarray:
    """before with the movie's part of the contiguous images of the cells padded in its images, stride values apart"""
    height, width, padded_height, padded_width = shape
    n_images = before.size // stride
    images = padded[: n_images * padded_height * padded_width * values_per_pixel]
    images = images.reshape(n_images, padded_height, padded_width, values_per_pixel)[:, :height, :width]
    cropped = before.astype(np.float64)
    cropped[: n_images * stride].reshape(n_images, stride)[:, : height * width * values_per_pixel] = images.reshape(
        n_images, -1
    )
    return cropped


def pad_pointers(pointers: np.ndarray, shape: tuple[int, int, int, int]) -> np.ndarray:
    """the pointers of the entries of the pixels of the movie for the pixels of the field of view of the cells"""
    height, width, padded_height, padded_width = shape
    counts = np.zeros((padded_height, padded_width), dtype=np.int64)
    counts[:height, :width] = np.diff(pointers[: height * width + 1].astype(np.int64)).reshape(height, width)
    return np.concatenate([[int(pointers[0])], int(pointers[0]) + np.cumsum(counts)]).astype(pointers.dtype)


def pad_pixels(pixels: np.ndarray, shape: tuple[int, int, int, int]) -> np.ndarray:
    """the indices of pixels of the movie as indices of pixels of the field of view of the cells"""
    _, width, _, padded_width = shape
    return (pixels.astype(np.int64) // width * padded_width + pixels % width).astype(pixels.dtype)


def get_padded_inputs(inputs: KernelInputs, layout: BoundsLayout) -> tuple[KernelInputs, tuple, dict, dict]:
    """
    the inputs of a *_bounds.wgsl kernel in the field of view of the cells, as the kernel that it copies takes them,
    the shape of get_padded_shape, and the values before (0 without captured values) and the stride of each image of
    the layout that the entry point binds, which need not be all those of its file
    """
    shape = get_padded_shape(inputs)
    height, width, padded_height, padded_width = shape
    cell_size = inputs.constants.get("cell_size", CELL_SIZE)
    padded = copy.copy(inputs)
    padded.constants = {
        **inputs.constants,
        "n_cells_x": padded_width // cell_size,
        "n_cells_y": padded_height // cell_size,
        **(layout.constants(inputs) if layout.constants is not None else {}),
    }
    if layout.cells_grid:
        padded.grid = (padded.constants["n_cells_x"] * padded.constants["n_cells_y"], inputs.grid[2], 1)
    padded.before = dict(inputs.before)
    for name in set(layout.trimmed) & set(inputs.before):
        padded.before[name] = trim_pointers(inputs.before[name])
    befores, strides = {}, {}
    for name, values_per_pixel in layout.images.items():
        if name not in inputs.before:
            continue
        stride = layout.strides.get(name)
        strides[name] = height * width * values_per_pixel if stride is None else inputs.constants[stride]
        befores[name] = inputs.before[name]
        if befores[name] is None:
            befores[name] = np.zeros(height * width * values_per_pixel, dtype=np.float32)
        padded.before[name] = pad_images(befores[name], shape, values_per_pixel, strides[name])
    for name in set(layout.pointers) & set(inputs.before):
        padded.before[name] = pad_pointers(inputs.before[name], shape)
    for name in set(layout.pixels) & set(inputs.before):
        padded.before[name] = pad_pixels(inputs.before[name], shape)
    return padded, shape, befores, strides


def get_bounds_views(get_views: Callable[[KernelInputs], dict[str, View]], layout: BoundsLayout):
    """
    the views of a *_bounds.wgsl kernel from those of the kernel that it copies, get_views, on its padded inputs: its
    images of one value per pixel in the field of view of the movie, the other bindings of the layout as lines
    """

    def get_bounds_kernel_views(inputs: KernelInputs) -> dict[str, View]:
        padded, (height, width, _, _), befores, strides = get_padded_inputs(inputs, layout)
        views = {
            name: view
            for name, view in get_views(padded).items()
            if name not in {*layout.images, *layout.pointers, *layout.pixels, *layout.trimmed}
        }
        for name, values_per_pixel in layout.images.items():
            # without the bindings that the dispatch does not use, as out1 of cell_quadratic_form without epilogue 0
            fits = name in befores and befores[name].size >= height * width
            if fits and name in strides and values_per_pixel == 1 and strides[name] == height * width:
                n_images = befores[name].size // strides[name]
                image = View("image", (height, width))
                views[name] = View("images", (n_images, height, width)) if n_images > 1 else image
        return views

    return get_bounds_kernel_views


def get_bounds_reference(reference: Reference, layout: BoundsLayout) -> Reference:
    """
    the reference of the *_bounds.wgsl copy of a kernel of the cells from that of the kernel, reference: on the inputs
    of the copy in the field of view of the cells, 0 outside the movie, with its images cropped to the movie
    """

    def compute(inputs: KernelInputs) -> dict[str, np.ndarray | tuple[np.ndarray, np.ndarray]]:
        padded, shape, befores, strides = get_padded_inputs(inputs, layout)
        expected = reference.compute(padded)
        for name in set(layout.outputs) & set(expected):
            values_per_pixel, stride = layout.images[name], strides[name]
            # with the scales of the comparison of a reference that gives them, 0 for the values that it copies
            values, scales = expected[name] if isinstance(expected[name], tuple) else (expected[name], None)
            values = crop_images(np.ravel(values), befores[name], shape, values_per_pixel, stride)
            if scales is not None:
                zeros = np.zeros(befores[name].size)
                expected[name] = (values, crop_images(np.ravel(scales), zeros, shape, values_per_pixel, stride))
            else:
                expected[name] = values
        return expected

    if layout == BoundsLayout():
        return reference
    return Reference(compute, reference.tolerance)


def get_region_means(inputs: KernelInputs) -> dict[str, np.ndarray]:
    """
    means[first_frame + f] = the mean over the pixels of the region of frame f of the chunk of the values of rows plus
    offset: int16 values, two per u32, the pixel_words of a pixel two times its word plus 1 in an odd column
    """
    n_frames, first_frame, n_pixels, words_per_frame = (int(word) for word in inputs.before["chunk"][:4])
    words = inputs.before["rows"][: n_frames * words_per_frame].reshape(n_frames, words_per_frame)
    entries = inputs.before["pixel_words"][:n_pixels].astype(np.int64)
    values = words.view(np.int16).reshape(n_frames, 2 * words_per_frame)[:, 2 * (entries >> 1) + (entries & 1)]
    means = inputs.before["means"].astype(np.float64)
    means[first_frame : first_frame + n_frames] = values.astype(np.float64).mean(axis=1) + inputs.constants["offset"]
    return {"means": means}


def get_region_means_views(inputs: KernelInputs) -> dict[str, View]:
    n_frames, _, n_pixels, words_per_frame = (int(word) for word in inputs.before["chunk"][:4])
    return {
        "rows": View("lines", (n_frames, 2 * words_per_frame), dtype="int16"),
        "pixel_words": View("line", (n_pixels,)),
        "means": View("line", (inputs.before["means"].size,)),
        "chunk": View("values", (4,)),
    }


def get_weighted_rows(inputs: KernelInputs) -> dict[str, np.ndarray]:
    """
    region_trace[first_value + t] = region_base[t] + constant + the sum over the terms j of the dispatch of weights[j]
    matrix[components[j], t], for t below n_frames: the terms x of terms, from its term z on, first_value its y, and
    the f32 constant the bits of its w
    """
    n_frames, n_frames_padded = inputs.constants["n_frames"], inputs.constants["n_frames_padded"]
    n_terms, first_value, first_term = (int(word) for word in inputs.before["terms"][:3])
    constant = float(np.asarray(inputs.before["terms"][3:4], dtype=np.uint32).view(np.float32)[0])
    terms = slice(first_term, first_term + n_terms)
    rows = inputs.before["matrix"].reshape(-1, n_frames_padded)[inputs.before["components"][terms], :n_frames]
    weights = inputs.before["weights"][terms].astype(np.float64)
    trace = inputs.before["region_trace"].astype(np.float64)
    region_base = inputs.before["region_base"][:n_frames].astype(np.float64)
    trace[first_value : first_value + n_frames] = region_base + constant + weights @ rows.astype(np.float64)
    return {"region_trace": trace}


def get_weighted_rows_views(inputs: KernelInputs) -> dict[str, View]:
    n_frames_padded = inputs.constants["n_frames_padded"]
    return {
        "matrix": View("lines", (inputs.before["matrix"].size // n_frames_padded, n_frames_padded)),
        "region_base": View("line", (inputs.before["region_base"].size,)),
        "region_trace": View("line", (inputs.before["region_trace"].size,)),
        "terms": View("values", (4,)),
    }


def get_frame_mean_texture(inputs: KernelInputs) -> dict[str, np.ndarray]:
    """texture[y, x] = the mean of frame[slots[i] slot_size + y stride + x] over the slots i below n_slots.x"""
    width, height, _ = inputs.dispatch.bindings[1].texture_size
    stride, slot_size = inputs.constants["stride"], inputs.constants["slot_size"]
    n_slots = int(inputs.before["n_slots"][0])
    rows = np.arange(height)[:, None] * stride + np.arange(width)
    frames = [inputs.before["frame"][slot * slot_size + rows] for slot in inputs.before["slots"][:n_slots]]
    return {"texture": np.mean(np.asarray(frames, dtype=np.float64), axis=0)}


def get_frame_mean_texture_views(inputs: KernelInputs) -> dict[str, View]:
    width, height, _ = inputs.dispatch.bindings[1].texture_size
    slot_size = inputs.constants["slot_size"]
    return {
        "frame": View("images", (inputs.before["frame"].size // slot_size, slot_size // width, width)),
        "texture": View("image", (height, width)),
        "slots": View("values", (int(inputs.before["n_slots"][0]),)),
        "n_slots": View("values", (4,)),
    }


def get_max_cell_columns(inputs: KernelInputs) -> dict[str, int]:
    """max_cell_cols of standard_image_bitmasks.wgsl, which its copy does not have: the most columns of U of a cell"""
    return {"max_cell_cols": int(np.diff(inputs.before["cell_col_ptr"].astype(np.int64)).max())}


# the references of the kernels of the cells that the *_bounds.wgsl kernels copy
CELL_REFERENCES = {
    **background.REFERENCES,
    **compression.REFERENCES,
    **correlation.REFERENCES,
    **filters.REFERENCES,
    **hals.REFERENCES,
    **local_correlation.REFERENCES,
}
# the kernel that each *_bounds.wgsl kernel copies, and the layout of its bindings
BOUNDS_KERNELS = {
    "cell_gram_bounds.cell_gram_bounds": ("cell_gram.cell_gram", BoundsLayout(cells_grid=True)),
    "cell_quadratic_form_bounds.cell_quadratic_form_bounds": (
        "cell_quadratic_form.cell_quadratic_form",
        BoundsLayout(images={"out0": 1, "out1": 1}, outputs=("out0", "out1")),
    ),
    "cell_spmm_bounds.cell_spmm_bounds": (
        "cell_spmm.cell_spmm",
        BoundsLayout(images={"out": 1}, strides={"out": "n_pixels"}, pointers=("pixel_ptr",), outputs=("out",)),
    ),
    "cell_spmm_t_bounds.cell_spmm_t_bounds": (
        "cell_spmm_t.cell_spmm_t",
        BoundsLayout(images={"x": 1, "scale": 1}, strides={"x": "n_pixels"}),
    ),
    "demixing_frames_bounds.demixing_frames_bounds": (
        "demixing_frames.demixing_frames",
        BoundsLayout(
            images={"b": 1, "pmd_texture": 1, "ac_texture": 1, "residual_texture": 1, "background_texture": 1},
            pointers=("pixel_ptr",),
            outputs=("pmd_texture", "ac_texture", "residual_texture"),
        ),
    ),
    "neighbor_correlations_bounds.neighbor_correlations_bounds": (
        "neighbor_correlations.neighbor_correlations",
        BoundsLayout(images={"partial": 4}, outputs=("partial",)),
    ),
    "residual_image_values_bounds.residual_image_values_bounds": (
        "residual_image_values.residual_image_values",
        BoundsLayout(images={"normalizer": 1}, pointers=("pixel_ptr",), pixels=("entry_pixels",)),
    ),
    "residual_image_values_bounds.residual_image_values_bounds_x": (
        "residual_image_values.residual_image_values_x",
        BoundsLayout(images={"normalizer": 1}, pointers=("pixel_ptr",), pixels=("entry_pixels",)),
    ),
    "residual_pixels_bounds.residual_pixels_bounds": (
        "residual_pixels.residual_pixels",
        BoundsLayout(
            images={"uv_sums": 1, "uv_norms": 1, "uv_mean": 1, "normalizer": 1, "norm2": 1},
            pointers=("pixel_ptr",),
            outputs=("uv_mean", "normalizer", "norm2"),
            cells_grid=True,
        ),
    ),
    "residual_pixels_bounds.residual_pixels_bounds_x": (
        "residual_pixels.residual_pixels_x",
        BoundsLayout(images={"uv_sums": 1}, pointers=("pixel_ptr",), outputs=("uv_sums",), cells_grid=True),
    ),
    "residual_traces_bounds.residual_traces_bounds": (
        "residual_traces.residual_traces",
        BoundsLayout(pointers=("pixel_ptr",)),
    ),
    "spatial_hals_bounds.spatial_hals_bounds": (
        "spatial_hals.spatial_hals",
        BoundsLayout(images={"b": 1}, pointers=("pixel_ptr",), pixels=("a_pixels",)),
    ),
    "spatial_hals_bounds.spatial_hals_bounds_u_diff": (
        "spatial_hals.spatial_hals_u_diff",
        BoundsLayout(pointers=("pixel_ptr",), pixels=("a_pixels",), trimmed=("block_col_ptr", "cell_col_ptr")),
    ),
    "standard_image_bitmasks_bounds.standard_image_bitmasks_bounds": (
        "standard_image_bitmasks.standard_image_bitmasks",
        BoundsLayout(images={"mean": 1, "normalizer": 1}, constants=get_max_cell_columns),
    ),
    "temporal_hals_w_bounds.temporal_hals_w_bounds": (
        "temporal_hals_w.temporal_hals_w",
        BoundsLayout(pixels=("a_pixels",), trimmed=("block_col_ptr", "cell_col_ptr")),
    ),
}
DEMIXING_FRAMES_BOUNDS = get_bounds_reference(
    CELL_REFERENCES["demixing_frames.demixing_frames"],
    BOUNDS_KERNELS["demixing_frames_bounds.demixing_frames_bounds"][1],
)


def get_demixing_frames_bounds(inputs: KernelInputs) -> dict[str, np.ndarray]:
    """those of demixing_frames.wgsl in the movie, and the frame of the background U x = U V - a c - b - the residual"""
    expected = DEMIXING_FRAMES_BOUNDS.compute(inputs)
    b = inputs.before["b"].view(np.float32)[: expected["pmd_texture"].size].astype(np.float64)
    ac, residual = expected["ac_texture"], expected["residual_texture"]
    expected["background_texture"] = expected["pmd_texture"] - ac - b - residual
    return expected


REFERENCES = {
    "region_traces.region_means": Reference(get_region_means, 1e-6),
    "region_traces.weighted_rows": Reference(get_weighted_rows, 1e-5),
    "frame_texture.frame_mean_texture": Reference(get_frame_mean_texture, 1e-6),
    **{
        name: get_bounds_reference(CELL_REFERENCES[kernel], layout)
        for name, (kernel, layout) in BOUNDS_KERNELS.items()
        if name != "demixing_frames_bounds.demixing_frames_bounds"
    },
    "demixing_frames_bounds.demixing_frames_bounds": Reference(
        get_demixing_frames_bounds, DEMIXING_FRAMES_BOUNDS.tolerance
    ),
}
# the views of the kernels of the cells that the *_bounds.wgsl kernels copy
CELL_VIEWS = {
    **background.VIEWS,
    **compression.VIEWS,
    **correlation.VIEWS,
    **filters.VIEWS,
    **hals.VIEWS,
    **local_correlation.VIEWS,
}
VIEWS = {
    "region_traces.region_means": get_region_means_views,
    "region_traces.weighted_rows": get_weighted_rows_views,
    "frame_texture.frame_mean_texture": get_frame_mean_texture_views,
    **{
        name: get_bounds_views(CELL_VIEWS[kernel], layout)
        for name, (kernel, layout) in BOUNDS_KERNELS.items()
        if kernel in CELL_VIEWS
    },
}
