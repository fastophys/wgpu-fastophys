"""
Shows the file of a kernel (store.py) in fastplotlib, with a run of the kernel on the GPU (replay.py): a row of
subplots per binding, with its values before the dispatch and, for a binding that the kernel writes, its expected
values after it, its values after the run, their difference and the values of the reference (references/). The views
of the references give the shapes and the layouts, a binding without a view is a line of its values, and the images of
each binding have a slider.

Usage, from the root of the repository, with python/ on PYTHONPATH:
    python python/tests/kernels/view.py --movie 2p --kernel pixel_median.pixel_median [--set ci] [--adapter 0]
"""

import argparse

import numpy as np

import fastplotlib as fpl
from w_fastophys.core import select_adapter

from kernel_data import MOVIES, SETS, get_kernel_path
from references import REFERENCES, VIEWS
from references.common import KernelInputs, View
from replay import RELATIVE_TOLERANCE, compare_outputs, replay
from store import Dispatch, get_kernel_name, read_dispatches

COLUMNS = ("before", "expected", "output", "output - expected", "reference")
# the lines of a view of the layout "lines" that a line stack shows, at most: more lines are an image, a row per line
MAX_LINES = 16
# the height of the row of subplots of a binding, and of the figure at most, in pixels
ROW_HEIGHT = 200
MAX_HEIGHT = 2400


def get_columns(inputs: KernelInputs, outputs: dict, references: dict, name: str) -> dict[str, np.ndarray]:
    """
    the flat values of the binding name before the dispatch, expected after it, after the run and of the reference,
    those that it has
    """
    before, after = inputs.before[name], inputs.after[name]
    columns = {} if before is None else {"before": before}
    if after is not None:
        columns["expected"] = after
        columns["output"] = outputs[name]
    if after is not None and name in references:
        # without the scales of a binding whose values have different magnitudes (references/common.py)
        reference = np.ravel(references[name][0] if isinstance(references[name], tuple) else references[name])
        # a struct per value, as the 32-bit words of the binding
        if reference.dtype.names is not None:
            reference = np.ascontiguousarray(reference).view(after.dtype)
        columns["reference"] = reference
    return columns


def get_view_values(values: np.ndarray, view: View) -> np.ndarray:
    """the values of view, from its offset on, in its shape, as float64: those of its dtype in 32-bit integer words"""
    if view.dtype is not None and values.dtype.kind in "iu" and values.dtype.itemsize == 4:
        values = values.view(view.dtype)
    size = int(np.prod(view.shape))
    return values[view.offset : view.offset + size].astype(np.float64).reshape(view.shape)


def add_values(
    ndw: fpl.NDWidget, subplot_name: str, slider_dim: str, values: np.ndarray, layout: str, cmap: str, limits: dict
):
    """
    values in the subplot subplot_name in the layout layout, with the slider slider_dim for images, and the vmin and
    the vmax of limits for an image, if it has them
    """
    subplot = ndw.figure[subplot_name]
    if layout == "images":
        graphic_kwargs = {"cmap": cmap, **limits}
        ndw[subplot_name].add_nd_image(values, (slider_dim, "m", "n"), ("m", "n"), graphic_kwargs=graphic_kwargs)
        # images of other proportions than a field of view, such as the frames of a tile, fill the subplot
        subplot.camera.maintain_aspect = max(values.shape[1:]) <= 4 * min(values.shape[1:])
    elif layout == "image" or (layout == "lines" and values.shape[0] > MAX_LINES):
        subplot.add_image(values, cmap=cmap, **limits)
        subplot.camera.maintain_aspect = layout == "image" and max(values.shape) <= 4 * min(values.shape)
    elif layout == "lines":
        spacing = float(np.ptp(values, axis=1).max()) if values.size else 0.0
        subplot.add_line_stack(values, separation=(0.0, spacing, 0.0))
        subplot.camera.maintain_aspect = False
    elif layout == "line":
        subplot.add_line(values)
        subplot.camera.maintain_aspect = False
    else:
        subplot.add_text(np.array2string(values, precision=6, threshold=64), font_size=12)


def show_dispatch(dispatch: Dispatch, outputs: dict[int, np.ndarray]) -> fpl.NDWidget:
    """the widget of the bindings of dispatch, other than its uniforms, with the outputs of a run, by binding index"""
    kernel = get_kernel_name(dispatch.kernel)
    inputs = KernelInputs(dispatch)
    views = VIEWS[kernel](inputs) if kernel in VIEWS else {}
    references = REFERENCES[kernel].compute(inputs) if kernel in REFERENCES else {}
    outputs = {dispatch.bindings[index].name: values for index, values in outputs.items()}
    rows = {
        binding.name: get_columns(inputs, outputs, references, binding.name)
        for binding in dispatch.bindings.values()
        if binding.kind != "uniform"
    }
    rows = {name: columns for name, columns in rows.items() if columns}
    for name, columns in rows.items():
        if name not in views:
            views[name] = View("line", (next(iter(columns.values())).size,))
    ranges = {name: (0, views[name].shape[0], 1) for name in rows if views[name].layout == "images"}
    # rows of ROW_HEIGHT pixels: a subplot of a few pixels in a figure of many bindings has no axes
    ndw = fpl.NDWidget(
        ranges=ranges,
        shape=(len(rows), len(COLUMNS)),
        names=[[f"{name} {column}" for column in COLUMNS] for name in rows],
        size=(1600, min(ROW_HEIGHT * len(rows), MAX_HEIGHT)),
    )
    for name, columns in rows.items():
        view = views[name]
        values = {column: get_view_values(flat, view) for column, flat in columns.items()}
        if "output" in values:
            values["output - expected"] = values["output"] - values["expected"]
        for column, shaped in values.items():
            if view.complex:
                shaped = np.hypot(shaped[..., 0], shaped[..., 1])
            cmap, limits = "gray", {}
            # the difference in a diverging colormap whose middle is 0, also for a difference of 0 everywhere
            if column == "output - expected":
                finite = np.abs(shaped[np.isfinite(shaped)])
                largest = float(finite.max()) if finite.size else 0.0
                cmap, limits = "coolwarm", {"vmin": -(largest or 1.0), "vmax": largest or 1.0}
            add_values(ndw, f"{name} {column}", name, shaped.astype(np.float32), view.layout, cmap, limits)
    # the columns that a binding does not have: the outputs of an input, the reference of a binding without one
    for subplot in ndw.figure:
        if len(subplot.graphics) == 0:
            subplot.axes.visible = False
    return ndw


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--movie", choices=list(MOVIES), required=True)
    parser.add_argument("--kernel", required=True, help="<file stem>.<entry point>, a kernel file of the set")
    parser.add_argument("--set", choices=list(SETS), default="ci")
    parser.add_argument("--adapter", type=int, default=0, help="the adapter that runs the kernel")
    arguments = parser.parse_args()
    select_adapter(fpl.enumerate_adapters()[arguments.adapter])
    path = get_kernel_path(arguments.set, arguments.movie, arguments.kernel)
    dispatch = read_dispatches(path, arguments.kernel)[0]
    outputs = replay(dispatch)
    print(f"{path}: grid {dispatch.grid}, constants {dispatch.constants}, expected outputs of {dispatch.kernel['gpu']}")
    for binding in dispatch.bindings.values():
        if binding.kind == "uniform":
            print(f"{binding.name}: {binding.before}")
    tolerance = max(RELATIVE_TOLERANCE, REFERENCES[arguments.kernel].tolerance if arguments.kernel in REFERENCES else 0)
    for index, values in outputs.items():
        reason = compare_outputs(values, dispatch.bindings[index].after, tolerance)
        print(f"{dispatch.bindings[index].name}: {'within float error' if reason is None else reason}")
    widget = show_dispatch(dispatch, outputs)
    widget.show()
    fpl.loop.run()
