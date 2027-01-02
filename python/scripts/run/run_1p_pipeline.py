"""
Interactive 1p pipeline of masknmf (OnePhotonCalciumPipeline) on a motion corrected movie on the GPU
(OnePhotonPipeline): compress compresses the movie with the spline detrender and filters the compression, demix
filtered runs the demixing passes on the filtered compression and demix unfiltered those on the compression from the
signals of the filtered passes, each pass viewed while it runs, and export writes masknmf's DemixingResults of the last
pass next to the movie. The frame rate sets the windows of the detrenders. With v_folder, compress runs out of core and
writes V to files there; the demixing then needs V in the GPU memory.

On top: the frames of the movie, the frames of masknmf's PMD array of the compression of the current demixing (the
filtered compression, then the compression), the local correlation image of the last superpixel initialization with
its superpixels (red) and pure superpixels (green), and the frames of masknmf's AC and residual arrays. The PMD, AC and
residual frames are without rescaling. Double click a signal in the PMD, AC or residual image to show its trace below,
outside the signals to clear it.
"""

import time
from pathlib import Path

import numpy as np
import tifffile
import torch
import fastplotlib as fpl
from fastplotlib.ui import ImguiColorbar
from imgui_bundle import imgui
from masknmf.demixing.demixing_arrays import SignalsArray
from masknmf.visualization.imgui import component_at_pixel

from w_fastophys.core import select_adapter
from w_fastophys.demix import DemixingFrames
from w_fastophys.pipeline import OnePhotonPipeline

# if WGPU can't find an adapter it will raise, or it will give you a LLVM CPU adapter which you don't want
# if you have multiple GPUs you can select it using the int index, here the GPU at index 0 is selected.
adapter = fpl.enumerate_adapters()[0]
print(adapter.info)
select_adapter(adapter)

# the motion corrected movie [n_frames, height, width], memory mapped: the compression reads it one group of rows at a
# time. Its first 960 of 972 rows, a multiple of 16, so that the cells of U are 16 x 16 pixels (see compute_cell_tiles)
movie_path = Path("/home/kushal/repos/wgpu-kernels-private/data/msCam_MC.tiff")
movie = tifffile.memmap(movie_path, mode="r")[:, :960]
frame_rate = 11.0
n_frames, height, width = movie.shape
results_path = movie_path.with_name(f"{movie_path.stem}_1p_results.hdf5")
pipeline = OnePhotonPipeline(movie, frame_rate)
# optional, for movies whose frames do not fit in the GPU memory: the folder of the files of V of the out-of-core
# compression and filters (OutOfCoreCompressor, OutOfCoreFilters), None to compress in the GPU memory, and the frames of
# a chunk of V, None for the default from the free GPU memory
v_folder = None
streaming_chunk_frames = None

image_names = ["movie", "pmd", "initialized", "ac", "residual"]
figure = fpl.Figure(
    extents={
        **{name: (i / 5, (i + 1) / 5, 0, 0.55) for i, name in enumerate(image_names)},
        "traces": (0, 1, 0.55, 1),
    },
    controller_ids=[tuple(image_names)],
    size=(1800, 1000),
    canvas_kwargs={"max_fps": 999, "vsync": False},
)

figure.imgui_show_fps = True

# the frames of the movie, with the vmin and vmax of 10 frames spread across it as for the other images
samples = movie[np.linspace(0, n_frames - 1, 10).astype(int)]
movie_image = figure["movie"].add_image(movie[0], vmin=float(samples.min()), vmax=float(samples.max()))
figure["movie"].add_imgui_window(
    ImguiColorbar(movie_image, data_range=(movie_image.vmin, movie_image.vmax)), location="right", size=80
)
# the frame shown in the movie image
movie_t = 0

# the contours of the signals, the selected one highlighted, in the AC and residual images after compress
highlight = fpl.ImageHighlightSelector()

# the trace of the selected signal, in the color of its contour. The line is created at the first selection: pygfx does
# not change the revision of a buffer that is already marked for upload, so a line updated before it was ever drawn
# keeps the bounding box of its first data, which auto_scale would fit. The traces are over the frame index
x = np.arange(n_frames, dtype=np.float32)
trace = None
figure["traces"].camera.maintain_aspect = False

# the local correlation image of the last superpixel initialization and the markers of its superpixels
correlation_image = None
superpixel_markers = None
pure_markers = None

# the PMD, AC and residual frames of the compression of the current demixing
frames = None
# the signals shown, of the demixer of the pipeline
signals = None
# masknmf's SignalsArray of the signals for the contours and the centers
rois = None
selected = None
# the demixing while it runs, its stage and pass, and the action requested from the controls
iterations = None
stage = None
current_pass = None
request = None
status = "compress to start"
t = 0


def select(signal: int | None):
    """highlight the contour of a signal and show its trace, None for no signal"""
    global selected, trace
    selected = signal
    highlight.selection = [] if signal is None else [signal]
    if signal is None:
        if trace is not None:
            trace.visible = False
    elif trace is None:
        trace = figure["traces"].add_line(np.column_stack([x, signals.get_trace(signal)]), colors="red")
    else:
        trace.visible = True
        trace.data[:, 1] = signals.get_trace(signal)


def update_rois():
    """masknmf's contours and centers of the signals, which clears the selection of the contours"""
    global rois
    rois = SignalsArray.from_tensors((height, width), signals.get_a(), torch.from_numpy(signals.get_c()))
    highlight.selection_options = {"pixels": rois.contours}


def show_signals(new_signals):
    """new signals in the frames and the contours, the selection cleared"""
    global signals
    signals = new_signals
    frames.set_signals(signals)
    update_rois()
    select(None)


def show_superpixels():
    """the local correlation image of the last superpixel initialization, its superpixels and pure superpixels"""
    global correlation_image, superpixel_markers, pure_markers
    superpixels = pipeline.demixer.get_superpixels()
    if superpixels is None:
        return
    image, peaks, pure_peaks = superpixels
    # (x, y) = (column, row)
    positions = [np.column_stack([p % width, p // width]).astype(np.float32) for p in (peaks, pure_peaks)]
    subplot = figure["initialized"]
    if correlation_image is None:
        correlation_image = subplot.add_image(image, cmap="gray")
        subplot.add_imgui_window(ImguiColorbar(correlation_image), location="right", size=80)
        superpixel_markers = subplot.add_scatter(positions[0], colors="red", sizes=4)
        pure_markers = subplot.add_scatter(positions[1], colors="lime", sizes=4)
        # the subplot was empty when the figure was shown, its camera starts at the view of the movie
        subplot.camera.set_state(figure["movie"].camera.get_state())
    else:
        correlation_image.data = image
        correlation_image.reset_vmin_vmax()
        superpixel_markers.data = positions[0]
        pure_markers.data = positions[1]


def show_compression(gpu_compression):
    """the PMD, AC and residual frames of a compression, in place of those of the previous one"""
    global frames
    previous = frames
    frames = DemixingFrames(gpu_compression)
    frames.t = t
    if previous is not None:
        # the contours of the signals on the frames of the demixing of the previous compression, AC and residual
        for image in previous.image_graphics[1:]:
            highlight.remove_graphic(image)
    # the PMD, AC and residual frames, each with its colorbar, which replaces the previous one
    vmin, vmax = frames.image_graphics[0].vmin, frames.image_graphics[0].vmax
    for i, (name, image) in enumerate(zip(["pmd", "ac", "residual"], frames.image_graphics)):
        subplot = figure[name]
        if previous is not None:
            subplot.delete_graphic(previous.image_graphics[i])
        subplot.add_graphic(image)
        subplot.add_imgui_window(ImguiColorbar(image, data_range=(vmin, vmax)), location="right", size=80)
        if previous is None:
            # the subplot was empty when the figure was shown, its camera starts at the view of the movie
            subplot.camera.set_state(figure["movie"].camera.get_state())
        image.add_event_handler(pick_signal, "double_click")
    # the contours of the signals on the frames of the demixing, AC and residual
    for image in frames.image_graphics[1:]:
        highlight.add_graphic(image)


def step():
    """one iteration of the demixing, new signals shown when they changed, the superpixels of each new pass, after
    the last iteration the despeckled signals or the contours again"""
    global iterations, stage, current_pass, status
    try:
        p, iteration = next(iterations)
    except StopIteration:
        iterations = None
        if pipeline.demixer.signals is signals:
            update_rois()
            select(selected)
        else:
            show_signals(pipeline.demixer.signals)
        stage = f"{stage} done"
        status = f"{stage}, {signals.n_signals} signals"
        return
    except ValueError as e:
        iterations = None
        status = f"demix stopped: {e}"
        return

    if p != current_pass:
        current_pass = p
        show_superpixels()
    demixer = pipeline.demixer
    if demixer.signals is signals:
        frames.set_signals(signals)
        if selected is not None:
            trace.data[:, 1] = signals.get_trace(selected)
    else:
        show_signals(demixer.signals)
    status = (
        f"{stage} pass {p}, iteration {iteration}, {signals.n_signals} signals, background rank "
        f"{demixer.background_rank}"
    )


def pick_signal(ev):
    """masknmf's picking: the signal whose footprint contains the pixel, of those the one with the nearest center"""
    if rois is None:
        return
    select(component_at_pixel(rois.spatial_demixed, rois.centers, (height, width), ev.pick_info["index"]))
    if selected is not None:
        figure["traces"].auto_scale(maintain_aspect=False)


@figure.add_imgui_window(location="bottom", size=70)
def controls(figure):
    global request, t
    imgui.begin_disabled(request is not None or iterations is not None)
    imgui.begin_disabled(stage is not None)
    if imgui.button("compress"):
        request = "compress"
    imgui.end_disabled()
    imgui.same_line()
    imgui.begin_disabled(stage != "compressed")
    if imgui.button("demix filtered"):
        request = "demix filtered"
    imgui.end_disabled()
    imgui.same_line()
    imgui.begin_disabled(stage != "filtered demixing done")
    if imgui.button("demix unfiltered"):
        request = "demix unfiltered"
    imgui.end_disabled()
    imgui.same_line()
    imgui.begin_disabled(pipeline.results is None)
    if imgui.button("export"):
        request = "export"
    imgui.end_disabled()
    imgui.end_disabled()
    imgui.same_line()
    imgui.text(status)
    imgui.set_next_item_width(-1)
    _, t = imgui.slider_int("##frame", t, 0, n_frames - 1, "frame %d")


def update():
    """
    the requested action, compress and export run a frame after their status is shown, one iteration of a running
    demixing, frame t
    """
    global request, iterations, stage, current_pass, status, movie_t
    if request == "compress":
        status = "compressing..."
        request = "compressing"
    elif request == "compressing":
        start = time.perf_counter()
        pipeline.compress(v_folder=v_folder, streaming_chunk_frames=streaming_chunk_frames)
        seconds = time.perf_counter() - start
        if pipeline.filtered_compression is None:
            # out of core, V of the filtered compression larger than a binding of the GPU
            stage = "compressed out of core"
            status = (
                f"compressed and filtered out of core in {seconds:.1f} s, rank "
                f"{pipeline.out_of_core_compression.rank}; V does not fit in the GPU memory for the demixing"
            )
        else:
            show_compression(pipeline.filtered_compression[0])
            stage = "compressed"
            status = f"compressed and filtered in {seconds:.1f} s, rank {pipeline.compression[0].rank}"
        request = None
    elif request == "demix filtered":
        iterations = pipeline.demix_filtered()
        stage, current_pass = "filtered demixing", None
        status = "initializing..."
        request = None
    elif request == "demix unfiltered":
        show_compression(pipeline.compression[0])
        iterations = pipeline.demix_unfiltered()
        stage, current_pass = "unfiltered demixing", None
        status = "initializing..."
        request = None
    elif request == "export":
        status = "exporting..."
        request = "exporting"
    elif request == "exporting":
        try:
            pipeline.export(results_path)
            status = f"exported to {results_path}"
        except FileExistsError as e:
            status = str(e)
        request = None

    if iterations is not None:
        step()
    if movie_t != t:
        movie_image.data = movie[t]
        movie_t = t
    if frames is not None and frames.t != t:
        frames.t = t


figure.add_animations(update)
figure.show()

if __name__ == "__main__":
    fpl.loop.run()
