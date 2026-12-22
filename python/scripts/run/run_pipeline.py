"""
Interactive compression and demixing of a motion corrected movie on the GPU: masknmf's compression with the
CompressStrategy defaults when compress is pressed (Compressor), then superpixel initialization and demixing passes
viewed while they run (Demixer), as in run_compression.py and run_demixer.py. initialize signals and demix signals use
masknmf's defaults. With v_folder, compress runs out of core and writes V to a file there; the demixing then needs V in
the GPU memory.

On top: the frames of the movie, the frames of masknmf's PMD array of the compression, the local correlation image of
the last initialization with its superpixels (red) and pure superpixels (green), and the frames of masknmf's AC and
residual arrays. The PMD, AC and residual frames are without rescaling. Double click a signal in the PMD, AC or residual
image to show its trace below, outside the signals to clear it.
"""

import time
from pathlib import Path

import numpy as np
import tifffile
import torch
import fastplotlib as fpl
from fastplotlib.ui import ImguiColorbar
from imgui_bundle import imgui
from masknmf.demixing import NoSignalsDetectedError
from masknmf.demixing.demixing_arrays import SignalsArray
from masknmf.visualization.imgui import component_at_pixel

from w_fastophys.core import select_adapter
from w_fastophys.compress import get_compression, CompressionBuffers, Compressor
from w_fastophys.demix import Demixer, DemixingFrames
from w_fastophys.out_of_core import OutOfCoreCompressor

# if WGPU can't find an adapter it will raise, or it will give you a LLVM CPU adapter which you don't want
# if you have multiple GPUs you can select it using the int index, here the GPU at index 0 is selected.
adapter = fpl.enumerate_adapters()[0]
print(adapter.info)
select_adapter(adapter)

# the motion corrected movie [n_frames, height, width], memory mapped: the compression reads it one group of rows at a
# time. Its first 960 of 972 rows, a multiple of 16, so that the cells of U are 16 x 16 pixels (see compute_cell_tiles)
movie_path = "/home/kushal/repos/wgpu-kernels-private/data/msCam_MC.tiff"
movie = tifffile.memmap(movie_path, mode="r")[:, :960]
n_frames, height, width = movie.shape
# optional, for movies whose frames do not fit in the GPU memory: the folder of the file of V of the out-of-core
# compression (OutOfCoreCompressor), None to compress in the GPU memory, and the frames of a chunk of V, None for the
# default from the free GPU memory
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

# the local correlation image of the last initialization and the markers of its superpixels, from the first one
correlation_image = None
superpixel_markers = None
pure_markers = None

# the demixer of the compression and its PMD, AC and residual frames, after compress
demixer = None
frames = None
# the signals shown: of initialize_signals before a pass, of the demixer during and after it
signals = None
# masknmf's SignalsArray of the signals for the contours and the centers
rois = None
selected = None
# the demix pass while it runs, and the action requested from the controls
iterations = None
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
    """the local correlation image of the last initialization, its superpixels and pure superpixels"""
    global correlation_image, superpixel_markers, pure_markers
    image, superpixels, pure_superpixels = demixer.get_superpixels()
    # (x, y) = (column, row)
    positions = [np.column_stack([p % width, p // width]).astype(np.float32) for p in (superpixels, pure_superpixels)]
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


def show_compression(pmd):
    """the PMD frames of a compression, and the demixer of the compression with its AC and residual frames"""
    global demixer, frames
    compression = get_compression(pmd)
    gpu_compression = CompressionBuffers(compression)
    demixer = Demixer(gpu_compression, compression)
    frames = DemixingFrames(gpu_compression)
    frames.t = t
    # the PMD, AC and residual frames, each with its colorbar
    vmin, vmax = frames.image_graphics[0].vmin, frames.image_graphics[0].vmax
    for name, image in zip(["pmd", "ac", "residual"], frames.image_graphics):
        subplot = figure[name]
        subplot.add_graphic(image)
        subplot.add_imgui_window(ImguiColorbar(image, data_range=(vmin, vmax)), location="right", size=80)
        # the subplot was empty when the figure was shown, its camera starts at the view of the movie
        subplot.camera.set_state(figure["movie"].camera.get_state())
        image.add_event_handler(pick_signal, "double_click")
    # the contours of the signals on the frames of the demixing, AC and residual
    for image in frames.image_graphics[1:]:
        highlight.add_graphic(image)


def step():
    """
    one iteration of the pass, new signals shown when they changed, after the last iteration the despeckled signals
    or the contours again
    """
    global iterations, status
    try:
        iteration = next(iterations)
    except StopIteration:
        iterations = None
        if demixer.signals is signals:
            update_rois()
            select(selected)
        else:
            show_signals(demixer.signals)
        status = f"pass done, {signals.n_signals} signals"
        return
    except ValueError as e:
        iterations = None
        status = f"demix stopped: {e}"
        return

    if demixer.signals is signals:
        frames.set_signals(signals)
        if selected is not None:
            trace.data[:, 1] = signals.get_trace(selected)
    else:
        show_signals(demixer.signals)
    status = f"iteration {iteration}, {signals.n_signals} signals, background rank {demixer.background_rank}"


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
    imgui.begin_disabled(demixer is not None)
    if imgui.button("compress"):
        request = "compress"
    imgui.end_disabled()
    imgui.same_line()
    imgui.begin_disabled(demixer is None)
    if imgui.button("initialize signals"):
        request = "initialize"
    imgui.end_disabled()
    imgui.same_line()
    imgui.begin_disabled(signals is None)
    if imgui.button("demix signals"):
        request = "demix"
    imgui.end_disabled()
    imgui.end_disabled()
    imgui.same_line()
    imgui.text(status)
    imgui.set_next_item_width(-1)
    _, t = imgui.slider_int("##frame", t, 0, n_frames - 1, "frame %d")


def update():
    """
    the requested action, compress and initialize run a frame after their status is shown, one iteration of a running
    pass, frame t
    """
    global request, iterations, status, movie_t
    if request == "compress":
        status = "compressing..."
        request = "compressing"
    elif request == "compressing":
        start = time.perf_counter()
        if v_folder is None:
            # a Compressor of its own, so that its buffers are released before the demixing
            pmd = Compressor().compress(movie)
            seconds = time.perf_counter() - start
            show_compression(pmd)
            status = f"compressed in {seconds:.1f} s, rank {pmd.compression_rank}"
        else:
            compressor = OutOfCoreCompressor(streaming_chunk_frames=streaming_chunk_frames)
            out_of_core = compressor.compress(movie, Path(v_folder) / "v.bin")
            seconds = time.perf_counter() - start
            status = f"compressed out of core in {seconds:.1f} s, rank {out_of_core.rank}"
            if out_of_core.fits_gpu_binding():
                show_compression(out_of_core.to_compression_array())
            else:
                status += "; V does not fit in the GPU memory for the demixing"
        request = None
    elif request == "initialize":
        status = "initializing..."
        request = "initializing"
    elif request == "initializing":
        try:
            show_signals(demixer.initialize_signals())
            show_superpixels()
            status = f"initialized, {signals.n_signals} signals"
        except NoSignalsDetectedError as e:
            status = f"no new signals: {e}"
        request = None
    elif request == "demix":
        iterations = demixer.demix(signals)
        status = "demixing"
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
