"""
Interactive compression and one demixing pass of a motion corrected movie on the NVIDIA RTX A1000, with the configs of
masknmf's TwoPhotonCalciumPipeline, without its spatial highpass and its passes on the highpassed compression: compress
compresses the movie with the compression detrender (Compressor), demix runs the first of masknmf's passes on the
compression with the superpixel initialization of its config instead of the signals of the highpassed passes, viewed
while it runs (Demixer), and export writes masknmf's DemixingResults of the pass next to the movie. The frame rate sets
the windows of the detrenders. With v_folder, compress runs out of core and writes V to a file there; the demixing then
needs V in the GPU memory.

On top: the frames of the movie, the compressed frames, the local correlation image of the superpixel initialization
with its superpixels (red) and pure superpixels (green), and the frames of masknmf's AC and residual arrays. The
compressed, AC and residual frames are without rescaling. Double click a signal in the compressed, AC or residual image
to show its trace below, outside the signals to clear it. The selector on the trace and the slider at the bottom set
the frame.
"""

import dataclasses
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
from masknmf.pipelines.twophoton_calcium.twophoton_population_imaging import TwoPhotonCalciumPipeline
from masknmf.visualization.imgui import component_at_pixel

from w_fastophys.core import select_adapter
from w_fastophys.compress import get_compression, CompressionBuffers, Compressor
from w_fastophys.demix import Demixer, DemixingFrames
from w_fastophys.out_of_core import OutOfCoreCompressor, OutOfCoreDetrender
from w_fastophys.pipeline._pipeline import get_parameters, get_spline_detrender, get_spline_parameters

# the NVIDIA RTX A1000, through Vulkan
adapter = next(
    a for a in fpl.enumerate_adapters() if "amd" in a.info["device"].lower() and a.info["backend_type"] == "Vulkan"
)
print(adapter.info)
select_adapter(adapter)

# the motion corrected movie [n_frames, height, width], memory mapped: the compression reads it one group of rows at a
# time. masknmf's rigid registration in motion_correction.hdf5 applied to ek350_250610_00001.tif, written as float32
# since the Compressor detrends a movie given as an array
movie_path = Path("/home/kushal/repos/wgpu-kernels-private/data/ek350_250610_00001_motion_corrected.tif")
movie = tifffile.memmap(movie_path, mode="r")
# SI.hRoiManager.scanFrameRate in the ScanImage metadata of ek350_250610_00001.tif
frame_rate = 19.6568
n_frames, height, width = movie.shape
results_path = movie_path.with_name(f"{movie_path.stem}_2p_results.hdf5")
# optional, for movies whose frames do not fit in the GPU memory: the folder of the file of V of the out-of-core
# compression (OutOfCoreCompressor), None to compress in the GPU memory, and the frames of a chunk of V, None for the
# default from the free GPU memory
v_folder = None
streaming_chunk_frames = None
# the configs of masknmf's TwoPhotonCalciumPipeline. The pass is the first of its passes on the compression, which the
# pipeline initializes with the signals of its passes on the spatially highpassed compression, here with the superpixel
# initialization of its config, its mad_correlation_threshold 0.7 instead of 0.8
configs = TwoPhotonCalciumPipeline.default_configs()
first_pass = configs["unfiltered_demixing_config"].DemixingConfigs[0]
demixing_pass = dataclasses.replace(
    first_pass, InitConfig=dataclasses.replace(first_pass.InitConfig, mad_correlation_threshold=0.60)
)

image_names = ["movie", "compressed", "initialized", "ac", "residual"]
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
for subplot in figure:
    subplot.tooltip.enabled = False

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

# the trace of the selected signal, in the color of its contour, and a selector of the frame on it. The line is created
# at the first selection: pygfx does not change the revision of a buffer that is already marked for upload, so a line
# updated before it was ever drawn keeps the bounding box of its first data, which auto_scale would fit. The traces are
# over the frame index
x = np.arange(n_frames, dtype=np.float32)
trace = None
selector = None
figure["traces"].camera.maintain_aspect = False

# the demixer of the compression and its compressed, AC and residual frames, after compress
demixer = None
frames = None
# the signals shown: of the superpixel initialization, then of the demixer during and after the pass
signals = None
# masknmf's SignalsArray of the signals for the contours and the centers
rois = None
selected = None
# the seconds of the compression, and of the demixing: its initialization and the iterations of its pass so far
compression_seconds = None
demixing_seconds = None
# the pass while it runs, whether it is done, and the action requested from the controls
iterations = None
demixed = False
request = None
status = "compress to start"
t = 0


def select(signal: int | None):
    """highlight the contour of a signal and show its trace with the selector of the frame, None for no signal"""
    global selected, trace, selector
    selected = signal
    highlight.selection = [] if signal is None else [signal]
    if signal is None:
        if trace is not None:
            trace.visible = False
            selector.visible = False
    elif trace is None:
        trace = figure["traces"].add_line(np.column_stack([x, signals.get_trace(signal)]), colors="red")
        selector = trace.add_linear_selector(selection=t)
        selector.add_event_handler(select_frame, "selection")
    else:
        trace.visible = True
        selector.visible = True
        trace.data[:, 1] = signals.get_trace(signal)


def select_frame(ev):
    """the frame at the selector on the trace"""
    global t
    t = ev.get_selected_index()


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
    """the local correlation image of the superpixel initialization, its superpixels and pure superpixels"""
    image, peaks, pure_peaks = demixer.get_superpixels()
    # (x, y) = (column, row)
    positions = [np.column_stack([p % width, p // width]).astype(np.float32) for p in (peaks, pure_peaks)]
    subplot = figure["initialized"]
    correlation_image = subplot.add_image(image, cmap="gray")
    subplot.add_imgui_window(ImguiColorbar(correlation_image), location="right", size=80)
    subplot.add_scatter(positions[0], colors="red", sizes=4)
    subplot.add_scatter(positions[1], colors="lime", sizes=4)
    # the subplot was empty when the figure was shown, its camera starts at the view of the movie
    subplot.camera.set_state(figure["movie"].camera.get_state())


def show_compression(compression: dict):
    """the demixer of a compression and its compressed, AC and residual frames"""
    global demixer, frames
    gpu_compression = CompressionBuffers(compression)
    # masknmf's frame_batch_size of TwoPhotonCalciumPipeline
    demixer = Demixer(gpu_compression, compression, frame_batch_size=300)
    frames = DemixingFrames(gpu_compression)
    frames.t = t
    # the compressed, AC and residual frames, each with its colorbar
    vmin, vmax = frames.image_graphics[0].vmin, frames.image_graphics[0].vmax
    for name, image in zip(["compressed", "ac", "residual"], frames.image_graphics):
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
    global iterations, demixed, status, demixing_seconds
    start = time.perf_counter()
    try:
        iteration = next(iterations)
    except StopIteration:
        # the despeckling and the outputs of the pass, after its last iteration
        demixing_seconds += time.perf_counter() - start
        iterations = None
        demixed = True
        if demixer.signals is signals:
            update_rois()
            select(selected)
        else:
            show_signals(demixer.signals)
        status = f"demixed, {signals.n_signals} signals"
        return
    except ValueError as e:
        iterations = None
        status = f"demix stopped: {e}"
        return
    demixing_seconds += time.perf_counter() - start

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
    imgui.begin_disabled(demixer is None or signals is not None)
    if imgui.button("demix"):
        request = "demix"
    imgui.end_disabled()
    imgui.same_line()
    imgui.begin_disabled(not demixed)
    if imgui.button("export"):
        request = "export"
    imgui.end_disabled()
    imgui.end_disabled()
    # the times of the compression and of the demixing, then the status
    for name, seconds in (("compression", compression_seconds), ("demixing", demixing_seconds)):
        if seconds is not None:
            imgui.same_line(spacing=20)
            imgui.text(f"{name}: {seconds:.1f} s")
    imgui.same_line(spacing=20)
    imgui.text(status)
    imgui.set_next_item_width(-1)
    changed, t = imgui.slider_int("##frame", t, 0, n_frames - 1, "frame %d")
    if changed and selector is not None:
        selector.selection = t


def update():
    """
    the requested action, compress, the initialization of demix and export run a frame after their status is shown,
    one iteration of a running pass, frame t
    """
    global request, iterations, status, movie_t, compression_seconds, demixing_seconds
    if request == "compress":
        status = "compressing..."
        request = "compressing"
    elif request == "compressing":
        start = time.perf_counter()
        config = configs["compress_config"]
        # a Compressor and a detrender of their own, so that their buffers are released before the demixing. Blocks of
        # 32 x 32 pixels: masknmf's 20 x 20 start every 10 pixels, so that the side of the cells of U divides 10, and
        # the kernels need a multiple of 4 (see CompressionBuffers)
        settings = {
            "block_sizes": (32, 32),
            "max_components": config.max_components,
            "sim_conf": config.sim_conf,
            "max_consecutive_failures": config.max_consecutive_failures,
        }
        if v_folder is None:
            compressed = Compressor(
                **settings,
                compute_normalizer=config.compute_normalizer,
                detrender=get_spline_detrender(n_frames, frame_rate, 40, 25, 0.3),
            ).compress(movie)
            compression_seconds = time.perf_counter() - start
            show_compression(get_compression(compressed))
            status = f"compressed, rank {compressed.compression_rank}"
        else:
            compressor = OutOfCoreCompressor(**settings, streaming_chunk_frames=streaming_chunk_frames)
            detrender = OutOfCoreDetrender(n_frames, **get_spline_parameters(n_frames, frame_rate, 40, 25, 0.3))
            out_of_core = compressor.compress(movie, Path(v_folder) / "v.bin", detrender=detrender)
            compression_seconds = time.perf_counter() - start
            status = f"compressed out of core, rank {out_of_core.rank}"
            if out_of_core.fits_gpu_binding():
                show_compression(get_compression(out_of_core.to_compression_array()))
            else:
                status += "; V does not fit in the GPU memory for the demixing"
        request = None
    elif request == "demix":
        status = "initializing..."
        request = "initializing"
    elif request == "initializing":
        start = time.perf_counter()
        # masknmf's demixing detrender, of the frames of the windows of the local correlation images of the demixer
        detrender = get_spline_detrender(demixer.window_frames, frame_rate, 20, 20, 0.3)
        try:
            initial_signals = demixer.initialize_signals(**get_parameters(demixing_pass.InitConfig, detrender))
            demixing_seconds = time.perf_counter() - start
            show_signals(initial_signals)
            show_superpixels()
            iterations = demixer.demix(signals, **get_parameters(demixing_pass.NMFConfig, detrender))
        except NoSignalsDetectedError as e:
            status = f"no signals: {e}"
        request = None
    elif request == "export":
        status = "exporting..."
        request = "exporting"
    elif request == "exporting":
        try:
            demixer.get_results().export(results_path)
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
