"""
Interactive compression of a motion corrected movie on the GPU: the raw movie and masknmf's rigid motion correction of
it, compressed with masknmf's CompressStrategy defaults when compress is pressed (Compressor).

Left: the motion corrected frames (MotionCorrection). Right, after compress: the frames of masknmf's PMD array of the
compression without rescaling. Each has its own color range.
"""

import time

import tifffile
import fastplotlib as fpl
from fastplotlib.ui import ImguiColorbar
from imgui_bundle import imgui
import masknmf

from w_fastophys.core import select_adapter
from w_fastophys.motion_correct import MotionCorrectedFrames
from w_fastophys.compress import get_compression, CompressionBuffers, Compressor
from w_fastophys.demix import DemixingFrames

# if WGPU can't find an adapter it will raise, or it will give you a LLVM CPU adapter which you don't want
# if you have multiple GPUs you can select it using the int index, here the GPU at index 0 is selected.
adapter = fpl.enumerate_adapters()[0]
print(adapter.info)
select_adapter(adapter)

# the raw movie and masknmf's rigid motion correction of it
raw_movie_path = "/home/kushal/repos/wgpu-kernels/data/ek350_250610_00001.tif"
motion_correction_path = "/home/kushal/repos/wgpu-kernels/data/motion_correction.hdf5"

registration = masknmf.RigidRegistrationArray.from_hdf5(motion_correction_path, tifffile.imread(raw_movie_path))
n_frames = registration.shape[0]
corrected_frames = MotionCorrectedFrames(registration)
compressor = Compressor()
# the PMD frames of the compression, see show_compression
pmd_frames = None

figure = fpl.Figure(
    shape=(1, 2),
    names=["motion corrected", "compressed"],
    controller_ids="sync",
    size=(1600, 900),
    canvas_kwargs={"max_fps": 999, "vsync": False},
)

figure.imgui_show_fps = True

image = corrected_frames.image_graphic
figure["motion corrected"].add_graphic(image)
figure["motion corrected"].add_imgui_window(
    ImguiColorbar(image, data_range=(image.vmin, image.vmax)), location="right", size=100
)

# the action requested from the controls
request = None
status = "compress to start"
t = 0


def show_compression(pmd):
    """the PMD frames of a compression in the right subplot"""
    global pmd_frames
    pmd_frames = DemixingFrames(CompressionBuffers(get_compression(pmd)))
    pmd_frames.t = t
    pmd_image = pmd_frames.image_graphics[0]
    subplot = figure["compressed"]
    subplot.add_graphic(pmd_image)
    subplot.add_imgui_window(
        ImguiColorbar(pmd_image, data_range=(pmd_image.vmin, pmd_image.vmax)), location="right", size=100
    )
    # the subplot was empty when the figure was shown, its camera starts at the view of the other one
    subplot.camera.set_state(figure["motion corrected"].camera.get_state())


@figure.add_imgui_window(location="bottom", size=70)
def controls(figure):
    global request, t
    imgui.begin_disabled(request is not None or pmd_frames is not None)
    if imgui.button("compress"):
        request = "compress"
    imgui.end_disabled()
    imgui.same_line()
    imgui.text(status)
    imgui.set_next_item_width(-1)
    _, t = imgui.slider_int("##frame", t, 0, n_frames - 1, "frame %d")


def update():
    """the requested compression, run a frame after its status is shown, frame t"""
    global request, status
    if request == "compress":
        status = "compressing..."
        request = "compressing"
    elif request == "compressing":
        start = time.perf_counter()
        pmd = compressor.compress(registration)
        seconds = time.perf_counter() - start
        show_compression(pmd)
        status = f"compressed in {seconds:.1f} s, rank {pmd.compression_rank}"
        request = None

    if corrected_frames.t != t:
        corrected_frames.t = t
    if pmd_frames is not None and pmd_frames.t != t:
        pmd_frames.t = t


figure.add_animations(update)
figure.show()

if __name__ == "__main__":
    fpl.loop.run()
