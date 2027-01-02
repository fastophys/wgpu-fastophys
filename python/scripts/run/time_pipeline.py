"""
masknmf's full two-photon or one-photon pipeline (TwoPhotonPipeline, OnePhotonPipeline) on a movie, with the seconds of
each step, the GPU idle before and after each step: the motion correction of a raw movie, the compression and its
filters, the filtered demixing, the unfiltered demixing, and the export of masknmf's DemixingResults next to the movie.
The movie is a ScanImage BigTIFF file, another TIFF file, or the folder of the AVI files of a Miniscope (AviMovie, which
needs asyncvideo).
"""

import time
from pathlib import Path

import fastplotlib as fpl
import numpy as np
import pygfx
import tifffile
from wgpu.backends.wgpu_native import GPUDevice

from w_fastophys.core import select_adapter
from w_fastophys.io import AviMovie, ScanImageTiff
from w_fastophys.pipeline import OnePhotonPipeline, TwoPhotonPipeline

# if WGPU can't find an adapter it will raise, or it will give you a LLVM CPU adapter which you don't want
# if you have multiple GPUs you can select it using the int index, here the GPU at index 0 is selected.
adapter = fpl.enumerate_adapters()[0]
print(adapter.info)
select_adapter(adapter)
device = pygfx.renderers.wgpu.get_shared().device

# the movie: a TIFF file, or a Miniscope folder of AVI files, and its frame rate
movie_path = Path("/home/kushal/repos/wgpu-kernels-private/data/ek350_250610_00001.tif")
frame_rate = 19.6568
# TwoPhotonPipeline or OnePhotonPipeline
pipeline_class = TwoPhotonPipeline

if movie_path.is_dir():
    movie = AviMovie(movie_path)
else:
    try:
        movie = ScanImageTiff(movie_path)
    except ValueError:
        movie = tifffile.memmap(movie_path, mode="r")
print(movie.shape, movie.dtype)

pipeline = pipeline_class(movie, frame_rate)
results_path = movie_path.with_name(f"{movie_path.stem}_results.hdf5")
steps = {
    "compression and filters": pipeline.compress,
    "filtered demixing": lambda: [None for _ in pipeline.demix_filtered()],
    "unfiltered demixing": lambda: [None for _ in pipeline.demix_unfiltered()],
    "export": lambda: pipeline.export(results_path),
}
# a movie of integers is raw: motion correct it first
if np.issubdtype(movie.dtype, np.integer):
    steps = {"motion correction": pipeline.motion_correct, **steps}

seconds = {}
for name, step in steps.items():
    GPUDevice._poll_wait(device)
    start = time.perf_counter()
    step()
    GPUDevice._poll_wait(device)
    seconds[name] = time.perf_counter() - start
    print(f"{name}: {seconds[name]:.2f} s", flush=True)
print(f"total: {sum(seconds.values()):.2f} s")
