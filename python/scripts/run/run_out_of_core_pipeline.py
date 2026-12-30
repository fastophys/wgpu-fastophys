"""
masknmf's 1p pipeline (OnePhotonPipeline) of a long motion corrected movie fully out of core: compress writes the files
of V of the compression and its filters to a folder (OutOfCoreCompressor, OutOfCoreFilters), the demixing passes of the
filtered compression and of the compression read V from them (OutOfCoreDemixer), and export writes masknmf's
DemixingResults of the last pass next to the movie. Without the viewer of run_1p_pipeline.py: the steps print their
progress. TwoPhotonPipeline runs masknmf's 2p pipeline in the same way.
"""

import time
from pathlib import Path

import fastplotlib as fpl
import tifffile

from w_fastophys.core import select_adapter
from w_fastophys.pipeline import OnePhotonPipeline

# if WGPU can't find an adapter it will raise, or it will give you a LLVM CPU adapter which you don't want
# if you have multiple GPUs you can select it using the int index, here the GPU at index 0 is selected.
adapter = fpl.enumerate_adapters()[0]
print(adapter.info)
select_adapter(adapter)

# the motion corrected movie [n_frames, height, width], memory mapped, and its frame rate for the detrenders
movie_path = Path("/home/kushal/repos/wgpu-kernels-private/data/msCam_MC.tiff")
movie = tifffile.memmap(movie_path, mode="r")[:, :960]
frame_rate = 11.0
pipeline = OnePhotonPipeline(movie, frame_rate)
# the folder of the files of V, and the frames of a chunk of the compression, None for the default from the free GPU
# memory
folder = movie_path.with_name(f"{movie_path.stem}_out_of_core")
folder.mkdir(exist_ok=True)
streaming_chunk_frames = None
results_path = movie_path.with_name(f"{movie_path.stem}_1p_results.hdf5")

start = time.perf_counter()
pipeline.compress(v_folder=folder, streaming_chunk_frames=streaming_chunk_frames)
print(f"compressed and filtered in {time.perf_counter() - start:.1f} s, rank {pipeline.out_of_core_compression.rank}")
for stage, iterations in (
    ("filtered", pipeline.demix_filtered(out_of_core=True)),
    ("unfiltered", pipeline.demix_unfiltered(out_of_core=True)),
):
    start = time.perf_counter()
    for p, iteration in iterations:
        demixer = pipeline.demixer
        print(
            f"{stage} pass {p}, iteration {iteration}: {demixer.signals.n_signals} signals, background rank "
            f"{demixer.background_rank}"
        )
    print(f"{stage} demixing in {time.perf_counter() - start:.1f} s")
pipeline.export(results_path)
print(f"exported to {results_path}")
