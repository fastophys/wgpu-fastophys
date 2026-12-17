"""
The run of the pipeline of a test movie on the raw frames of its crop (kernel_data.py), as make_kernel_files.py and the
end-to-end test (test_pipeline.py) run it: with FIXED_MEMORY_BYTES of free GPU memory for the compressor, whose layout
of the movie, and so its dispatches, follow the free memory, which differs from run to run where a movie does not fit
at once.
"""

import numpy as np

from w_fastophys.compress import _compressor
from w_fastophys.pipeline import OnePhotonPipeline, TwoPhotonPipeline

from kernel_data import Movie

# the GPU memory that the compressor finds free (measure_device_memory), at most
FIXED_MEMORY_BYTES = 3 << 30


def measure_fixed_memory(device, buffer_bytes: int, max_bytes: int) -> int:
    """measure_device_memory of the compressor for FIXED_MEMORY_BYTES of free GPU memory, without a measurement"""
    return min(max_bytes, FIXED_MEMORY_BYTES)


def run_pipeline(movie: Movie, frames: np.ndarray):
    """the pipeline of movie on its raw frames, from the motion correction to the last pass of the demixing"""
    _compressor.measure_device_memory = measure_fixed_memory
    pipeline_class = TwoPhotonPipeline if movie.pipeline == "two-photon" else OnePhotonPipeline
    pipeline = pipeline_class(frames, frame_rate=movie.frame_rate)
    pipeline.motion_correct()
    pipeline.compress()
    for _ in pipeline.demix_filtered():
        pass
    for _ in pipeline.demix_unfiltered():
        pass
    return pipeline
