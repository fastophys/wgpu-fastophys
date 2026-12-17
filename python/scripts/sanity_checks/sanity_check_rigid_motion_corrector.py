"""
Compare the GPU motion correction of a raw movie (RigidMotionCorrector: the template and the shifts) against masknmf's
RigidMotionCorrector on CUDA, both with random.seed(seed) for the chunks of the template, on the raw movie
data/ek350_250610_00001.tif (ScanImage BigTIFF, int16), read with ScanImageTiff.

Asserted: ScanImageTiff's frames equal to tifffile's, the first template (the median of the first 500 frames) equal to
masknmf's torch.quantile, the template within 1e-5 of masknmf's relative to its largest value, the shifts within one
step of the finest grid (0.001 pixels) of masknmf's, and the HDF5 export read back by masknmf. Reported: the times, the
largest differences, and the fraction of frames whose shifts equal masknmf's.
"""

import random
import tempfile
import time
from pathlib import Path

import numpy as np
import tifffile
import torch

import fastplotlib as fpl
import masknmf
from masknmf.motion_correction.rigid_strategy import RigidMotionCorrector as MasknmfRigidMotionCorrector

from w_fastophys.core import select_adapter
from w_fastophys.core._gpu import read_buffer
from w_fastophys.io import ScanImageTiff
from w_fastophys.motion_correct import RigidMotionCorrector
from w_fastophys.motion_correct._correctors import TEMPLATE_FRAMES

adapter = fpl.enumerate_adapters()[0]
print(adapter.info.device)
select_adapter(adapter)
path = "./data/ek350_250610_00001.tif"
seed = 0
movie = ScanImageTiff(path)
n_frames = movie.shape[0]

# the reader against tifffile
for frames in ([0, 1, 2], [17, 4000, 9999], [n_frames - 2, n_frames - 1]):
    assert np.array_equal(movie[frames], tifffile.imread(path, key=frames)), frames
print(f"ScanImageTiff: {movie.shape} {movie.dtype} at {movie.frame_rate} Hz, frames equal to tifffile's")


class FloatFrames:
    """the raw movie in float32 for masknmf: its torch.quantile needs floats"""

    def __init__(self, frames):
        self.frames, self.shape, self.dtype, self.ndim = frames, frames.shape, np.dtype(np.float32), 3

    def __getitem__(self, key):
        return np.asarray(self.frames[key], dtype=np.float32)


# masknmf on CUDA
reference = MasknmfRigidMotionCorrector(max_shifts=(15, 15), batch_size=300, device="cuda")
first_reference = torch.quantile(torch.as_tensor(FloatFrames(movie)[:TEMPLATE_FRAMES], device="cuda"), 0.5, dim=0)
start = time.perf_counter()
random.seed(seed)
reference.compute_template(FloatFrames(movie))
reference_shifts = reference._compute_all_shifts(FloatFrames(movie)).numpy()
print(f"masknmf on CUDA: {time.perf_counter() - start:.1f} s")

# on the GPU: the first template alone, then the template and the shifts
corrector = RigidMotionCorrector(max_shifts=(15, 15), batch_size=300)
corrector._set_movie_format(movie)
first = corrector._buffer("template", 4 * movie.shape[1] * movie.shape[2])
corrector._compute_first_template(movie, first)
assert np.array_equal(read_buffer(first, np.float32, movie.shape[1:]), first_reference.cpu().numpy())
start = time.perf_counter()
corrector.compute_template(movie, seed=seed)
template_seconds = time.perf_counter() - start
registration = corrector.motion_correct(movie)
shifts = registration.shifts.numpy()
print(f"GPU: template {template_seconds:.2f} s, shifts {time.perf_counter() - start - template_seconds:.2f} s")

template_difference = np.abs(corrector.template - reference.template).max() / np.abs(reference.template).max()
shift_difference = np.abs(shifts - reference_shifts).max()
equal_frames = np.mean(np.all(shifts == reference_shifts, axis=1))
print(
    f"first template equal to masknmf's; template within {template_difference:.1e} of masknmf's (relative to its "
    f"largest value); shifts within {shift_difference:.4f} pixels, equal in {100 * equal_frames:.2f}% of the frames"
)
assert template_difference <= 1e-5
assert shift_difference <= 0.0015

# masknmf's HDF5 file of the motion correction, read back by masknmf
with tempfile.TemporaryDirectory() as directory:
    export_path = Path(directory) / "motion_correction.hdf5"
    registration.export(export_path)
    loaded = masknmf.RigidRegistrationArray.from_hdf5(export_path, movie, device="cpu")
    assert torch.equal(loaded.shifts.cpu(), registration.shifts.cpu())
    assert np.array_equal(loaded.strategy.template, corrector.template)
print("the HDF5 export read back by masknmf: shifts and template equal")
