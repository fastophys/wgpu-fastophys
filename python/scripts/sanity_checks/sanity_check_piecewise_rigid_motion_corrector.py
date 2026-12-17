"""
Compare the GPU piecewise rigid motion correction of a raw movie (PiecewiseRigidMotionCorrector: the template and the
shifts of the patches) against masknmf's PiecewiseRigidMotionCorrector on CUDA, both with random.seed(seed) for the
chunks of the template and batches of 100 frames (masknmf runs out of memory with 300 on a 6 GB GPU), on the raw movie
data/ek350_250610_00001.tif (ScanImage BigTIFF, int16). masknmf uses the patches of get_patch_starts here: masknmf's
own patches of 52 x 52 pixels have a prime factor above 7, the GPU rounds them up to 54 x 54.

Asserted: the template within 2e-3 of masknmf's relative to its largest value, at least 80% of the patch shifts equal
to masknmf's with a mean difference of at most 1e-3 pixels, and the HDF5 export read back by masknmf. Reported: the
times and the differences. With masknmf's final template, 99.94% of the patch shifts are equal; the template of the
piecewise rigid iteration is sensitive to small differences, which can move the argmax of a weak patch.
"""

import random
import tempfile
import time
from pathlib import Path

import numpy as np
import torch

import fastplotlib as fpl
import masknmf
import masknmf.motion_correction.registration_methods as registration_methods
from masknmf.motion_correction.piecewise_rigid_strategy import (
    PiecewiseRigidMotionCorrector as MasknmfPiecewiseRigidMotionCorrector,
)

from w_fastophys.core import select_adapter
from w_fastophys.io import ScanImageTiff
from w_fastophys.motion_correct import PiecewiseRigidMotionCorrector
from w_fastophys.motion_correct._correctors import get_patch_starts

adapter = fpl.enumerate_adapters()[0]
print(adapter.info.device)
select_adapter(adapter)
path = "./data/ek350_250610_00001.tif"
seed = 0
batch_size = 100
movie = ScanImageTiff(path)


class FloatFrames:
    """the raw movie in float32 for masknmf"""

    def __init__(self, frames):
        self.frames, self.shape, self.dtype, self.ndim = frames, frames.shape, np.dtype(np.float32), 3

    def __getitem__(self, key):
        return np.asarray(self.frames[key], dtype=np.float32)


def get_stride_routine(shape, minimum_patch_sizes, overlaps):
    """masknmf's compute_stride_routine with the patches of get_patch_starts"""
    rows, patch_height = get_patch_starts(shape[1], minimum_patch_sizes[0], overlaps[0])
    columns, patch_width = get_patch_starts(shape[2], minimum_patch_sizes[1], overlaps[1])
    strides = (torch.tensor(float(patch_height - overlaps[0])), torch.tensor(float(patch_width - overlaps[1])))
    return strides, torch.tensor(rows, dtype=torch.float32), torch.tensor(columns, dtype=torch.float32)


registration_methods.compute_stride_routine = get_stride_routine

# masknmf on CUDA
reference = MasknmfPiecewiseRigidMotionCorrector(batch_size=batch_size, device="cuda")
start = time.perf_counter()
random.seed(seed)
reference.compute_template(FloatFrames(movie))
reference_shifts = reference._compute_all_shifts(FloatFrames(movie)).numpy()
print(f"masknmf on CUDA: {time.perf_counter() - start:.1f} s")

# on the GPU
corrector = PiecewiseRigidMotionCorrector(batch_size=batch_size)
start = time.perf_counter()
corrector.compute_template(movie, seed=seed)
template_seconds = time.perf_counter() - start
registration = corrector.motion_correct(movie)
shifts = registration.shifts.numpy()
print(f"GPU: template {template_seconds:.2f} s, shifts {time.perf_counter() - start - template_seconds:.2f} s")

template_difference = np.abs(corrector.template - reference.template).max() / np.abs(reference.template).max()
difference = np.abs(shifts - reference_shifts)
equal_patches = np.mean(np.all(difference == 0, axis=-1))
print(
    f"patches {corrector._patch_grid} of {corrector._patch_windows.lengths}; template within {template_difference:.1e} "
    f"of masknmf's (relative to its largest value); patch shifts equal in {100 * equal_patches:.2f}% of the patches, "
    f"mean difference {difference.mean():.1e} pixels, largest {difference.max():.3f}"
)
assert template_difference <= 2e-3
assert equal_patches >= 0.8
assert difference.mean() <= 1e-3

# masknmf's HDF5 file of the motion correction, read back by masknmf
with tempfile.TemporaryDirectory() as directory:
    export_path = Path(directory) / "motion_correction.hdf5"
    registration.export(export_path)
    loaded = masknmf.PiecewiseRigidRegistrationArray.from_hdf5(export_path, movie, device="cpu")
    assert torch.equal(loaded.shifts.cpu(), registration.shifts.cpu())
    assert np.array_equal(loaded.strategy.template, corrector.template)
print("the HDF5 export read back by masknmf: shifts and template equal")
