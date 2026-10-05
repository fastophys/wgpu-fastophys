"""
Compare the GPU motion correction (MotionCorrection) against masknmf's registration arrays read as whole frames: the
small movie (small_movie.tif, uint16, PiecewiseRigidRegistrationArray from mcorr.hdf5) frames 0:200 and the large movie
(data/ek350_250610_00001.tif, int16, RigidRegistrationArray from data/motion_correction.hdf5) frames 0:64.

Asserted: the corrected values (float_output) within 1e-5 of masknmf's, relative to their max, and the int16 output
equal to them rounded, minus the offset of a uint16 movie. Reported: the largest difference from masknmf's values and
the fraction of pixels whose int16 value differs from masknmf's value rounded.
"""

import numpy as np
import pygfx
import tifffile

import fastplotlib as fpl
import masknmf

from project import select_adapter
from project._hals import create_empty_buffer, read_buffer
from project._motion_correction import MotionCorrection, get_tiled_width, untile_movie

adapter = fpl.enumerate_adapters()[0]
print(adapter.info.device)
select_adapter(adapter)
device = pygfx.renderers.wgpu.get_shared().device
tolerance = 1e-5

cases = (
    (
        "piecewise rigid, small movie",
        masknmf.PiecewiseRigidRegistrationArray.from_hdf5("./mcorr.hdf5", tifffile.imread("./small_movie.tif")),
        slice(0, 200),
    ),
    (
        "rigid, large movie",
        masknmf.RigidRegistrationArray.from_hdf5(
            "./data/motion_correction.hdf5", tifffile.imread("./data/ek350_250610_00001.tif")
        ),
        slice(0, 64),
    ),
)
passed = True
for name, registration, frames in cases:
    correction = MotionCorrection(registration)
    n_frames = frames.stop - frames.start
    _, height, width = registration.shape
    n_values = n_frames * height * get_tiled_width(width)
    values = create_empty_buffer(device, 4 * n_values)
    int16_values = create_empty_buffer(device, 2 * n_values)
    correction.correct([(values, 0, height)], frames, float_output=True)
    correction.correct([(int16_values, 0, height)], frames)
    corrected = untile_movie(read_buffer(values, np.float32, (n_values,)), n_frames, width).astype(np.float64)
    rounded = untile_movie(read_buffer(int16_values, np.int16, (n_values,)), n_frames, width).astype(np.float64)
    rounded += correction.offset
    reference = registration[frames].numpy().astype(np.float64)
    difference = np.abs(corrected - reference).max() / np.abs(reference).max()
    print(
        f"{name}: max difference from masknmf {np.abs(corrected - reference).max():.2e} raw units, {difference:.1e} of "
        f"the max; int16 values differing from masknmf's rounded: {np.mean(rounded != np.rint(reference)):.1e}"
    )
    passed &= difference <= tolerance and np.array_equal(rounded, np.rint(corrected))

if not passed:
    raise AssertionError("the GPU motion correction differs from masknmf's")
print("passed")
