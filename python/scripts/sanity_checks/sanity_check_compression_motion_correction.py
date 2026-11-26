"""
Check the compression of a raw movie with its GPU motion correction, Compressor.compress of a masknmf
RigidRegistrationArray or PiecewiseRigidRegistrationArray: frames 0:1000 of data/ek350_250610_00001.tif (int16), motion
corrected by RigidMotionCorrector and PiecewiseRigidMotionCorrector (seed 0), with storage bindings of at most 256 MiB,
so that the row groups have parts.

Asserted per kind of motion correction:
- with one motion correction read for all row groups: U, V and the images equal, bit for bit, to those of the float32
  path on MotionCorrection.correct_frames rounded (the int16 values take half the bytes, other parts)
- with device_memory_gb 0.9, several motion correction reads: piecewise rigid equal to one read, bit for bit; rigid,
  whose reads shift their rows in other windows, the rank within 1% of one read, the mean image within 1e-3 and the
  noise image within 1e-2 relative to their max
- with the detrender of the compression of the pipelines (a window of 40 s, a knot every 25 s, sigma 0.3 s): against the
  float32 path, the trend bases equal, the rank within 1%, the images within 2e-4 relative to their max (the int16 path
  rounds the detrended values)
Reported: the motion correction reads, the times and the differences.
"""

import time

import numpy as np
import pygfx

import fastplotlib as fpl

from w_uphoria.core import select_adapter
from w_uphoria.core._gpu import create_empty_buffer, read_buffer
from w_uphoria.core._tiles import get_tiled_width, untile_movie
from w_uphoria.io import ScanImageTiff
from w_uphoria.motion_correct import MotionCorrection, PiecewiseRigidMotionCorrector, RigidMotionCorrector
from w_uphoria.compress import _compressor, Compressor
from w_uphoria.pipeline._pipeline import get_spline_detrender

adapter = fpl.enumerate_adapters()[0]
print(adapter.info.device)
select_adapter(adapter)
pygfx.renderers.wgpu.set_wgpu_limits(**{"max-storage-buffer-binding-size": 256 << 20})
device = pygfx.renderers.wgpu.get_shared().device

n_frames = 1000
movie = np.asarray(ScanImageTiff("./data/ek350_250610_00001.tif")[0:n_frames])
frame_rate = 19.6568
_, height, width = movie.shape


class CountedMotionCorrection(MotionCorrection):
    """MotionCorrection that keeps the rows of the row groups of each motion correction read of correct"""

    reads = []

    def correct(self, groups, part_first_cols, part_width):
        CountedMotionCorrection.reads.append([(first, first + n_rows) for first, n_rows, _ in groups])
        super().correct(groups, part_first_cols, part_width)


_compressor.MotionCorrection = CountedMotionCorrection


def compress(dataset, **parameters) -> tuple[dict, list]:
    """the compression of dataset as arrays, and the row groups of its motion correction reads"""
    CountedMotionCorrection.reads = []
    start = time.perf_counter()
    result = Compressor(**parameters).compress(dataset, seed=0)
    seconds = time.perf_counter() - start
    u = result.spatial_compressed.coalesce()
    arrays = {
        "u indices": u.indices().numpy(),
        "u values": u.values().numpy(),
        "v": result.temporal_compressed.numpy(),
        "mean image": result.mean_image.numpy(),
        "noise image": result.noise_variance_image.numpy(),
    }
    if result.spatial_trend_basis is not None:
        arrays["trend"] = result.spatial_trend_basis.numpy()
    return arrays, CountedMotionCorrection.reads, seconds


def get_rounded_frames(registration, chunk_frames: int = 100) -> np.ndarray:
    """MotionCorrection.correct_frames of all frames, chunk_frames at a time, rounded, as float32 frames"""
    correction = MotionCorrection(registration)
    tiled_width = get_tiled_width(width)
    out = create_empty_buffer(device, 4 * chunk_frames * height * tiled_width)
    frames = []
    for start in range(0, n_frames, chunk_frames):
        n = min(chunk_frames, n_frames - start)
        correction.correct_frames(out, slice(start, start + n))
        frames.append(untile_movie(read_buffer(out, np.float32, (n * height * tiled_width,)), n, width))
    correction.destroy()
    out.destroy()
    return np.rint(np.concatenate(frames)).astype(np.float32)


def get_differences(a: dict, b: dict) -> dict:
    """per array: True if equal, else the largest difference relative to the largest value (None for other shapes)"""
    differences = {}
    for name in a:
        x, y = a[name].astype(np.float64), b[name].astype(np.float64)
        if x.shape != y.shape:
            differences[name] = None
        else:
            differences[name] = True if np.array_equal(x, y) else float(np.abs(x - y).max() / np.abs(x).max())
    return differences


def get_rank_change(a: dict, b: dict) -> float:
    return abs(a["v"].shape[0] - b["v"].shape[0]) / b["v"].shape[0]


def get_detrender():
    return get_spline_detrender(n_frames, frame_rate, window_seconds=40, knot_seconds=25, sigma_seconds=0.3)


registrations = {
    "rigid": RigidMotionCorrector().motion_correct(movie),
    "piecewise rigid": PiecewiseRigidMotionCorrector().motion_correct(movie),
}
passed = True
for kind, registration in registrations.items():
    one_read, reads, seconds = compress(registration)
    print(f"{kind}: one read {reads} in {seconds:.2f} s, rank {one_read['v'].shape[0]}")

    rounded = get_rounded_frames(registration)
    floats, _, seconds = compress(rounded)
    differences = get_differences(one_read, floats)
    ok = all(value is True for value in differences.values())
    print(f"  float32 path on the rounded frames ({seconds:.2f} s): {'equal' if ok else differences}")
    passed &= ok

    several, reads, seconds = compress(registration, device_memory_gb=0.9)
    differences = get_differences(several, one_read)
    if kind == "piecewise rigid":
        ok = len(reads) > 1 and all(value is True for value in differences.values())
    else:
        ok = (
            len(reads) > 1
            and get_rank_change(several, one_read) <= 0.01
            and get_differences(several, one_read)["mean image"] <= 1e-3
            and get_differences(several, one_read)["noise image"] <= 1e-2
        )
    print(
        f"  {len(reads)} reads {reads} ({seconds:.2f} s): rank {several['v'].shape[0]}, against one read "
        f"{differences}{'' if ok else ' NOT ok'}"
    )
    passed &= ok

    detrended, _, seconds = compress(registration, detrender=get_detrender())
    detrended_floats, _, _ = compress(rounded, detrender=get_detrender())
    differences = get_differences(detrended, detrended_floats)
    ok = (
        differences["trend"] is True
        and get_rank_change(detrended, detrended_floats) <= 0.01
        and all(differences[name] is True or differences[name] <= 2e-4 for name in ("mean image", "noise image"))
    )
    print(
        f"  detrended ({seconds:.2f} s): rank {detrended['v'].shape[0]} against {detrended_floats['v'].shape[0]} of the "
        f"float32 path, {differences}{'' if ok else ' NOT ok'}"
    )
    passed &= ok

assert passed
print("passed")
