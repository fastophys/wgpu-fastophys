"""
Compare the GPU motion correction of raw movies (MotionCorrection) against masknmf's registration arrays on the CPU:
frames 2000:2100 of data/ek350_250610_00001.tif (int16) with seeded random shifts, rigid and piecewise rigid (11 x 11
patches); also its first 509 columns, the movie as uint16 (+32768), as uint8 (raw / 64 + 64, clipped) and tiled to
512 x 2048 pixels (one line of apply_rigid_shifts.wgsl in workgroup memory where two do not fit).

Asserted per case:
- correct_frames within 2e-5 of masknmf's whole frames, registration[frames], relative to their largest value (float32
  sample coordinates near column 2047 are 1.2e-4 pixels apart)
- correct of all rows in one pass equal to correct_frames rounded to int16 minus offset
- correct of the row groups 100:180 and 164:260 in one pass: with rigid shifts within 1 count of masknmf's window of
  these rows, registration[frames, 100:260, :] rounded; with piecewise rigid shifts equal to the pass of all rows
- correct of the rows 0:128 into two parts of 272 columns, from the first and the last column of 272, equal to the
  columns of one part
Reported: the int16 values equal to masknmf's values rounded.
"""

import numpy as np
import pygfx
import torch

import fastplotlib as fpl
from masknmf.motion_correction.piecewise_rigid_strategy import (
    PiecewiseRigidMotionCorrector as MasknmfPiecewiseRigidMotionCorrector,
)
from masknmf.motion_correction.piecewise_rigid_strategy import PiecewiseRigidRegistrationArray
from masknmf.motion_correction.rigid_strategy import RigidMotionCorrector as MasknmfRigidMotionCorrector
from masknmf.motion_correction.rigid_strategy import RigidRegistrationArray

from w_fastophys.core import select_adapter
from w_fastophys.core._gpu import create_empty_buffer, read_buffer
from w_fastophys.core._tiles import get_tiled_width, untile_movie
from w_fastophys.io import ScanImageTiff
from w_fastophys.motion_correct import MotionCorrection

adapter = fpl.enumerate_adapters()[0]
print(adapter.info.device)
select_adapter(adapter)
device = pygfx.renderers.wgpu.get_shared().device
tolerance = 2e-5
groups_rows = [(100, 180), (164, 260)]

frames = np.asarray(ScanImageTiff("./data/ek350_250610_00001.tif")[2000:2100])
movies = {
    "int16": frames,
    "509 columns": frames[:, :, :509],
    "uint16": (frames.astype(np.int32) + 32768).astype(np.uint16),
    "uint8": np.clip(frames // 64 + 64, 0, 255).astype(np.uint8),
    "512 x 2048": np.tile(frames, (1, 1, 4)),
}
generator = np.random.default_rng(0)


def get_registrations(movie: np.ndarray) -> dict:
    """masknmf's rigid and piecewise rigid registration arrays of movie with seeded random shifts, on the CPU"""
    n_frames, height, width = movie.shape
    template = np.zeros((height, width), dtype=np.float32)
    rigid_shifts = generator.uniform(-8, 8, (n_frames, 2)).astype(np.float32)
    patch_shifts = generator.uniform(-5, 5, (n_frames, 11, 11, 2)).astype(np.float32)
    return {
        "rigid": RigidRegistrationArray(
            input_movie=movie,
            shifts=torch.from_numpy(rigid_shifts),
            strategy=MasknmfRigidMotionCorrector(template=template, device="cpu"),
            compute_device="cpu",
        ),
        "piecewise rigid": PiecewiseRigidRegistrationArray(
            movie,
            torch.from_numpy(patch_shifts),
            strategy=MasknmfPiecewiseRigidMotionCorrector(template=template, device="cpu"),
        ),
    }


def correct_rows(
    correction: MotionCorrection, groups: list[tuple[int, int]], part_first_cols: list[int], part_width: int
) -> list[list[np.ndarray]]:
    """the int16 values plus offset of each part of each row group of one pass, [n_frames, rows, part_width] each"""
    n_frames = correction._shape[0]
    tiled_width = get_tiled_width(part_width)
    buffers = [
        [create_empty_buffer(device, 2 * (last - first) * tiled_width * n_frames) for _ in part_first_cols]
        for first, last in groups
    ]
    correction.correct(
        [(first, last - first, parts) for (first, last), parts in zip(groups, buffers)], part_first_cols, part_width
    )
    return [
        [
            untile_movie(read_buffer(part, np.int16, ((last - first) * tiled_width * n_frames,)), n_frames, part_width)
            .astype(np.float64)
            + correction.offset
            for part in parts
        ]
        for (first, last), parts in zip(groups, buffers)
    ]


passed = True
for movie_name, movie in movies.items():
    n_frames, height, width = movie.shape
    for kind, registration in get_registrations(movie).items():
        name = f"{kind}, {movie_name}"
        correction = MotionCorrection(registration)
        reference = registration[0:n_frames].numpy().astype(np.float64)

        tiled_width = get_tiled_width(width)
        out = create_empty_buffer(device, 4 * n_frames * height * tiled_width)
        correction.correct_frames(out)
        values = untile_movie(read_buffer(out, np.float32, (n_frames * height * tiled_width,)), n_frames, width)
        difference = np.abs(values.astype(np.float64) - reference).max() / np.abs(reference).max()

        ((all_rows,),) = correct_rows(correction, [(0, height)], [0], width)
        rounded_equal = np.array_equal(all_rows, np.rint(values.astype(np.float64)))

        bands = correct_rows(correction, groups_rows, [0], width)
        if kind == "rigid":
            window = registration[0:n_frames, groups_rows[0][0] : groups_rows[-1][1], :].numpy().astype(np.float64)
            references = [np.rint(window[:, first - groups_rows[0][0] : last - groups_rows[0][0]]) for first, last in groups_rows]
            bands_ok = all(np.abs(band - ref).max() <= 1 for (band,), ref in zip(bands, references))
            bands_equal = np.mean([np.mean(band == ref) for (band,), ref in zip(bands, references)])
        else:
            bands_ok = all(np.array_equal(band, all_rows[:, first:last]) for (band,), (first, last) in zip(bands, groups_rows))
            bands_equal = np.mean([np.mean(band == np.rint(reference[:, first:last])) for (band,), (first, last) in zip(bands, groups_rows)])

        part_width = min(272, width)
        part_first_cols = [0, max(0, width - part_width)]
        (parts,) = correct_rows(correction, [(0, 128)], part_first_cols, part_width)
        ((one_part,),) = correct_rows(correction, [(0, 128)], [0], width)
        parts_ok = all(
            np.array_equal(part, one_part[:, :, first_col : first_col + part_width])
            for part, first_col in zip(parts, part_first_cols)
        )

        ok = difference <= tolerance and rounded_equal and bands_ok and parts_ok
        passed &= ok
        print(
            f"{name}: correct_frames within {difference:.1e} of masknmf's whole frames; one pass of all rows "
            f"{'equal' if rounded_equal else 'NOT equal'} to them rounded, {100 * np.mean(all_rows == np.rint(reference)):.3f}% "
            f"equal to masknmf's rounded; two row groups in one pass {'ok' if bands_ok else 'NOT ok'} "
            f"({100 * bands_equal:.3f}% equal to masknmf's rounded); parts {'ok' if parts_ok else 'NOT ok'}"
        )
        correction.destroy()

assert passed
print("passed")
