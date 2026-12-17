"""
Compare the GPU motion correction with masknmf's highpass filter of the reference frames (reference_highpass_sigma, as
its one-photon pipeline) and with masknmf's pixel weighting against masknmf on CUDA, on the raw one-photon movie
data/1p.tif (1,000 frames of 128 x 128 uint16 pixels, read with tifffile).

masknmf's references come from CUDA and go to REFERENCES (an npz file); without CUDA (container B) the script loads
them from there. Asserted: the highpassed frames within 1e-5 of masknmf's _highpass_relu (relative to their largest
value), then for each case the template and the shifts within the tolerances of sanity_check_rigid_motion_corrector.py
and sanity_check_piecewise_rigid_motion_corrector.py. The cases: rigid with the highpass filter, rigid with a Gaussian
pixel weighting, and piecewise rigid with the one-photon pipeline's values (patches of at least 100 x 100 pixels with
overlaps of 30, rigid shifts up to 30, deviations up to 3) with the highpass filter, then also with a pixel weighting
that is 1 in the middle of the frame and 0.2 elsewhere.
"""

import os
import random
import time

import numpy as np
import tifffile
import torch

import fastplotlib as fpl
from masknmf.motion_correction.piecewise_rigid_strategy import (
    PiecewiseRigidMotionCorrector as MasknmfPiecewiseRigidMotionCorrector,
)
from masknmf.motion_correction.rigid_strategy import RigidMotionCorrector as MasknmfRigidMotionCorrector
from masknmf.motion_correction.spatial_filters import compute_highpass_filter_kernel
from masknmf.pipelines._base import _highpass_relu

from w_fastophys.core import select_adapter
from w_fastophys.core._gpu import read_buffer
from w_fastophys.motion_correct import PiecewiseRigidMotionCorrector, RigidMotionCorrector

adapter = fpl.enumerate_adapters()[0]
print(adapter.info.device)
select_adapter(adapter)
path = os.environ.get("MOVIE", "./data/1p.tif")
references_path = os.environ.get("REFERENCES", "/root/claude-scratch/mc_filters/references.npz")
seed = 0
sigma = 5.0
movie = tifffile.imread(path)
n_frames, height, width = movie.shape
print(f"{path}: {movie.shape} {movie.dtype}")

rows, columns = np.mgrid[:height, :width]
gaussian = np.exp(-((rows - height / 2) ** 2 + (columns - width / 2) ** 2) / (2 * (height / 4) ** 2))
middle = np.full((height, width), 0.2)
middle[height // 4 : 3 * height // 4, width // 4 : 3 * width // 4] = 1
# name: piecewise rigid, highpass filter, pixel weighting
cases = {
    "rigid, highpass": (False, True, None),
    "rigid, gaussian weighting": (False, False, gaussian),
    "piecewise, highpass": (True, True, None),
    "piecewise, highpass, middle weighting": (True, True, middle),
}
one_photon = {
    "minimum_patch_sizes": (100, 100),
    "overlaps": (30, 30),
    "max_rigid_shifts": (30, 30),
    "max_deviation_rigid": (3, 3),
}

if torch.cuda.is_available():
    references = {}
    kernel = compute_highpass_filter_kernel([sigma, sigma]).to("cuda")
    highpassed = _highpass_relu(torch.as_tensor(movie.astype(np.float32), device="cuda"), kernel).cpu().numpy()
    references["highpassed"] = highpassed
    for name, (piecewise, highpass, weighting) in cases.items():
        start = time.perf_counter()
        frames = highpassed if highpass else movie.astype(np.float32)
        if piecewise:
            strategy = MasknmfPiecewiseRigidMotionCorrector(
                **one_photon, pixel_weighting=weighting, batch_size=300, device="cuda"
            )
        else:
            strategy = MasknmfRigidMotionCorrector(
                max_shifts=(30, 30), pixel_weighting=weighting, batch_size=300, device="cuda"
            )
        random.seed(seed)
        strategy.compute_template(frames)
        references[f"{name}: template"] = strategy.template
        references[f"{name}: shifts"] = strategy._compute_all_shifts(frames).numpy()
        print(f"masknmf on CUDA, {name}: {time.perf_counter() - start:.1f} s")
    os.makedirs(os.path.dirname(references_path), exist_ok=True)
    np.savez(references_path, **references)
    print(f"masknmf's references saved to {references_path}")
else:
    references = dict(np.load(references_path))
    print(f"masknmf's references loaded from {references_path}")

# the highpassed frames of the first batch
corrector = RigidMotionCorrector(batch_size=300, reference_highpass_sigma=sigma)
corrector._set_movie_format(movie)
raw = corrector._upload(movie[:300])
encoder = corrector._new_encoder()
reference = corrector._encode_reference(encoder, raw, 300)
corrector._submit(encoder)
highpassed = read_buffer(reference, np.float32, (300, height, width))
expected = references["highpassed"][:300]
difference = np.abs(highpassed - expected).max() / np.abs(expected).max()
print(f"highpassed frames within {difference:.1e} of masknmf's (relative to their largest value)")
assert difference <= 1e-5
corrector.destroy()

for name, (piecewise, highpass, weighting) in cases.items():
    sigma_value = sigma if highpass else None
    if piecewise:
        corrector = PiecewiseRigidMotionCorrector(
            **one_photon, batch_size=300, pixel_weighting=weighting, reference_highpass_sigma=sigma_value
        )
    else:
        corrector = RigidMotionCorrector(
            max_shifts=(30, 30), batch_size=300, pixel_weighting=weighting, reference_highpass_sigma=sigma_value
        )
    start = time.perf_counter()
    corrector.compute_template(movie, seed=seed)
    template_seconds = time.perf_counter() - start
    shifts = corrector.motion_correct(movie).shifts.numpy()
    shift_seconds = time.perf_counter() - start - template_seconds
    template = references[f"{name}: template"]
    reference_shifts = references[f"{name}: shifts"]
    template_difference = np.abs(corrector.template - template).max() / np.abs(template).max()
    difference = np.abs(shifts - reference_shifts)
    print(
        f"{name}: template {template_seconds:.2f} s, shifts {shift_seconds:.2f} s; template within "
        f"{template_difference:.1e} of masknmf's (relative to its largest value), shifts within {difference.max():.4f} "
        f"pixels, mean {difference.mean():.1e}, equal in {100 * np.mean(difference == 0):.2f}% of the values"
    )
    if piecewise:
        equal_patches = np.mean(np.all(shifts == reference_shifts, axis=-1))
        assert template_difference <= 2e-3
        assert equal_patches >= 0.8
        assert difference.mean() <= 1e-3
    else:
        assert template_difference <= 1e-5
        assert difference.max() <= 0.0015
    corrector.destroy()
print("all cases within the tolerances")
