"""
Compare the OnePhotonPipeline against masknmf's OnePhotonCalciumPipeline on data/1p.tif, a raw one-photon movie of
1000 frames of 128 x 128 pixels (uint16) at 10 frames per second, from the raw movie: the motion correction (piecewise
rigid, with the shifts of the highpassed frames), the shift mask, the compression weighted by it with the detrender of
"line" edges, then the filtered and the unfiltered demixing with the detrender of knots dense at the start. masknmf
runs its default_configs with compress_config CompressConfig(block_sizes=(32, 32)), since the Compressor has no
denoisers, twice: with torch's default seed and with seed 1.

The random draws of the two pipelines differ, so their signals can only match as those of two runs of masknmf with
other draws do. Each signal of masknmf is matched to the signal of the other run whose footprint has the largest
cosine similarity with its footprint.

Asserted: the shifts within 1e-3 pixels and the shift masks equal; the ranks of the compressions within 1%; and at
least 90% as many signals of masknmf matched above a similarity of 0.8 as between its two runs. Reported: the numbers
of signals, the matches, the correlations of the traces of the matches and the times.
"""

import tempfile
import time
from pathlib import Path

import h5py
import numpy as np
import pandas as pd
import tifffile
import torch

import fastplotlib as fpl
from masknmf.motion_correction.moco_preprocessing import construct_moco_template
from masknmf.pipelines.configs.compression_configs import CompressConfig
from masknmf.pipelines.onephoton_calcium.onephoton_calcium_population_imaging import OnePhotonCalciumPipeline

from w_fastophys.core import select_adapter
from w_fastophys.pipeline import OnePhotonPipeline

adapter = fpl.enumerate_adapters()[0]
print(adapter.info.device)
select_adapter(adapter)
masknmf_device = "cuda" if torch.cuda.is_available() else "cpu"

movie = tifffile.imread("./data/1p.tif")
frame_rate = 10.0
folder = Path(tempfile.mkdtemp())


def read_signals(path: Path) -> tuple[np.ndarray, np.ndarray]:
    """the footprints [n_pixels, n_signals], dense, and the traces [n_frames, n_signals] of a results file"""
    with h5py.File(path, "r") as f:
        group = f["DemixingResults"]
        indices = group["spatial_demixed/indices"][:]
        footprints = np.zeros(group["spatial_demixed/size"][:], dtype=np.float64)
        footprints[indices[0], indices[1]] = group["spatial_demixed/values"][:]
        return footprints, group["temporal_demixed"][:].astype(np.float64)


def compare_signals(reference: tuple, other: tuple) -> dict:
    """the signals of reference matched to those of other, see the description at the top"""
    (a, c), (a_other, c_other) = reference, other
    unit = lambda x: x / np.maximum(np.linalg.norm(x, axis=0), 1e-12)
    similarity = unit(a).T @ unit(a_other)
    best = similarity.argmax(axis=1)
    matched = similarity.max(axis=1) > 0.8
    traces = [np.corrcoef(c[:, i], c_other[:, j])[0, 1] for i, j in enumerate(best) if matched[i]]
    return {
        "signals": a_other.shape[1],
        "matched above 0.9": int((similarity.max(axis=1) > 0.9).sum()),
        "matched above 0.8": int(matched.sum()),
        "smallest trace correlation": min(traces),
    }


# the OnePhotonPipeline from the raw movie
pipeline = OnePhotonPipeline(movie, frame_rate)
start = time.perf_counter()
pipeline.motion_correct()
pipeline.compress()
for _ in pipeline.demix_filtered():
    pass
for _ in pipeline.demix_unfiltered():
    pass
seconds = time.perf_counter() - start
pipeline.export(folder / "w_fastophys.hdf5")

# masknmf with the default seed and with seed 1
configs = OnePhotonCalciumPipeline.default_configs()
configs["compress_config"] = CompressConfig(block_sizes=(32, 32))
results = {}
for seed in (None, 1):
    if seed is not None:
        torch.manual_seed(seed)
    start_masknmf = time.perf_counter()
    run_folder = OnePhotonCalciumPipeline(
        **configs, output_folder=folder / f"masknmf_{seed}", device=masknmf_device, log_level="warning"
    ).run(movie, frame_rate=frame_rate)
    results[seed] = (Path(run_folder) / "results.hdf5", time.perf_counter() - start_masknmf)
masknmf_path = results[None][0]

with h5py.File(masknmf_path, "r") as f:
    shifts = f["PiecewiseRigidRegistrationArray/shifts"][:]
    rank = f["CompressionArray/temporal_compressed"].shape[0]
shift_difference = float(np.abs(pipeline.registration.shifts.cpu().numpy() - shifts).max())
masks_equal = np.array_equal(pipeline.shift_mask, construct_moco_template(shifts, movie.shape[1:]).astype(np.float32))
rank_change = abs(pipeline.compression[0].rank - rank) / rank
print(
    f"shifts: largest difference {shift_difference:.2e} pixels; shift masks equal: {masks_equal}, "
    f"{int((pipeline.shift_mask == 0).sum())} pixels of weight 0"
)
print(f"compression ranks: {pipeline.compression[0].rank}, masknmf {rank}")

reference = read_signals(masknmf_path)
others = pd.DataFrame(
    {
        "run": ["OnePhotonPipeline", "masknmf, seed 1"],
        "seconds": [seconds, results[1][1]],
        "path": [folder / "w_fastophys.hdf5", results[1][0]],
    }
)
table = pd.DataFrame(
    [
        {"run": other.run, "seconds": other.seconds, **compare_signals(reference, read_signals(other.path))}
        for other in others.itertuples()
    ]
)
print(f"the {reference[0].shape[1]} signals of masknmf ({results[None][1]:.1f} s) matched in the other runs")
print(table.to_string(index=False, float_format="%.3f"))
ours, masknmf_runs = table["matched above 0.8"]
if not (shift_difference <= 1e-3 and masks_equal and rank_change <= 0.01 and ours >= 0.9 * masknmf_runs):
    raise AssertionError("the OnePhotonPipeline differs from masknmf's")
print("passed")
