"""
Makes the file of the test of the AR(2) deconvolution of the browser version (js/tests/oasis_test.mjs) for the crop
of a test movie in a set (kernel_data.py): the traces of signals of the expected final output of the pipeline on the
crop (temporal_demixed of its DemixingResults), and oasis's deconvolve with an AR(2) process of each, in two cases:
"estimated", tau_d and tau_r None, and "given", tau_d 0.5 s and tau_r 0.05 s at the frame rate of the movie. Each case
holds c and s [n_signals, n_frames] as float32, b, sn and lam [n_signals], g [n_signals, 2], and failed [n_signals], 1
where oasis raises an error. numpy's draws for the roots of g out of range come from a generator with a seed, and the
case keeps them, 2 per signal (deviates, 0 where not drawn), for the WASM module. Needs the package oasis-deconv.
Usage, from the root of the repository, with python/ on PYTHONPATH:

    python python/tests/kernels/make_oasis_files.py --set ci --movie 2p
"""

import argparse
import warnings

import h5py
import numpy as np
from oasis.functions import GetSn, deconvolve

from kernel_data import MOVIES, REPOSITORY, SETS, get_pipeline_path

OASIS_DIR = REPOSITORY / "data" / "kernel_tests" / "oasis"
# the times of the case "given", s
DECAY_TIME = 0.5
RISE_TIME = 0.05


def deconvolve_case(traces: np.ndarray, times: tuple[float, float, float] | None) -> dict[str, np.ndarray]:
    """oasis's deconvolve with AR(2) of each trace, estimated or with times (tau_d, tau_r, frame rate)"""
    generator = np.random.default_rng(0)
    drawn = []

    def normal(loc=0.0, scale=1.0, size=None):
        values = generator.normal(loc, scale, size)
        drawn.extend(np.atleast_1d(values).tolist())
        return values

    n_signals, n_frames = traces.shape
    case = {
        "c": np.zeros((n_signals, n_frames), np.float32),
        "s": np.zeros((n_signals, n_frames), np.float32),
        "b": np.zeros(n_signals),
        "g": np.zeros((n_signals, 2)),
        "sn": np.zeros(n_signals),
        "lam": np.zeros(n_signals),
        "deviates": np.zeros((n_signals, 2)),
        "failed": np.zeros(n_signals, np.uint8),
    }
    np_normal = np.random.normal
    np.random.normal = normal
    try:
        for i, trace in enumerate(traces):
            y = trace.astype(np.float64)
            drawn.clear()
            try:
                if times is None:
                    c, s, b, g, lam = deconvolve(y, tau_r=None)
                else:
                    c, s, b, g, lam = deconvolve(y, tau_d=times[0], tau_r=times[1], framerate=times[2])
            except (ValueError, IndexError, ZeroDivisionError):
                case["failed"][i] = 1
                continue
            case["c"][i], case["s"][i], case["b"][i], case["g"][i], case["lam"][i] = c, s, b, g, lam
            case["sn"][i] = GetSn(y)
            case["deviates"][i] = (drawn + [0.0, 0.0])[:2]
    finally:
        np.random.normal = np_normal
    return case


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--set", choices=list(SETS), default="ci")
    parser.add_argument("--movie", choices=list(MOVIES), default="2p")
    args = parser.parse_args()
    with h5py.File(get_pipeline_path(args.set, args.movie), "r") as source:
        traces = np.ascontiguousarray(source["DemixingResults/temporal_demixed"][:].T, dtype=np.float32)
    path = OASIS_DIR / args.set / f"{args.movie}.h5"
    path.parent.mkdir(parents=True, exist_ok=True)
    frame_rate = MOVIES[args.movie].frame_rate
    with warnings.catch_warnings(), h5py.File(path, "w") as output:
        warnings.simplefilter("ignore")
        output["traces"] = traces
        for name, times in [("estimated", None), ("given", (DECAY_TIME, RISE_TIME, frame_rate))]:
            group = output.create_group(name)
            tau_d, tau_r, rate = times or (0.0, 0.0, 0.0)
            group.attrs.update(tau_d=tau_d, tau_r=tau_r, frame_rate=rate)
            for key, values in deconvolve_case(traces, times).items():
                group[key] = values
    print(f"{path}: {traces.shape[0]} traces of {traces.shape[1]} frames")


if __name__ == "__main__":
    main()
