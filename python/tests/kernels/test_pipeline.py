"""
The end-to-end test: the Python pipeline on the raw frames of the crop of each test movie (pipeline_run.py) gives the
expected final output of make_kernel_files.py, masknmf's DemixingResults, on any device. The pipeline makes free
choices, the signs of the components of the compression and the order of the signals, and another device rounds
differently, which the iterations of the demixing amplify. So the test compares measures that do not depend on these
choices, with limits from the differences between the Radeon 780M and the RTX A1000 on the set "ci":

- the relative Frobenius differences of U V, of the mean image and of the noise image, at most COMPRESSION_LIMIT;
- the number of signals, equal, and the relative Frobenius difference of A C^T, at most DEMIXING_LIMIT;
- the signals matched one to one by the cosine similarity of their footprints: for each pair, the cosine similarity of
  the footprints at least FOOTPRINT_SIMILARITY and the correlation of the traces at least TRACE_CORRELATION.
"""

import gc

import numpy as np
import pytest
import scipy.sparse as sp
import tifffile
import torch
from masknmf.utils._serialization import load_dict
from scipy.optimize import linear_sum_assignment

from kernel_data import MOVIES, get_crop_path, get_pipeline_path
from pipeline_run import run_pipeline

# the group of the results in the HDF5 files (DemixingResults.export)
GROUP = "DemixingResults"
# the relative Frobenius differences of U V, of the mean image and of the noise image, at most: 2.5e-4 at most between
# the 780M and the A1000
COMPRESSION_LIMIT = 1e-3
# the relative Frobenius difference of A C^T, at most: 2.7e-2 at most between the 780M and the A1000
DEMIXING_LIMIT = 5e-2
# the cosine similarity of the footprints and the correlation of the traces of each pair of matched signals, at least:
# 0.941 and 0.969 at least between the 780M and the A1000
FOOTPRINT_SIMILARITY = 0.9
TRACE_CORRELATION = 0.95


def to_csr(tensor: torch.Tensor) -> sp.csr_matrix:
    """a sparse tensor of load_dict as a CSR matrix of float64"""
    tensor = tensor.coalesce()
    rows, columns = tensor.indices().numpy()
    return sp.csr_matrix((tensor.values().numpy().astype(np.float64), (rows, columns)), shape=tuple(tensor.shape))


def get_inner_product(left: sp.csr_matrix, right: np.ndarray, other_left: sp.csr_matrix, other_right: np.ndarray):
    """the Frobenius inner product of left right and other_left other_right, from the products of their factors"""
    return float((left.T @ other_left).multiply(right @ other_right.T).sum())


def get_relative_difference(
    left: sp.csr_matrix, right: np.ndarray, expected_left: sp.csr_matrix, expected_right: np.ndarray
) -> float:
    """
    ||left right - expected_left expected_right||_F / ||expected_left expected_right||_F, of sparse left factors
    [pixels, k] and dense right factors [k, frames] of float64, without the products
    """
    squares = get_inner_product(left, right, left, right)
    expected_squares = get_inner_product(expected_left, expected_right, expected_left, expected_right)
    cross = get_inner_product(left, right, expected_left, expected_right)
    return float(np.sqrt(max(squares + expected_squares - 2 * cross, 0.0) / expected_squares))


def get_differences(results: dict, expected: dict) -> dict[str, float]:
    """
    the relative Frobenius differences of U V, of the mean image, of the noise image and of A C^T of results from
    expected, dicts of load_dict
    """
    u, expected_u = (to_csr(d["spatial_compressed"]) for d in (results, expected))
    v, expected_v = (d["temporal_compressed"].numpy().astype(np.float64) for d in (results, expected))
    differences = {"U V": get_relative_difference(u, v, expected_u, expected_v)}
    for name in ("mean_image", "noise_variance_image"):
        image, expected_image = (d[name].numpy().astype(np.float64) for d in (results, expected))
        differences[name] = float(np.linalg.norm(image - expected_image) / np.linalg.norm(expected_image))
    a, expected_a = (to_csr(d["spatial_demixed"]) for d in (results, expected))
    c, expected_c = (d["temporal_demixed"].numpy().astype(np.float64) for d in (results, expected))
    differences["A C^T"] = get_relative_difference(a, c.T, expected_a, expected_c.T)
    return differences


def get_matched_signals(results: dict, expected: dict) -> tuple[np.ndarray, np.ndarray]:
    """
    the signals of results and expected, dicts of load_dict with the same number of signals, matched one to one by the
    cosine similarity of their footprints (linear_sum_assignment): for each expected signal, the cosine similarity of
    the footprints and the correlation of the traces of its pair
    """
    a, expected_a = (to_csr(d["spatial_demixed"]) for d in (results, expected))
    c, expected_c = (d["temporal_demixed"].numpy().astype(np.float64) for d in (results, expected))
    norms = np.outer(sp.linalg.norm(a, axis=0), sp.linalg.norm(expected_a, axis=0))
    products = (a.T @ expected_a).toarray()
    similarities = np.divide(products, norms, out=np.zeros_like(products), where=norms > 0)
    rows, columns = linear_sum_assignment(similarities, maximize=True)
    rows = rows[np.argsort(columns)]
    columns = np.sort(columns)
    correlations = np.array([np.corrcoef(c[:, row], expected_c[:, column])[0, 1] for row, column in zip(rows, columns)])
    return similarities[rows, columns], correlations


@pytest.mark.parametrize("movie", list(MOVIES))
def test_pipeline(movie, kernel_tests, tmp_path):
    expected_path = get_pipeline_path(kernel_tests.set_name, movie)
    if not expected_path.exists():
        pytest.skip(f"no expected output of {movie} in the set {kernel_tests.set_name}, see make_kernel_files.py")
    frames = tifffile.imread(get_crop_path(movie, kernel_tests.set_name))
    path = tmp_path / "results.h5"
    pipeline = run_pipeline(MOVIES[movie], frames)
    pipeline.export(path)
    # the GPU memory of the pipeline and the movie are freed before the comparison: a failed test keeps its variables
    del pipeline, frames
    gc.collect()
    results, expected = load_dict(path, GROUP), load_dict(expected_path, GROUP)

    failures = []
    limits = {"U V": COMPRESSION_LIMIT, "mean_image": COMPRESSION_LIMIT, "noise_variance_image": COMPRESSION_LIMIT}
    limits["A C^T"] = DEMIXING_LIMIT
    differences = get_differences(results, expected)
    for name, limit in limits.items():
        if not differences[name] <= limit:
            failures.append(f"{name}: relative Frobenius difference {differences[name]:.3e}, more than {limit}")
    n_signals, n_expected = (d["temporal_demixed"].shape[1] for d in (results, expected))
    if n_signals != n_expected:
        failures.append(f"{n_signals} signals, {n_expected} expected")
    else:
        similarities, correlations = get_matched_signals(results, expected)
        measures = [
            ("footprint cosine similarity", similarities, FOOTPRINT_SIMILARITY),
            ("trace correlation", correlations, TRACE_CORRELATION),
        ]
        for name, values, limit in measures:
            below = np.flatnonzero(~(values >= limit))
            if below.size > 0:
                lowest = below[np.argmin(np.nan_to_num(values[below], nan=-np.inf))]
                failures.append(
                    f"{name} below {limit} for {below.size} of {values.size} signals, the lowest {values[lowest]:.4f} "
                    f"for expected signal {lowest}"
                )
    assert not failures, "\n".join(failures)
