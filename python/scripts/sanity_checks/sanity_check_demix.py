"""
Compare the WGSL demixing pass (Demixer.demix) against masknmf's DemixingState.demix: a pass with masknmf's defaults
except 24 iterations, so that the last iteration has a support update, and reassign_background, from the signals of
sanity_check_merge.py and one more signal of one pixel, the most active one outside their footprints, whose trace is
minus the pixel's trace in U V, so that the first spatial update sets its footprint to 0 and deletes it. On the
compression results cut to their first 2000 frames, with masknmf on CUDA if torch has a GPU, and a frame_batch_size of
500 for both (masknmf's default of 5000 needs more than the 6 GB of the A1000 here, the results do not depend on it for
these signals). In lockstep: before each iteration masknmf's state is set to the WGSL one (a, c and its blocks, the
ring term and the background rank), then masknmf's loop body runs on it with the random matrices of the WGSL ring model
(drawn on the CPU for both), so that both start each iteration from the same inputs. So does the end of the loop:
masknmf's despeckle_spatial, the refit after it and the reassignment of the background, with masknmf's least-squares
solve in float64, as the WGSL one (in float32, masknmf's solve differs by 1.7e-2 between the CPU and CUDA).

Asserted: the defaults of demix are masknmf's. After each iteration and the end of the loop: the numbers of signals,
the groups and the background rank are masknmf's, and the supports of a, except at entries that a float64 settlement
explains after a support update. After a
support update, an entry of a in only one of the two is a threshold decision of the mask expansion: value minus
threshold at the dilated entries of its signal is computed from the WGSL buffers, by masknmf on the same signals and
in float64 from the residual traces, and the WGSL error at the entry must be within 2x masknmf's max error over the
signal, floored at one float32 spacing of the threshold. Then a is compared on the entries of both, and the groups to
masknmf's schedule of the WGSL a. a, c and the ring term are within 1e-3 of masknmf's, relative to their max (the
float32 differences of one iteration are at most ~2e-5 in the component checks, errors in the steps of the loop 1e-2
and above). c is compared by the contribution of each signal, ||a_i|| |c_i|: a footprint that the spatial update sets
nearly to 0 gives a large c_i = projection / ||a_i||^2, in which the float32 rounding of a_i is amplified.
At the end of the pass, from the final state: the supports of the residual correlation images are masknmf's, and the
WGSL normalizers are 0 where masknmf's are (a radicand that is not positive); the differences of the images and of the
global residual correlation image on the last 3 rows of cells are reported, their accuracy is covered by the component
checks. Then the deletion of a signal whose trace is set to 0 must give masknmf's a, c and blocks. Last, a pass on all
frames without masknmf, the random matrices drawn on the GPU, is timed.
"""

import contextlib
import gc
import inspect
import io
import os
import time
import types
from unittest import mock

import numpy as np
import pandas as pd
import pygfx
import scipy.sparse as sp
import torch

import fastplotlib as fpl
from masknmf.compression import CompressionArray
from masknmf.demixing.background_estimation import RingModel
from masknmf.demixing.initialization_results import InitializationResults
from masknmf.demixing.signal_demixer import (
    DemixingState,
    _compute_hals_schedule,
    _compute_residual_correlation_image,
    _compute_standard_correlation_image,
    _evaluate_global_residual_correlation,
    delete_comp,
    get_local_correlation_structure,
)
from masknmf.utils._serialization import load_dict, save_dict

from w_fastophys.core import select_adapter
from w_fastophys.core._gpu import read_buffer
from w_fastophys.compress import load_compression, CompressionBuffers
from w_fastophys.demix import SignalBuffers, FluctuatingBaseline, CorrelationImages, Demixer
from w_fastophys.demix._correlation import dilate_supports

adapter = fpl.enumerate_adapters()[0]
print(adapter.info.device)
select_adapter(adapter)
torch.set_num_threads(16)
device = pygfx.renderers.wgpu.get_shared().device
masknmf_device = "cuda" if torch.cuda.is_available() else "cpu"
print(f"masknmf on {torch.cuda.get_device_name() if masknmf_device == 'cuda' else 'the CPU'}")

dmr_path = "./data/demix_new.hdf5"
n_crop_frames = 2000
crop_path = f"./data/demix_new_{n_crop_frames}_frames.hdf5"
n_signals = 400
frame_batch_size = 500
tolerance = 1e-3

# the compression results cut to their first n_crop_frames frames, written once
if not os.path.exists(crop_path):
    d = load_dict(dmr_path, "DemixingResults")
    save_dict(
        {
            "shape": np.array([n_crop_frames, *(int(i) for i in d["shape"][1:])]),
            "spatial_compressed": d["spatial_compressed"].coalesce(),
            "temporal_compressed": d["temporal_compressed"][:, :n_crop_frames].contiguous(),
            "mean_image": d["mean_image"],
            "noise_variance_image": d["noise_variance_image"],
            "spatial_compressed_local_projector": d["spatial_compressed_local_projector"].coalesce(),
        },
        crop_path,
        "DemixingResults",
    )
    del d

# the defaults of masknmf's demix, those of the loop body below
masknmf_defaults = {
    name: p.default
    for name, p in inspect.signature(DemixingState.demix).parameters.items()
    if p.default is not inspect.Parameter.empty
}
wgsl_defaults = {
    name: p.default
    for name, p in inspect.signature(Demixer.demix).parameters.items()
    if p.default is not inspect.Parameter.empty
}
shared_defaults = sorted(set(masknmf_defaults) & set(wgsl_defaults))
same_defaults = all(masknmf_defaults[name] == wgsl_defaults[name] for name in shared_defaults)
print(f"defaults of demix identical to masknmf's: {same_defaults} ({', '.join(shared_defaults)})")
# masknmf's default maxiter rounded down to a multiple of update_frequency, so that the last iteration, whose temporal
# update is unconstrained, has a support update
update_frequency = masknmf_defaults["update_frequency"]
maxiter = masknmf_defaults["maxiter"] // update_frequency * update_frequency


def make_signals(compression: dict, gpu_compression: CompressionBuffers) -> tuple[torch.Tensor, np.ndarray, int]:
    """the signals of sanity_check_merge.py and the one-pixel signal at the pixel with the largest norm of U V - mean
    outside their footprints, a [n_pixels, n_signals + 1], c [n_frames, n_signals + 1] and the pixel"""
    u = compression["u"].coalesce()
    v = compression["v"]
    _, height, width = compression["shape"]
    n_pixels = height * width
    rng = np.random.default_rng(1)
    rows, cols = np.mgrid[:height, :width]
    entries = []
    centers = []
    for i in range(n_signals):
        if i % 4 == 1:
            r0, c0 = centers[-1][0] + rng.uniform(-1.5, 1.5), centers[-1][1] + rng.uniform(-1.5, 1.5)
        else:
            r0, c0 = rng.uniform(12, height - 12), rng.uniform(12, width - 12)
        centers.append((r0, c0))
        radius = rng.uniform(3, 7)
        d2 = (rows - r0) ** 2 + (cols - c0) ** 2
        mask = d2 <= radius**2
        pixels = (rows[mask] * width + cols[mask]).astype(np.int64)
        entries.append((pixels, np.full(pixels.size, i), np.exp(-d2[mask] / (2 * (radius / 2) ** 2))))
    pixels, signal_indices, values = (np.concatenate(x) for x in zip(*entries))
    u_csr = sp.csr_matrix((u.values().numpy().astype(np.float64), u.indices().numpy()), shape=(n_pixels, v.shape[0]))
    a_csr = sp.csr_matrix((values, (pixels, signal_indices)), shape=(n_pixels, n_signals))
    weights = np.asarray((a_csr.T @ u_csr).todense()) / np.asarray(a_csr.sum(axis=0)).T
    c = (torch.from_numpy(weights.astype(np.float32)) @ v).numpy().T

    images = CorrelationImages(gpu_compression)
    activity = images.get_std_corr_img_normalizer()
    activity[pixels] = 0
    p = int(np.argmax(activity))
    trace = -np.asarray(u_csr[p] @ v.numpy()).ravel()
    a = torch.sparse_coo_tensor(
        np.stack([np.append(pixels, p), np.append(signal_indices, n_signals)]),
        np.append(values, 1.0).astype(np.float32),
        (n_pixels, n_signals + 1),
    ).coalesce()
    c = np.ascontiguousarray(np.concatenate([c, trace[:, None]], axis=1).astype(np.float32))
    return a, c, p


compression = load_compression(crop_path)
u = compression["u"].coalesce()
v = compression["v"]
n_frames, height, width = compression["shape"]
rank = v.shape[0]
n_pixels = height * width
gpu_compression = CompressionBuffers(crop_path)
cell_size = gpu_compression.cell_size
n_frames_padded = gpu_compression.n_frames_padded
a, c, p = make_signals(compression, gpu_compression)
print(f"{n_frames} frames, one-pixel signal at row {p // width}, column {p % width}")

# the random matrices of the WGSL ring model drawn on the CPU, for masknmf's torch.randn
omegas = []
omega_rng = np.random.default_rng(5)
encode_omega = FluctuatingBaseline._encode_omega


def encode_shared_omega(self, encoder, k, k8, omega, seed):
    if omega is None:
        omega = omega_rng.standard_normal((n_frames, k)).astype(np.float32)
        omegas.append(omega)
    return encode_omega(self, encoder, k, k8, omega, seed)


def shared_randn(*size, device=None, **kwargs):
    omega = omegas.pop(0)
    if omega.shape != tuple(size):
        raise AssertionError(f"masknmf draws {tuple(size)}, the WGSL ring model drew {omega.shape}")
    return torch.from_numpy(omega).to(device)


FluctuatingBaseline._encode_omega = encode_shared_omega


def get_state(demixer: Demixer) -> dict:
    """the WGSL state as masknmf's tensors"""
    signals = demixer.signals
    ring = signals.get_factorized_ring_term()
    if ring is None:
        ring = (np.zeros((rank, 1), dtype=np.float32), np.zeros((1, n_frames), dtype=np.float32))
    s = signals.structures
    ptr = s["group_ptr"].astype(np.int64)
    return {
        "a": signals.get_a(),
        "c": signals.get_c(),
        "ring": ring,
        "background_rank": demixer.background_rank,
        "groups": [s["group_signals"][ptr[g] : ptr[g + 1]].tolist() for g in range(ptr.size - 1)],
    }


def set_state(state: DemixingState, ours: dict):
    """masknmf's state from the WGSL one, a as the CSR tensor masknmf holds, its blocks as masknmf's
    update_hals_scheduler computes them from a and mask_ab, which masknmf no longer reads, a's support"""
    state.a = ours["a"].clone().to_sparse_csr().to(masknmf_device)
    state.c = torch.from_numpy(ours["c"].copy()).to(masknmf_device)
    state.mask_ab = state.a.bool()
    state.factorized_ring_term = tuple(torch.from_numpy(q.copy()).to(masknmf_device) for q in ours["ring"])
    state.background_rank = ours["background_rank"]
    state.update_hals_scheduler()
    state.standard_correlation_image.temporal_demixed = state.c


def relative_difference(x, reference) -> float:
    """max difference relative to the max of the reference"""
    x, reference = (t.cpu() if isinstance(t, torch.Tensor) else t for t in (x, reference))
    x, reference = np.asarray(x, dtype=np.float64), np.asarray(reference, dtype=np.float64)
    return float(np.abs(x - reference).max() / np.abs(reference).max())


probe = np.random.default_rng(1).standard_normal((n_frames, 16))


def ring_term_difference(q, q_ref) -> float:
    """max difference of q0 q1 applied to probe, relative to the max of the reference"""
    x = q[0].astype(np.float64) @ (q[1].astype(np.float64) @ probe)
    ref = q_ref[0].astype(np.float64) @ (q_ref[1].astype(np.float64) @ probe)
    return float(np.abs(x - ref).max() / np.abs(ref).max())


def contribution_difference(c, c_ref, a_ref: torch.Tensor) -> float:
    """max over the signals of ||a_i|| max |c_i - c_ref_i|, relative to the max of ||a_i|| max |c_ref_i|"""
    c, c_ref = (np.asarray(x, dtype=np.float64) for x in (c, c_ref))
    signals = a_ref.indices()[1].numpy()
    norms = np.sqrt(np.bincount(signals, a_ref.values().numpy().astype(np.float64) ** 2, minlength=c_ref.shape[1]))
    return float((norms * np.abs(c - c_ref).max(axis=0)).max() / (norms * np.abs(c_ref).max(axis=0)).max())


def compare(state: DemixingState, ours: dict, iteration: int) -> dict:
    """the WGSL state after an iteration and masknmf's after its loop body. Where the supports of a differ, a is
    compared on the entries of both, and the groups to masknmf's schedule of the WGSL a"""
    masknmf_a = state.a.to_sparse_coo().coalesce().cpu()
    masknmf_ring = tuple(q.cpu().numpy() for q in state.factorized_ring_term)
    same_n = masknmf_a.shape == ours["a"].shape
    same_support = same_n and torch.equal(masknmf_a.indices(), ours["a"].indices())
    same_ring_rank = masknmf_ring[0].shape[1] == ours["ring"][0].shape[1]
    blocks = state.blocks
    a_difference = np.nan
    if same_support:
        a_difference = relative_difference(ours["a"].values(), masknmf_a.values())
    elif same_n:
        with quiet:
            blocks = _compute_hals_schedule(ours["a"], "cpu", frame_batch_size)
        n = ours["a"].shape[1]
        keys = [(x.indices()[0] * n + x.indices()[1]).numpy() for x in (ours["a"], masknmf_a)]
        _, ours_common, masknmf_common = np.intersect1d(*keys, return_indices=True)
        a_difference = relative_difference(
            ours["a"].values().numpy()[ours_common], masknmf_a.values().numpy()[masknmf_common]
        )
    return {
        "iteration": iteration,
        "n_signals": ours["a"].shape[1],
        "same_n_signals": same_n,
        "same_supports": same_support,
        "same_groups": [block.tolist() for block in blocks] == ours["groups"],
        "background_rank": ours["background_rank"],
        "same_background_rank": state.background_rank == ours["background_rank"],
        "ring_rank": ours["ring"][0].shape[1],
        "same_ring_rank": same_ring_rank,
        "a": a_difference,
        "c": contribution_difference(ours["c"], state.c.cpu(), masknmf_a) if same_n else np.nan,
        "ring_term": ring_term_difference(ours["ring"], masknmf_ring) if same_ring_rank else np.nan,
    }


# the compression in float64, for the entries of a in which the supports differ
u64 = sp.csr_matrix((u.values().numpy().astype(np.float64), u.indices().numpy()), shape=(n_pixels, rank))
v64 = v.numpy().astype(np.float64)


def settle_support_differences(state: DemixingState, ours: dict, iteration: int) -> dict:
    """
    The entries of a in only one of the WGSL's and masknmf's after the support update of iteration, settled in
    float64. On the WGSL signals before the mask expansion (those of the last update_residual) with their ring term
    and the robust noise term, value - threshold at the dilated entries of the signal of each entry: from the WGSL
    buffers of expand_masks, from masknmf's residual correlation images of the same signals
    (_evaluate_global_residual_correlation for the new pixels), and in float64 from the residual traces. Settled: the
    WGSL error of value - threshold at each entry is within 2x masknmf's max error over the dilated entries of its
    signal, floored at one float32 spacing of the threshold. masknmf's error at a single entry can be far below its
    typical error, where the errors of the value and of the threshold cancel. The entries are printed with the float64
    value - threshold, the decisions and the errors.
    """
    correlation = demixer._correlation
    kept = correlation._residual_signals
    n = kept.n_signals
    a_kept = kept.get_a()
    c_kept = kept.get_c()
    ring_kept = kept.get_factorized_ring_term()
    fraction = support_threshold[iteration]
    noise = correlation.robust_noise
    keys_wgsl = set(zip(*ours["a"].indices().tolist()))
    keys_masknmf = set(zip(*state.a.to_sparse_coo().coalesce().cpu().indices().tolist()))
    entries = sorted(keys_wgsl ^ keys_masknmf)

    # WGSL: the values of expand_masks at the dilated entries, sorted by (signal, pixel), and the maxima of the supports
    s = kept.structures
    dilated_pixels, dilated_signals, dilated_on_support = dilate_supports(
        s["a_pixels"], np.repeat(np.arange(n), np.diff(s["a_ptr"])), n, (height, width)
    )
    dilated_ptr = np.concatenate([[0], np.cumsum(np.bincount(dilated_signals, minlength=n))])
    values_wgsl = read_buffer(correlation._buffers["dilated_values"], np.float32, (dilated_pixels.size,))
    maxima_wgsl = read_buffer(correlation._signal_maxima, np.float32, (n, 2))[:, 0]

    # masknmf on the same signals
    a_csr = a_kept.to_sparse_csr().to(masknmf_device)
    c_torch = torch.from_numpy(c_kept).to(masknmf_device)
    ring_torch = (None, None) if ring_kept is None else tuple(torch.from_numpy(q).to(masknmf_device) for q in ring_kept)
    with quiet:
        residual = _compute_residual_correlation_image(
            state.spatial_compressed,
            state.temporal_compressed,
            None if ring_kept is None else ring_torch,
            a_csr,
            c_torch,
            (height, width),
            blocks=_compute_hals_schedule(a_csr, masknmf_device, frame_batch_size),
            noise_std=torch.full((n_pixels,), noise, device=masknmf_device),
            frame_batch_size=frame_batch_size,
            device=masknmf_device,
        )
    support = residual.residual_correlation_image_support_values.coalesce().cpu()
    support_signals = support.indices()[1].numpy()
    maxima_masknmf = np.full(n, -np.inf, dtype=np.float32)
    np.maximum.at(maxima_masknmf, support_signals, support.values().numpy())
    # sorted by (signal, pixel), as the dilated entries
    support_keys = support_signals * n_pixels + support.indices()[0].numpy()
    support_order = np.argsort(support_keys)
    support_keys, support_values = support_keys[support_order], support.values().numpy()[support_order]

    # float64: the residual traces at pixels with signal i added back, centered, and their correlations with c_i
    a64 = sp.csr_matrix(
        (a_kept.values().numpy().astype(np.float64), a_kept.indices().numpy()), shape=(n_pixels, n)
    )
    c_bar = c_kept.astype(np.float64) - c_kept.astype(np.float64).mean(axis=0)
    c_norm = np.linalg.norm(c_bar, axis=0)
    c_tilde = np.divide(c_bar, c_norm, out=np.zeros_like(c_bar), where=c_norm > 0)
    ring64 = None if ring_kept is None else tuple(q.astype(np.float64) for q in ring_kept)
    noise_term = n_frames * np.float64(noise) ** 2

    def values64(pixels: np.ndarray, i: int) -> np.ndarray:
        x = np.asarray(u64[pixels] @ v64)
        if ring64 is not None:
            x = x - np.asarray(u64[pixels] @ ring64[0]) @ ring64[1]
        r = x - x.mean(axis=1, keepdims=True) - np.asarray(a64[pixels] @ c_bar.T)
        r += a64[pixels, i].toarray() * c_bar[:, i]
        return r @ c_tilde[:, i] / np.sqrt(np.einsum("pt,pt->p", r, r) + noise_term)

    settled = True
    for p, i in entries:
        # value - threshold at the dilated entries of signal i, in float64, from the WGSL buffers and by masknmf
        signal_entries = slice(dilated_ptr[i], dilated_ptr[i + 1])
        pixels = dilated_pixels[signal_entries]
        on_support = dilated_on_support[signal_entries]
        at = np.searchsorted(pixels, p)
        if at == pixels.size or pixels[at] != p:
            raise AssertionError(f"pixel {p} is not in the dilated support of signal {i}")
        v_float64 = values64(pixels, i)
        max64 = v_float64[on_support].max()
        d_float64 = v_float64 - max64 * fraction
        d_wgsl = values_wgsl[signal_entries] - np.float64(maxima_wgsl[i] * np.float32(fraction))
        v_masknmf = np.empty(pixels.size, dtype=np.float32)
        v_masknmf[on_support] = support_values[np.searchsorted(support_keys, i * n_pixels + pixels[on_support])]
        new_pixels = pixels[~on_support]
        v_masknmf[~on_support] = (
            _evaluate_global_residual_correlation(
                state.spatial_compressed,
                state.temporal_compressed,
                *ring_torch,
                a_csr,
                c_torch,
                residual.residual_correlation_image_normalizer,
                c_torch,
                torch.from_numpy(new_pixels).to(masknmf_device),
                torch.full((new_pixels.size,), i, device=masknmf_device),
            )
            .cpu()
            .numpy()
        )
        d_masknmf = v_masknmf - np.float64(maxima_masknmf[i] * np.float32(fraction))
        errors_wgsl, errors_masknmf = np.abs(d_wgsl - d_float64), np.abs(d_masknmf - d_float64)

        floor = float(np.spacing(np.float32(abs(max64 * fraction))))
        settled &= bool(errors_wgsl[at] <= 2 * max(errors_masknmf.max(), floor))
        kept64 = d_float64[at] >= 0 or (on_support[at] and v_float64[at] == max64)
        print(
            f"  iteration {iteration}, pixel {p}, signal {i} ({'support' if on_support[at] else 'new pixel'}): "
            f"float64 value - threshold {d_float64[at]:.3e}, kept by wgsl {(p, i) in keys_wgsl}, masknmf "
            f"{(p, i) in keys_masknmf}, float64 {kept64}; errors of value - threshold wgsl {errors_wgsl[at]:.2e} "
            f"(max over the signal {errors_wgsl.max():.2e}), masknmf {errors_masknmf[at]:.2e} "
            f"(max {errors_masknmf.max():.2e})"
        )
    return {"differing_entries": len(entries), "settled": settled}


# masknmf's DemixingState from the same signals
pmd = CompressionArray.from_tensors(
    (n_frames, height, width),
    u,
    v,
    compression["mean_img"],
    compression["var_img"],
    spatial_compressed_local_projector=compression["u_local_projector"],
    device=masknmf_device,
)
init = InitializationResults(
    a.to_sparse_csr(), a.bool().coalesce().to_sparse_csr(), torch.from_numpy(c), torch.zeros(n_pixels, 1)
)
quiet = contextlib.redirect_stdout(io.StringIO())
with quiet:
    state = DemixingState(pmd, init, frame_batch_size=frame_batch_size, device=masknmf_device)
    # the start of masknmf's demix, lines 3611-3624
    state.detrender = None
    state.precompute_quantities()
    state.W = RingModel(state.shape[0], state.shape[1], masknmf_defaults["ring_radius"], state.device)
    state.update_hals_scheduler()
    state.initialize_standard_correlation_image()
    state.compute_residual_correlation_image()

# its schedules, lines 3626-3653, for a support_threshold of one value
support_threshold = [masknmf_defaults["support_threshold"]] * maxiter
min_brightness = masknmf_defaults["min_brightness"]
min_brightness_list = [None] * maxiter if min_brightness is None else np.linspace(0, min_brightness, maxiter)
background_enabled = False


def masknmf_iteration(iteration: int):
    """masknmf's loop body, lines 3656-3695"""
    global background_enabled
    d = masknmf_defaults
    state.static_baseline_update()
    if d["ring_model_start_pt"] is not None and iteration >= d["ring_model_start_pt"]:
        background_enabled = True
    if background_enabled:
        state.fluctuating_baseline_update(downsampling_factor=d["background_downsampling_factor"])
    state.spatial_update(plot_en=False)
    state.static_baseline_update()
    state.temporal_update(denoise=False, plot_en=False, c_nonneg=d["c_nonneg"] if iteration < maxiter - 1 else False)
    if d["update_frequency"] and ((iteration + 1) % d["update_frequency"] == 0):
        state.standard_correlation_image.temporal_demixed = state.c
        original_shape = state.a.shape[1]
        state.merge_signals(d["merge_threshold"], d["merge_overlap_threshold"], False)
        if state.a.shape[1] < original_shape:
            state.update_hals_scheduler()
        state.support_update_routine(
            support_threshold[iteration], d["deletion_threshold"], min_brightness=min_brightness_list[iteration]
        )
        state.update_hals_scheduler()


lstsq = torch.linalg.lstsq


def lstsq64(a: torch.Tensor, b: torch.Tensor, **kwargs):
    """torch.linalg.lstsq in float64, its solution in the dtype of a"""
    return types.SimpleNamespace(solution=lstsq(a.double(), b.double(), **kwargs).solution.to(a.dtype))


def masknmf_end_of_loop():
    """the end of masknmf's loop, lines 3707-3720: despeckle_spatial and the refit after it, then reassign_background"""
    d = masknmf_defaults
    if d["max_speckle_size"]:
        state.despeckle_spatial(d["max_speckle_size"], d["speckle_connectivity"], d["speckle_rel_threshold"])
        state.static_baseline_update()
        if background_enabled:
            state.fluctuating_baseline_update(downsampling_factor=d["background_downsampling_factor"])
        state.static_baseline_update()
        state.temporal_update(denoise=False, plot_en=False, c_nonneg=False)
    if state.factorized_ring_term is not None:
        _, c_diff = state.reassign_background_to_signal(max(1, d["ring_radius"] // 2), c_nonneg=False)
        state.factorized_ring_term = state.apply_reassignment_background_term(c_diff)


# the lockstep pass
demixer = Demixer(gpu_compression, compression, frame_batch_size)
signals = SignalBuffers(gpu_compression, a, c, np.zeros(n_pixels, dtype=np.float32), frame_batch_size=frame_batch_size)
passes = demixer.demix(signals, maxiter=maxiter, reassign_background=True)
results = []
start = time.perf_counter()
for iteration in range(maxiter):
    if iteration == 0:
        before = {
            "a": a,
            "c": c,
            "ring": (np.zeros((rank, 1), dtype=np.float32), np.zeros((1, n_frames), dtype=np.float32)),
            "background_rank": None,
        }
    else:
        before = get_state(demixer)
    next(passes)
    set_state(state, before)
    with quiet, mock.patch("torch.randn", shared_randn):
        masknmf_iteration(iteration)
    if omegas:
        raise AssertionError(f"masknmf drew {len(omegas)} random matrices fewer than the WGSL ring model")
    ours = get_state(demixer)
    if iteration == 0:
        # no other footprint has its pixel before the first mask expansion
        one_pixel_deleted = not bool((ours["a"].indices()[0] == p).any())
        print(f"one-pixel signal deleted in the first iteration: {one_pixel_deleted}")
    results.append(compare(state, ours, iteration))
    if results[-1]["same_supports"]:
        results[-1].update({"differing_entries": 0, "settled": True})
    elif results[-1]["same_n_signals"]:
        results[-1].update(settle_support_differences(state, ours, iteration))
    else:
        results[-1].update({"differing_entries": np.nan, "settled": False})
    print(f"{time.perf_counter() - start:.0f} s: {results[-1]}")

# the end of the loop from the state after the last iteration, its supports compared without a settlement; torch's
# cached memory on the GPU freed first, on the A1000 the end of the pass needs it
before = get_state(demixer)
if masknmf_device == "cuda":
    torch.cuda.empty_cache()
if next(passes, None) is not None:
    raise AssertionError("demix yielded more than maxiter iterations")
set_state(state, before)
with quiet, mock.patch("torch.randn", shared_randn), mock.patch("torch.linalg.lstsq", lstsq64):
    masknmf_end_of_loop()
if omegas:
    raise AssertionError(f"masknmf drew {len(omegas)} random matrices fewer than the WGSL ring model")
final = get_state(demixer)
results.append(compare(state, final, "end"))
results[-1].update({"differing_entries": np.nan, "settled": results[-1]["same_supports"]})
print(f"{time.perf_counter() - start:.0f} s: {results[-1]}")

table = pd.DataFrame(results)
print(
    "WGSL demixing loop compared to masknmf's loop body and the end of its loop from the same state: a, c (by "
    "contribution) and the ring term"
)
print("relative to their max")
print(table.to_string(index=False, float_format="%.2e"))
# the supports may differ at entries that the float64 settlement explains
same_columns = [name for name in table.columns if name.startswith("same_") and name != "same_supports"]
loop_passed = (
    same_defaults
    and table[same_columns].all().all()
    and table["settled"].all()
    and (table[["a", "c", "ring_term"]] <= tolerance).all().all()
    and one_pixel_deleted
)

# the outputs of the pass, masknmf's lines 3723-3745 on the same final state
set_state(state, final)
with quiet:
    state.standard_correlation_image.temporal_demixed = state.c
    state.compute_residual_correlation_image()
    background_images = _compute_standard_correlation_image(
        state.spatial_compressed,
        state.factorized_ring_term[0] @ state.factorized_ring_term[1],
        state.c,
        (state.fov_height, state.fov_width),
        pixel_batch_size=state.pixel_batch_size,
        device=state.device,
    )
correlation = demixer._correlation
residual = state.residual_correlation_image
masknmf_support = residual.residual_correlation_image_support_values.coalesce().cpu()
s = demixer.signals.structures
entry_signals = np.repeat(np.arange(demixer.signals.n_signals), np.diff(s["a_ptr"]))
order = np.lexsort((entry_signals, s["a_pixels"]))
same_support_values = torch.equal(masknmf_support.indices(), final["a"].indices())

# the global residual correlation image on the last 3 rows of cells and the row above, as sanity_check_local_correlation
first_row = height - 3 * cell_size - 1
crop_pixels = torch.arange(first_row * width, n_pixels, device=masknmf_device)
q0, q1 = state.factorized_ring_term
with quiet:
    image_masknmf = get_local_correlation_structure(
        torch.index_select(state.spatial_compressed.to_sparse_coo(), 0, crop_pixels).coalesce().to_sparse_csr(),
        state.temporal_compressed,
        (height - first_row, width, n_frames),
        1,
        state.robust_noise_term[first_row:],
        batch_size=10000,
        a=torch.index_select(state.a.to_sparse_coo(), 0, crop_pixels).coalesce(),
        c=state.c,
        fluctuating_background_term1=q0,
        fluctuating_background_term2=q1,
        sign=masknmf_defaults["sign"],
    )[1:]


def normalizer_difference(normalizer: np.ndarray, normalizer_masknmf: torch.Tensor, name: str) -> tuple[float, bool]:
    """the difference, and whether the WGSL normalizer is 0 where masknmf's is"""
    normalizer_masknmf = normalizer_masknmf.cpu().numpy()
    zero = normalizer_masknmf == 0
    zero_where_zero = bool(np.all(normalizer[zero] == 0))
    print(f"{name}: masknmf's 0 at {np.count_nonzero(zero)} pixels, the WGSL one 0 there: {zero_where_zero}")
    return relative_difference(normalizer, normalizer_masknmf), zero_where_zero


resid_normalizer, resid_zero_where_zero = normalizer_difference(
    correlation.get_resid_corr_img_normalizer(),
    residual.residual_correlation_image_normalizer,
    "residual_correlation_image_normalizer",
)
bkgd_normalizer, bkgd_zero_where_zero = normalizer_difference(
    correlation.get_bkgd_corr_img_normalizer(),
    background_images.standard_correlation_image_normalizer,
    "background_correlation_image_normalizer",
)
outputs = pd.DataFrame(
    [
        (
            "residual_correlation_image_mean",
            relative_difference(correlation.get_resid_corr_img_mean(), residual.residual_correlation_image_mean),
        ),
        ("residual_correlation_image_normalizer", resid_normalizer),
        (
            "residual_correlation_image_support_values",
            (
                relative_difference(correlation.get_resid_corr_img_support_values()[order], masknmf_support.values())
                if same_support_values
                else np.nan
            ),
        ),
        (
            "background_correlation_image_mean",
            relative_difference(
                correlation.get_bkgd_corr_img_mean(), background_images.standard_correlation_image_mean
            ),
        ),
        ("background_correlation_image_normalizer", bkgd_normalizer),
        (
            "global residual correlation image, last 3 rows of cells",
            relative_difference(demixer._local_correlation.get_image()[first_row + 1 :], image_masknmf),
        ),
    ],
    columns=["output", "difference"],
)
print(f"end of the pass: supports of the residual images identical: {same_support_values}")
print("differences from masknmf's outputs on the same final state, relative to their max")
print(outputs.to_string(index=False, float_format="%.2e"))

# the deletion of a signal whose trace is 0, at the end of masknmf's temporal_update, lines 3236-3255
deleted_signal = 0
device.queue.write_buffer(
    demixer.signals.buffers["temporal_demixed"],
    4 * deleted_signal * n_frames_padded,
    np.zeros(n_frames_padded, dtype=np.float32),
)
set_state(state, get_state(demixer))
encoder = demixer._new_encoder()
sums = demixer._encode_c_sums(encoder)
demixer._submit(encoder)
deleted = demixer._delete_zero_signals(sums)
temp = torch.squeeze(torch.all(state.c == 0, dim=0)).long()
with quiet:
    if torch.sum(temp):
        state.a, state.c, state.standard_correlation_image, state.mask_ab = delete_comp(
            state.a,
            state.c,
            state.standard_correlation_image,
            state.mask_ab,
            temp,
            "zero c!",
            False,
        )
        state.update_hals_scheduler()
after = get_state(demixer)
masknmf_a = state.a.to_sparse_coo().coalesce().cpu()
zero_c = {
    "deleted": deleted and after["a"].shape[1] == final["a"].shape[1] - 1,
    "a": torch.equal(masknmf_a.indices(), after["a"].indices())
    and np.array_equal(masknmf_a.values().numpy(), after["a"].values().numpy()),
    "c": np.array_equal(state.c.cpu().numpy(), after["c"]),
    "blocks": [block.tolist() for block in state.blocks] == after["groups"],
}
print(f"deletion of a signal with c = 0 identical to masknmf's: {zero_c}")

# a timed pass on all frames, the random matrices drawn on the GPU; torch's memory on the GPU freed first, on the A1000
# it shares the 6 GB with the pass
FluctuatingBaseline._encode_omega = encode_omega
del demixer, signals, gpu_compression, state, pmd, init, residual, background_images, image_masknmf, q0, q1
gc.collect()
if masknmf_device == "cuda":
    torch.cuda.empty_cache()
compression = load_compression(dmr_path)
gpu_compression = CompressionBuffers(dmr_path)
a, c, _ = make_signals(compression, gpu_compression)
# the local correlation image of all frames at once, as masknmf's
demixer = Demixer(gpu_compression, compression, frame_batch_size, window_frames=gpu_compression.n_frames)
signals = SignalBuffers(gpu_compression, a, c, np.zeros(n_pixels, dtype=np.float32), frame_batch_size=frame_batch_size)
times = []
start = time.perf_counter()
for _ in demixer.demix(signals):
    times.append(time.perf_counter() - start)
total = time.perf_counter() - start
iteration_times = np.diff(np.concatenate([[0.0], times]))
print(
    f"timed pass on {compression['shape'][0]} frames: {total:.2f} s, iterations {iteration_times.sum():.2f} s "
    f"(median {np.median(iteration_times) * 1000:.0f} ms, max {iteration_times.max() * 1000:.0f} ms), "
    f"end of the pass {total - times[-1]:.2f} s, {demixer.signals.n_signals} signals"
)

if not (
    loop_passed
    and same_support_values
    and resid_zero_where_zero
    and bkgd_zero_where_zero
    and all(zero_c.values())
):
    raise AssertionError("the WGSL demixing loop differs from masknmf's")
print("passed")
