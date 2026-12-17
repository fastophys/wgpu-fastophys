"""
The steps of a capture (make_kernel_files.py) after the pipeline, for the kernels that the pipeline does not run, on
data of the same crop. With the pipeline, run_pipeline_steps:

- SpMVImage, the frame U V[:, t] by a sparse matrix-vector product (spmv_csr_scalar.wgsl, spmv_csr_vector.wgsl);
- QR and BlockJacobiEigh of the background of the browser version, on rows of V and on their Gram matrix (qr.wgsl,
  jacobi_eigh.wgsl);
- the local correlation image without subgroups (trace_statistics_workgroup.wgsl);
- the bit check of the tuner (count_differences.wgsl), on V and a copy of V with some words changed;
- the kernels of the figures and benchmarks of docs/ on rows of V (gemm_nt_naive.wgsl, gemm_nt_workgroup.wgsl,
  gemm_nt_workgroup_register.wgsl, matvec.wgsl, matvec_coalesced.wgsl), and signal_trace.wgsl on the traces of the
  signals;
- temporal_hals_cumulator.wgsl, which the rows of partial sums of temporal_hals_partials.wgsl replaced, on the inputs
  of the captured temporal_hals dispatch.

Without it, after the pipeline is freed, run_crop_steps:

- the test kernels of the files that only other kernels include (wgsl/reductions_test.wgsl, random_test.wgsl and
  fft_test.wgsl), on a frame of the crop;
- the hardware probes of the tuner (hardware_probes.wgsl), on the frames of the crop as data;
- the compression of the first CROP_STEP_FRAMES frames of the raw crop with a motion corrector, whose correction shifts
  the rows of the frames on the fly:
  with one line of the FFT per workgroup (shift_columns_forward and the other entry points of apply_rigid_shifts.wgsl
  that the pipeline does not run) and with short leaves of the TSQR, so that its tree has nodes (tsqr_nodes,
  tsqr_apply_nodes and tsqr_apply_leaves of block_qr.wgsl).
"""

import numpy as np
import pygfx
import scipy.sparse as sp

from w_fastophys.compress import Compressor, _compressor
from w_fastophys.core import ComputeShader
from w_fastophys.core._gpu import (
    create_buffer,
    create_empty_buffer,
    dispatch_grid,
    load_shader,
    set_constants_and_resources,
)
from w_fastophys.core._linalg import QR, BlockJacobiEigh
from w_fastophys.core._spmv import SpMVImage
from w_fastophys.demix import LocalCorrelationImage
from w_fastophys.demix import _local_correlation
from w_fastophys.motion_correct import PiecewiseRigidMotionCorrector, RigidMotionCorrector, _correction
from w_fastophys.motion_correct._correction import get_twiddles
from w_fastophys.tuning import BitCheck

from replay import compose

# the test kernels of the files that only other kernels include, relative to the repository
TEST_KERNELS = "python/tests/kernels/wgsl"
# the rows of V of the steps of linear algebra and of the figures, at most
MAX_ROWS = 256
# the rows and the columns (frames, a multiple of 4) of the QR, at most
QR_ROWS = 64
QR_COLUMNS = 512
# the frames of a leaf of the TSQR of the compression of the crop steps, at most: QR_MAX_ROWS of the compressor
TSQR_LEAF_ROWS = 64
# the first frames of the crop that the compression of the crop steps compresses: those of the set "ci", which its
# kernels need, and with the set "full" the GPU memory of 6 GB holds them after the pipeline
CROP_STEP_FRAMES = 1000


def submit(encode):
    """records encode(encoder) into a command encoder and submits it"""
    device = pygfx.renderers.wgpu.get_shared().device
    encoder = device.create_command_encoder()
    encode(encoder)
    device.queue.submit([encoder.finish()])


def get_v(pipeline) -> np.ndarray:
    """V of the compression of the pipeline, [rank, n_frames] float32"""
    return np.ascontiguousarray(pipeline.compression[1]["v"].numpy(), dtype=np.float32)


def run_pipeline_steps(pipeline, kept: dict):
    """the steps that use the compression and the signals of the pipeline, and the dispatches kept by the capture"""
    device = pygfx.renderers.wgpu.get_shared().device
    compression, results = pipeline.compression
    v = get_v(pipeline)
    rank, n_frames = v.shape

    u = results["u"].coalesce()
    u_csr = sp.csr_matrix((u.values().numpy(), u.indices().numpy()), shape=tuple(u.shape))
    for mode in ("scalar", "vector"):
        image = SpMVImage(u_csr, v, compression.fov_shape, spmv_mode=mode)
        image.t = n_frames // 2

    # Q of the QR of Y = V[:n_rows, :n_cols]^T, given as x = V[:n_rows, :n_cols]: qr.wgsl stages the columns of a panel
    # in workgroup memory, as long as the sketches of the background model
    n_rows, n_cols = min(rank, QR_ROWS), min(n_frames, QR_COLUMNS)
    qr = QR()
    qr.set_arguments(create_buffer(device, np.ascontiguousarray(v[:n_rows, :n_cols])), n_rows, n_cols, n_cols)
    submit(qr.encode)
    # the eigendecomposition of the Gram matrix of rows of V
    n_rows = min(rank, MAX_ROWS)
    gram = (v[:n_rows].astype(np.float64) @ v[:n_rows].T.astype(np.float64)).astype(np.float32)
    eigh = BlockJacobiEigh()
    values = create_empty_buffer(device, 4 * eigh.max_n_pad)
    vectors = create_empty_buffer(device, 4 * eigh.max_n_pad * eigh.max_n_pad)
    eigh.set_arguments(create_buffer(device, gram), n_rows, n_rows, values, vectors, n_rows)
    submit(eigh.encode)

    get_subgroup_size = _local_correlation.get_subgroup_size
    _local_correlation.get_subgroup_size = lambda: None
    try:
        local_correlation = LocalCorrelationImage(compression)
    finally:
        _local_correlation.get_subgroup_size = get_subgroup_size
    local_correlation.compute(pipeline.demixer._correlation.robust_noise, signals=pipeline.demixer.signals)

    changed = v.copy()
    changed[:, ::7] += 1.0
    BitCheck().count(create_buffer(device, v), create_buffer(device, changed), v.size)

    # out = a b^T of rows of V, [n, k] each, k a multiple of the tiles of the kernels
    n = min(rank // 2, MAX_ROWS) // 64 * 64
    k = n_frames // 64 * 64
    if n > 0 and k > 0:
        a = create_buffer(device, np.ascontiguousarray(v[:n, :k]))
        b = create_buffer(device, np.ascontiguousarray(v[n : 2 * n, :k]))
        out = create_empty_buffer(device, 4 * n * n)
        for kernel, tile in (("gemm_nt_naive", 16), ("gemm_nt_workgroup", 16), ("gemm_nt_workgroup_register", 64)):
            shader = load_shader(f"{kernel}.wgsl")
            set_constants_and_resources(shader, {"M": n, "N": n, "K": k}, {0: a, 1: b, 2: out})
            submit(lambda encoder: shader.encode(encoder, -(-n // tile), -(-n // tile)))
    # c = A v for the first m rows of V and a ramp over the frames: A in rows for matvec.wgsl, in columns for
    # matvec_coalesced.wgsl. m is a multiple of the workgroup size, since the kernels have no bounds check
    wg_size = 64
    m = rank // wg_size * wg_size
    ramp = create_buffer(device, np.linspace(-1.0, 1.0, n_frames, dtype=np.float32))
    for kernel, a in (("matvec", v[:m]), ("matvec_coalesced", v[:m].T)):
        resources = {0: create_buffer(device, np.ascontiguousarray(a)), 1: ramp, 2: create_empty_buffer(device, 4 * m)}
        shader = load_shader(f"{kernel}.wgsl", entry_point="main")
        set_constants_and_resources(shader, {"wg_size": wg_size, "m": m, "n": n_frames}, resources)
        submit(lambda encoder: shader.encode(encoder, m // wg_size))

    signals = pipeline.demixer.signals
    shader = load_shader("signal_trace.wgsl", reductions=True)
    set_constants_and_resources(
        shader,
        {"n_frames": n_frames, "n_frames_padded": compression.n_frames_padded},
        {
            0: signals.buffers["temporal_demixed"],
            1: create_empty_buffer(device, 4 * 3 * n_frames),
            2: create_empty_buffer(device, 16),
        },
    )
    shader.set_uniform(3, np.array([0, 0], dtype=np.uint32))
    submit(lambda encoder: shader.encode(encoder, 1))

    hals = kept.get("temporal_hals.temporal_hals")
    if hals is not None:
        run_temporal_hals_cumulator(hals, n_frames)


def run_temporal_hals_cumulator(hals, n_frames: int):
    """
    temporal_hals_cumulator.wgsl on the inputs of a dispatch of temporal_hals.wgsl: the partial rows of each signal,
    gathered one after the other, in one chunk of all frames, the ring term in the cumulator and atb
    """
    device = pygfx.renderers.wgpu.get_shared().device
    bindings = {binding.name: binding.before for binding in hals.bindings.values()}
    pointers = bindings["signal_partial_ptr"].astype(np.uint32)
    # the n_signals + 1 pointers, then zeros up to 16 bytes (create_empty_buffer): the last nonzero one is the end of
    # the partial rows of the last signal
    n_signals = int(np.flatnonzero(pointers)[-1])
    pointers = pointers[: n_signals + 1]
    ring_term = bindings["ring_term"]
    n_frames_padded = hals.constants["n_frames_padded"]
    # the rows of the buffer of the partial rows, which can hold more (check_buffer_size)
    values = bindings["partial"]
    rows = values[: values.size // n_frames_padded * n_frames_padded].reshape(-1, n_frames_padded)
    partial = np.ascontiguousarray(rows[bindings["signal_partials"][: pointers[-1]]])
    size4 = n_frames_padded // 4
    shader = load_shader("temporal_hals_cumulator.wgsl")
    set_constants_and_resources(
        shader,
        {"n_frames": n_frames, "n_frames_padded": n_frames_padded},
        {
            1: create_buffer(device, pointers),
            2: create_buffer(device, partial),
            3: create_buffer(device, np.ascontiguousarray(bindings["atb"][:n_signals])),
            4: create_buffer(device, np.ascontiguousarray(ring_term[: n_signals * n_frames_padded])),
        },
    )
    shader.set_uniform(0, np.array([0, size4], dtype=np.uint32))
    submit(lambda encoder: shader.encode(encoder, -(-size4 // 64), n_signals))


def load_test_kernel(capture, file: str, entry_point: str, before=(), after=()) -> ComputeShader:
    """
    the test kernel file of TEST_KERNELS with the files of kernels/ before and after it, registered in capture, which
    finds it in no file of kernels/
    """
    composition = [*before, f"{TEST_KERNELS}/{file}", *after]
    code = compose({"file": f"{TEST_KERNELS}/{file}", "composition": composition})
    capture.register(code, f"{TEST_KERNELS}/{file}", composition)
    return ComputeShader(code, entry_point=entry_point, label=entry_point)


def run_crop_steps(movie, frames: np.ndarray, capture):
    """the steps that use only the crop, after the pipeline is freed; capture registers the test kernels"""
    device = pygfx.renderers.wgpu.get_shared().device
    frame = np.ascontiguousarray(frames[frames.shape[0] // 2], dtype=np.float32)
    height, width = frame.shape

    shader = load_test_kernel(capture, "reductions_test.wgsl", "row_reductions", before=["reductions.wgsl"])
    outputs = {1: create_empty_buffer(device, 4 * height), 2: create_empty_buffer(device, 4 * height)}
    set_constants_and_resources(shader, {"n_cols": width}, {0: create_buffer(device, frame), **outputs})
    submit(lambda encoder: shader.encode(encoder, height))

    shader = load_test_kernel(capture, "random_test.wgsl", "standard_normals", before=["random.wgsl"])
    set_constants_and_resources(shader, {"n": frame.size, "seed": 0}, {0: create_empty_buffer(device, 4 * frame.size)})
    submit(lambda encoder: shader.encode(encoder, *dispatch_grid(-(-frame.size // 256))))

    shader = load_test_kernel(capture, "fft_test.wgsl", "transform_rows", after=["fft.wgsl"])
    rows = np.zeros((height, width, 2), dtype=np.float32)
    rows[..., 0] = frame
    set_constants_and_resources(
        shader,
        {"n": width},
        {
            0: create_buffer(device, rows),
            1: create_buffer(device, get_twiddles(width)),
            2: create_empty_buffer(device, rows.nbytes),
        },
    )
    submit(lambda encoder: shader.encode(encoder, height))

    # read_sweep reads a power of two of vec4s of the frames, occupy holds 1,024 floats of workgroup memory
    data = np.ascontiguousarray(frames[: max(1, (1 << 22) // frame.size)], dtype=np.float32).reshape(-1)
    n4 = 1 << int(np.log2(data.size // 4))
    out = create_empty_buffer(device, 4 * 256 * 64)
    shader = load_shader("hardware_probes.wgsl", entry_point="read_sweep")
    constants = {"n4": n4, "reads": 16, "stride4": int(n4 * 0.6180339887) | 1}
    set_constants_and_resources(shader, constants, {0: create_buffer(device, data[: 4 * n4]), 1: out})
    submit(lambda encoder: shader.encode(encoder, 64))
    shader = load_shader("hardware_probes.wgsl", entry_point="occupy")
    set_constants_and_resources(shader, {"n_floats": 1024, "iterations": 100}, {1: out})
    submit(lambda encoder: shader.encode(encoder, 64))

    # the compression of the first frames of the raw crop with a motion corrector: with leaves of the TSQR of
    # TSQR_LEAF_ROWS frames, so that its tree has nodes (tsqr_nodes, tsqr_apply_nodes and tsqr_apply_leaves), and
    # with one line of the FFT per workgroup, as on devices whose workgroup memory holds only one (the forward and
    # inverse entry points of apply_rigid_shifts.wgsl)
    corrector = RigidMotionCorrector() if movie.pipeline == "two-photon" else PiecewiseRigidMotionCorrector()
    max_rows = _compressor.QR_MAX_ROWS
    get_fitting_constant = _correction.get_fitting_constant

    def get_one_line(filename: str, constants: dict, name: str, values):
        return 1 if name == "lines" else get_fitting_constant(filename, constants, name, values)

    _compressor.QR_MAX_ROWS = TSQR_LEAF_ROWS
    _correction.get_fitting_constant = get_one_line
    try:
        Compressor().compress(frames[:CROP_STEP_FRAMES], seed=0, motion_corrector=corrector)
    finally:
        _compressor.QR_MAX_ROWS = max_rows
        _correction.get_fitting_constant = get_fitting_constant
