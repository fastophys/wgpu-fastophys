"""
The tuner of the kernel config of the adapter (core/_kernel_config.py). For each parameter, it runs the kernels of its
candidate values on generated data, measures their GPU time with timestamp queries, and compares their outputs bit for
bit with those of the default value. It keeps the fastest candidate with equal bits, so that the results do not depend
on the tuning. It also measures hardware values that WebGPU does not give (hardware_probes.wgsl): the workgroups that
run at the same time, the L2 size and the read bandwidth. select_adapter runs it once per adapter.
"""

import statistics
import time
from collections.abc import Callable
from dataclasses import replace

import numpy as np
import pygfx
import torch
import wgpu
from masknmf.motion_correction import rigid_strategy
from masknmf.motion_correction.rigid_strategy import RigidRegistrationArray

from .core._gpu import (
    create_buffer,
    create_empty_buffer,
    dispatch_grid,
    get_fitting_constant,
    get_subgroup_size,
    load_shader,
    read_buffer,
    record_kernel_files,
    round_up,
    set_constants_and_resources,
)
from .core._gemm import GEMM, GEMMNN, Gram
from .core._detrend import MAX_ENVELOPE_BYTES, SplineDetrender
from .core._kernel_config import (
    MOTION_CORRECTION_DEFAULTS,
    KernelConfig,
    TunedSegment,
    get_kernel_hash,
    set_kernel_config,
)
from .core._roofline import time_compute_passes
from .core._tiles import get_tiled_width
from .motion_correct._correction import MotionCorrection
from .motion_correct._correctors import SINC_MARGIN, PiecewiseRigidMotionCorrector, RigidMotionCorrector
from .compress._buffers import CompressionBuffers
from .compress._compressor import BlockData, Compressor, get_sketch_chunks
from .core._shader import ComputeShader
from .demix._background import ring_wgsl
from .demix._local_correlation import LocalCorrelationImage

# the grid of maximin.wgsl: the windows in tiles, of the compression, are 40 s, and in rows, of the demixing, 20 s, for
# 10, 20 and 40 Hz, each with the Gaussian of its frame rate. The frame counts, and the segment lengths besides the
# default, bounded by the workgroup memory of the device. The fastest lengths for 12000 and 30000 frames, taken by
# get_segment_frames for other frame counts, cost a mean 0 to 0.3% and at most 3.8% more time of maximin.wgsl for 2000
# and 6000 frames on the Radeon 780M, the RTX A1000 and the RTX 3080 than the fastest for each frame count
MAXIMIN_WINDOWS = {True: ((401, 10.0), (801, 20.0), (1601, 40.0)), False: ((201, 10.0), (401, 20.0), (801, 40.0))}
MAXIMIN_FRAME_COUNTS = (12000, 30000)
MAXIMIN_SEGMENTS = (1024, 1536, 2048, 3072, 4096)
# rounds of the timings of maximin.wgsl, each times every candidate of a grid point once, so that a change of the GPU
# clocks affects all of them; the median time of a candidate is its time (see N_RUNS)
N_ROUNDS = 3
# the width of the movie of the traces in tiles
TILED_WIDTH = 512
# the traces of a measurement of the detrender, a batch of encode divided by this: the number of traces of a batch
# changes the fastest segment length, as it changes how many workgroups run at the same time
BATCH_DIVISOR = 1
# the frames of the other kernels and the rows of the Gram matrices
FRAMES = 12000
# the detrender of tune_detrender_variants: the demixing detrender of a long one-photon movie, 23,711 frames at 10 Hz, a
# knot every 10 s (rank 248), a window of 15 s
VARIANT_FRAMES = 23711
VARIANT_DETRENDER = {"num_knots": 244, "window": 150, "sigma": 3.0, "edge_mode": "line"}
GRAM_ROWS = (128, 192, 256, 320, 352)
# the blocks of tune_block_products, a row of blocks of 32 x 32 pixels every 16 pixels, as many as a batch of the
# browser's compressor (DECOMPOSITION_BLOCKS of compressor.js)
PRODUCT_BLOCKS = 16
# the kernels of the Gram matrices: gram.wgsl, and its variant for GPUs where the bits of gram.wgsl differ from
# those of the GEMM, gram_loop.wgsl, with the steps of a chunk as a loop (gram.wgsl gave wrong sums on an Apple M4)
GRAM_KERNELS = ("gram.wgsl", "gram_loop.wgsl")
# the ring term: signals, ring rank, frames
RING_TERM_SHAPE = (256, 240, FRAMES)
# the tiles of the ring kernel of the background (ring_wgsl), (columns, rows), the default first, whose output is the
# reference; timed on RING_IMAGES images of 512 x 512 pixels with the default ring radius of the demixing
RING_TILES = ((64, 16), (64, 8), (64, 4), (64, 2), (32, 8), (32, 4), (32, 2), (32, 1), (128, 2))
RING_IMAGES = 32
RING_RADIUS = 10
# the FFT lengths at which the tuner measures the parameters of the motion correction kernels, those of the patches of
# patch_peaks, and the pixels of the frames of a measurement, as many frames of each length as hold them
MOTION_CORRECTION_LENGTHS = (64, 128, 256, 512, 1024, 2048)
PATCH_LENGTHS = (64, 128, 256)
MOTION_CORRECTION_PIXELS = 2**22
# the candidates of each parameter of MOTION_CORRECTION_DEFAULTS besides its default, and the labels of the kernels
# whose times it changes
MOTION_CORRECTION_CANDIDATES = {
    "real_fft_rows_workgroup": ((64, 256), ("real_fft_rows",)),
    "fft_columns_workgroup": ((64, 128, 512), ("fft_columns", "ifft_columns")),
    "subpixel_sums_workgroup": ((128, 256), ("subpixel_sums",)),
    "subpixel_chunk": ((32, 128), ("subpixel_sums", "subpixel_step")),
    "shift_rows_workgroup": ((128, 512), ("shift_rows",)),
    "patch_peaks_workgroup": ((32, 128), ("patch_peaks",)),
}
# timed runs of a candidate after the run that compiles it, their median time is its time: the browser version's
# WebKit 27.2 on an Apple M4 sometimes read a compute pass far shorter than it ran, which the least of two times kept
N_RUNS = 3
# compute passes of one timing at most
MAX_PASSES = 512


class GPUTimer:
    """
    the GPU times of the compute passes that a function encodes, by label, with timestamp queries
    (time_compute_passes), or without the feature timestamp-query the time until the queue is done, under the empty
    label
    """

    def __init__(self):
        self._device = pygfx.renderers.wgpu.get_shared().device
        self.timestamps = "timestamp-query" in self._device.features
        self._probe = create_empty_buffer(self._device, 16)

    def time(self, encode: Callable[[wgpu.GPUCommandEncoder], None]) -> dict[str, float]:
        """ms of the compute passes that encode records, summed by label"""
        if self.timestamps:
            # floats, so that yaml can store them
            times = {label: float(ms) for label, ms in time_compute_passes(encode, MAX_PASSES)[0].items()}
            if not times or any(ms > 0 for ms in times.values()):
                return times
            # timestamps of 0, as wgpu-native gave on an Apple M4: the time until the queue is done from now on
            self.timestamps = False
        encoder = self._device.create_command_encoder()
        encode(encoder)
        start = time.perf_counter()
        self._device.queue.submit([encoder.finish()])
        self._device.queue.read_buffer(self._probe)
        return {"": 1000 * (time.perf_counter() - start)}

    def time_runs(self, encode: Callable[[wgpu.GPUCommandEncoder], None]) -> dict[str, float]:
        """the median ms by label of N_RUNS timings of encode, after one that compiles its kernels"""
        runs = [self.time(encode) for _ in range(N_RUNS + 1)][1:]
        return {label: statistics.median(run[label] for run in runs) for label in runs[0]}


def sum_labels(times: dict[str, float], prefixes: tuple[str, ...] = ("",)) -> float:
    """the ms of the labels of times that start with one of prefixes, the total of a timing without timestamps"""
    if "" in times:
        return times[""]
    return sum(ms for label, ms in times.items() if label.startswith(prefixes))


class BitCheck:
    """counts the 32-bit words that differ between two buffers on the GPU (count_differences.wgsl)"""

    def __init__(self):
        self._device = pygfx.renderers.wgpu.get_shared().device
        self._shader = load_shader("count_differences.wgsl")
        self._count = create_empty_buffer(self._device, 16)

    def count(self, a: wgpu.GPUBuffer, b: wgpu.GPUBuffer, n_words: int) -> int:
        self._device.queue.write_buffer(self._count, 0, np.zeros(4, dtype=np.uint32))
        set_constants_and_resources(self._shader, {"n": n_words}, {0: a, 1: b, 2: self._count})
        encoder = self._device.create_command_encoder()
        self._shader.encode(encoder, *dispatch_grid(-(-n_words // 256)))
        self._device.queue.submit([encoder.finish()])
        return int(read_buffer(self._count, np.uint32, (1,))[0])


def generate_normal(n_values: int, seed: int) -> wgpu.GPUBuffer:
    """a buffer of n_values standard normal floats or more, drawn on the GPU (normal.wgsl)"""
    device = pygfx.renderers.wgpu.get_shared().device
    n_cols = 4096
    n_rows = -(-n_values // n_cols)
    out = create_empty_buffer(device, 4 * n_rows * n_cols)
    shader = load_shader("normal.wgsl", random=True)
    constants = {"n_rows": n_rows, "n_cols": n_cols, "n_used": n_rows, "n_cols_used": n_cols}
    set_constants_and_resources(shader, constants, {0: out})
    shader.set_uniform(1, np.array([seed], dtype=np.uint32))
    encoder = device.create_command_encoder()
    shader.encode(encoder, *dispatch_grid(-(-n_rows * n_cols // 256)))
    device.queue.submit([encoder.finish()])
    return out


def copy_buffer(source: wgpu.GPUBuffer) -> wgpu.GPUBuffer:
    """a copy of source on the GPU"""
    device = pygfx.renderers.wgpu.get_shared().device
    out = create_empty_buffer(device, source.size)
    encoder = device.create_command_encoder()
    encoder.copy_buffer_to_buffer(source, 0, out, 0, source.size)
    device.queue.submit([encoder.finish()])
    return out


def get_fastest(times: dict, differ: list) -> object:
    """the candidate with the least ms in times of those not in differ, the first of equal times"""
    return min((candidate for candidate in times if candidate not in differ), key=lambda candidate: times[candidate])


def tune_maximin(timer: GPUTimer, bits: BitCheck) -> tuple[tuple[TunedSegment, ...], list[dict]]:
    """
    the fastest segment length of maximin.wgsl for each layout, window and frame count of the grid, on a part of a
    batch of traces, whose envelope is bitwise equal to that of the default length
    """
    device = pygfx.renderers.wgpu.get_shared().device
    segments, measurements = [], []
    for n_frames in MAXIMIN_FRAME_COUNTS:
        n_frames_padded = round_up(n_frames, 4)
        for tiled in (False, True):
            n_traces = MAX_ENVELOPE_BYTES // (4 * n_frames_padded) // BATCH_DIVISOR
            width, n_values = None, n_traces * n_frames_padded
            if tiled:
                width = TILED_WIDTH
                n_traces = n_traces // width * width
                n_values = n_traces // width * get_tiled_width(width) * n_frames
            traces = generate_normal(n_values, n_frames)
            reference = create_empty_buffer(device, 4 * n_traces * n_frames_padded)
            for window, frame_rate in MAXIMIN_WINDOWS[tiled]:
                # a detrender per segment length, the default first, whose envelope is the reference
                detrenders = {}
                for candidate in (None, *MAXIMIN_SEGMENTS):
                    segment = () if candidate is None else (TunedSegment(tiled, window, n_frames, candidate),)
                    set_kernel_config(KernelConfig(maximin_segments=segment))
                    detrender = SplineDetrender(n_frames, num_knots=1, window=window, sigma=max(2.0, 0.3 * frame_rate))
                    detrenders.setdefault(detrender.get_segment_frames(tiled), detrender)
                # the times of each length in the rounds, then their median
                runs, differ = {length: [] for length in detrenders}, []
                for round_index in range(N_ROUNDS):
                    for length, detrender in detrenders.items():
                        ms = sum_labels(timer.time(lambda e: detrender.encode_maximin(e, traces, n_traces, width)))
                        runs[length].append(ms)
                        if round_index == 0 and length == next(iter(detrenders)):
                            encoder = device.create_command_encoder()
                            encoder.copy_buffer_to_buffer(detrender.envelope, 0, reference, 0, reference.size)
                            device.queue.submit([encoder.finish()])
                        elif round_index == 0 and bits.count(detrender.envelope, reference, reference.size // 4) > 0:
                            differ.append(length)
                        # frees the envelope, a later round creates it again
                        detrender.destroy()
                times = {length: statistics.median(ms) for length, ms in runs.items()}
                fastest = get_fastest(times, differ)
                segments.append(TunedSegment(tiled, window, n_frames, fastest))
                measurements.append(
                    {"tiled": tiled, "window": window, "n_frames": n_frames, "times": times, "differ": differ}
                )
            traces.destroy()
            reference.destroy()
    return tuple(segments), measurements


def tune_detrender_variants(timer: GPUTimer, bits: BitCheck) -> tuple[int, dict]:
    """
    the traces per invocation of the subtraction of the trends of traces in rows, the faster of the two with traces and
    coefficients bitwise equal to those of the default, on the traces of one submission of VARIANT_DETRENDER
    (SplineDetrender.get_submission_traces)
    """
    device = pygfx.renderers.wgpu.get_shared().device
    n_frames_padded = round_up(VARIANT_FRAMES, 4)
    set_kernel_config(KernelConfig())
    n_traces = SplineDetrender(VARIANT_FRAMES, **VARIANT_DETRENDER).get_submission_traces()
    source = generate_normal(n_traces * n_frames_padded, 1)
    traces = create_empty_buffer(device, source.size)
    candidates = {
        "default": KernelConfig(),
        "4 traces per invocation": KernelConfig(subtract_trend_traces_per_invocation=4),
    }
    times, outputs = {}, {}
    for name, config in candidates.items():
        set_kernel_config(config)
        detrender = SplineDetrender(VARIANT_FRAMES, **VARIANT_DETRENDER)
        coefficients = create_empty_buffer(device, 4 * n_traces * round_up(detrender.spline_rank, 4))

        def encode(encoder: wgpu.GPUCommandEncoder):
            encoder.copy_buffer_to_buffer(source, 0, traces, 0, source.size)
            detrender.encode(encoder, traces, n_traces, coefficients=coefficients)

        label_times = timer.time_runs(encode)
        times[name] = {"subtract": sum_labels(label_times, ("subtract_trend",))}
        outputs[name] = (copy_buffer(traces), coefficients)
        detrender.destroy()
    differ = [
        name
        for name in candidates
        if any(bits.count(a, b, a.size // 4) for a, b in zip(outputs[name], outputs["default"]))
    ]
    for buffers in outputs.values():
        for buffer in buffers:
            buffer.destroy()
    source.destroy()
    traces.destroy()
    rows = "4 traces per invocation" not in differ
    rows = rows and times["4 traces per invocation"]["subtract"] < times["default"]["subtract"]
    return 4 if rows else 1, {"times": times, "differ": differ}


def tune_gram(timer: GPUTimer, bits: BitCheck) -> tuple[int, dict[str, str], dict]:
    """
    the kernel of the Gram matrices and the invocations of its workgroups at most: the first of GRAM_KERNELS whose bits
    equal those of the GEMM for each Gram matrix of GRAM_ROWS that the device takes, and the invocations of the largest
    one that it computes faster than the GEMM, 0 if none or if the bits of each kernel differ. Returns the invocations,
    the shaders (the entry of gram_loop.wgsl if it is the kernel) and the measurements
    """
    device = pygfx.renderers.wgpu.get_shared().device
    x = generate_normal(max(GRAM_ROWS) * FRAMES, 2)
    times, differ = {}, {kernel: [] for kernel in GRAM_KERNELS}

    def kernel_shaders(kernel: str) -> dict[str, str]:
        return {} if kernel == "gram.wgsl" else {"gram.wgsl": kernel}

    for n_rows in GRAM_ROWS:
        # gram.wgsl up to the device limit, which the default config does not use
        set_kernel_config(KernelConfig(gram_max_invocations=None))
        if not Gram.supports(n_rows):
            continue
        gemm_out = create_empty_buffer(device, 4 * n_rows * n_rows)
        gemm = GEMM("tune")
        gemm.set_arguments(x, x, gemm_out, n_rows, n_rows, FRAMES)
        times[n_rows] = {"gemm": sum_labels(timer.time_runs(gemm.encode))}
        for kernel in GRAM_KERNELS:
            set_kernel_config(KernelConfig(gram_max_invocations=None, shaders=kernel_shaders(kernel)))
            gram_out = create_empty_buffer(device, 4 * n_rows * n_rows)
            gram = Gram("tune")
            gram.set_arguments(x, gram_out, n_rows, FRAMES)
            times[n_rows][kernel] = sum_labels(timer.time_runs(gram.encode))
            if bits.count(gram_out, gemm_out, n_rows * n_rows) > 0:
                differ[kernel].append(n_rows)
            gram_out.destroy()
        gemm_out.destroy()
    x.destroy()
    kernel = next((candidate for candidate in GRAM_KERNELS if not differ[candidate]), None)
    max_invocations = 0
    for n_rows, row_times in times.items():
        if kernel is not None and row_times[kernel] < row_times["gemm"]:
            max_invocations = max(max_invocations, Gram.get_workgroup_size(n_rows))
    shaders = {} if kernel is None else kernel_shaders(kernel)
    return max_invocations, shaders, {"times": times, "differ": differ, "kernel": kernel}


def tune_block_products(timer: GPUTimer, bits: BitCheck) -> tuple[bool, bool, dict]:
    """
    whether block_sketch and block_projection of block_products.wgsl load the words of the next step of frames or of
    the next row of a block during the products of the current one (block_sketch_prefetch, block_projection_prefetch):
    for each kernel the faster of the two with outputs bitwise equal to those of the default, on a row of PRODUCT_BLOCKS
    blocks of a movie of random int16 values of FRAMES frames, with the most columns, 7 vec4s
    """
    device = pygfx.renderers.wgpu.get_shared().device
    set_kernel_config(KernelConfig())
    width = 16 * (PRODUCT_BLOCKS + 1)
    n_frames_padded = round_up(FRAMES, 4)
    compressor = Compressor()
    compressor._set_movie_shape(FRAMES, (32, width))
    # random bits as the int16 values of the movie in tiles, two per word
    words = generate_normal(32 * get_tiled_width(width) * FRAMES // 2, 4)
    offsets = 16 * np.arange(PRODUCT_BLOCKS, dtype=np.uint32)
    data = BlockData(
        PRODUCT_BLOCKS,
        False,
        create_buffer(device, offsets),
        compressor._create_sketch_dispatches(get_sketch_chunks(offsets, width, (32, 32), False)),
        [words],
        create_buffer(device, np.zeros(32 * width, dtype=np.float32)),
        create_buffer(device, np.ones(32 * width, dtype=np.float32)),
        width,
        32,
        int16_values=True,
    )
    # the parameter of each kernel, its w and the values of its output: the sketches of the pixels, the projections of
    # the frames
    kernels = {
        "block_sketch": (
            "block_sketch_prefetch",
            generate_normal(PRODUCT_BLOCKS * 28 * n_frames_padded, 5),
            PRODUCT_BLOCKS * 1024 * 28,
        ),
        "block_projection": (
            "block_projection_prefetch",
            generate_normal(PRODUCT_BLOCKS * 1024 * 28, 6),
            PRODUCT_BLOCKS * 28 * n_frames_padded,
        ),
    }
    prefetch, measurements = {}, {}
    for kernel, (parameter, w, n_out) in kernels.items():
        candidates = {"default": KernelConfig(), "no prefetch": KernelConfig(**{parameter: False})}
        times, outputs = {}, {}
        for name, config in candidates.items():
            set_kernel_config(config)
            out = create_empty_buffer(device, 4 * n_out)

            def encode(encoder: wgpu.GPUCommandEncoder):
                compressor._encode_block_products(encoder, kernel, name, data, w, 7, out)

            times[name] = sum_labels(timer.time_runs(encode))
            outputs[name] = out
        differ = [name for name in candidates if bits.count(outputs[name], outputs["default"], n_out) > 0]
        for buffer in (*outputs.values(), w):
            buffer.destroy()
        prefetch[kernel] = "no prefetch" in differ or times["default"] <= times["no prefetch"]
        measurements[kernel] = {"times": times, "differ": differ}
    words.destroy()
    compressor.destroy()
    set_kernel_config(KernelConfig())
    return prefetch["block_sketch"], prefetch["block_projection"], measurements


def tune_ring_term(timer: GPUTimer, bits: BitCheck) -> tuple[str | None, dict]:
    """
    with subgroups of 64, gemm_nn.wgsl or gemm_nt.wgsl for the ring term of HALS, the faster with equal bits, None
    without subgroups of 64, where only gemm_nt.wgsl runs it
    """
    if get_subgroup_size() != 64:
        return None, {}
    device = pygfx.renderers.wgpu.get_shared().device
    set_kernel_config(KernelConfig())
    m, k, n = RING_TERM_SHAPE
    rng = np.random.default_rng(3)
    b = rng.standard_normal((k, n), dtype=np.float32)
    a, b_nn, b_nt = (create_buffer(device, x) for x in (rng.standard_normal((m, k), dtype=np.float32), b, b.T.copy()))
    out_nn, out_nt = create_empty_buffer(device, 4 * m * n), create_empty_buffer(device, 4 * m * n)
    gemm_nn, gemm_nt = GEMMNN("tune"), GEMM("tune")
    gemm_nn.set_arguments(a, b_nn, out_nn, m, n, k)
    gemm_nt.set_arguments(a, b_nt, out_nt, m, n, k)
    times = {
        "gemm_nn": sum_labels(timer.time_runs(gemm_nn.encode)),
        "gemm_nt": sum_labels(timer.time_runs(gemm_nt.encode)),
    }
    differ = bits.count(out_nn, out_nt, m * n) > 0
    for buffer in (a, b_nn, b_nt, out_nn, out_nt):
        buffer.destroy()
    kernel = None if differ or times["gemm_nn"] <= times["gemm_nt"] else "gemm_nt"
    return kernel, {"times": times, "differ": ["gemm_nt"] if differ else []}


def tune_ring(timer: GPUTimer, bits: BitCheck) -> tuple[tuple[int, int], dict]:
    """
    the tile of the ring kernel of the background (ring_wgsl), (columns, rows): the fastest of RING_TILES whose output
    has the bits of the default's, on RING_IMAGES images of normal values. Each pixel adds its taps in the same order
    for every tile, so the bits differ only where a GPU gets that wrong. Returns the tile and the measurements
    """
    device = pygfx.renderers.wgpu.get_shared().device
    limits = device.limits
    height = width = 512
    n_values = RING_IMAGES * height * width
    x = generate_normal(n_values, 8)
    reference, wx = create_empty_buffer(device, 4 * n_values), create_empty_buffer(device, 4 * n_values)
    times, differ = {}, []
    for i, tile in enumerate(RING_TILES):
        if tile[0] > min(limits["max-compute-workgroup-size-x"], limits["max-compute-invocations-per-workgroup"]):
            continue
        name = f"{tile[0]}x{tile[1]}"
        shader = ComputeShader(ring_wgsl(RING_RADIUS, tile), entry_point="ring", label="ring")
        out = reference if i == 0 else wx
        set_constants_and_resources(shader, {"height": height, "width": width}, {0: x, 1: out})
        grid = (-(-width // tile[0]), -(-height // tile[1]), RING_IMAGES)
        times[name] = sum_labels(timer.time_runs(lambda e: shader.encode(e, *grid)))
        if i > 0 and bits.count(wx, reference, n_values) > 0:
            differ.append(name)
    for buffer in (x, reference, wx):
        buffer.destroy()
    fastest = min((name for name in times if name not in differ), key=lambda name: times[name])
    return (int(fastest.split("x")[0]), int(fastest.split("x")[1])), {"times": times, "differ": differ, "tile": fastest}


def make_compression(
    height: int = 256, width: int = 256, n_frames: int = 6000, block: int = 32, n_block_cols: int = 4
) -> dict:
    """
    the compression results of a random U whose columns lie in blocks of block x block pixels that overlap by half a
    block, n_block_cols columns per block, as the compressor's, so that the cells have block / 2 pixels per side, and of
    a random V
    """
    rng = np.random.default_rng(4)
    rows, cols = [], []
    for by in range(0, height - block + 1, block // 2):
        for bx in range(0, width - block + 1, block // 2):
            pixels = ((by + np.arange(block))[:, None] * width + bx + np.arange(block)).ravel()
            for _ in range(n_block_cols):
                rows.append(pixels)
                cols.append(np.full(pixels.size, len(cols)))
    rank = len(cols)
    indices = torch.from_numpy(np.stack([np.concatenate(rows), np.concatenate(cols)]).astype(np.int64))
    values = torch.from_numpy(rng.standard_normal(indices.shape[1], dtype=np.float32))
    return {
        "shape": (n_frames, height, width),
        "u": torch.sparse_coo_tensor(indices, values, (height * width, rank)),
        "u_local_projector": torch.sparse_coo_tensor(indices, values, (height * width, rank)),
        "v": torch.from_numpy(rng.standard_normal((rank, n_frames), dtype=np.float32)),
        "mean_img": torch.zeros(height, width),
        "var_img": torch.ones(height, width),
    }


class RecordingLocalCorrelationImage(LocalCorrelationImage):
    """a LocalCorrelationImage whose compute records into encoder instead of a command encoder of its own"""

    encoder: wgpu.GPUCommandEncoder | None = None

    def _new_encoder(self) -> wgpu.GPUCommandEncoder:
        return self.encoder

    def _submit(self, encoder: wgpu.GPUCommandEncoder):
        pass


def tune_shader_variants(timer: GPUTimer, bits: BitCheck) -> tuple[dict, dict]:
    """
    the variants of cell_spmm_t.wgsl and of the trace statistics of the local correlation image, each where it is
    faster than the original with equal bits, on a random compression of 256 x 256 pixels
    """
    device = pygfx.renderers.wgpu.get_shared().device
    set_kernel_config(KernelConfig())
    comp = CompressionBuffers(make_compression())
    shaders, measurements = {}, {}

    # cell_spmm_t: the projection of 256 rows of x [256, n_pixels] onto the tiles of U, as _filters.py
    n_j = 256
    height, width = comp.fov_shape
    x = generate_normal(n_j * height * width, 5)
    ones = create_buffer(device, np.ones(height * width, dtype=np.float32))
    tiles = comp.spatial_compressed
    n_tile_cols = comp.get_cell_structure()[1].size
    outputs, times = {}, {}
    for original, variant in (("cell_spmm_t.wgsl", None), ("cell_spmm_t.wgsl", "cell_spmm_t_unrolled.wgsl")):
        set_kernel_config(KernelConfig(shaders={} if variant is None else {original: variant}))
        shader = load_shader(original)
        partial = create_empty_buffer(device, 4 * n_tile_cols * n_j)
        set_constants_and_resources(
            shader,
            {"cell_size": comp.cell_size, "n_cells_x": comp.n_cells[1], "n_cells_y": comp.n_cells[0], "n_j": n_j},
            {0: tiles.cell_col_ptr, 1: tiles.tiles, 2: x, 3: ones, 4: partial},
        )
        name = variant or original
        times[name] = sum_labels(
            timer.time_runs(lambda e: shader.encode(e, -(-n_j // 64), comp.n_cells[0] * comp.n_cells[1]))
        )
        outputs[name] = partial
    differ = [name for name in outputs if bits.count(outputs[name], outputs["cell_spmm_t.wgsl"], n_tile_cols * n_j)]
    if "cell_spmm_t_unrolled.wgsl" not in differ and get_fastest(times, differ) == "cell_spmm_t_unrolled.wgsl":
        shaders["cell_spmm_t.wgsl"] = "cell_spmm_t_unrolled.wgsl"
    measurements["cell_spmm_t"] = {"times": times, "differ": differ}
    for buffer in (x, ones, *outputs.values()):
        buffer.destroy()

    # the trace statistics of the local correlation image of U V, with subgroups trace_statistics.wgsl
    subgroups = (get_subgroup_size() or 0) >= 32
    original = "trace_statistics.wgsl" if subgroups else "trace_statistics_workgroup.wgsl"
    variant = "trace_statistics_unrolled.wgsl" if subgroups else "trace_statistics_workgroup_unrolled.wgsl"
    images, times = {}, {}
    for name, config in ((original, KernelConfig()), (variant, KernelConfig(shaders={original: variant}))):
        set_kernel_config(config)
        local = RecordingLocalCorrelationImage(comp)

        def encode(encoder: wgpu.GPUCommandEncoder):
            local.encoder = encoder
            local.compute(1.0, 1, "positive")

        times[name] = sum_labels(timer.time_runs(encode), ("trace_statistics",))
        images[name] = local.get_image().view(np.uint32)
    differ = [name for name in images if not np.array_equal(images[name], images[original])]
    if variant not in differ and get_fastest(times, differ) == variant:
        shaders[original] = variant
    measurements["trace_statistics"] = {"times": times, "differ": differ}
    return shaders, measurements


def get_recording_class(base: type) -> type:
    """a subclass of base whose GPU work records into its attribute encoder instead of command encoders of its own"""

    class Recording(base):
        encoder = None

        def _new_encoder(self) -> wgpu.GPUCommandEncoder:
            return self.encoder

        def _submit(self, encoder: wgpu.GPUCommandEncoder):
            pass

    return Recording


def fits_device(parameter: str, value: int) -> bool:
    """whether a value of a parameter of MOTION_CORRECTION_DEFAULTS fits the limits of the device"""
    if parameter == "subpixel_chunk":
        try:
            get_fitting_constant("subpixel_shifts.wgsl", {}, "chunk", [value])
        except ValueError:
            return False
        return True
    limits = pygfx.renderers.wgpu.get_shared().device.limits
    return value <= limits["max-compute-invocations-per-workgroup"] and value <= limits["max-compute-workgroup-size-x"]


def tune_at_length(
    timer: GPUTimer,
    bits: BitCheck,
    length: int,
    parameters: tuple[str, ...],
    run: Callable[[wgpu.GPUCommandEncoder], None],
    get_outputs: Callable[[], list[tuple[wgpu.GPUBuffer, int]]],
) -> tuple[dict[str, int], list[dict]]:
    """
    the fastest value of each parameter of MOTION_CORRECTION_DEFAULTS in parameters at the FFT length, of the values
    whose outputs are bitwise equal to those of the defaults: run(encoder) records the kernels on generated data, and
    get_outputs() gives the buffers that they write, (buffer, words) each. Each candidate changes one parameter from
    the defaults. A run of the defaults first creates the buffers; then N_ROUNDS rounds time each config once, so that
    a change of the GPU clocks affects all of them, and the median ms of a config is its ms. Returns the values by
    parameter and the measurements, {length, parameter, times, differ} each.
    """
    # (parameter, value, motion_correction of the KernelConfig) of the defaults, then of each candidate
    configs = [(None, None, {})]
    for parameter in parameters:
        for value in MOTION_CORRECTION_CANDIDATES[parameter][0]:
            if fits_device(parameter, value):
                configs.append((parameter, value, {parameter: [[length, value]]}))
    set_kernel_config(KernelConfig())
    timer.time(run)
    references = [(copy_buffer(buffer), n_words) for buffer, n_words in get_outputs()]
    # the ms of each config by label in the rounds, and the configs whose outputs differ from the references
    config_runs = [{} for _ in configs]
    differ = set()
    for round_index in range(N_ROUNDS):
        for i, (_, _, motion_correction) in enumerate(configs):
            set_kernel_config(KernelConfig(motion_correction=motion_correction))
            for label, ms in timer.time(run).items():
                config_runs[i].setdefault(label, []).append(ms)
            if round_index == 0 and i > 0:
                outputs = zip(get_outputs(), references)
                if sum(bits.count(buffer, reference, n_words) for (buffer, n_words), (reference, _) in outputs) > 0:
                    differ.add(i)
    for buffer, _ in references:
        buffer.destroy()
    # the median ms of each config by label
    config_times = [{label: statistics.median(ms) for label, ms in runs.items()} for runs in config_runs]
    values, measurements = {}, []
    for parameter in parameters:
        labels = MOTION_CORRECTION_CANDIDATES[parameter][1]
        times = {MOTION_CORRECTION_DEFAULTS[parameter]: sum_labels(config_times[0], labels)}
        parameter_differ = []
        for i, (config_parameter, value, _) in enumerate(configs):
            if config_parameter == parameter:
                times[value] = sum_labels(config_times[i], labels)
                if i in differ:
                    parameter_differ.append(value)
        values[parameter] = get_fastest(times, parameter_differ)
        measurements.append({"length": length, "parameter": parameter, "times": times, "differ": parameter_differ})
    return values, measurements


def tune_frame_kernels(timer: GPUTimer, bits: BitCheck, length: int) -> tuple[dict[str, int], list[dict]]:
    """
    the parameters of the kernels of the shift estimation of RigidMotionCorrector at the FFT length: the estimation of
    a batch of generated raw frames of length x length pixels with a generated template, its spectra, peaks and shifts
    compared
    """
    device = pygfx.renderers.wgpu.get_shared().device
    rng = np.random.default_rng(length)
    n_frames = max(1, round(MOTION_CORRECTION_PIXELS / length**2))
    frames = rng.integers(0, 4096, (n_frames, length, length), dtype=np.int16)
    corrector = get_recording_class(RigidMotionCorrector)(
        template=rng.random((length, length), dtype=np.float32), batch_size=n_frames
    )
    corrector._set_movie_format(frames)
    device.queue.write_buffer(corrector._buffer("template", 4 * length**2), 0, corrector.template)
    corrector.encoder = device.create_command_encoder()
    corrector._encode_template_spectrum(corrector.encoder)
    device.queue.submit([corrector.encoder.finish()])
    out = create_empty_buffer(device, 8 * n_frames)

    def run(encoder: wgpu.GPUCommandEncoder):
        corrector.encoder = encoder
        corrector._estimate_shifts(lambda first, last: frames[first:last], n_frames, out, 0)

    def get_outputs() -> list[tuple[wgpu.GPUBuffer, int]]:
        return [
            (out, 2 * n_frames),
            (corrector._buffers["spectrum"], 2 * n_frames * length * (length // 2 + 1)),
            (corrector._buffers["peaks"], 4 * n_frames * length),
        ]

    parameters = ("real_fft_rows_workgroup", "fft_columns_workgroup", "subpixel_sums_workgroup", "subpixel_chunk")
    result = tune_at_length(timer, bits, length, parameters, run, get_outputs)
    out.destroy()
    corrector.destroy()
    return result


def tune_shift_rows(timer: GPUTimer, bits: BitCheck, length: int) -> tuple[dict[str, int], list[dict]]:
    """
    the invocations along the rows of apply_rigid_shifts.wgsl at the FFT length: MotionCorrection of a band of all rows
    of generated raw frames whose rigid window has length x length pixels, with shifts of 0, its int16 rows compared
    """
    device = pygfx.renderers.wgpu.get_shared().device
    side = length - 2 * SINC_MARGIN
    n_frames = max(1, round(MOTION_CORRECTION_PIXELS / side**2))
    movie = np.random.default_rng(length + 2).integers(0, 4096, (n_frames, side, side), dtype=np.int16)
    strategy = rigid_strategy.RigidMotionCorrector(template=np.zeros((side, side), dtype=np.float32), device="cpu")
    registration = RigidRegistrationArray(input_movie=movie, shifts=torch.zeros((n_frames, 2)), strategy=strategy)
    correction = get_recording_class(MotionCorrection)(registration)
    raw = create_buffer(device, movie)
    # the frames of one chunk at most, so that the rows hold the outputs of all frames
    n_chunk = n_frames

    def run(encoder: wgpu.GPUCommandEncoder):
        nonlocal n_chunk
        _, chunk_frames, correct_chunk = correction._prepare_band(0, side, slice(0, n_frames), None, None)
        n_chunk = min(n_frames, chunk_frames)
        correction.encoder = encoder
        correct_chunk(raw, 0, 0, n_chunk)

    def get_outputs() -> list[tuple[wgpu.GPUBuffer, int]]:
        return [(correction._buffers["rows"], n_chunk * side * -(-side // 2))]

    result = tune_at_length(timer, bits, length, ("shift_rows_workgroup",), run, get_outputs)
    raw.destroy()
    correction.destroy()
    return result


def tune_patch_peaks(timer: GPUTimer, bits: BitCheck, length: int) -> tuple[dict[str, int], list[dict]]:
    """
    the invocations of a workgroup of patch_peaks at the patch length: the patch shifts of
    PiecewiseRigidMotionCorrector on generated raw frames of 2.5 x length pixels per side, whose patches have length x
    length pixels, after their rigid shifts, the patch shifts and the peaks compared
    """
    device = pygfx.renderers.wgpu.get_shared().device
    rng = np.random.default_rng(length + 3)
    side = 5 * length // 2
    n_frames = max(1, round(MOTION_CORRECTION_PIXELS / side**2))
    frames = rng.integers(0, 4096, (n_frames, side, side), dtype=np.int16)
    corrector = get_recording_class(PiecewiseRigidMotionCorrector)(
        minimum_patch_sizes=(length, length),
        overlaps=(length // 4, length // 4),
        template=rng.random((side, side), dtype=np.float32),
        batch_size=n_frames,
    )
    corrector._set_movie_format(frames)
    n_patches = corrector._patch_windows.n_windows
    device.queue.write_buffer(corrector._buffer("template", 4 * side**2), 0, corrector.template)
    # the template spectra and the rigid shifts of the frames, once

    def read(first: int, last: int) -> np.ndarray:
        return frames[first:last]

    corrector.encoder = device.create_command_encoder()
    corrector._encode_template_spectrum(corrector.encoder)
    rigid_shifts = corrector._buffer("rigid_shifts", 8 * n_frames)
    raw = corrector._estimate_shifts(read, n_frames, rigid_shifts, 0)
    device.queue.submit([corrector.encoder.finish()])
    out = create_empty_buffer(device, 8 * n_frames * n_patches)

    def run(encoder: wgpu.GPUCommandEncoder):
        corrector.encoder = encoder
        corrector._estimate_patch_shifts(read, raw, n_frames, rigid_shifts, out, 0)

    def get_outputs() -> list[tuple[wgpu.GPUBuffer, int]]:
        return [(out, 2 * n_frames * n_patches), (corrector._buffers["patch_peaks"], 4 * n_frames * n_patches)]

    result = tune_at_length(timer, bits, length, ("patch_peaks_workgroup",), run, get_outputs)
    out.destroy()
    corrector.destroy()
    return result


def tune_motion_correction(timer: GPUTimer, bits: BitCheck) -> tuple[dict[str, list[list[int]]], list[dict]]:
    """
    the parameters of MOTION_CORRECTION_DEFAULTS at the FFT lengths of MOTION_CORRECTION_LENGTHS, those of patch_peaks
    at the patch lengths of PATCH_LENGTHS, [length, value] each by parameter, and their measurements
    """
    values = {parameter: [] for parameter in MOTION_CORRECTION_DEFAULTS}
    measurements = []
    for length in MOTION_CORRECTION_LENGTHS:
        tunings = [tune_frame_kernels, tune_shift_rows] + ([tune_patch_peaks] if length in PATCH_LENGTHS else [])
        for tune in tunings:
            length_values, length_measurements = tune(timer, bits, length)
            for parameter, value in length_values.items():
                values[parameter].append([length, int(value)])
            measurements.extend(length_measurements)
    set_kernel_config(KernelConfig())
    return values, measurements


def measure_hardware(timer: GPUTimer) -> dict:
    """
    the subgroup size, and with hardware_probes.wgsl: the workgroups that run at the same time with the largest
    workgroup memory, one or two per compute unit, the L2 size as the power of two at or above it, the size read before
    the largest drop of the read bandwidth, and the read bandwidth from memory
    """
    device = pygfx.renderers.wgpu.get_shared().device
    limits = device.limits
    values = {
        "subgroup_size": get_subgroup_size(),
        "max_workgroup_memory": limits["max-compute-workgroup-storage-size"],
        "max_invocations_per_workgroup": limits["max-compute-invocations-per-workgroup"],
        "timestamps": timer.timestamps,
    }
    data = generate_normal((64 << 20) // 4, 6)
    out = create_empty_buffer(device, 4 << 20)

    # read_sweep: 512 MiB read per size, from 256 KiB to 64 MiB
    n_workgroups, reads = 2048, 64
    bandwidths = {}
    for size in (1 << k for k in range(18, 27)):
        shader = load_shader("hardware_probes.wgsl", entry_point="read_sweep")
        stride4 = int(size // 16 * 0.6180339887) | 1
        set_constants_and_resources(shader, {"n4": size // 16, "reads": reads, "stride4": stride4}, {0: data, 1: out})
        ms = sum_labels(timer.time_runs(lambda e: shader.encode(e, n_workgroups)))
        bandwidths[size] = n_workgroups * 256 * reads * 16 / ms / 1e6
    # False if the timestamps of the first timings were 0, see GPUTimer.time
    values["timestamps"] = timer.timestamps
    values["read_bandwidth_gb_per_s"] = {size >> 10: round(b, 1) for size, b in bandwidths.items()}
    values["memory_bandwidth_gb_per_s"] = round(bandwidths[64 << 20], 1)
    # the size before the largest drop of the bandwidth from one size to the next, twice as large
    sizes = sorted(bandwidths)
    values["l2_bytes"] = max(sizes[:-1], key=lambda size: bandwidths[size] / bandwidths[2 * size])

    # occupy with the largest workgroup memory: the most workgroups whose time is at most 1.3 times that of one, by
    # doubling, then bisection. With less workgroup memory the time grows when the loops fill the compute units, before
    # the workgroups stop fitting
    shader = load_shader("hardware_probes.wgsl", entry_point="occupy")
    n_floats = limits["max-compute-workgroup-storage-size"] // 4
    set_constants_and_resources(shader, {"n_floats": n_floats, "iterations": 20000}, {1: out})

    def fits(n: int) -> bool:
        return sum_labels(timer.time_runs(lambda e: shader.encode(e, *dispatch_grid(n)))) <= 1.3 * single

    single = sum_labels(timer.time_runs(lambda e: shader.encode(e, 1)))
    low, high = 1, 2
    while high * 256 * 4 <= out.size and fits(high):
        low, high = high, 2 * high
    while high - low > 1:
        middle = (low + high) // 2
        low, high = (middle, high) if fits(middle) else (low, middle)
    values["concurrent_workgroups_largest_memory"] = low
    data.destroy()
    out.destroy()
    return values


def tune_kernel_config() -> KernelConfig:
    """
    the kernel config of the adapter of select_adapter, measured (measure_kernel_config), with the WGSL files that the
    tuning ran and their hash: after a change of one of them, load_kernel_config does not return the config
    """
    with record_kernel_files() as files:
        config = measure_kernel_config()
    return replace(config, kernel_files=tuple(sorted(files)), kernel_hash=get_kernel_hash(files))


def measure_kernel_config() -> KernelConfig:
    """the kernel config of the adapter of select_adapter, measured, see the module docstring"""
    start = time.perf_counter()
    timer, bits = GPUTimer(), BitCheck()
    seconds = {}

    def run(name: str, tune: Callable[[], tuple]) -> tuple:
        """the result of tune, its seconds in seconds[name]"""
        part_start = time.perf_counter()
        result = tune()
        seconds[name] = round(time.perf_counter() - part_start, 2)
        return result

    hardware = run("hardware", lambda: measure_hardware(timer))
    maximin_segments, maximin = run("maximin", lambda: tune_maximin(timer, bits))
    traces_per_invocation, detrender = run("detrender", lambda: tune_detrender_variants(timer, bits))
    gram_max_invocations, gram_shaders, gram = run("gram", lambda: tune_gram(timer, bits))
    block_sketch_prefetch, block_projection_prefetch, block_products = run(
        "block_products", lambda: tune_block_products(timer, bits)
    )
    ring_term_kernel, ring_term = run("ring_term", lambda: tune_ring_term(timer, bits))
    ring_tile, ring = run("ring", lambda: tune_ring(timer, bits))
    shaders, shader_measurements = run("shaders", lambda: tune_shader_variants(timer, bits))
    motion_correction, motion_correction_measurements = run(
        "motion_correction", lambda: tune_motion_correction(timer, bits)
    )
    seconds["total"] = round(time.perf_counter() - start, 1)
    set_kernel_config(KernelConfig())
    return KernelConfig(
        maximin_segments=maximin_segments,
        subtract_trend_traces_per_invocation=traces_per_invocation,
        gram_max_invocations=gram_max_invocations,
        block_sketch_prefetch=block_sketch_prefetch,
        block_projection_prefetch=block_projection_prefetch,
        ring_term_kernel=ring_term_kernel,
        ring_tile=ring_tile,
        motion_correction=motion_correction,
        shaders={**shaders, **gram_shaders},
        hardware=hardware,
        measurements={
            "seconds": seconds,
            "maximin": maximin,
            "detrender": detrender,
            "gram": gram,
            **block_products,
            "ring_term": ring_term,
            "ring": ring,
            **shader_measurements,
            "motion_correction": motion_correction_measurements,
        },
    )
