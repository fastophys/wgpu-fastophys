"""
masknmf's maximin spline detrending (MaximinSplineDetrend) on the GPU, see SplineDetrender
"""

import warnings
from collections.abc import Sequence

import numpy as np
import pygfx
import torch
import wgpu
from masknmf.compression.preprocessing import MaximinSplineDetrend

from ._shader import ComputeShader
from ._kernel_config import KernelConfig, get_kernel_config
from ._gpu import (
    create_buffer,
    create_empty_buffer,
    dispatch_grid,
    load_shader,
    round_up,
    set_constants_and_resources,
)
from ._gemm import compute_split_k
from ._computation import GPUComputation
from ._tiles import TILE_WIDTH, get_tiled_width

# the floats of each of the two arrays of workgroup memory of maximin.wgsl at most, and at most what the workgroup
# memory of the device holds
SEGMENT_CAPACITY = 8000
# the floats of each of these arrays are a multiple of this, 32 bytes: the browser version's WebKit 27.2 zeroes each
# workgroup variable at the start of each workgroup with a loop over its bytes, which took up to 12 times as long on an
# Apple M4 for sizes that are not multiples of 32 bytes; naga's code is not affected, the arrays are the same here
CAPACITY_MULTIPLE = 8
# the max size of the envelope of a batch of traces
MAX_ENVELOPE_BYTES = 1 << 28
# the most work of encode in one submission, traces x padded frames x spline rank (get_submission_traces): about 0.15 s
# on an RTX A1000. A submission that runs for seconds makes the driver reset the GPU (the Radeon 780M after 10 s)
MAX_SUBMISSION_WORK = 1 << 32


def get_maximin_sizes(n_frames: int, window: int, sigma: float, edge_mode: str) -> tuple[int, float, int]:
    """
    masknmf's window, sigma and smoothing radius of MaximinSplineDetrend for n_frames frames: the window made odd, and
    for recordings too short for them a smaller sigma and window, with masknmf's warnings. With mirrored edges a
    recording shorter than the window is one window, and each of the three pads is shorter than the trace. With "line"
    edges the one pad of 2 (window // 2) + radius frames on each side has at most n_frames - 1 frames.
    """
    radius = max(1, int(3 * sigma))
    if edge_mode == "mirror":
        window = min(window, n_frames)
        if window % 2 == 0:
            window += 1
        if radius > n_frames - 1:
            warnings.warn(
                f"MaximinSplineDetrend: {n_frames} frames is too short for sigma={sigma:g}; using "
                f"sigma={(n_frames - 1) / 3:g} (smoothing radius {n_frames - 1} frames) instead."
            )
            radius = n_frames - 1
            sigma = radius / 3
        if window // 2 > n_frames - 1:
            window = 2 * (n_frames - 1) - 1
            warnings.warn(
                f"MaximinSplineDetrend: {n_frames} frames is too short for the window; using a {window}-frame window "
                "instead."
            )
        return window, sigma, radius
    if window % 2 == 0:
        window += 1
    max_padding = n_frames - 1
    if radius > max_padding - 2:
        radius = max_padding - 2
        warnings.warn(
            f"MaximinSplineDetrend: {n_frames} frames is too short for sigma={sigma:g}; using sigma={radius / 3:g} "
            f"(smoothing radius {radius} frames) instead."
        )
        sigma = radius / 3
    max_window = 2 * ((max_padding - radius) // 2) + 1
    if window > max_window:
        warnings.warn(
            f"MaximinSplineDetrend: {n_frames} frames is too short for a {window}-frame window; using a "
            f"{max_window}-frame window instead."
        )
        window = max_window
    return window, sigma, radius


def get_line_anchor(n: int) -> np.ndarray:
    """
    the weights of the value at frame 0 of the least squares line through frames 0:n of a trace, masknmf's
    pinv([1, s])[0] of _point_reflect_pad: (S2 - s S1) / (n S2 - S1^2), S1 and S2 the sums of s and s^2 (exact
    integers), in float64 rounded to float32; [1] for one frame
    """
    if n == 1:
        return np.ones(1, dtype=np.float32)
    s = np.arange(n, dtype=np.float64)
    s1 = n * (n - 1) // 2
    s2 = (n - 1) * n * (2 * n - 1) // 6
    return ((s2 - s * s1) / (n * s2 - s1 * s1)).astype(np.float32)


def get_gram_band(basis: np.ndarray) -> np.ndarray:
    """
    [rank, 4] the band of B^T B for spline_solve.wgsl, of the basis [n_frames, rank] (float64, degree 3): row i is
    (B^T B)[i][i], [i][i - 1], [i][i - 2], [i][i - 3], 0 beyond the matrix, summed in float64 over the frames in order
    (np.add.at), then rounded to float32, as getGramBand of js/src/core/detrender.js. At most 4 consecutive functions of
    the basis are not zero at a frame
    """
    n_frames, rank = basis.shape
    nonzero = basis != 0
    first = np.where(nonzero.any(axis=1), nonzero.argmax(axis=1), rank)
    frames = np.arange(n_frames)
    # the pairs of functions first + a and first + a - d at each frame, frame after frame
    pairs = [(a, d) for a in range(4) for d in range(a + 1)]
    rows = np.stack([first + a for a, _ in pairs], axis=1)
    columns = np.stack([first + a - d for a, d in pairs], axis=1)
    offsets = np.broadcast_to(np.array([d for _, d in pairs]), rows.shape)
    valid = rows < rank
    row_values = basis[frames[:, None], np.minimum(rows, rank - 1)]
    products = row_values * basis[frames[:, None], np.minimum(columns, rank - 1)]
    band = np.zeros((rank, 4))
    np.add.at(band, (rows[valid], offsets[valid]), products[valid])
    return band.astype(np.float32)


class SplineDetrender(GPUComputation):
    """
    masknmf's MaximinSplineDetrend on the GPU: each trace minus the least squares fit of its lower envelope by a
    B-spline basis, the envelope the rolling max of the rolling min over ``window`` frames of the trace smoothed by a
    Gaussian of width sigma (maximin.wgsl). The Gaussian and the basis are masknmf's, the solve matrix (B^T B)^-1 B^T
    is computed in float32 as masknmf computes it, by a Cholesky factorization of the band of B^T B on the GPU
    (spline_solve.wgsl). The coefficients are a GEMM of the envelope with the solve matrix,
    subtract_trend.wgsl subtracts the trend. The kernel config at its creation sets the segment length of maximin.wgsl,
    and selects the variants spline_coefficients.wgsl and subtract_trend_rows.wgsl (see _kernel_config.py).

    Parameters
    ----------
    n_frames, num_knots, knot_positions, degree, window, sigma, edge_mode:
        masknmf's parameters of the same names, with its smaller window and sigma for short recordings (see
        get_maximin_sizes). edge_mode "line" pads each trace once by point reflection about lines through its first
        and its last frames, see maximin.wgsl.
    """

    def __init__(
        self,
        n_frames: int,
        num_knots: int,
        knot_positions: Sequence[float] | None = None,
        degree: int = 3,
        window: int = 600,
        sigma: float = 10.0,
        edge_mode: str = "mirror",
    ):
        super().__init__()
        device = pygfx.renderers.wgpu.get_shared().device
        if num_knots < 1:
            raise ValueError(f"num_knots must be >= 1, got {num_knots}")
        if window < 3:
            raise ValueError(f"window must be >= 3, got {window}")
        if sigma <= 0:
            raise ValueError(f"sigma must be > 0, got {sigma}")
        if edge_mode not in ("mirror", "line"):
            raise ValueError(f'edge_mode must be "mirror" or "line", got {edge_mode!r}')
        if n_frames < 4:
            raise ValueError(f"MaximinSplineDetrend needs at least 4 frames, got {n_frames}")
        if degree != 3:
            raise ValueError(f"spline_solve.wgsl takes a basis of degree 3, got {degree}")
        window, sigma, self._radius = get_maximin_sizes(n_frames, window, sigma, edge_mode)
        self.window = window
        self.edge_mode = edge_mode
        self._half_window = window // 2
        # with "line" edges the pad on each side of the traces, and the intercept weights of their lines
        self._padding = 2 * self._half_window + self._radius if edge_mode == "line" else 0
        self._n_anchor = max(1, min(max(2, self._half_window), n_frames)) if edge_mode == "line" else 1
        self._anchor = create_buffer(device, get_line_anchor(self._n_anchor))
        capacity = min(SEGMENT_CAPACITY, device.limits["max-compute-workgroup-storage-size"] // 8)
        self._max_capacity = capacity
        # the frames of a segment at most, the halos are 4 half windows and 2 Gaussian radii
        self._max_segment_frames = capacity - 4 * self._half_window - 2 * self._radius
        if self._max_segment_frames < 1:
            raise ValueError(
                f"maximin.wgsl holds 4 half windows and 2 Gaussian radii of at most {capacity} frames on this device, "
                f"got {window} and {2 * self._radius + 1} frames"
            )
        self._n_frames = n_frames
        self._n_frames_padded = round_up(n_frames, 4)
        config = get_kernel_config()
        # the segment length of maximin.wgsl and the largest extent of the stages of a segment, in rows and in tiles
        self._segments = {tiled: self._get_segments(config, tiled) for tiled in (False, True)}
        # traces in rows with 4 traces per invocation use subtract_trend_rows.wgsl, see encode
        self._subtract_rows = config.subtract_trend_traces_per_invocation == 4
        # the coefficients with spline_coefficients.wgsl instead of the GEMM, see encode
        self._coefficients_two_passes = config.spline_two_passes

        # masknmf's Gaussian, computed by torch in float32
        t = torch.arange(2 * self._radius + 1, dtype=torch.float32) - self._radius
        gauss = torch.exp(-(t**2) / (2 * sigma**2))
        self._weights = create_buffer(device, (gauss / gauss.sum()).numpy())

        # masknmf's basis and the solve matrix [rank4, n_frames_padded], zero beyond the basis. The basis as the vec4s
        # of subtract_trend.wgsl [rank4 / 4, n_frames, 4]: those of a vec4 index for consecutive frames next to each
        # other
        basis = MaximinSplineDetrend._build_basis(
            n_frames, MaximinSplineDetrend._resolve_interior_knots(num_knots, knot_positions), degree
        )
        self._basis = basis.astype(np.float32)
        rank = basis.shape[1]
        self._rank4 = round_up(rank, 4)
        basis4 = np.zeros((n_frames, self._rank4), dtype=np.float32)
        basis4[:, :rank] = basis
        self._basis4 = create_buffer(device, basis4.reshape(n_frames, self._rank4 // 4, 4).transpose(1, 0, 2).copy())
        # the vec4s of the basis that are not zero at each frame, [first, last), see subtract_trend.wgsl: [0, 0) for a
        # frame without one
        nonzero = (basis4.reshape(n_frames, self._rank4 // 4, 4) != 0).any(axis=2)
        found = nonzero.any(axis=1)
        first = np.where(found, nonzero.argmax(axis=1), 0)
        last = np.where(found, nonzero.shape[1] - nonzero[:, ::-1].argmax(axis=1), 0)
        self._frame_groups = create_buffer(device, np.stack([first, last], axis=1).astype(np.uint32))
        # the solve matrix from the Cholesky factorization of the band of B^T B in float32 on the GPU, as masknmf
        # computes it in float32 (spline_solve.wgsl), and for spline_coefficients.wgsl transposed, [n_frames_padded,
        # rank4]
        gram_band = create_buffer(device, get_gram_band(basis))
        factor = create_empty_buffer(device, 16 * rank)
        rank4, n_frames_padded = self._rank4, self._n_frames_padded
        self._solve = create_empty_buffer(device, 4 * rank4 * n_frames_padded)
        constants = {"rank": rank, "n_frames": n_frames, "n_frames_padded": n_frames_padded}
        cholesky = self._shader("spline_solve", entry_point="band_cholesky")
        set_constants_and_resources(cholesky, constants, {0: gram_band, 1: factor})
        solve = self._shader("spline_solve", entry_point="band_solve")
        set_constants_and_resources(
            solve, constants, {1: factor, 2: self._basis4, 3: self._frame_groups, 4: self._solve}
        )
        encoder = self._new_encoder()
        cholesky.encode(encoder, 1)
        solve.encode(encoder, *dispatch_grid(-(-n_frames // 256)))
        if self._coefficients_two_passes:
            self._solve_t = create_empty_buffer(device, 4 * n_frames_padded * rank4)
            self._encode_transpose(encoder, "solve", self._solve, rank4, n_frames_padded, self._solve_t, rank4)
            self._spline_partials = load_shader("spline_coefficients.wgsl", entry_point="spline_partials")
            self._spline_sum = load_shader("spline_coefficients.wgsl", entry_point="spline_sum")
        self._submit(encoder)

    @property
    def spline_rank(self) -> int:
        return self._basis.shape[1]

    def get_submission_traces(self) -> int:
        """
        the traces of a submission of encode: at most MAX_SUBMISSION_WORK of work, at least 64. Its splits of the frames
        do not depend on the number of traces, so the traces in chunks of it give the values of one call, bit for bit
        """
        return max(64, MAX_SUBMISSION_WORK // (self._n_frames_padded * self.spline_rank))

    @property
    def basis(self) -> np.ndarray:
        """[n_frames, spline_rank] float32, masknmf's basis"""
        return self._basis

    @property
    def envelope(self) -> wgpu.GPUBuffer:
        """the envelopes of the last batch of encode or encode_maximin, [batch, n_frames_padded]"""
        return self._buffers["envelope"]

    def get_segment_frames(self, tiled: bool) -> int:
        """the segment length of maximin.wgsl for traces in tiles or in rows"""
        return self._segments[tiled][0]

    def _get_segments(self, config: KernelConfig, tiled: bool) -> tuple[int, int]:
        """
        the segment length of maximin.wgsl in a layout, see KernelConfig.get_segment_frames, and the floats of its
        arrays: the largest extent of the stages of a segment (the trace, the smoothed trace and the padded rolling min,
        in the trace extended by the pads of "line" edges), rounded up to a multiple of CAPACITY_MULTIPLE where the
        workgroup memory holds it. Larger arrays give the same values
        """
        segment_frames = config.get_segment_frames(tiled, self.window, self._n_frames, self._max_segment_frames)
        n_extended = self._n_frames + 2 * self._padding
        extent = max(
            min(n_extended, segment_frames + 4 * self._half_window + 2 * self._radius),
            min(n_extended, segment_frames + 2 * self._half_window) + 2 * self._half_window,
        )
        return segment_frames, max(extent, min(self._max_capacity, round_up(extent, CAPACITY_MULTIPLE)))

    def _get_batch(self, n_traces: int, tiled_width: int | None) -> int:
        """the traces of a batch of encode: as many as their envelope fits in MAX_ENVELOPE_BYTES, whole rows when tiled"""
        batch = max(1, min(n_traces, MAX_ENVELOPE_BYTES // (4 * self._n_frames_padded)))
        if tiled_width is not None:
            batch = max(1, batch // tiled_width) * tiled_width
        return batch

    def get_encode_bytes(self, n_traces: int, tiled_width: int | None = None) -> int:
        """
        the bytes of the GPU buffers of encode for n_traces traces: the envelope and the coefficients of a batch, and
        the partial coefficients of its splits, of spline_coefficients.wgsl or of the GEMM
        """
        batch = self._get_batch(n_traces, tiled_width)
        n_frames_padded = self._n_frames_padded
        n_splits, _ = compute_split_k(batch, self._rank4, n_frames_padded, n_splits=n_frames_padded // 256)
        return 4 * batch * (n_frames_padded + self._rank4) + 4 * n_splits * batch * self._rank4

    def _get_batches(self, n_traces: int, tiled_width: int | None, first_trace: int = 0) -> np.ndarray:
        """[n, first, 0, 0] for each batch of encode of the traces first_trace to n_traces, the uniforms of its kernels"""
        batch = self._get_batch(n_traces - first_trace, tiled_width)
        firsts = range(first_trace, n_traces, batch)
        return np.array([[min(batch, n_traces - first), first, 0, 0] for first in firsts], dtype=np.uint32)

    @staticmethod
    def _get_layout(tiled_width: int | None) -> dict:
        """the layout constants of maximin.wgsl and subtract_trend.wgsl, for traces in rows or in tiles"""
        if tiled_width is None:
            return {"tiled": False}
        return {"tiled": True, "width": tiled_width, "n_tiles": get_tiled_width(tiled_width) // TILE_WIDTH}

    def _set_maximin(
        self,
        traces: wgpu.GPUBuffer,
        tiled_width: int | None,
        batches: np.ndarray,
        int16_values: bool = False,
        offset: float = 0.0,
    ) -> ComputeShader:
        """maximin.wgsl for the batches of traces, into the buffer envelope"""
        segment_frames, capacity = self._segments[tiled_width is not None]
        maximin = self._shader("maximin", (tiled_width, int16_values))
        set_constants_and_resources(
            maximin,
            {
                "n_frames": self._n_frames,
                "n_frames_padded": self._n_frames_padded,
                "radius": self._radius,
                "half_window": self._half_window,
                "n_doublings": self.window.bit_length() - 1,
                "segment_frames": segment_frames,
                "capacity": capacity,
                "int16_values": int16_values,
                "offset": offset,
                "line_edges": self.edge_mode == "line",
                "padding": self._padding,
                "n_anchor": self._n_anchor,
                **self._get_layout(tiled_width),
            },
            {
                0: traces,
                1: self._weights,
                2: self._buffer("envelope", 4 * int(batches[0, 0]) * self._n_frames_padded),
                4: self._anchor,
            },
        )
        maximin.set_uniform(3, batches)
        return maximin

    def encode_maximin(
        self, encoder: wgpu.GPUCommandEncoder, traces: wgpu.GPUBuffer, n_traces: int, tiled_width: int | None = None
    ):
        """
        encodes the envelopes of encode alone (maximin.wgsl), batch after batch into the buffer envelope, so that the
        tuner (tuning.py) can time them
        """
        batches = self._get_batches(n_traces, tiled_width)
        maximin = self._set_maximin(traces, tiled_width, batches)
        n_segments = -(-self._n_frames // self._segments[tiled_width is not None][0])
        for i, (n, _, _, _) in enumerate(batches.tolist()):
            maximin.encode(encoder, n_segments, *dispatch_grid(n), uniform_entry=i)

    def encode(
        self,
        encoder: wgpu.GPUCommandEncoder,
        traces: wgpu.GPUBuffer,
        n_traces: int,
        tiled_width: int | None = None,
        coefficients: wgpu.GPUBuffer | None = None,
        coefficients_offset: int = 0,
        int16_values: bool = False,
        offset: float = 0.0,
        first_trace: int = 0,
    ):
        """
        Detrends the traces first_trace to n_traces in place, in rows [n_traces, n_frames_padded], or with tiled_width
        the pixels in row-major order of the rows of a movie in tiles (see TILE_WIDTH) of this width, first_trace and
        n_traces multiples of it. float32 traces, or with int16_values (tiled only) int16 values two per u32 to which
        offset is added: the detrended values replace them, rounded to int16, with no offset. Writes masknmf's coeffs
        transposed, [n_traces, round_up(spline_rank, 4)], to coefficients if given, trace i to its row
        coefficients_offset + i. In batches of traces whose envelope fits in MAX_ENVELOPE_BYTES, whole rows of a tiled
        movie.
        """
        if int16_values and tiled_width is None:
            raise ValueError("int16 traces must be in tiles, give tiled_width")
        rank4 = self._rank4
        n_frames, n_frames_padded = self._n_frames, self._n_frames_padded
        batch = self._get_batch(n_traces - first_trace, tiled_width)
        layout = self._get_layout(tiled_width)
        n_batch_values = batch * n_frames_padded
        if tiled_width is not None:
            n_batch_values = batch // tiled_width * layout["n_tiles"] * TILE_WIDTH * n_frames
        batches = self._get_batches(n_traces, tiled_width, first_trace)

        envelope = self._buffer("envelope", 4 * batch * n_frames_padded)
        batch_coefficients = self._buffer("coefficients", 4 * batch * rank4)
        maximin = self._set_maximin(traces, tiled_width, batches, int16_values, offset)
        # the shortest splits of the frames that the GEMM takes, sums of 256 frames or more: the solve matrix's rows
        # change sign, the sums cancel
        if self._coefficients_two_passes:
            # spline_coefficients.wgsl with the splits of the GEMM: the partial values of all splits, then their sums
            n_splits, k_per_split = compute_split_k(batch, rank4, n_frames_padded, n_splits=n_frames_padded // 256)
            partial = self._buffer("coefficient_partials", 4 * n_splits * batch * rank4)
            coefficient_constants = {
                "K": n_frames_padded,
                "lda": n_frames_padded,
                "n4": rank4 // 4,
                "k_per_split": k_per_split,
                "n_splits": n_splits,
            }
            set_constants_and_resources(
                self._spline_partials, coefficient_constants, {0: envelope, 1: self._solve_t, 2: partial}
            )
            set_constants_and_resources(self._spline_sum, coefficient_constants, {2: partial, 3: batch_coefficients})
            self._spline_partials.set_uniform(4, batches)
            self._spline_sum.set_uniform(4, batches)
        else:
            # all splits in one dispatch and their sums by gemm_nt_reduce, the sums of accumulate_splits in the same
            # order: one dispatch per split had a few workgroups each, 92 dispatches of 12 at 23,712 frames, rank 246
            # and 736 traces
            g = self._gemm("coefficients", n_splits=n_frames_padded // 256)
            g.set_arguments(envelope, self._solve, batch_coefficients, batch, rank4, n_frames_padded)
        constants = {"n_frames": n_frames, "n_frames_padded": n_frames_padded, "n_vec4": rank4 // 4}
        rows = tiled_width is None and self._subtract_rows
        if rows:
            subtract = self._shader("subtract_trend_rows")
        else:
            subtract = self._shader("subtract_trend", (tiled_width, int16_values))
            constants |= {**layout, "int16_values": int16_values, "offset": offset}
        set_constants_and_resources(
            subtract, constants, {0: traces, 1: batch_coefficients, 2: self._basis4, 4: self._frame_groups}
        )
        subtract.set_uniform(3, batches)

        n_segments = -(-n_frames // self._segments[tiled_width is not None][0])
        for i, (n, first, _, _) in enumerate(batches.tolist()):
            maximin.encode(encoder, n_segments, *dispatch_grid(n), uniform_entry=i)
            if self._coefficients_two_passes:
                n_values = n * rank4 // 4
                self._spline_partials.encode(encoder, *dispatch_grid(-(-n_splits * n_values // 256)), uniform_entry=i)
                self._spline_sum.encode(encoder, *dispatch_grid(-(-n_values // 256)), uniform_entry=i)
            else:
                g.encode(encoder)
            # workgroups of 64 frames of 16 traces (subtract_trend_rows.wgsl), or of 256 values, or of 256 pairs of
            # int16 values
            if rows:
                grid = dispatch_grid(-(-n // 16) * -(-n_frames // 64))
            else:
                grid = dispatch_grid(-(-n_batch_values // (512 if int16_values else 256)))
            subtract.encode(encoder, *grid, uniform_entry=i)
            if coefficients is not None:
                encoder.copy_buffer_to_buffer(
                    batch_coefficients, 0, coefficients, 4 * (coefficients_offset + first) * rank4, 4 * n * rank4
                )
