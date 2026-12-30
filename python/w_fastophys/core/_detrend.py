"""
masknmf's maximin spline detrending (MaximinSplineDetrend) on the GPU, see SplineDetrender
"""

import warnings
from collections.abc import Callable, Sequence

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
    round_up,
    set_constants_and_resources,
)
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
# the most work of encode in one submission, traces x padded frames (get_submission_traces): 707 traces of 23,711 frames
# take 12.5 ms on the RTX A1000 and 18.4 ms on the Radeon 780M. A submission that runs for seconds makes the driver reset
# the GPU (the Radeon 780M after 10 s)
MAX_SUBMISSION_WORK = 1 << 24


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


def get_spline_basis(n_frames: int, interior_knots: np.ndarray, degree: int) -> tuple[np.ndarray, np.ndarray, int]:
    """
    masknmf's B-spline basis (MaximinSplineDetrend._build_basis) at n_frames points from 0 to 1 by the functions that
    can be nonzero at each frame, as scipy's BSpline evaluates them (its interval search and _deBoor_D) and as
    buildBasis of js/src/core/detrender.js: the first of them at each frame [n_frames], their degree + 1 values
    [n_frames, degree + 1] (float64), and the number of functions
    """
    k = degree
    knots = np.concatenate([np.zeros(k + 1), interior_knots, np.ones(k + 1)])
    n_basis = len(knots) - k - 1
    x = np.linspace(0, 1, n_frames)
    # knots[interval] <= x < knots[interval + 1], the last interval for x = 1
    interval = np.clip(np.searchsorted(knots, x, side="right") - 1, k, n_basis - 1)
    h = np.zeros((n_frames, k + 1))
    h[:, 0] = 1
    for order in range(1, k + 1):
        hh = h[:, :order].copy()
        h[:, 0] = 0
        for n in range(1, order + 1):
            xb = knots[interval + n]
            xa = knots[interval + n - order]
            same = xb == xa
            w = hh[:, n - 1] / np.where(same, 1.0, xb - xa)
            h[:, n - 1] = np.where(same, h[:, n - 1], h[:, n - 1] + w * (xb - x))
            h[:, n] = np.where(same, 0.0, w * (x - xa))
    return interval - k, h, n_basis


def get_gram_band(first: np.ndarray, values: np.ndarray, rank: int) -> np.ndarray:
    """
    [rank, 4] the band of B^T B for spline_solve.wgsl, of the basis by the functions that can be nonzero at each frame
    (get_spline_basis, degree 3): row i is (B^T B)[i][i], [i][i - 1], [i][i - 2], [i][i - 3], 0 beyond the matrix,
    summed in float64 over the frames in order (np.add.at), then rounded to float32, as getGramBand of
    js/src/core/detrender.js
    """
    # the pairs of functions first + a and first + a - d at each frame, frame after frame
    pairs = [(a, d) for a in range(4) for d in range(a + 1)]
    rows = first[:, None] + np.array([a for a, _ in pairs])
    offsets = np.broadcast_to(np.array([d for _, d in pairs]), rows.shape)
    products = values[:, [a for a, _ in pairs]] * values[:, [a - d for a, d in pairs]]
    band = np.zeros((rank, 4))
    np.add.at(band, (rows.ravel(), offsets.ravel()), products.ravel())
    return band.astype(np.float32)


class SplineDetrender(GPUComputation):
    """
    masknmf's MaximinSplineDetrend on the GPU: each trace minus the least squares fit of its lower envelope by a
    B-spline basis, the envelope the rolling max of the rolling min over ``window`` frames of the trace smoothed by a
    Gaussian of width sigma (maximin.wgsl). The Gaussian and the basis are masknmf's. The coefficients (B^T B)^-1 B^T y
    of each envelope y are computed in float32 from the basis by its nonzero values: B^T y (spline_coefficients.wgsl),
    then the two triangular solves with the Cholesky factor of the band of B^T B (spline_solve.wgsl), and one step of
    iterative refinement, where masknmf multiplies y by the solve matrix (B^T B)^-1 B^T. subtract_trend.wgsl subtracts
    the trend. The kernel config at its creation sets the segment length of maximin.wgsl, and selects the variant
    subtract_trend_rows.wgsl (see _kernel_config.py).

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

        # masknmf's Gaussian, computed by torch in float32
        t = torch.arange(2 * self._radius + 1, dtype=torch.float32) - self._radius
        gauss = torch.exp(-(t**2) / (2 * sigma**2))
        self._weights = create_buffer(device, (gauss / gauss.sum()).numpy())

        # masknmf's basis by the 4 functions that can be nonzero at each frame (de Boor's algorithm), from first on
        self._first, self._values, self._rank = get_spline_basis(
            n_frames, MaximinSplineDetrend._resolve_interior_knots(num_knots, knot_positions), degree
        )
        rank = self._rank
        self._rank4 = round_up(rank, 4)
        # the vec4 groups of the 4 functions of each frame, [first, last), and the basis at each frame in them, the
        # group first and the next one, 0 beyond the 4 functions: [n_frames, 2] vec4s, see subtract_trend.wgsl
        groups = np.stack([self._first // 4, (self._first + 3) // 4 + 1], axis=1)
        self._frame_groups = create_buffer(device, groups.astype(np.uint32))
        basis = np.zeros((n_frames, 8), dtype=np.float32)
        basis[np.arange(n_frames)[:, None], self._first[:, None] - 4 * groups[:, :1] + np.arange(4)] = self._values
        self._basis = create_buffer(device, basis)
        # the support of each function, its first frame and the frame after its last, see spline_coefficients.wgsl
        functions = np.arange(rank)
        supports = [np.searchsorted(self._first + 3, functions), np.searchsorted(self._first, functions, side="right")]
        self._supports = create_buffer(device, np.stack(supports, axis=1).astype(np.uint32))
        # the blocks of 64 frames of spline_coefficients.wgsl, and the functions of a block at most, from the first of
        # the vec4 group of its first frame on
        self._n_blocks = -(-n_frames // 64)
        starts = 64 * np.arange(self._n_blocks)
        ends = np.minimum(starts + 63, n_frames - 1)
        self._n_slots = int((self._first[ends] + 4 - 4 * (self._first[starts] // 4)).max())
        # the Cholesky factor of the band of B^T B in float32 on the GPU (spline_solve.wgsl), the band in float64
        gram_band = create_buffer(device, get_gram_band(self._first, self._values, rank))
        self._factor = create_empty_buffer(device, 16 * rank)
        cholesky = self._shader("spline_solve", entry_point="band_cholesky")
        set_constants_and_resources(cholesky, {"rank": rank}, {0: gram_band, 1: self._factor})
        encoder = self._new_encoder()
        cholesky.encode(encoder, 1)
        self._submit(encoder)

    @property
    def spline_rank(self) -> int:
        return self._rank

    @property
    def n_frames(self) -> int:
        return self._n_frames

    def get_submission_traces(self) -> int:
        """
        the traces of a submission of encode: at most MAX_SUBMISSION_WORK of work, at least 64. The values of a trace do
        not depend on the other traces, so the traces in chunks of it give the values of one call, bit for bit
        """
        return max(64, MAX_SUBMISSION_WORK // self._n_frames_padded)

    def get_basis(self) -> np.ndarray:
        """[n_frames, spline_rank] float32, masknmf's basis, from the values of the functions of each frame"""
        basis = np.zeros((self._n_frames, self._rank), dtype=np.float32)
        basis[np.arange(self._n_frames)[:, None], self._first[:, None] + np.arange(4)] = self._values
        return basis

    @property
    def envelope(self) -> wgpu.GPUBuffer:
        """
        the envelopes of the last batch of encode_maximin, [batch, n_frames_padded]; encode replaces them with their
        residuals from the trend of the first solve
        """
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
        the bytes of the GPU buffers of encode for n_traces traces: the envelope, the coefficients, their corrections
        and the partial sums of the blocks of a batch
        """
        per_trace = self._n_frames_padded + 2 * self._rank4 + self._n_blocks * self._n_slots
        return 4 * self._get_batch(n_traces, tiled_width) * per_trace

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
        # the coefficients: B^T y of each envelope by blocks of 64 frames and the solves in place, then one step of
        # iterative refinement: B^T (y - B c) in the same way, and the solutions added to the coefficients
        # (_set_right_sides, spline_coefficients.wgsl, spline_solve.wgsl)
        corrections = self._buffer("corrections", 4 * batch * rank4)
        partials = self._buffer("partials", 4 * batch * self._n_blocks * self._n_slots)
        encode_right_sides = self._set_right_sides(envelope, partials, batch_coefficients, corrections, batches)
        solve_constants = {"rank": self._rank, "rank4": rank4}
        solve = self._shader("spline_solve", entry_point="band_solve_traces")
        set_constants_and_resources(solve, solve_constants, {1: self._factor, 2: batch_coefficients})
        correct = self._shader("spline_solve", entry_point="band_solve_corrections")
        set_constants_and_resources(correct, solve_constants, {1: self._factor, 2: corrections, 4: batch_coefficients})
        for shader in (solve, correct):
            shader.set_uniform(3, batches)
        constants = {"n_frames": n_frames, "n_frames_padded": n_frames_padded, "n_vec4": rank4 // 4}
        trend_resources = {1: batch_coefficients, 2: self._basis, 4: self._frame_groups}
        rows = tiled_width is None and self._subtract_rows
        if rows:
            subtract = self._shader("subtract_trend_rows")
        else:
            subtract = self._shader("subtract_trend", (tiled_width, int16_values))
            constants |= {**layout, "int16_values": int16_values, "offset": offset}
        set_constants_and_resources(subtract, constants, {0: traces, **trend_resources})
        subtract.set_uniform(3, batches)

        n_segments = -(-n_frames // self._segments[tiled_width is not None][0])
        for i, (n, first, _, _) in enumerate(batches.tolist()):
            maximin.encode(encoder, n_segments, *dispatch_grid(n), uniform_entry=i)
            encode_right_sides(encoder, i, n, False)
            solve.encode(encoder, *dispatch_grid(-(-n // 256)), uniform_entry=i)
            encode_right_sides(encoder, i, n, True)
            correct.encode(encoder, *dispatch_grid(-(-n // 256)), uniform_entry=i)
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

    def _set_right_sides(
        self,
        envelope: wgpu.GPUBuffer,
        partials: wgpu.GPUBuffer,
        coefficients: wgpu.GPUBuffer,
        corrections: wgpu.GPUBuffer,
        batches: np.ndarray,
    ) -> Callable[[wgpu.GPUCommandEncoder, int, int, bool], None]:
        """
        The kernels of the right-hand sides of the solves of encode for the batches of envelopes. Returns a function of
        (encoder, i, n, refinement) that encodes the right-hand sides of batch i of n envelopes y into coefficients,
        B^T y, or with refinement into corrections, B^T (y - B c), c the coefficients of the first solve, after y - B c
        replaces y in the buffer envelope (subtract_trend.wgsl): the partial sums of the blocks into partials
        (block_products of spline_coefficients.wgsl), then their sums (block_sums)
        """
        n_frames, n_frames_padded, rank4 = self._n_frames, self._n_frames_padded, self._rank4
        product_constants = {
            "rank": self._rank,
            "rank4": rank4,
            "n_frames": n_frames,
            "n_frames_padded": n_frames_padded,
            "n_slots": self._n_slots,
        }
        products = self._shader("spline_coefficients", entry_point="block_products")
        set_constants_and_resources(
            products, product_constants, {0: envelope, 1: self._basis, 2: self._frame_groups, 6: partials}
        )
        products.set_uniform(4, batches)
        sum_resources = {2: self._frame_groups, 3: self._supports, 6: partials}
        sums = self._shader("spline_coefficients", "coefficients", entry_point="block_sums")
        set_constants_and_resources(sums, product_constants, {**sum_resources, 5: coefficients})
        correction_sums = self._shader("spline_coefficients", "corrections", entry_point="block_sums")
        set_constants_and_resources(correction_sums, product_constants, {**sum_resources, 5: corrections})
        for shader in (sums, correction_sums):
            shader.set_uniform(4, batches)
        constants = {"n_frames": n_frames, "n_frames_padded": n_frames_padded, "n_vec4": rank4 // 4}
        trend_resources = {1: coefficients, 2: self._basis, 4: self._frame_groups}
        # y - B c of the envelopes, in rows from the first row of the buffer envelope: [n, 0, 0, 0] for each batch
        if self._subtract_rows:
            residuals = self._shader("subtract_trend_rows", "envelope")
            set_constants_and_resources(residuals, constants, {0: envelope, **trend_resources})
        else:
            residuals = self._shader("subtract_trend", "envelope")
            set_constants_and_resources(residuals, constants | {"tiled": False}, {0: envelope, **trend_resources})
        envelope_batches = np.zeros_like(batches)
        envelope_batches[:, 0] = batches[:, 0]
        residuals.set_uniform(3, envelope_batches)

        def encode_right_sides(encoder: wgpu.GPUCommandEncoder, i: int, n: int, refinement: bool):
            if refinement:
                # workgroups of 64 frames of 16 traces (subtract_trend_rows.wgsl), or of 256 values
                if self._subtract_rows:
                    grid = dispatch_grid(-(-n // 16) * -(-n_frames // 64))
                else:
                    grid = dispatch_grid(-(-n * n_frames_padded // 256))
                residuals.encode(encoder, *grid, uniform_entry=i)
            products.encode(encoder, *dispatch_grid(-(-n * self._n_blocks * self._n_slots // 256)), uniform_entry=i)
            sum_grid = dispatch_grid(-(-n * rank4 // 256))
            (correction_sums if refinement else sums).encode(encoder, *sum_grid, uniform_entry=i)

        return encode_right_sides
