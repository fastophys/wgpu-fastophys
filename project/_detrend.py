"""
masknmf's maximin spline detrending (MaximinSplineDetrend) on the GPU, see SplineDetrender
"""

from collections.abc import Sequence

import numpy as np
import pygfx
import torch
import wgpu
from masknmf.compression.preprocessing import MaximinSplineDetrend

from ._hals import (
    GPUComputation,
    compute_split_k,
    create_buffer,
    dispatch_grid,
    load_shader,
    round_up,
    set_constants_and_resources,
)
from ._kernel_config import KernelConfig, get_kernel_config
from ._motion_correction import TILE_WIDTH, get_tiled_width
from ._spmv import ComputeShader

# the floats of each of the two arrays of workgroup memory of maximin.wgsl at most, and at most what the workgroup
# memory of the device holds
SEGMENT_CAPACITY = 8000
# the max size of the envelope of a batch of traces
MAX_ENVELOPE_BYTES = 1 << 28


class SplineDetrender(GPUComputation):
    """
    masknmf's MaximinSplineDetrend on the GPU: each trace minus the least squares fit of its lower envelope by a
    B-spline basis, the envelope the rolling max of the rolling min over ``window`` frames of the trace smoothed by a
    Gaussian of width sigma (maximin.wgsl). The Gaussian and the basis are masknmf's, the solve matrix (B^T B)^-1 B^T
    is computed in float64 (masknmf: float32). The coefficients are a GEMM of the envelope with the solve matrix,
    subtract_trend.wgsl subtracts the trend. The kernel config at its creation sets the segment length of maximin.wgsl,
    and selects the variants spline_coefficients.wgsl and subtract_trend_rows.wgsl (see _kernel_config.py).

    Parameters
    ----------
    n_frames, num_knots, knot_positions, degree, window, sigma:
        masknmf's parameters of the same names
    """

    def __init__(
        self,
        n_frames: int,
        num_knots: int,
        knot_positions: Sequence[float] | None = None,
        degree: int = 3,
        window: int = 600,
        sigma: float = 10.0,
    ):
        super().__init__()
        device = pygfx.renderers.wgpu.get_shared().device
        if num_knots < 1:
            raise ValueError(f"num_knots must be >= 1, got {num_knots}")
        if window < 3:
            raise ValueError(f"window must be >= 3, got {window}")
        # a recording shorter than the window is one window
        window = min(window, n_frames)
        if window % 2 == 0:
            window += 1
        if sigma <= 0:
            raise ValueError(f"sigma must be > 0, got {sigma}")
        self.window = window
        self._half_window = window // 2
        self._radius = max(1, int(3 * sigma))
        capacity = min(SEGMENT_CAPACITY, device.limits["max-compute-workgroup-storage-size"] // 8)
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
        solve = np.zeros((self._rank4, self._n_frames_padded), dtype=np.float32)
        solve[:rank, :n_frames] = np.linalg.solve(basis.T @ basis, basis.T)
        self._solve = create_buffer(device, solve)
        if self._coefficients_two_passes:
            # the solve matrix transposed, [n_frames_padded, rank4]
            self._solve_t = create_buffer(device, np.ascontiguousarray(solve.T))
            self._spline_partials = load_shader("spline_coefficients.wgsl", entry_point="spline_partials")
            self._spline_sum = load_shader("spline_coefficients.wgsl", entry_point="spline_sum")

    @property
    def spline_rank(self) -> int:
        return self._basis.shape[1]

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
        the segment length of maximin.wgsl in a layout, see KernelConfig.get_segment_frames, and the largest extent of
        the stages of a segment: the trace, the smoothed trace and the padded rolling min
        """
        segment_frames = config.get_segment_frames(tiled, self.window, self._n_frames, self._max_segment_frames)
        capacity = max(
            min(self._n_frames, segment_frames + 4 * self._half_window + 2 * self._radius),
            min(self._n_frames, segment_frames + 2 * self._half_window) + 2 * self._half_window,
        )
        return segment_frames, capacity

    def _get_batch(self, n_traces: int, tiled_width: int | None) -> int:
        """the traces of a batch of encode: as many as their envelope fits in MAX_ENVELOPE_BYTES, whole rows when tiled"""
        batch = max(1, min(n_traces, MAX_ENVELOPE_BYTES // (4 * self._n_frames_padded)))
        if tiled_width is not None:
            batch = max(1, batch // tiled_width) * tiled_width
        return batch

    def get_encode_bytes(self, n_traces: int, tiled_width: int | None = None) -> int:
        """
        the bytes of the GPU buffers of encode for n_traces traces: the envelope and the coefficients of a batch, and
        the partial coefficients of its splits with spline_coefficients.wgsl
        """
        batch = self._get_batch(n_traces, tiled_width)
        n_bytes = 4 * batch * (self._n_frames_padded + self._rank4)
        if self._coefficients_two_passes:
            n_frames_padded = self._n_frames_padded
            n_splits, _ = compute_split_k(batch, self._rank4, n_frames_padded, n_splits=n_frames_padded // 256)
            n_bytes += 4 * n_splits * batch * self._rank4
        return n_bytes

    def _get_batches(self, n_traces: int, tiled_width: int | None) -> np.ndarray:
        """[n, first, 0, 0] for each batch of encode, the uniforms of its kernels"""
        batch = self._get_batch(n_traces, tiled_width)
        firsts = range(0, n_traces, batch)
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
                **self._get_layout(tiled_width),
            },
            {0: traces, 1: self._weights, 2: self._buffer("envelope", 4 * int(batches[0, 0]) * self._n_frames_padded)},
        )
        maximin.set_uniform(3, batches)
        return maximin

    def encode_maximin(
        self, encoder: wgpu.GPUCommandEncoder, traces: wgpu.GPUBuffer, n_traces: int, tiled_width: int | None = None
    ):
        """
        encodes the envelopes of encode alone (maximin.wgsl), batch after batch into the buffer envelope, so that the
        tuner (_tuning.py) can time them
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
    ):
        """
        Detrends n_traces traces in place, in rows [n_traces, n_frames_padded], or with tiled_width the pixels in
        row-major order of the rows of a movie in tiles (see TILE_WIDTH) of this width, n_traces a multiple of it.
        float32 traces, or with int16_values (tiled only) int16 values two per u32 to which offset is added: the
        detrended values replace them, rounded to int16, with no offset. Writes masknmf's coeffs transposed,
        [n_traces, round_up(spline_rank, 4)], to coefficients if given, from its row coefficients_offset on. In batches
        of traces whose envelope fits in MAX_ENVELOPE_BYTES, whole rows of a tiled movie.
        """
        if int16_values and tiled_width is None:
            raise ValueError("int16 traces must be in tiles, give tiled_width")
        rank4 = self._rank4
        n_frames, n_frames_padded = self._n_frames, self._n_frames_padded
        batch = self._get_batch(n_traces, tiled_width)
        layout = self._get_layout(tiled_width)
        n_batch_values = batch * n_frames_padded
        if tiled_width is not None:
            n_batch_values = batch // tiled_width * layout["n_tiles"] * TILE_WIDTH * n_frames
        batches = self._get_batches(n_traces, tiled_width)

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
            g = self._gemm("coefficients", n_splits=n_frames_padded // 256, accumulate_splits=True)
            g.set_arguments(envelope, self._solve, batch_coefficients, batch, rank4, n_frames_padded)
        constants = {"n_frames": n_frames, "n_frames_padded": n_frames_padded, "n_vec4": rank4 // 4}
        rows = tiled_width is None and self._subtract_rows
        if rows:
            subtract = self._shader("subtract_trend_rows")
        else:
            subtract = self._shader("subtract_trend", (tiled_width, int16_values))
            constants |= {**layout, "int16_values": int16_values, "offset": offset}
        set_constants_and_resources(subtract, constants, {0: traces, 1: batch_coefficients, 2: self._basis4})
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
