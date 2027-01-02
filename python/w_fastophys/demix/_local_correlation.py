"""
masknmf's local correlation image (get_local_correlation_structure) on the GPU, see LocalCorrelationImage
"""

import numpy as np
import pygfx
import wgpu

from ..core._gpu import (
    set_constants_and_resources,
    create_buffer,
    create_empty_buffer,
    read_buffer,
    dispatch_grid,
    get_fitting_constant,
    get_subgroup_size,
    next_power_of_two,
    round_up,
)
from ..core._computation import GPUComputation
from ..core._detrend import SplineDetrender
from ..compress._buffers import CompressionBuffers
from ._buffers import SignalBuffers

SIGNS = {"unconstrained": 0, "positive": 1, "negative": 2}


class LocalCorrelationImage(GPUComputation):
    """
    masknmf's local correlation image (get_local_correlation_structure): the mean correlation of each pixel's residual
    trace with those of the adjacent pixels, the traces thresholded at their median absolute deviation and normalized
    with the robust noise term. Superpixel initialization finds its peaks, at the end of a pass it is the global
    residual correlation image.

    Band by band, one row of cells at a time: the residual traces of the band (residual_traces.wgsl, with
    V - q0 q1 from subtract_ring.wgsl in a buffer of the size of V for the call), detrended by a SplineDetrender if
    given, the statistics of each trace (trace_statistics.wgsl) and the correlations with the pixels to the left and
    above (neighbor_correlations.wgsl, the row above from the previous band), then the means (neighbor_average.wgsl).
    trace_statistics.wgsl counts through subgroups of at least 32 invocations, trace_statistics_workgroup.wgsl through
    workgroup memory on devices without them. At most 32 frames per invocation of a workgroup: 32768 frames with 1024
    invocations. Each band is a submission of its own, and the detrender of a band several
    (SplineDetrender.get_submission_traces): the driver resets the GPU when a submission runs for seconds.

    Parameters
    ----------
    compression: CompressionBuffers

    n_frame_groups: int
        the frames of the correlations are split into this many groups, summed by separate workgroups
    """

    # the kernel of the residual traces of a band, a file of kernels/ without its extension
    _residual_traces_kernel = "residual_traces"
    # the kernel of the statistics of the traces on devices with subgroups of at least 32 invocations
    _trace_statistics_kernel = "trace_statistics"
    # the kernel of the correlations of adjacent pixels
    _neighbor_correlations_kernel = "neighbor_correlations"

    def __init__(self, compression: CompressionBuffers, n_frame_groups: int = 8):
        super().__init__()
        device = pygfx.renderers.wgpu.get_shared().device
        self._compression = compression
        self._n_groups = n_frame_groups
        height, width = compression.fov_shape
        n_pixels = height * width
        # 8 vec4s of frames per invocation of a workgroup
        max_frames = 4 * 8 * device.limits["max-compute-invocations-per-workgroup"]
        if compression.n_frames_padded > max_frames:
            raise ValueError(
                f"trace_statistics.wgsl holds at most {max_frames} frames per trace on this device, got "
                f"{compression.n_frames_padded}"
            )
        subgroup_size = get_subgroup_size()
        self._subgroups = subgroup_size is not None and subgroup_size >= 32

        n_band_pixels = compression.cell_size * width
        self._traces = create_empty_buffer(device, 4 * n_band_pixels * compression.n_frames_padded)
        self._carry_traces = create_empty_buffer(device, 4 * width * compression.n_frames_padded)
        self._stats = create_empty_buffer(device, 16 * n_band_pixels)
        self._carry_stats = create_empty_buffer(device, 16 * width)
        self._partial = create_empty_buffer(device, 16 * n_frame_groups * n_pixels)
        self._image = create_empty_buffer(device, 4 * n_pixels)
        # the pixel-major view of a without signals
        self._no_entries = create_buffer(device, np.zeros(n_pixels + 1, dtype=np.uint32))

    def compute(
        self,
        noise: float,
        mad_threshold: int = 1,
        sign: str = "unconstrained",
        signals: SignalBuffers | None = None,
        detrender: SplineDetrender | None = None,
    ):
        """
        The local correlation image of the residual U V - a c^T - U q0 q1 of signals with their ring term, or of U V
        without signals, with masknmf's robust noise term noise (``CorrelationImages.robust_noise``), the residual
        traces detrended by detrender if given. A mad_threshold of 0 keeps all frames whatever the sign, as masknmf
        does.
        """
        device = pygfx.renderers.wgpu.get_shared().device
        comp = self._compression
        if detrender is not None and detrender.n_frames != comp.n_frames:
            raise ValueError(f"the detrender is for {detrender.n_frames} frames, not {comp.n_frames}")
        tiles = comp.spatial_compressed
        height, width = comp.fov_shape
        cell_size = comp.cell_size
        n_cells_y, n_cells_x = comp.n_cells
        n4 = comp.n_frames_padded // 4
        n_band_pixels = cell_size * width
        sign_index = SIGNS[sign] if mad_threshold != 0 else 0

        encoder = self._new_encoder()
        v = comp.temporal_compressed
        if signals is None:
            pixel_ptr = pixel_entries = pixel_signals = a_values = c = self._no_entries
        else:
            b = signals.buffers
            pixel_ptr, pixel_entries, pixel_signals = b["pixel_ptr"], b["pixel_entries"], b["pixel_signals"]
            a_values, c = b["a_values"], b["temporal_demixed"]
            rrp = signals.ring_rank_padded
            # V' = V - q0 q1 for the duration of the call
            if rrp > 0:
                v = create_empty_buffer(device, 16 * comp.rank * n4)
                shader = self._shader("subtract_ring")
                set_constants_and_resources(
                    shader,
                    {"rank": comp.rank, "n4": n4, "ring_rank_padded": rrp},
                    {0: comp.temporal_compressed, 1: b["ring_left"], 2: b["ring_right"], 3: v},
                )
                shader.encode(encoder, -(-n4 // 256), -(-comp.rank // 8))

        bands = np.zeros((n_cells_y, 4), dtype=np.uint32)
        bands[:, 0] = np.arange(n_cells_y)
        bands[1:, 1] = 1
        traces = self._shader(self._residual_traces_kernel)
        set_constants_and_resources(
            traces,
            {"cell_size": cell_size, "n_cells_x": n_cells_x, "max_cell_cols": comp.max_cell_cols, "n4": n4},
            {
                0: tiles.cell_col_ptr,
                1: tiles.cell_cols,
                2: tiles.tiles,
                3: v,
                4: pixel_ptr,
                5: pixel_entries,
                6: pixel_signals,
                7: a_values,
                8: c,
                9: self._traces,
            },
        )
        traces.set_uniform(10, bands)
        if self._subgroups:
            statistics = self._shader(self._trace_statistics_kernel)
        else:
            statistics = self._shader("trace_statistics_workgroup", reductions=True)
        # invocations per trace, the smallest power of two of at least 64 with at most 8 vec4s of frames each
        wg_size = max(64, next_power_of_two(-(-n4 // 8)))
        set_constants_and_resources(
            statistics,
            {
                "wg_size": wg_size,
                "n_frames": comp.n_frames,
                "n4": n4,
                "n_slots": -(-n4 // wg_size),
                "mad_threshold": float(mad_threshold),
                "sign": sign_index,
            },
            {0: self._traces, 1: self._stats},
        )
        noise_term = np.array([np.float32(comp.n_frames) * np.float32(noise) ** 2], dtype=np.float32)
        statistics.set_uniform(2, np.array([n_band_pixels, noise_term.view(np.uint32)[0], 0, 0], dtype=np.uint32))
        correlations = self._shader(self._neighbor_correlations_kernel)
        constants = {
            "cell_size": cell_size,
            "n_cells_x": n_cells_x,
            "n_cells_y": n_cells_y,
            "n4": n4,
            "n_frames": comp.n_frames,
            "group4": round_up(-(-n4 // self._n_groups), 4),
            "sign": sign_index,
        }
        # the vec4s of frames staged at once, as many as the workgroup memory of the device holds
        constants["chunk4"] = get_fitting_constant(
            f"{self._neighbor_correlations_kernel}.wgsl", constants, "chunk4", range(8, 0, -1)
        )
        set_constants_and_resources(
            correlations,
            constants,
            {0: self._traces, 1: self._carry_traces, 2: self._stats, 3: self._carry_stats, 4: self._partial},
        )
        correlations.set_uniform(5, bands)

        last_row = (cell_size - 1) * width
        # a submission per band, and the detrender of a band in submissions of its own (get_submission_traces): the
        # driver resets the GPU when a submission runs for seconds (the Radeon 780M after 10 s)
        chunk_traces = n_band_pixels if detrender is None else detrender.get_submission_traces()
        for band in range(n_cells_y):
            traces.encode(encoder, -(-n4 // 8), n_cells_x, uniform_entry=band)
            if detrender is not None:
                for first in range(0, n_band_pixels, chunk_traces):
                    last = min(first + chunk_traces, n_band_pixels)
                    detrender.encode(encoder, self._traces, last, first_trace=first)
                    self._submit(encoder)
                    encoder = self._new_encoder()
            statistics.encode(encoder, *dispatch_grid(n_band_pixels))
            correlations.encode(encoder, self._n_groups, n_cells_x, uniform_entry=band)
            # the band's last row for the next band
            encoder.copy_buffer_to_buffer(self._traces, 16 * last_row * n4, self._carry_traces, 0, 16 * width * n4)
            encoder.copy_buffer_to_buffer(self._stats, 16 * last_row, self._carry_stats, 0, 16 * width)
            self._submit(encoder)
            encoder = self._new_encoder()
        average = self._shader("neighbor_average")
        set_constants_and_resources(
            average,
            {"height": height, "width": width, "n_groups": self._n_groups},
            {0: self._partial, 1: self._image},
        )
        average.encode(encoder, *dispatch_grid(-(-height * width // 256)))
        self._submit(encoder)

    def get_image(self) -> np.ndarray:
        """[height, width] the local correlation image of the last ``compute``"""
        return read_buffer(self._image, np.float32, self._compression.fov_shape).copy()

    @property
    def image(self) -> wgpu.GPUBuffer:
        """[n_pixels] the local correlation image of the last ``compute``, pixels in row-major order"""
        return self._image
