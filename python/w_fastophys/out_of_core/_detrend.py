"""
masknmf's maximin spline detrending of the traces of the local correlation images of OutOfCoreDemixer, with kernels of
its own: OutOfCoreSplineDetrender
"""

from collections.abc import Callable

import numpy as np
import pygfx
import wgpu

from ..core._detrend import SplineDetrender
from ..core._gpu import create_buffer, dispatch_grid, set_constants_and_resources
from ..core._kernel_config import SHADER_DIR
from ..core._shader import get_workgroup_storage_size

# the functions of a block of 64 frames of spline_products.wgsl at most
MAX_SLOTS = 8
# no partial sum in a row of the offsets of function_sums of spline_products.wgsl
NO_BLOCK = 0xFFFFFFFF


class OutOfCoreSplineDetrender(SplineDetrender):
    """
    The SplineDetrender of the local correlation images of OutOfCoreDemixer, the same values with the kernels of
    spline_products.wgsl for the right-hand sides of its solves: one invocation per trace and block of 64 frames for the
    partial sums of the blocks, those of the step of iterative refinement without writing y - B c into the envelopes,
    which keep y, and their sums from a table of the offsets of the blocks of each function. The kernels of the
    SplineDetrender where a block of 64 frames has more than MAX_SLOTS functions or where the partial sums of a trace do
    not fit in workgroup memory.
    """

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        # the buffer of the offsets of function_sums and the blocks of a function at most, made at the first use
        self._block_offsets = None
        # the kernels of spline_products.wgsl, unless a block has more than MAX_SLOTS functions or the partial sums of a
        # trace do not fit in the workgroup memory of function_sums
        wgsl = SHADER_DIR.joinpath("out_of_core/spline_products.wgsl").read_text()
        size = get_workgroup_storage_size(wgsl, {"n_frames": self._n_frames, "n_slots": self._n_slots})
        limit = pygfx.renderers.wgpu.get_shared().device.limits["max-compute-workgroup-storage-size"]
        self._own_kernels = self._n_slots <= MAX_SLOTS and size <= limit

    def _set_right_sides(
        self,
        envelope: wgpu.GPUBuffer,
        partials: wgpu.GPUBuffer,
        coefficients: wgpu.GPUBuffer,
        corrections: wgpu.GPUBuffer,
        batches: np.ndarray,
    ) -> Callable[[wgpu.GPUCommandEncoder, int, int, bool], None]:
        """SplineDetrender._set_right_sides with block_products, residual_products and function_sums of
        spline_products.wgsl"""
        if not self._own_kernels:
            return super()._set_right_sides(envelope, partials, coefficients, corrections, batches)
        constants = {
            "n_frames": self._n_frames,
            "n_frames_padded": self._n_frames_padded,
            "n_slots": self._n_slots,
            "n_vec4": self._rank4 // 4,
        }
        # both kernels bind the coefficients, which their common function reads with residual only
        resources = {0: envelope, 1: self._basis, 2: self._frame_groups, 3: coefficients, 6: partials}
        products = self._shader("out_of_core/spline_products", entry_point="block_products")
        set_constants_and_resources(products, constants, resources)
        residual_products = self._shader("out_of_core/spline_products", entry_point="residual_products")
        set_constants_and_resources(residual_products, constants, resources)
        offsets, max_blocks = self._get_block_offsets()
        sum_constants = {
            "n_frames": self._n_frames,
            "n_slots": self._n_slots,
            "rank": self._rank,
            "rank4": self._rank4,
            "max_blocks": max_blocks,
        }
        sums = self._shader("out_of_core/spline_products", "coefficients", entry_point="function_sums")
        set_constants_and_resources(sums, sum_constants, {5: coefficients, 6: partials, 7: offsets})
        correction_sums = self._shader("out_of_core/spline_products", "corrections", entry_point="function_sums")
        set_constants_and_resources(correction_sums, sum_constants, {5: corrections, 6: partials, 7: offsets})
        for shader in (products, residual_products, sums, correction_sums):
            shader.set_uniform(4, batches)

        def encode_right_sides(encoder: wgpu.GPUCommandEncoder, i: int, n: int, refinement: bool):
            # workgroups of 64 envelopes of a block, then one workgroup per envelope
            shader = residual_products if refinement else products
            shader.encode(encoder, -(-n // 64), self._n_blocks, uniform_entry=i)
            (correction_sums if refinement else sums).encode(encoder, *dispatch_grid(n), uniform_entry=i)

        return encode_right_sides

    def _get_block_offsets(self) -> tuple[wgpu.GPUBuffer, int]:
        """
        The buffer of the offsets of function_sums [rank, max_blocks] and max_blocks: for each function, the offsets
        b n_slots + k of its slot k in the partial sums of each block b of its support, the blocks that block_sums of
        spline_coefficients.wgsl adds, in block order, then NO_BLOCK
        """
        if self._block_offsets is None:
            device = pygfx.renderers.wgpu.get_shared().device
            functions = np.arange(self._rank)
            support_starts = np.searchsorted(self._first + 3, functions)
            support_ends = np.searchsorted(self._first, functions, side="right")
            # the first vec4 group of the functions of each block, frame_groups[64 b].x
            block_groups = self._first[64 * np.arange(self._n_blocks)] // 4
            rows = []
            for i in functions:
                blocks = np.arange(support_starts[i] // 64, (support_ends[i] - 1) // 64 + 1)
                slots = i - 4 * block_groups[blocks]
                used = (slots >= 0) & (slots < self._n_slots)
                rows.append(blocks[used] * self._n_slots + slots[used])
            max_blocks = max(row.size for row in rows)
            table = np.full((self._rank, max_blocks), NO_BLOCK, dtype=np.uint32)
            for i, row in enumerate(rows):
                table[i, : row.size] = row
            self._block_offsets = (create_buffer(device, table), max_blocks)
        return self._block_offsets
