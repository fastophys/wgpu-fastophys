"""GPUComputation, the base of the computations of several kernels"""

import numpy as np
import wgpu
import pygfx

from ._shader import ComputeShader
from ._gpu import check_buffer_size, dispatch_grid, load_shader, set_constants_and_resources
from ._gemm import GEMM, Gram


class GPUComputation:
    """
    Base of the computations of several kernels (FluctuatingBaseline, CorrelationImages): their shaders, GEMMs and
    buffers by name, created when first used, the command encoders they record into, and the small kernels they share.
    Subclasses that time the compute passes override ``_new_encoder`` and ``_submit`` (see benchmark_background.py).
    """

    def __init__(self):
        self._shaders = {}
        self._gemms = {}
        self._grams = {}
        self._buffers = {}

    def _shader(
        self,
        name: str,
        key=None,
        reductions: bool = False,
        random: bool = False,
        entry_point: str | None = None,
        fft: bool = False,
    ) -> ComputeShader:
        """one shader object per kernel and key, so that sets of constants that alternate (e.g. for the sketch and
        the rank of the background) do not recreate each other's pipelines; the kernel is the entry point name of
        name.wgsl, or entry_point if given"""
        if (name, entry_point, key) not in self._shaders:
            self._shaders[(name, entry_point, key)] = load_shader(
                f"{name}.wgsl", entry_point=entry_point, reductions=reductions, random=random, fft=fft
            )
        return self._shaders[(name, entry_point, key)]

    def _gemm(
        self, name: str, target_workgroups: int = 512, n_splits: int | None = None, accumulate_splits: bool = False
    ) -> GEMM:
        if name not in self._gemms:
            self._gemms[name] = GEMM(name, target_workgroups, n_splits, accumulate_splits)
        return self._gemms[name]

    def _gram(self, name: str, n_rows: int) -> Gram:
        """one Gram per name and number of rows, whose constants they are, see ``_shader``"""
        if (name, n_rows) not in self._grams:
            self._grams[(name, n_rows)] = Gram(name)
        return self._grams[(name, n_rows)]

    def _buffer(self, name: str, nbytes: int) -> wgpu.GPUBuffer:
        self._buffers[name] = check_buffer_size(self._buffers.get(name), nbytes)
        return self._buffers[name]

    def destroy(self):
        """
        frees the buffers by name and the partial products of the GEMMs now, instead of when they are collected; they
        are created again when used
        """
        for buffer in self._buffers.values():
            buffer.destroy()
        self._buffers.clear()
        for gemm in self._gemms.values():
            gemm.destroy()

    def _encode_x_sub_y(
        self,
        encoder: wgpu.GPUCommandEncoder,
        key: str,
        x: wgpu.GPUBuffer,
        y: wgpu.GPUBuffer,
        out: wgpu.GPUBuffer,
        n: int,
        y_stride: int,
    ):
        """out = x - y[::y_stride] over n entries, see x_sub_y.wgsl"""
        shader = self._shader("x_sub_y", key)
        set_constants_and_resources(shader, {}, {0: x, 1: y, 2: out})
        shader.set_uniform(3, np.array([n, y_stride, 0, 0], dtype=np.uint32))
        shader.encode(encoder, *dispatch_grid(-(-n // 256)))

    def _encode_transpose(
        self,
        encoder: wgpu.GPUCommandEncoder,
        key: str,
        src: wgpu.GPUBuffer,
        n_rows: int,
        n_cols: int,
        dst: wgpu.GPUBuffer,
        dst_stride: int,
    ):
        """dst [n_cols, dst_stride] = src^T for src [n_rows, n_cols], see transpose.wgsl"""
        shader = self._shader("transpose", key)
        set_constants_and_resources(
            shader, {"n_rows": n_rows, "n_cols": n_cols, "dst_stride": dst_stride}, {0: src, 1: dst}
        )
        shader.encode(encoder, -(-n_cols // 16), -(-n_rows // 16))

    def _encode_row_sums(
        self,
        encoder: wgpu.GPUCommandEncoder,
        key: str,
        x: wgpu.GPUBuffer,
        stride: int,
        first: int,
        last: int,
        out: wgpu.GPUBuffer,
        n_rows: int,
    ):
        """out [n_rows] = sums of the rows of x [n_rows, stride] over the columns first:last, see row_sums.wgsl"""
        shader = self._shader("row_sums", key, reductions=True)
        set_constants_and_resources(
            shader, {"x_stride4": stride // 4, "first": first, "last": last}, {0: x, 1: out}
        )
        shader.set_uniform(2, np.array([n_rows, 0, 0, 0], dtype=np.uint32))
        shader.encode(encoder, *dispatch_grid(n_rows))

    def _new_encoder(self) -> wgpu.GPUCommandEncoder:
        return pygfx.renderers.wgpu.get_shared().device.create_command_encoder()

    def _submit(self, encoder: wgpu.GPUCommandEncoder):
        pygfx.renderers.wgpu.get_shared().device.queue.submit([encoder.finish()])
