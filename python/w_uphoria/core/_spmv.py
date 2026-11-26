"""The starting point: sparse matrix-vector products of A C[:, t] into a texture (SpMVImage)"""

from dataclasses import dataclass
from typing import Literal

import numpy as np
import scipy.sparse
import wgpu
import pygfx
import fastplotlib as fpl
from fastplotlib.graphics.features import TextureArray

from ._shader import ComputeShader
from ._gpu import SHADER_DIR, create_storage_buffer


@dataclass
class MatrixCSR:
    """organize our CSR buffers"""

    indptr: wgpu.GPUBuffer
    indices: wgpu.GPUBuffer
    values: wgpu.GPUBuffer


class SpMVImage:
    """
    Sparse matrix-vector multiply with the result stored in a Texture that can
    be visualized as a fastplotlib ImageGraphic.

    Parameters
    ----------
    A: scipy.sparse.csr_matrix
        Spatial components, shape is [p, k]

    C: np.ndarray
        dense array of temporal components, shape is [k, T]

    shape: (int, int)
        2D shape of the image that A @ C[:, t] represents, i.e. FOV shape

    scale_factor: np.ndarray
        scale factor image from masknmf

    scale_add: np.ndarray
        scale addition from masknmf

    """

    def __init__(
        self,
        A: scipy.sparse.csr_matrix,
        C: np.ndarray,
        shape: tuple[int, int],
        scale_factor: np.ndarray = None,
        scale_add: np.ndarray = None,
        workgroup_size: int = 32,
        benchmark: bool = False,
        spmv_mode: Literal["scalar", "vector"] = "vector",
    ):
        # get the shapes of things
        p, k = A.shape
        _, T = C.shape
        m, n = shape
        self._workgroup_size = workgroup_size

        if spmv_mode == "vector" and workgroup_size != 32:
            raise ValueError

        self._spmv_mode = spmv_mode

        # we only use scaling for the PMD results
        if scale_factor is None:
            scale_factor = np.ones(shape=(p,), dtype=np.float32)

        if scale_add is None:
            scale_add = np.zeros(shape=(p,), dtype=np.float32)

        device = pygfx.renderers.wgpu.get_shared().device

        self._p, self._T = p, T
        self._m, self._n = m, n

        # create GPU buffers
        self._A = MatrixCSR(
            indptr=create_storage_buffer(
                device, np.ascontiguousarray(A.indptr, np.uint32)
            ),
            indices=create_storage_buffer(
                device, np.ascontiguousarray(A.indices, np.uint32)
            ),
            values=create_storage_buffer(
                device, np.ascontiguousarray(A.data, np.float32)
            ),
        )
        self._C = create_storage_buffer(device, np.ascontiguousarray(C))
        self._scale_factor = create_storage_buffer(device, scale_factor)
        self._scale_add = create_storage_buffer(device, scale_add)

        # fastplotlib TextureArray to write the data into so we can visualize it
        self._texture_array = TextureArray(
            data=np.zeros((m, n), dtype=np.float32),
            cpu_buffer=False,  # buffer only exists on the GPU
            usage=(
                wgpu.TextureUsage.STORAGE_BINDING  # used in compute kernel
                | wgpu.TextureUsage.TEXTURE_BINDING  # used as a texture
                | wgpu.TextureUsage.COPY_SRC  # allow compute kernel to write to it
                | wgpu.TextureUsage.COPY_DST
            ),
        )

        # fastplotlib uses a TextureArray which represents an array of textures, not used here but it's useful for
        # very large images. So we just get the actual texture by indexing the (0, 0) texture in the array
        self._texture = self._texture_array.buffer[0, 0]

        self._benchmark = benchmark
        self._timings = list()

        # create compute shader module, set resources
        self._compute_shader = ComputeShader(
            SHADER_DIR.joinpath(f"spmv_csr_{self._spmv_mode}.wgsl").read_text(),
            entry_point="spmv_csr",
            report_time=self._benchmark,
        )
        self._compute_shader.set_constant("wg_size", self._workgroup_size)
        self._compute_shader.set_constant("T", T)
        self._compute_shader.set_constant("n_cols", n)
        self._compute_shader.set_resource(0, self._A.indptr)
        self._compute_shader.set_resource(1, self._A.indices)
        self._compute_shader.set_resource(2, self._A.values)
        self._compute_shader.set_resource(3, self._C)
        self._compute_shader.set_resource(5, self._texture)
        self._compute_shader.set_resource(6, self._scale_factor)
        self._compute_shader.set_resource(7, self._scale_add)

        self._t = np.array([0], dtype=np.uint32)

        vmin, vmax = self.estimate_vmin_vmax()

        self._image_graphic = fpl.ImageGraphic(
            self._texture_array, vmin=vmin, vmax=vmax, cmap="viridis"
        )

        self.dispatch()

    @property
    def image_graphic(self) -> fpl.ImageGraphic:
        return self._image_graphic

    def estimate_vmin_vmax(self) -> tuple[float, float]:
        """
        Estimate (vmin, vmax) by computing 10 frames
        """
        n_samples = min(10, self._T - 1)

        if n_samples < 1:
            return 0.0, 1.0

        timepoints = np.unique(
            np.linspace(1, self._T - 1, n_samples).round().astype(int)
        )

        vmin = np.inf
        vmax = -np.inf

        for t in timepoints:
            self.t = t
            frame = self.to_numpy()
            vmin = min(vmin, float(frame.min()))
            vmax = max(vmax, float(frame.max())) / 2

        return vmin, vmax

    def to_numpy(self) -> np.ndarray:
        """
        Download the current image from the GPU and get as a numpy array
        """
        device = pygfx.renderers.wgpu.get_shared().device
        wgpu_texture = pygfx.renderers.wgpu.engine.update.ensure_wgpu_object(
            self._texture
        )

        buf = device.queue.read_texture(
            source={"texture": wgpu_texture, "origin": (0, 0, 0), "mip_level": 0},
            data_layout={"offset": 0, "bytes_per_row": self._n * 4},
            size=(self._n, self._m, 1),
        )

        return np.frombuffer(buf, dtype=np.float32).reshape(self._m, self._n)

    @property
    def t(self) -> int:
        """get or set the current t index vlaue"""
        return self._t[0]

    @t.setter
    def t(self, value: int):
        self._t[0] = int(value)

        self._compute_shader.set_uniform(4, self._t)
        self._timings.append(self.dispatch())

    def dispatch(self):
        """run the compute shader"""

        if self._spmv_mode == "vector":
            n_wg = self._p
            nx = min(65535, n_wg)
            ny = (n_wg + nx - 1) // nx
        else:
            nx = (self._p + self._workgroup_size - 1) // self._workgroup_size
            ny = 1

        return self._compute_shader.dispatch(
            nx, ny, 1
        )

    def get_timings(self):
        if not self._benchmark:
            raise ValueError("Must create with benchmark=True to get stats")

        return np.asarray(self._timings)

    def clear_timings(self):
        self._timings = list()
