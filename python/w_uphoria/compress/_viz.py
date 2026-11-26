"""UVImage, a frame of the denoised movie shown as an ImageGraphic"""

import numpy as np
import wgpu
import pygfx
import fastplotlib as fpl
from fastplotlib.graphics.features import TextureArray

from ..core._shader import ComputeShader
from ..core._gpu import SHADER_DIR
from ._buffers import CompressionBuffers


class UVImage:
    """
    Frame of the denoised movie, (U @ V[:, t]) * noise_variance_image + mean_image, computed into a
    Texture that is shown as a fastplotlib ImageGraphic.

    Parameters
    ----------
    compression: CompressionBuffers

    benchmark: bool, default False
        record the compute time of every frame

    """

    def __init__(self, compression: CompressionBuffers, benchmark: bool = False):
        self._compression = compression
        height, width = compression.fov_shape

        self._texture_array = TextureArray(
            data=np.zeros((height, width), dtype=np.float32),
            cpu_buffer=False,
            usage=(
                wgpu.TextureUsage.STORAGE_BINDING
                | wgpu.TextureUsage.TEXTURE_BINDING
                | wgpu.TextureUsage.COPY_SRC
                | wgpu.TextureUsage.COPY_DST
            ),
        )
        self._texture = self._texture_array.buffer[0, 0]

        self._benchmark = benchmark
        self._timings = list()

        tiles = compression.spatial_compressed
        self._compute_shader = ComputeShader(
            SHADER_DIR.joinpath("uv_frame.wgsl").read_text(),
            entry_point="uv_frame",
            report_time=benchmark,
        )
        self._compute_shader.set_constant("cell_size", compression.cell_size)
        self._compute_shader.set_constant("n_cells_x", compression.n_cells[1])
        self._compute_shader.set_constant("n_frames_padded", compression.n_frames_padded)
        self._compute_shader.set_constant("max_cell_cols", compression.max_cell_cols)
        self._compute_shader.set_resource(0, tiles.cell_col_ptr)
        self._compute_shader.set_resource(1, tiles.cell_cols)
        self._compute_shader.set_resource(2, tiles.tiles)
        self._compute_shader.set_resource(3, compression.temporal_compressed)
        self._compute_shader.set_resource(5, self._texture)
        self._compute_shader.set_resource(6, compression.noise_variance_image)
        self._compute_shader.set_resource(7, compression.mean_image)

        self._t = np.array([0], dtype=np.uint32)
        self.t = 0

        vmin, vmax = self._compute_vmin_vmax()
        self._image_graphic = fpl.ImageGraphic(self._texture_array, vmin=vmin, vmax=vmax)

    @property
    def image_graphic(self) -> fpl.ImageGraphic:
        return self._image_graphic

    def _compute_vmin_vmax(self, n_samples: int = 10) -> tuple[float, float]:
        """min and max over ``n_samples`` frames spread across the movie"""
        vmin, vmax = np.inf, -np.inf
        for t in np.linspace(0, self._compression.n_frames - 1, n_samples).astype(int):
            self.t = t
            frame = self.to_numpy()
            vmin, vmax = min(vmin, float(frame.min())), max(vmax, float(frame.max()))

        self.t = 0
        return vmin, vmax

    def to_numpy(self) -> np.ndarray:
        """download the current frame from the GPU"""
        device = pygfx.renderers.wgpu.get_shared().device
        wgpu_texture = pygfx.renderers.wgpu.engine.update.ensure_wgpu_object(
            self._texture
        )
        height, width = self._compression.fov_shape

        buf = device.queue.read_texture(
            source={"texture": wgpu_texture, "origin": (0, 0, 0), "mip_level": 0},
            data_layout={"offset": 0, "bytes_per_row": width * 4},
            size=(width, height, 1),
        )

        return np.frombuffer(buf, dtype=np.float32).reshape(height, width)

    @property
    def t(self) -> int:
        """get or set the frame index"""
        return int(self._t[0])

    @t.setter
    def t(self, value: int):
        self._t[0] = int(value)
        self._compute_shader.set_uniform(4, self._t)

        n_cells_y, n_cells_x = self._compression.n_cells
        timing = self._compute_shader.dispatch(n_cells_x, n_cells_y)
        if self._benchmark:
            self._timings.append(timing)

    def get_timings(self) -> np.ndarray:
        """compute time of every frame in milliseconds"""
        if not self._benchmark:
            raise ValueError("Must create with benchmark=True to get timings")

        return np.asarray(self._timings)

    def clear_timings(self):
        self._timings = list()
