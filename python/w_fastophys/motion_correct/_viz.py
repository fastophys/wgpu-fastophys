"""
The GPU side of the compression viewer: frames of a movie motion corrected on the GPU (MotionCorrectedFrames)
"""

import numpy as np
import pygfx
import wgpu
import fastplotlib as fpl
from fastplotlib.graphics.features import TextureArray

from ..core._gpu import create_empty_buffer, load_shader, read_buffer, set_constants_and_resources
from ..core._tiles import get_tiled_width
from ._correction import MotionCorrection


class MotionCorrectedFrames:
    """
    Frame t of a masknmf RigidRegistrationArray or PiecewiseRigidRegistrationArray motion corrected on the GPU
    (MotionCorrection), computed into a Texture that is shown as a fastplotlib ImageGraphic, with the vmin and vmax of
    10 frames spread across the movie.

    Parameters
    ----------
    registration: RigidRegistrationArray | PiecewiseRigidRegistrationArray

    """

    def __init__(self, registration):
        device = pygfx.renderers.wgpu.get_shared().device
        self._n_frames, height, width = registration.shape
        self._fov_shape = (height, width)
        self._correction = MotionCorrection(registration)

        # the corrected frame in tiles, its rows get_tiled_width(width) values apart
        self._frame = create_empty_buffer(device, 4 * height * get_tiled_width(width))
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
        self._frame_texture = load_shader("frame_texture.wgsl")
        set_constants_and_resources(
            self._frame_texture,
            {"stride": get_tiled_width(width)},
            {0: self._frame, 1: self._texture_array.buffer[0, 0]},
        )

        self._t = 0
        vmin, vmax = self._compute_vmin_vmax()
        self._image_graphic = fpl.ImageGraphic(self._texture_array, vmin=vmin, vmax=vmax)

    @property
    def image_graphic(self) -> fpl.ImageGraphic:
        return self._image_graphic

    def _compute_vmin_vmax(self, n_samples: int = 10) -> tuple[float, float]:
        """min and max over ``n_samples`` frames spread across the movie"""
        vmin, vmax = np.inf, -np.inf
        for t in np.linspace(0, self._n_frames - 1, n_samples).astype(int):
            self.t = t
            frame = self.get_frame()
            vmin, vmax = min(vmin, float(frame.min())), max(vmax, float(frame.max()))

        self.t = 0
        return vmin, vmax

    @property
    def t(self) -> int:
        """get or set the frame index"""
        return self._t

    @t.setter
    def t(self, value: int):
        self._t = int(value)
        self._compute_frame()

    def _compute_frame(self):
        """frame t into the texture"""
        device = pygfx.renderers.wgpu.get_shared().device
        height, width = self._fov_shape
        self._correction.correct_frames(self._frame, slice(self._t, self._t + 1))
        encoder = device.create_command_encoder()
        self._frame_texture.encode(encoder, -(-width // 16), -(-height // 16))
        device.queue.submit([encoder.finish()])

    def get_frame(self) -> np.ndarray:
        """download the current frame from the GPU"""
        height, width = self._fov_shape
        return read_buffer(self._frame, np.float32, (height, get_tiled_width(width)))[:, :width]
