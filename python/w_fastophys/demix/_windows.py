"""
masknmf's local correlation image of a movie in windows of frames that overlap by half, for the demixers: the largest
value of each pixel over the local correlation images of the windows, each as the Demixer computes it for a movie of
the frames of the window
"""

from collections.abc import Callable

import numpy as np
import pygfx
import wgpu

from ..compress._buffers import CompressionBuffers
from ..core._computation import GPUComputation
from ..core._detrend import SplineDetrender
from ..core._gpu import create_empty_buffer, round_up, set_constants_and_resources
from ._buffers import SignalBuffers
from ._correlation import CorrelationImages

# the frames of the windows of the local correlation images of the demixers, which overlap by half, and without a given
# window the most frames of a movie whose image is that of all its frames: windows cost 1.5 to 2 times that image, and
# help only for neurons that are active in a small part of a long movie
WINDOW_FRAMES = 10_000
WINDOW_THRESHOLD_FRAMES = 20_000


def get_window_frames(n_frames: int, window_frames: int | None = None) -> int:
    """the frames of the windows of the local correlation images of a movie of n_frames frames: window_frames if given,
    else WINDOW_FRAMES for a movie of more than WINDOW_THRESHOLD_FRAMES frames, else all frames; at most n_frames"""
    if window_frames is None:
        window_frames = WINDOW_FRAMES if n_frames > WINDOW_THRESHOLD_FRAMES else n_frames
    return min(window_frames, n_frames)


def get_window_starts(n_frames: int, window_frames: int) -> list[int]:
    """the first frames of the windows of window_frames frames every window_frames // 2 frames, the last one ending at
    the last frame"""
    if n_frames <= window_frames:
        return [0]
    starts = list(range(0, n_frames - window_frames + 1, window_frames // 2))
    return starts if starts[-1] + window_frames == n_frames else starts + [n_frames - window_frames]


class WindowedCorrelationImage(GPUComputation):
    """
    The largest value of each pixel over masknmf's local correlation images of U V, or of the residual
    U V - a c^T - U q0 q1 of signals, in windows of window_frames frames every window_frames // 2 frames, the last one
    ending at the last frame (get_window_starts): each as the Demixer computes it for a movie of the frames of the
    window, with the robust noise term of these frames (CorrelationImages). The movie of a window, U of spatial with V
    of its frames, and its local correlation image (local_class) are made at the first image and kept, and so is the
    robust noise term of each window. With a ring term, V - q0 q1 of the window replaces V in its buffer
    (out_of_core/subtract_ring.wgsl, the sums of subtract_ring.wgsl in VRAM), and the local correlation image is that
    of the signals without the ring term.

    Parameters
    ----------
    spatial: CompressionBuffers
        U and its local projector, for the movies of the windows (with_temporal)

    mean_image, noise_image: np.ndarray
        the images [height, width] of the movies of the windows, as with_temporal takes them

    n_frames: int
        the frames of the movie

    window_frames: int
        the frames of a window, at most n_frames

    local_class: type
        LocalCorrelationImage, or a subclass of its values

    frame_batch_size: int
        masknmf's frame_batch_size, for the signals on the movie of a window
    """

    def __init__(
        self,
        spatial: CompressionBuffers,
        mean_image: np.ndarray,
        noise_image: np.ndarray,
        n_frames: int,
        window_frames: int,
        local_class: type,
        frame_batch_size: int,
    ):
        super().__init__()
        self._spatial = spatial
        self._mean_image = mean_image
        self._noise_image = noise_image
        self.n_frames = n_frames
        self.window_frames = window_frames
        self._local_class = local_class
        self._frame_batch_size = frame_batch_size
        # the movie of a window and its local correlation image, made at the first image, and the robust noise term
        # of each window by its first frame
        self.movie = None
        self.local = None
        self._noise = {}

    def compute(
        self,
        write_v: Callable[[int, wgpu.GPUBuffer], None],
        write_c: Callable[[int, wgpu.GPUBuffer], None],
        write_q1: Callable[[int, wgpu.GPUBuffer], None],
        mad_threshold: int = 1,
        sign: str = "unconstrained",
        signals: SignalBuffers | None = None,
        detrender: SplineDetrender | None = None,
    ) -> np.ndarray:
        """
        The image [height, width] of the residual of signals, or of U V without signals, with mad_threshold and sign,
        the traces detrended by detrender, a SplineDetrender of window_frames frames, if given. For the window from
        frame first, write_v(first, v) writes V of its frames into v [rank, window_frames rounded up to 4]; with
        signals, write_c(first, c) writes their c of these frames into c [n_signals, window_frames rounded up to 4];
        with a ring term, write_q1(first, q1) writes q1 of these frames into q1 [ring rank padded, window_frames
        rounded up to 4]; each 0 beyond the frames.
        """
        device = pygfx.renderers.wgpu.get_shared().device
        rank = self._spatial.rank
        window = self.window_frames
        n_frames_padded = round_up(window, 4)
        if self.local is None:
            v_buffer = create_empty_buffer(device, 4 * rank * n_frames_padded)
            self.movie = self._spatial.with_temporal(v_buffer, self._mean_image, self._noise_image, window)
            self.local = self._local_class(self.movie)
        movie, local = self.movie, self.local
        v_buffer = movie.temporal_compressed
        window_signals = None
        subtract = None
        window_q1 = None
        if signals is not None:
            s = signals.structures
            window_signals = SignalBuffers.from_buffers(
                movie,
                s["a_pixels"].astype(np.int64),
                np.repeat(np.arange(signals.n_signals), np.diff(s["a_ptr"])),
                signals.n_signals,
                signals.buffers["a_values"],
                create_empty_buffer(device, 4 * signals.n_signals * n_frames_padded),
                signals.buffers["b"],
                self._frame_batch_size,
            )
            if signals.ring_rank > 0:
                # V - q0 q1 of the window in place, q1 of its frames in a buffer of their own
                rrp = signals.ring_rank_padded
                window_q1 = self._buffer("window_q1", 4 * rrp * n_frames_padded)
                subtract = self._shader("out_of_core/subtract_ring")
                set_constants_and_resources(
                    subtract,
                    {"rank": rank, "n4": n_frames_padded // 4, "ring_rank_padded": rrp},
                    {0: v_buffer, 1: signals.buffers["ring_left"], 2: window_q1},
                )
        height, width = self._spatial.fov_shape
        image = np.full((height, width), -np.inf, dtype=np.float32)
        for first in get_window_starts(self.n_frames, window):
            write_v(first, v_buffer)
            if first not in self._noise:
                correlation = CorrelationImages(movie)
                self._noise[first] = correlation.robust_noise
                correlation.destroy()
            if window_signals is not None:
                write_c(first, window_signals.buffers["temporal_demixed"])
            if subtract is not None:
                write_q1(first, window_q1)
                encoder = self._new_encoder()
                # workgroups of 256 vec4s of frames of 8 rows
                subtract.encode(encoder, -(-(n_frames_padded // 4) // 256), -(-rank // 8))
                self._submit(encoder)
            local.compute(self._noise[first], mad_threshold, sign, window_signals, detrender)
            np.maximum(image, local.get_image(), out=image)
        return image

    def destroy(self):
        """frees V of the movie of a window, the buffers of its local correlation image and the buffers by name now"""
        if self.local is not None:
            self.local.destroy()
            self.movie.temporal_compressed.destroy()
        self.movie = self.local = None
        super().destroy()
