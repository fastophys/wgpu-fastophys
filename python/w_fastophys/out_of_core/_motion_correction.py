"""
masknmf's piecewise rigid motion correction of a raw movie with the shifts estimated in the first read of the
out-of-core compression (docs/out_of_core/out_of_core_svd.pdf), see OutOfCoreMotionCorrection
"""

from collections.abc import Callable

import numpy as np
import torch
import wgpu

from ..core._tiles import get_tiled_width
from ..motion_correct._correction import MAX_CORRECTION_BYTES, MotionCorrection, RawFrameUploader
from ..motion_correct._correctors import SINC_MARGIN, PiecewiseRigidMotionCorrector


def get_tile_bytes(shape: tuple[int, int, int], n_frames: int) -> int:
    """the bytes of n_frames float32 frames in tiles of a movie of shape, see MotionCorrection.correct_frames"""
    return 4 * n_frames * shape[1] * get_tiled_width(shape[2])


class OutOfCoreMotionCorrection(MotionCorrection):
    """
    masknmf's piecewise rigid motion correction of a raw movie for the two reads of the out-of-core compression, the
    frames corrected in float32 as masknmf corrects them. In the first read (estimate), motion_corrector, with its
    template, estimates the shifts of each batch of frames (its motion_correct), and the batch is corrected with them.
    In the second read (correct_frames of MotionCorrection), the frames are corrected with the same shifts, which
    registration, masknmf's registration array of motion_correct, holds after the first read.

    The rigid correction is not done so: masknmf's rigid window depends on the largest shift of all frames, so that the
    frames before it would have other values in the first read. OutOfCoreCompressor estimates rigid shifts before the
    reads.

    Parameters
    ----------
    movie
        the raw movie [n_frames, height, width] of 8-bit or 16-bit integers
    motion_corrector: PiecewiseRigidMotionCorrector
        the motion corrector, with its template
    """

    def __init__(self, movie, motion_corrector: PiecewiseRigidMotionCorrector):
        if not isinstance(motion_corrector, PiecewiseRigidMotionCorrector):
            raise ValueError("the first read estimates piecewise rigid shifts only, see OutOfCoreMotionCorrection")
        # a MotionCorrection without a registration array: the shifts estimated so far, 0 for the other frames
        RawFrameUploader.__init__(self, MAX_CORRECTION_BYTES)
        n_frames = movie.shape[0]
        grid = motion_corrector.get_patch_grid(movie)
        self._set_movie(movie, torch.zeros((n_frames, *grid, 2)), False, SINC_MARGIN)
        self._motion_corrector = motion_corrector
        # masknmf's registration array of motion_correct, after the first read
        self.registration = None

    def estimate(self, on_batch: Callable[[wgpu.GPUBuffer, int, int], None]):
        """
        The first read: the shifts of each batch of frames of motion_correct, then the batch corrected with them into
        float32 frames in tiles (see MotionCorrection.correct_frames), on_batch(tiles, start, n) for its n frames from
        frame start. The GPU buffers of the motion corrector are freed after the read.
        """
        _, height, _ = self._shape

        def correct_batch(raw: wgpu.GPUBuffer, start: int, n: int, shifts: np.ndarray):
            self._shifts[start : start + n] = torch.tensor(shifts)
            tiles = self._buffer("batch_tiles", get_tile_bytes(self._shape, n))
            raw_rows, chunk_frames, correct_chunk = self._prepare_band(0, height, slice(start, start + n), tiles, None)
            if raw_rows != (0, height):
                raise ValueError("the first read corrects the frames from all rows of the raw frames")
            for first in range(start, start + n, chunk_frames):
                correct_chunk(raw, first - start, first, min(first + chunk_frames, start + n))
            on_batch(tiles, start, n)

        self.registration = self._motion_corrector.motion_correct(self._movie, on_batch=correct_batch)
        self._motion_corrector.destroy()
