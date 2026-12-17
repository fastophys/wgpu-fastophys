"""The layout of a movie in tiles, see TILE_WIDTH"""

import numpy as np

from ._gpu import round_up

# The movie in tiles, as MotionCorrection.correct writes it and the Compressor reads it: the rows of each frame in tiles
# of TILE_WIDTH pixels, the frames of each tile of a row contiguous, pixel (r, c) of frame t at ((r n_tiles + c //
# TILE_WIDTH) n_frames + t) TILE_WIDTH + c % TILE_WIDTH, n_tiles the tiles of a row
TILE_WIDTH = 16


def get_tiled_width(width: int) -> int:
    """the pixels of a row of a movie in tiles, width rounded up to a multiple of TILE_WIDTH"""
    return round_up(width, TILE_WIDTH)


def untile_movie(values: np.ndarray, n_frames: int, width: int) -> np.ndarray:
    """the frames [n_frames, n_rows, width] of the values of a movie in tiles, see TILE_WIDTH"""
    tiled_width = get_tiled_width(width)
    tiles = values.reshape(-1, tiled_width // TILE_WIDTH, n_frames, TILE_WIDTH)
    return tiles.transpose(2, 0, 1, 3).reshape(n_frames, -1, tiled_width)[:, :, :width]
