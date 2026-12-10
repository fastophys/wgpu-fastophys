"""
Writes the crops of the kernel tests (kernel_data.py) from the raw movies in data/: for each movie, the crop of all its
frames (set "full") and of its first 1,000 frames (set "ci"), as TIFF files of tifffile with their shape in the
description, which the browser version also reads. The frames are read in chunks, so that a movie is never in memory
at once.

Usage, from the root of the repository: python python/tests/kernels/make_crops.py [2p] [1p]
"""

import sys

import numpy as np
import tifffile

from kernel_data import CROPS_DIR, MOVIES, REPOSITORY, SETS, get_crop_path

# the frames of a chunk of the reads
CHUNK_FRAMES = 500


def read_frames(path, start: int, stop: int) -> np.ndarray:
    """the frames start:stop of the TIFF file path: a ScanImage file page by page, a contiguous file through a memmap"""
    with tifffile.TiffFile(path) as tif:
        if tif.is_scanimage:
            return tif.asarray(key=range(start, stop))
    return np.asarray(tifffile.memmap(path, mode="r")[start:stop])


def get_frame_count(path) -> int:
    """the frames of the TIFF file path"""
    with tifffile.TiffFile(path) as tif:
        if tif.is_scanimage:
            return len(tif.pages)
        return tif.series[0].shape[0]


def write_crops(name: str):
    """the crops of the movie name, in each set"""
    movie = MOVIES[name]
    source = REPOSITORY / "data" / movie.source
    (r0, r1), (c0, c1) = movie.rows, movie.cols
    n_frames = get_frame_count(source)
    first = read_frames(source, 0, 1)
    for set_name, set_frames in SETS.items():
        n = n_frames if set_frames is None else min(set_frames, n_frames)
        path = get_crop_path(name, set_name)
        crop = tifffile.memmap(path, shape=(n, r1 - r0, c1 - c0), dtype=first.dtype)
        for start in range(0, n, CHUNK_FRAMES):
            stop = min(start + CHUNK_FRAMES, n)
            crop[start:stop] = read_frames(source, start, stop)[:, r0:r1, c0:c1]
        crop.flush()
        del crop
        print(f"{path.name}: {n} frames of {r1 - r0} x {c1 - c0}, {first.dtype}")


if __name__ == "__main__":
    CROPS_DIR.mkdir(parents=True, exist_ok=True)
    for name in sys.argv[1:] or MOVIES:
        write_crops(name)
