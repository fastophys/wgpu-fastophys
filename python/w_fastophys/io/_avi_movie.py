"""
The AVI files of a Miniscope folder as one movie, see AviMovie
"""

import json
import re
from pathlib import Path

import numpy as np


def get_name_key(path: Path) -> list:
    """the sort key of a file name by the numbers in it, so that 2.avi comes before 10.avi"""
    return [int(part) if part.isdigit() else part.lower() for part in re.split(r"(\d+)", path.name)]


def read_frame_rate(folder: Path) -> float | None:
    """
    the frame rate of the metaData.json of folder, as a Miniscope writes it ("frameRate": "30FPS"), None without one:
    of the file metaData.json, else of the only file whose name ends with metaData.json, such as neural_metaData.json
    """
    candidates = [path for path in folder.iterdir() if path.name.lower().endswith("metadata.json")]
    exact = [path for path in candidates if path.name.lower() == "metadata.json"]
    paths = exact if exact else candidates if len(candidates) == 1 else []
    if not paths:
        return None
    try:
        match = re.match(r"\s*[0-9]*\.?[0-9]+", str(json.loads(paths[0].read_text())["frameRate"]))
    except (OSError, ValueError, KeyError, TypeError):
        return None
    if match is None or float(match.group()) <= 0:
        return None
    return float(match.group())


class AviMovie:
    """
    The AVI files of a folder as one movie [n_frames, height, width] of uint8, as a Miniscope writes them (0.avi,
    1.avi, ... or msCam1.avi, msCam2.avi, ...): the files in the order of the numbers in their names, as AviMovie of
    the browser version (avi_worker.js). asyncvideo's VideoHandler reads the frames of each file in their native
    8-bit grayscale format, so the values and the order of the rows are those of the files. One file is open at a time.
    Indexing as numpy's: frames, then optional slices of the rows and the columns of the frames.

    Parameters
    ----------
    folder: str | Path
        the folder of the AVI files
    """

    def __init__(self, folder: str | Path):
        # asyncvideo is the optional dependency "avi" of the package
        from asyncvideo import VideoHandler

        self._video_handler = VideoHandler
        self._folder = Path(folder)
        paths = [path for path in self._folder.iterdir() if path.suffix.lower() == ".avi"]
        # hidden files, such as the ._0.avi that macOS writes, are not AVI files
        self._paths = sorted((path for path in paths if not path.name.startswith(".")), key=get_name_key)
        if not self._paths:
            raise ValueError(f"{self._folder} holds no AVI files")
        n_frames = []
        frame_shape = None
        for path in self._paths:
            with VideoHandler(path) as video:
                pixel_format = video[0].format.name
                n, *shape = video.shape
            if pixel_format != "gray":
                raise ValueError(f"{path.name} holds frames of the format {pixel_format}, not 8-bit grayscale frames")
            if frame_shape is not None and tuple(shape) != frame_shape:
                raise ValueError(f"{path.name} holds frames of {shape}, {self._paths[0].name} of {frame_shape}")
            frame_shape = tuple(shape)
            n_frames.append(n)
        # the first frame of each file in the movie, and the frames of the movie
        self._starts = np.concatenate([[0], np.cumsum(n_frames)]).astype(np.int64)
        self._shape = (int(self._starts[-1]), *frame_shape)
        self._frame_rate = read_frame_rate(self._folder)
        # the open file, its VideoHandler
        self._open_file = None
        self._video = None

    @property
    def path(self) -> Path:
        return self._folder

    @property
    def files(self) -> list[Path]:
        """the AVI files, in their order in the movie"""
        return list(self._paths)

    @property
    def shape(self) -> tuple[int, int, int]:
        return self._shape

    @property
    def dtype(self) -> np.dtype:
        return np.dtype(np.uint8)

    @property
    def ndim(self) -> int:
        return 3

    @property
    def frame_rate(self) -> float | None:
        """
        frames per second, the frameRate of the metaData.json of the folder, None without one. The header of the AVI
        files is not used: Miniscope files of 20 FPS declare 60.
        """
        return self._frame_rate

    def close(self):
        """closes the open file"""
        if self._video is not None:
            self._video.close()
        self._open_file = None
        self._video = None

    def __len__(self) -> int:
        return self._shape[0]

    def __getitem__(self, key) -> np.ndarray:
        frame_key, spatial_key = (key[0], key[1:]) if isinstance(key, tuple) else (key, ())
        n_frames = self._shape[0]
        if isinstance(frame_key, (int, np.integer)):
            t = int(frame_key) + n_frames if frame_key < 0 else int(frame_key)
            if not 0 <= t < n_frames:
                raise IndexError(f"frame {frame_key} of a movie of {n_frames} frames")
            return self._read_frames(t, t + 1)[0][spatial_key]
        if isinstance(frame_key, slice):
            start, stop, step = frame_key.indices(n_frames)
            if step == 1:
                frames = self._read_frames(start, max(start, stop))
            else:
                frames = self._read_indices(range(start, stop, step))
        else:
            frames = self._read_indices(np.arange(n_frames)[frame_key])
        return frames[(slice(None), *spatial_key)]

    def _read_indices(self, indices) -> np.ndarray:
        """the frames of the indices, [len(indices), height, width]"""
        frames = np.empty((len(indices), *self._shape[1:]), dtype=np.uint8)
        for i, t in enumerate(indices):
            frames[i] = self._read_frames(int(t), int(t) + 1)[0]
        return frames

    def _read_frames(self, start: int, stop: int) -> np.ndarray:
        """the frames start:stop of the movie, [stop - start, height, width], file by file"""
        frames = np.empty((stop - start, *self._shape[1:]), dtype=np.uint8)
        t = start
        while t < stop:
            file = int(np.searchsorted(self._starts, t, side="right")) - 1
            last = min(stop, int(self._starts[file + 1]))
            if self._open_file != file:
                self.close()
                self._video = self._video_handler(self._paths[file])
                self._open_file = file
            first = int(self._starts[file])
            decoded = self._video[t - first : last - first]
            if len(decoded) != last - t:
                raise ValueError(f"{self._paths[file].name}: {len(decoded)} frames decoded of {last - t}")
            for i, frame in enumerate(decoded):
                frames[t - start + i] = frame.to_ndarray()
            t = last
        return frames
