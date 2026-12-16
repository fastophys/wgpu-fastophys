"""
CaImAn's metrics of a motion correction (compute_metrics_motion_correction; the NoRMCorre paper, section 2.2),
computed batch by batch in the shift pass of a motion corrector, see MotionCorrectionMetrics
"""

import numpy as np
import pygfx
import wgpu

from ..core._computation import GPUComputation
from ..core._gpu import create_buffer, dispatch_grid, read_buffer, set_constants_and_resources

# CaImAn's correlation image of more than MAX_SINGLE_CHUNK frames is the maximum of those of chunks of CHUNK_FRAMES
# frames, the last one with the frames after them (movie.local_correlations)
CHUNK_FRAMES = 1500
MAX_SINGLE_CHUNK = 3000
# the index of the raw frames and of the motion corrected frames in the results
RAW, CORRECTED = 0, 1


def get_chunk_ends(n_frames: int) -> list[int]:
    """the frame after the last frame of each chunk of CaImAn's correlation image of n_frames frames"""
    if n_frames <= MAX_SINGLE_CHUNK:
        return [n_frames]
    n_chunks = n_frames // CHUNK_FRAMES
    return [CHUNK_FRAMES * (i + 1) for i in range(n_chunks - 1)] + [n_frames]


def get_crispness(image: np.ndarray) -> float:
    """CaImAn's crispness of an image: the Frobenius norm of its gradient field, the differences of np.gradient"""
    return float(np.sqrt(np.sum(np.array(np.gradient(image.astype(np.float64))) ** 2)))


class MotionCorrectionMetrics(GPUComputation):
    """
    CaImAn's metrics of a motion correction (compute_metrics_motion_correction) of the n_frames reference frames of a
    movie, raw and motion corrected, with the template of the motion corrector, on the crop without border[0] rows and
    border[1] columns at each edge: the correlation of each frame with the template (scipy.stats.pearsonr), the mean
    image and the correlation image (CaImAn's 8 neighbours, the maximum over chunks of 1,500 frames above 3,000
    frames), and their crispness (CaImAn's smoothness and smoothness_corr), see motion_metrics.wgsl. The motion
    corrector adds the frames of each batch as it estimates their shifts, in the order of the frames: prepare_batch,
    then encode_part for each part. finish reads the results back:

        correlations [2, n_frames], mean_images [2, rows, cols], correlation_images [2, rows, cols], crispness [2, 2]

    with the raw frames at index 0 and the motion corrected frames at index 1, the crispness of the mean image in
    column 0 and that of the correlation image in column 1.

    Parameters
    ----------
    template: np.ndarray
        the template of the motion corrector [height, width]

    border: tuple[int, int]
        the rows and the columns left out at each edge

    n_frames: int
        the frames of the movie

    raw_unsigned: bool
        whether the raw reference frames are unsigned 16-bit integers, else signed

    raw_float: bool
        whether the raw reference frames are float32, the highpassed frames of a motion corrector, else integers
    """

    def __init__(
        self, template: np.ndarray, border: tuple[int, int], n_frames: int, raw_unsigned: bool, raw_float: bool
    ):
        super().__init__()
        height, width = template.shape
        n_rows, n_cols = height - 2 * border[0], width - 2 * border[1]
        if n_rows < 2 or n_cols < 2:
            raise ValueError(f"the border {border} leaves no crop of the frames of {height} x {width} pixels")
        self._n_frames = n_frames
        self._n_pixels = n_rows * n_cols
        self._n_squares = -(-n_rows // 16) * -(-n_cols // 16)
        self._crop = (slice(border[0], border[0] + n_rows), slice(border[1], border[1] + n_cols))
        crop = np.ascontiguousarray(template[self._crop], dtype=np.float32)
        centered = (crop.astype(np.float64) - crop.mean(dtype=np.float64)).astype(np.float32)
        self._template = crop
        # the sum of the squares of the centered template, as the GPU holds it
        self._template_squares = float(np.sum(centered.astype(np.float64) ** 2))
        device = pygfx.renderers.wgpu.get_shared().device
        self._buffers["template"] = create_buffer(device, crop)
        self._buffers["centered_template"] = create_buffer(device, centered)
        self._constants = {
            "height": height,
            "width": width,
            "first_row": border[0],
            "first_col": border[1],
            "n_rows": n_rows,
            "n_cols": n_cols,
            "raw_unsigned": raw_unsigned,
            "raw_float": raw_float,
        }
        self._chunk_ends = get_chunk_ends(n_frames)
        for version in (RAW, CORRECTED):
            for name in ("image", "movie_sums"):
                self._buffer(f"{name} {version}", 4 * self._n_pixels)
            self._buffer(f"pixel_sums {version}", 4 * 6 * self._n_pixels)
            self._buffer(f"frame_sums {version}", 16 * n_frames)
            correlation = self._shader("motion_metrics", version, entry_point="correlation_image")
            set_constants_and_resources(
                correlation,
                self._constants | {"tiled": version == CORRECTED},
                {
                    4: self._buffers[f"pixel_sums {version}"],
                    6: self._buffers[f"image {version}"],
                    7: self._buffers[f"movie_sums {version}"],
                },
            )
            # one row per chunk: its frames, 1 for the first chunk
            starts = [0, *self._chunk_ends[:-1]]
            rows = [[end - start, int(start == 0), 0, 0] for start, end in zip(starts, self._chunk_ends)]
            correlation.set_uniform(8, np.array(rows, dtype=np.uint32))
        encoder = device.create_command_encoder()
        for version in (RAW, CORRECTED):
            encoder.clear_buffer(self._buffers[f"pixel_sums {version}"])
            encoder.clear_buffer(self._buffers[f"movie_sums {version}"])
        device.queue.submit([encoder.finish()])
        # the pieces of each part of the current batch: (row of the uniforms, frames, index of the chunk of the
        # correlation image that ends with it or -1), see prepare_batch
        self._pieces = []
        self.correlations = None
        self.mean_images = None
        self.correlation_images = None
        self.crispness = None

    def prepare_batch(self, first_frame: int, n: int, part_frames: int, reference_holds_batch: bool):
        """
        the pieces of the parts of the batch of the n frames first_frame:first_frame + n in parts of part_frames frames,
        each part split at the ends of the chunks of the correlation image, and their uniforms. reference_holds_batch:
        whether the reference frames of the parts are those of the batch, else those of each part
        """
        self._pieces = []
        rows = []
        for start in range(0, n, part_frames):
            stop = min(start + part_frames, n)
            pieces = []
            first = start
            while first < stop:
                chunk = next(i for i, end in enumerate(self._chunk_ends) if end > first_frame + first)
                last = min(stop, self._chunk_ends[chunk] - first_frame)
                ends_chunk = first_frame + last == self._chunk_ends[chunk]
                reference_first = first if reference_holds_batch else first - start
                pieces.append((len(rows), last - first, chunk if ends_chunk else -1))
                rows.append([last - first, reference_first, first - start, first_frame + first])
                first = last
            self._pieces.append(pieces)
        rows = np.array(rows, dtype=np.uint32)
        for version in (RAW, CORRECTED):
            statistics = self._shader("motion_metrics", version, entry_point="frame_statistics")
            constants = self._constants | {"tiled": version == CORRECTED, "tile_frames": part_frames}
            partials = self._buffer(f"partials {version}", 16 * part_frames * self._n_squares)
            set_constants_and_resources(
                statistics,
                constants,
                {
                    1: self._buffers["template"],
                    2: self._buffers["centered_template"],
                    3: partials,
                    4: self._buffers[f"pixel_sums {version}"],
                },
            )
            # x frames, y first frame in the reference frames, z first frame in the tiles
            statistics.set_uniform(8, np.column_stack([rows[:, :3], np.zeros(len(rows), dtype=np.uint32)]))
            reduce = self._shader("motion_metrics", version, entry_point="frame_statistics_reduce")
            set_constants_and_resources(reduce, constants, {3: partials, 5: self._buffers[f"frame_sums {version}"]})
            # x frames, y first frame in the movie
            zeros = np.zeros(len(rows), dtype=np.uint32)
            reduce.set_uniform(8, np.column_stack([rows[:, 0], rows[:, 3], zeros, zeros]))

    def encode_part(self, encoder, i: int, reference: wgpu.GPUBuffer, tiles: wgpu.GPUBuffer):
        """
        the statistics of part i of the batch (see prepare_batch): its raw reference frames in reference, its motion
        corrected frames in tiles; and the correlation images of the chunks that end with it
        """
        for row, n, chunk in self._pieces[i]:
            for version, frames in ((RAW, reference), (CORRECTED, tiles)):
                statistics = self._shader("motion_metrics", version, entry_point="frame_statistics")
                statistics.set_resource(0, frames)
                statistics.encode(encoder, *dispatch_grid(self._n_squares), uniform_entry=row)
                reduce = self._shader("motion_metrics", version, entry_point="frame_statistics_reduce")
                reduce.encode(encoder, *dispatch_grid(n), uniform_entry=row)
            if chunk >= 0:
                for version in (RAW, CORRECTED):
                    correlation = self._shader("motion_metrics", version, entry_point="correlation_image")
                    correlation.encode(encoder, *dispatch_grid(-(-self._n_pixels // 256)), uniform_entry=chunk)
                    encoder.clear_buffer(self._buffers[f"pixel_sums {version}"])

    def finish(self):
        """the results, see MotionCorrectionMetrics, read back; then the buffers are freed"""
        n_frames = self._n_frames
        q = self._template_squares
        n = self._n_pixels
        rows, cols = self._template.shape
        self.correlations = np.empty((2, n_frames))
        self.mean_images = np.empty((2, rows, cols))
        self.correlation_images = np.empty((2, rows, cols), dtype=np.float32)
        self.crispness = np.empty((2, 2))
        for version in (RAW, CORRECTED):
            sums = read_buffer(self._buffers[f"frame_sums {version}"], np.float32, (n_frames, 4)).astype(np.float64)
            values, squares, products = sums[:, 0], sums[:, 1], sums[:, 2]
            covariance = products + q
            variance = squares - values**2 / n + 2 * products + q
            self.correlations[version] = covariance / np.sqrt(variance * q)
            movie_sums = read_buffer(self._buffers[f"movie_sums {version}"], np.float32, (rows, cols))
            self.mean_images[version] = self._template + movie_sums.astype(np.float64) / n_frames
            self.correlation_images[version] = read_buffer(self._buffers[f"image {version}"], np.float32, (rows, cols))
            self.crispness[version] = [
                get_crispness(self.mean_images[version]),
                get_crispness(self.correlation_images[version]),
            ]
        self.destroy()
