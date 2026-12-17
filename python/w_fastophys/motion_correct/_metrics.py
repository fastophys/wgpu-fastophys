"""
The metrics of a motion correction of the NoRMCorre paper (section 2.2), computed batch by batch in the shift pass of a
motion corrector, see MotionCorrectionMetrics
"""

import math

import numpy as np
import pygfx
import wgpu

from ..core._computation import GPUComputation
from ..core._gpu import create_buffer, dispatch_grid, read_buffer, set_constants_and_resources
from ._flow import IMAGE_FLOATS, FarnebackFlow

# the correlation image of more than MAX_SINGLE_CHUNK frames is the maximum of those of chunks of CHUNK_FRAMES frames,
# the last one with the frames after them
CHUNK_FRAMES = 1500
MAX_SINGLE_CHUNK = 3000
# the residual optical flow is that of the frames averaged over time to this fraction of their number, with OpenCV's
# INTER_AREA
FLOW_TIME_FACTOR = 0.2
# the bytes of the buffers of FarnebackFlow for a group of averaged frames, at most
FLOW_GROUP_BYTES = 2**28
# the index of the raw frames and of the motion corrected frames in the results
RAW, CORRECTED = 0, 1


def get_chunk_ends(n_frames: int) -> list[int]:
    """the frame after the last frame of each chunk of the correlation image of n_frames frames"""
    if n_frames <= MAX_SINGLE_CHUNK:
        return [n_frames]
    n_chunks = n_frames // CHUNK_FRAMES
    return [CHUNK_FRAMES * (i + 1) for i in range(n_chunks - 1)] + [n_frames]


def get_crispness(image: np.ndarray) -> float:
    """the crispness of an image: the Frobenius norm of its gradient field, the differences of np.gradient"""
    return float(np.sqrt(np.sum(np.array(np.gradient(image.astype(np.float64))) ** 2)))


def get_flow_frames(n_frames: int) -> int:
    """the frames of n_frames frames averaged over time by FLOW_TIME_FACTOR, at least 1"""
    return max(1, int(FLOW_TIME_FACTOR * n_frames))


def get_area_weights(n_frames: int, n_out: int) -> tuple[np.ndarray, np.ndarray]:
    """
    OpenCV's resize with INTER_AREA from n_frames to n_out frames along time: each output frame is a weighted sum of
    frames, in their order. Returns for each frame the output frames that it adds to [n_frames, 2], the second one the
    first one if it adds to one only, and their float32 weights [n_frames, 2], 0 for none: for a scale of an integer
    number of frames the mean of the frames of each output frame (resizeAreaFast_), else the weights of the overlaps of
    the frames with each output frame (computeResizeAreaTab)
    """
    outputs = np.zeros((n_frames, 2), dtype=np.uint32)
    weights = np.zeros((n_frames, 2), dtype=np.float32)
    counts = np.zeros(n_frames, dtype=np.int64)

    def add(frame: int, out: int, weight: float):
        outputs[frame, counts[frame] :] = out
        weights[frame, counts[frame]] = weight
        counts[frame] += 1

    scale = 1.0 / (n_out / n_frames)
    integer_scale = round(scale)
    if abs(scale - integer_scale) < np.finfo(np.float64).eps:
        weight = np.float32(1.0) / np.float32(integer_scale)
        for frame in range(min(n_frames, n_out * integer_scale)):
            add(frame, frame // integer_scale, weight)
        return outputs, weights
    for out in range(n_out):
        start = out * scale
        stop = start + scale
        cell_width = min(scale, n_frames - start)
        last = min(math.floor(stop), n_frames - 1)
        first = min(math.ceil(start), last)
        if first - start > 1e-3:
            add(first - 1, out, (first - start) / cell_width)
        for frame in range(first, last):
            add(frame, out, 1.0 / cell_width)
        if stop - last > 1e-3:
            add(last, out, min(min(stop - last, 1.0), cell_width) / cell_width)
    return outputs, weights


def get_flow_group(n_pixels: int, n_flow: int) -> int:
    """the averaged frames of a group of flows: as many as the buffers of FarnebackFlow hold in FLOW_GROUP_BYTES"""
    return max(1, min(n_flow, FLOW_GROUP_BYTES // (4 * IMAGE_FLOATS * n_pixels)))


class MotionCorrectionMetrics(GPUComputation):
    """
    The metrics of a motion correction of the NoRMCorre paper of the n_frames reference frames of a movie, raw and
    motion corrected, with the template of the motion corrector, on the crop without border[0] rows and border[1]
    columns at each edge: the correlation of each frame with the template (scipy.stats.pearsonr), the mean image and the
    correlation image (8 neighbours, the maximum over chunks of 1,500 frames above 3,000 frames), their crispness, see
    motion_metrics.wgsl, and the residual optical flow from the template to each frame of the frames averaged over time
    to a fifth of their number with OpenCV's INTER_AREA, see FarnebackFlow. The motion corrector adds the frames of
    each batch as it estimates their shifts, in the order of the frames: prepare_batch, then encode_part for each part.
    A group of averaged frames (get_flow_group) gets its flows once its last frame is added, the last group in finish.
    finish reads the results back:

        correlations [2, n_frames], mean_images [2, rows, cols], correlation_images [2, rows, cols], crispness [2, 2],
        flow_norms [2, n_flow], flow_magnitudes [2, n_flow], flow_magnitude_images [2, rows, cols]

    with the raw frames at index 0 and the motion corrected frames at index 1, the crispness of the mean image in
    column 0 and that of the correlation image in column 1, and for the n_flow averaged frames the Frobenius norm of
    each flow, the mean magnitude of its displacements, and the mean over the flows of the magnitude of the
    displacement of each pixel.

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
        # the averaged frames of the flow, their groups, and the frame after the last frame of each group of
        # flow_group averaged frames, by group; a smaller last group gets its flows in finish
        self._n_flow = get_flow_frames(n_frames)
        self._flow_group = get_flow_group(self._n_pixels, self._n_flow)
        outputs, weights = get_area_weights(n_frames, self._n_flow)
        area_weights = np.column_stack(
            [outputs[:, 0], weights[:, 0].view(np.uint32), outputs[:, 1], weights[:, 1].view(np.uint32)]
        )
        self._buffers["area_weights"] = create_buffer(device, np.ascontiguousarray(area_weights))
        last_frames = np.zeros(self._n_flow, dtype=np.int64)
        for k in range(2):
            added = np.flatnonzero(weights[:, k] > 0)
            np.maximum.at(last_frames, outputs[added, k], added)
        group = self._flow_group
        self._group_ends = {int(last_frames[(g + 1) * group - 1]) + 1: g for g in range(self._n_flow // group)}
        self._constants = {
            "height": height,
            "width": width,
            "first_row": border[0],
            "first_col": border[1],
            "n_rows": n_rows,
            "n_cols": n_cols,
            "raw_unsigned": raw_unsigned,
            "raw_float": raw_float,
            "flow_group": group,
        }
        self._chunk_ends = get_chunk_ends(n_frames)
        # one row per group of flows: its flows, its first averaged frame
        n_groups = -(-self._n_flow // group)
        flow_rows = np.array([[min(group, self._n_flow - g * group), g * group, 0, 0] for g in range(n_groups)])
        flow_partials = self._buffer("flow_partials", 16 * group * self._n_squares)
        for version in (RAW, CORRECTED):
            for name in ("image", "movie_sums", "magnitude_sums"):
                self._buffer(f"{name} {version}", 4 * self._n_pixels)
            self._buffer(f"pixel_sums {version}", 4 * 6 * self._n_pixels)
            self._buffer(f"frame_sums {version}", 16 * n_frames)
            self._buffer(f"flow_sums {version}", 16 * self._n_flow)
            for half in range(2):
                self._buffer(f"flow_frames {version} {half}", 4 * group * self._n_pixels)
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
            statistics = self._shader("motion_metrics", ("flow", version), entry_point="flow_statistics")
            set_constants_and_resources(
                statistics,
                self._constants | {"tiled": False},
                {3: flow_partials, 13: self._buffers[f"magnitude_sums {version}"]},
            )
            statistics.set_uniform(8, flow_rows.astype(np.uint32))
            reduce = self._shader("motion_metrics", ("flow", version), entry_point="frame_statistics_reduce")
            set_constants_and_resources(
                reduce, self._constants | {"tiled": False}, {3: flow_partials, 5: self._buffers[f"flow_sums {version}"]}
            )
            reduce.set_uniform(8, flow_rows.astype(np.uint32))
        encoder = device.create_command_encoder()
        for version in (RAW, CORRECTED):
            for name in ("pixel_sums", "movie_sums", "magnitude_sums"):
                encoder.clear_buffer(self._buffers[f"{name} {version}"])
            for half in range(2):
                encoder.clear_buffer(self._buffers[f"flow_frames {version} {half}"])
        device.queue.submit([encoder.finish()])
        self._flow = FarnebackFlow(crop, group)
        # the pieces of each part of the current batch: (row of the uniforms, frames, index of the chunk of the
        # correlation image that ends with it or -1, index of the group of averaged frames that ends with it or -1),
        # see prepare_batch
        self._pieces = []
        self.correlations = None
        self.mean_images = None
        self.correlation_images = None
        self.crispness = None
        self.flow_norms = None
        self.flow_magnitudes = None
        self.flow_magnitude_images = None

    def prepare_batch(self, first_frame: int, n: int, part_frames: int, reference_holds_batch: bool):
        """
        the pieces of the parts of the batch of the n frames first_frame:first_frame + n in parts of part_frames frames,
        each part split at the ends of the chunks of the correlation image and of the groups of averaged frames, and
        their uniforms. reference_holds_batch: whether the reference frames of the parts are those of the batch, else
        those of each part
        """
        ends = sorted(set(self._chunk_ends) | set(self._group_ends))
        self._pieces = []
        rows = []
        for start in range(0, n, part_frames):
            stop = min(start + part_frames, n)
            pieces = []
            first = start
            while first < stop:
                end = next(end for end in ends if end > first_frame + first)
                last = min(stop, end - first_frame)
                chunk = self._chunk_ends.index(end) if first_frame + last == end and end in self._chunk_ends else -1
                group = self._group_ends.get(end, -1) if first_frame + last == end else -1
                reference_first = first if reference_holds_batch else first - start
                pieces.append((len(rows), last - first, chunk, group))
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
                    9: self._buffers[f"flow_frames {version} 0"],
                    10: self._buffers[f"flow_frames {version} 1"],
                    11: self._buffers["area_weights"],
                },
            )
            # x frames, y first frame in the reference frames, z first frame in the tiles, w first frame in the movie
            statistics.set_uniform(8, rows)
            reduce = self._shader("motion_metrics", version, entry_point="frame_statistics_reduce")
            set_constants_and_resources(reduce, constants, {3: partials, 5: self._buffers[f"frame_sums {version}"]})
            # x frames, y first frame in the movie
            zeros = np.zeros(len(rows), dtype=np.uint32)
            reduce.set_uniform(8, np.column_stack([rows[:, 0], rows[:, 3], zeros, zeros]))

    def encode_part(self, encoder, i: int, reference: wgpu.GPUBuffer, tiles: wgpu.GPUBuffer):
        """
        the statistics of part i of the batch (see prepare_batch): its raw reference frames in reference, its motion
        corrected frames in tiles; the correlation images of the chunks that end with it, and the flows of the groups
        of averaged frames that end with it
        """
        for row, n, chunk, group in self._pieces[i]:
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
            if group >= 0:
                self._encode_flows(encoder, group)

    def finish(self):
        """
        the flows of the last group of averaged frames if it is smaller than the others, then the results, see
        MotionCorrectionMetrics, read back; then the buffers are freed
        """
        if self._n_flow % self._flow_group != 0:
            encoder = self._new_encoder()
            self._encode_flows(encoder, self._n_flow // self._flow_group)
            self._submit(encoder)
        n_frames = self._n_frames
        q = self._template_squares
        n = self._n_pixels
        rows, cols = self._template.shape
        self.correlations = np.empty((2, n_frames))
        self.mean_images = np.empty((2, rows, cols))
        self.correlation_images = np.empty((2, rows, cols), dtype=np.float32)
        self.crispness = np.empty((2, 2))
        self.flow_norms = np.empty((2, self._n_flow))
        self.flow_magnitudes = np.empty((2, self._n_flow))
        self.flow_magnitude_images = np.empty((2, rows, cols))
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
            flow_sums = read_buffer(self._buffers[f"flow_sums {version}"], np.float32, (self._n_flow, 4))
            self.flow_norms[version] = np.sqrt(flow_sums[:, 0].astype(np.float64))
            self.flow_magnitudes[version] = flow_sums[:, 1].astype(np.float64) / n
            magnitude_sums = read_buffer(self._buffers[f"magnitude_sums {version}"], np.float32, (rows, cols))
            self.flow_magnitude_images[version] = magnitude_sums.astype(np.float64) / self._n_flow
        self._flow.destroy()
        self.destroy()

    def _encode_flows(self, encoder, group: int):
        """
        the flows from the template to the averaged frames of a group, then their sums of squared magnitudes and of
        magnitudes into flow_sums and magnitude_sums; then the buffer of the averaged frames of the group is cleared
        for the group after the next one. All groups but a smaller last group have flow_group averaged frames: the
        dispatches of FarnebackFlow in one encoder must have the same number of images.
        """
        n = min(self._flow_group, self._n_flow - group * self._flow_group)
        for version in (RAW, CORRECTED):
            frames = self._buffers[f"flow_frames {version} {group % 2}"]
            flows = self._flow.encode(encoder, frames, n)
            statistics = self._shader("motion_metrics", ("flow", version), entry_point="flow_statistics")
            statistics.set_resource(12, flows)
            statistics.encode(encoder, *dispatch_grid(self._n_squares), uniform_entry=group)
            reduce = self._shader("motion_metrics", ("flow", version), entry_point="frame_statistics_reduce")
            reduce.encode(encoder, *dispatch_grid(n), uniform_entry=group)
            encoder.clear_buffer(frames)
