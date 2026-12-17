"""
Farnebäck's dense optical flow on the GPU, OpenCV's calcOpticalFlowFarneback with the arguments of the residual optical
flow of the metrics of the motion correction (the NoRMCorre paper), from a template to groups of images, see
FarnebackFlow
"""

import math

import numpy as np
import pygfx
import wgpu

from ..core._computation import GPUComputation
from ..core._gpu import create_buffer, dispatch_grid, read_buffer, round_up, set_constants_and_resources

# the arguments of calcOpticalFlowFarneback of the residual optical flow: pyr_scale, levels, winsize, iterations,
# poly_n and poly_sigma, with flags 0; winsize and poly_n are constants of farneback.wgsl
PYR_SCALE = 0.5
LEVELS = 3
WINSIZE = 100
ITERATIONS = 15
POLY_N = 5
POLY_SIGMA = 1.2 / 5
# OpenCV's smallest side of a level of the pyramid
MIN_SIZE = 32
# OpenCV's kernels of getGaussianKernel for odd sizes up to 7 and sigma <= 0
FIXED_GAUSSIAN_KERNELS = {
    1: [1.0],
    3: [0.25, 0.5, 0.25],
    5: [0.0625, 0.25, 0.375, 0.25, 0.0625],
    7: [0.03125, 0.109375, 0.21875, 0.28125, 0.21875, 0.109375, 0.03125],
}
# box_rows_solve of farneback.wgsl: the windows of an invocation, the invocations of a workgroup and the floats of its
# workgroup memory
RUN = 16
ROWS_WORKGROUP = 256
LINES_SIZE = 4096
# the floats per pixel of the buffers of encode for each image: the row blurs, the level images, the 5 planes of the
# coefficients, of the matrices and of the column sums, and the 2 planes of each of the two flows
IMAGE_FLOATS = 21


def get_level_sizes(height: int, width: int) -> list[tuple[int, int]]:
    """
    the (height, width) of each level of OpenCV's pyramid of an image of height x width pixels, level 0 the image: the
    levels whose sides stay at least MIN_SIZE, with cvRound's halves to even, as round
    """
    sizes = [(height, width)]
    scale = 1.0
    for _ in range(LEVELS):
        scale *= PYR_SCALE
        if width * scale < MIN_SIZE or height * scale < MIN_SIZE:
            break
        sizes.append((round(height * scale), round(width * scale)))
    return sizes


def get_gaussian_kernel(n: int, sigma: float) -> np.ndarray:
    """OpenCV's getGaussianKernel(n, sigma, CV_32F)"""
    if n % 2 == 1 and n <= 7 and sigma <= 0:
        taps = np.array(FIXED_GAUSSIAN_KERNELS[n], dtype=np.float32)
    else:
        sigma = sigma if sigma > 0 else ((n - 1) * 0.5 - 1) * 0.3 + 0.8
        scale = -0.5 / (sigma * sigma)
        taps = np.array(
            [math.exp(scale * (i - (n - 1) * 0.5) * (i - (n - 1) * 0.5)) for i in range(n)], dtype=np.float32
        )
    # the float64 sum of the float32 taps in their order, as OpenCV's
    total = 0.0
    for tap in taps:
        total += float(tap)
    return (taps.astype(np.float64) * (1.0 / total)).astype(np.float32)


def get_level_blur(k: int) -> np.ndarray:
    """the taps from the center of OpenCV's Gaussian blur of the image at full resolution for level k of the pyramid"""
    scale = PYR_SCALE**k
    sigma = (1.0 / scale - 1) * 0.5
    n = max(round(sigma * 5) | 1, 3)
    return get_gaussian_kernel(n, sigma)[n // 2 :]


def get_linear_samples(source: int, target: int) -> np.ndarray:
    """
    OpenCV's resize with INTER_LINEAR from source to target samples on one axis: for each target sample the first source
    sample and the float32 weight of the next one [target, 2], clamped at the edges
    """
    scale = 1.0 / (target / source)
    positions = ((np.arange(target) + 0.5) * scale - 0.5).astype(np.float32)
    first = np.floor(positions)
    weights = positions - first
    beyond = (first < 0) | (first >= source - 1)
    weights[beyond] = 0
    first = np.clip(first, 0, source - 1)
    return np.column_stack([first, weights]).astype(np.float32)


def get_expansion_constants() -> tuple[np.ndarray, tuple[float, float, float, float]]:
    """
    OpenCV's FarnebackPrepareGaussian(POLY_N, POLY_SIGMA): its g, xg and xxg from the center, POLY_N + 1 each, float32,
    and ig11, ig03, ig33 and ig55 of the inverse of its matrix G, float64
    """
    n = POLY_N
    sigma = POLY_SIGMA if POLY_SIGMA >= np.finfo(np.float32).eps else n * 0.3
    g = np.array([math.exp(-x * x / (2 * sigma * sigma)) for x in range(-n, n + 1)], dtype=np.float32)
    total = 0.0
    for value in g:
        total += float(value)
    g = (g.astype(np.float64) * (1.0 / total)).astype(np.float32)
    positions = np.arange(-n, n + 1).astype(np.float32)
    xg = positions * g
    xxg = positions * positions * g
    # OpenCV's float32 products, summed in float64 in its order
    matrix = np.zeros((6, 6))
    for i in range(2 * n + 1):
        for j in range(2 * n + 1):
            product = g[i] * g[j]
            x, y = positions[j], positions[i]
            matrix[0, 0] += float(product)
            matrix[1, 1] += float(product * x * x)
            matrix[3, 3] += float(product * x * x * x * x)
            matrix[5, 5] += float(product * x * x * y * y)
    matrix[2, 2] = matrix[0, 3] = matrix[0, 4] = matrix[3, 0] = matrix[4, 0] = matrix[1, 1]
    matrix[4, 4] = matrix[3, 3]
    matrix[3, 4] = matrix[4, 3] = matrix[5, 5]
    inverse = np.linalg.inv(matrix)
    weights = np.concatenate([g[n:], xg[n:], xxg[n:]]).astype(np.float32)
    return weights, (inverse[1, 1], inverse[0, 3], inverse[3, 3], inverse[5, 5])


def get_line_stride(tile_cols: int) -> int:
    """box_rows_solve: the words of a line of tile_cols columns and their windows in workgroup memory"""
    length = tile_cols + WINSIZE
    return length + length // RUN + 1


def get_row_tiles(height: int, width: int) -> tuple[int, int]:
    """
    box_rows_solve: the columns of a tile, a multiple of RUN, and the rows of a workgroup, whose lines of the 5 planes
    fit LINES_SIZE floats of workgroup memory, with at most one run per invocation
    """
    tile_cols = round_up(width, RUN)
    while 5 * get_line_stride(tile_cols) > LINES_SIZE or 5 * tile_cols // RUN > ROWS_WORKGROUP:
        tile_cols -= RUN
    line_words = 5 * get_line_stride(tile_cols)
    group_rows = max(1, min(LINES_SIZE // line_words, ROWS_WORKGROUP // (5 * tile_cols // RUN), height))
    return tile_cols, group_rows


class FarnebackFlow(GPUComputation):
    """
    Farnebäck's dense optical flow on the GPU, in float32: OpenCV's calcOpticalFlowFarneback(template, image, None, 0.5,
    3, 100, 15, 5, 0.24, 0) from a template to each image of groups of at most n_images images, the arguments of the
    residual optical flow, see farneback.wgsl. The level images and the polynomial expansions of
    the template are computed once. OpenCV computes the expansion and the window sums in float64; here the expansion of
    an image is that of its difference to the template plus that of the template, and the window sums do not subtract.

    Parameters
    ----------
    template: np.ndarray
        the template [rows, cols], the first image of each flow

    n_images: int
        the images of a group, at most
    """

    def __init__(self, template: np.ndarray, n_images: int):
        super().__init__()
        self._template = np.ascontiguousarray(template, dtype=np.float32)
        self._shape = self._template.shape
        self._n_images = int(n_images)
        self._sizes = get_level_sizes(*self._shape)
        weights, self._inverse_constants = get_expansion_constants()
        device = pygfx.renderers.wgpu.get_shared().device
        self._placeholder = create_buffer(device, np.zeros(4, dtype=np.float32))
        self._buffers["expansion weights"] = create_buffer(device, weights)
        rows, cols = self._shape
        # the radius of the Gaussian of each level
        self._radii = []
        for k, (height, width) in enumerate(self._sizes):
            taps = get_level_blur(k)
            self._radii.append(len(taps) - 1)
            self._buffers[f"blur {k}"] = create_buffer(device, taps)
            samples = [get_linear_samples(cols, width), get_linear_samples(rows, height)]
            self._buffers[f"resize {k}"] = create_buffer(device, np.concatenate(samples))
            if k + 1 < len(self._sizes):
                coarse_height, coarse_width = self._sizes[k + 1]
                samples = [get_linear_samples(coarse_width, width), get_linear_samples(coarse_height, height)]
                self._buffers[f"upsample {k}"] = create_buffer(device, np.concatenate(samples))
        self._compute_template_levels()

    @property
    def level_sizes(self) -> list[tuple[int, int]]:
        return self._sizes

    def compute(self, images: np.ndarray) -> np.ndarray:
        """the flows [n, rows, cols, 2] from the template to the images [n, rows, cols], in groups of n_images"""
        images = np.ascontiguousarray(images, dtype=np.float32)
        flows = np.empty((len(images), *self._shape, 2), dtype=np.float32)
        device = pygfx.renderers.wgpu.get_shared().device
        for start in range(0, len(images), self._n_images):
            group = images[start : start + self._n_images]
            buffer = self._buffer("images", group.nbytes)
            device.queue.write_buffer(buffer, 0, group)
            encoder = self._new_encoder()
            flow = self.encode(encoder, buffer, len(group))
            self._submit(encoder)
            values = read_buffer(flow, np.float32, (len(group), 2, *self._shape))
            flows[start : start + len(group)] = np.moveaxis(values, 1, -1)
        return flows

    def encode(self, encoder: wgpu.GPUCommandEncoder, images: wgpu.GPUBuffer, n: int) -> wgpu.GPUBuffer:
        """
        the flows from the template to the n images [n, rows, cols] of images, at most n_images; returns the buffer of
        the flows [n, 2, rows, cols], the x and then the y displacement. The dispatches of one encoder must have the
        same n, the row of their uniforms.
        """
        if n > self._n_images:
            raise ValueError(f"a group has at most {self._n_images} images, not {n}")
        rows, cols = self._shape
        n_pixels = rows * cols
        row_blurs = self._buffer("row blurs", 4 * n * n_pixels)
        levels = self._buffer("level images", 4 * n * n_pixels)
        coefficients = self._buffer("coefficients", 4 * 5 * n * n_pixels)
        matrices = self._buffer("matrices", 4 * 5 * n * n_pixels)
        column_sums = self._buffer("column sums", 4 * 5 * n * n_pixels)
        flows = [self._buffer(f"flows {i}", 4 * 2 * n * n_pixels) for i in range(2)]
        for k in reversed(range(len(self._sizes))):
            height, width = self._sizes[k]
            self._encode_level(encoder, k, k, images, row_blurs, levels, n, relative=True)
            self._encode_expansion(encoder, k, k, levels, coefficients, n, relative=True)
            constants = {"height": height, "width": width}
            update = self._shader("farneback", k, entry_point="update_matrices")
            coarsest = k == len(self._sizes) - 1
            coarse_height, coarse_width = (height, width) if coarsest else self._sizes[k + 1]
            set_constants_and_resources(
                update,
                constants | {"source_height": coarse_height, "source_width": coarse_width, "coarsest": coarsest},
                {
                    4: self._buffers[f"resize {k}"] if coarsest else self._buffers[f"upsample {k}"],
                    5: self._buffers[f"template coefficients {k}"],
                    6: coefficients,
                    7: matrices,
                    9: flows[(k + 1) % 2],
                },
            )
            update.set_uniform(10, np.array([n, 0, 0, 0], dtype=np.uint32))
            update.encode(encoder, *dispatch_grid(-(-n * height * width // 256)))
            columns = self._shader("farneback", k, entry_point="box_columns")
            set_constants_and_resources(columns, constants, {7: matrices, 8: column_sums})
            columns.set_uniform(10, np.array([n, 0, 0, 0], dtype=np.uint32))
            # one workgroup per 64 columns of a run of 16 rows of a plane of an image
            n_columns = n * 5 * -(-width // 64) * -(-height // RUN)
            tile_cols, group_rows = get_row_tiles(height, width)
            solve = self._shader("farneback", k, entry_point="box_rows_solve")
            set_constants_and_resources(
                solve,
                constants | {"tile_cols": tile_cols, "group_rows": group_rows, "rows_workgroup": ROWS_WORKGROUP},
                {
                    5: self._buffers[f"template coefficients {k}"],
                    6: coefficients,
                    7: matrices,
                    8: column_sums,
                    9: flows[k % 2],
                },
            )
            # one row per dispatch: 1 in the last iteration
            solve.set_uniform(10, np.array([[n, 0, 0, 0], [n, 1, 0, 0]], dtype=np.uint32))
            n_solve = n * -(-height // group_rows) * -(-width // tile_cols)
            for i in range(ITERATIONS):
                columns.encode(encoder, *dispatch_grid(n_columns))
                solve.encode(encoder, *dispatch_grid(n_solve), uniform_entry=int(i == ITERATIONS - 1))
        return flows[0]

    def _encode_level(
        self,
        encoder: wgpu.GPUCommandEncoder,
        key,
        k: int,
        images: wgpu.GPUBuffer,
        row_blurs: wgpu.GPUBuffer,
        out: wgpu.GPUBuffer,
        n: int,
        relative: bool,
    ):
        """the level images of level k of the n images [n, rows, cols] into out, minus the template's if relative"""
        height, width = self._sizes[k]
        rows, cols = self._shape
        blur = self._buffers[f"blur {k}"]
        constants = {
            "height": height,
            "width": width,
            "source_height": rows,
            "source_width": cols,
            "radius": self._radii[k],
        }
        shader = self._shader("farneback", key, entry_point="blur_rows")
        set_constants_and_resources(shader, constants, {0: images, 1: row_blurs, 3: blur})
        shader.set_uniform(10, np.array([n, 0, 0, 0], dtype=np.uint32))
        shader.encode(encoder, *dispatch_grid(-(-n * rows * cols // 256)))
        shader = self._shader("farneback", key, entry_point="resize_level")
        template = self._buffers[f"template level {k}"] if relative else self._placeholder
        set_constants_and_resources(
            shader,
            constants | {"relative": relative},
            {0: row_blurs, 1: out, 2: template, 3: blur, 4: self._buffers[f"resize {k}"]},
        )
        shader.set_uniform(10, np.array([n, 0, 0, 0], dtype=np.uint32))
        shader.encode(encoder, *dispatch_grid(-(-n * height * width // 256)))

    def _encode_expansion(
        self,
        encoder: wgpu.GPUCommandEncoder,
        key,
        k: int,
        levels: wgpu.GPUBuffer,
        out: wgpu.GPUBuffer,
        n: int,
        relative: bool,
    ):
        """the polynomial expansions of the n level images of level k into out, plus that of the template if relative"""
        height, width = self._sizes[k]
        ig11, ig03, ig33, ig55 = self._inverse_constants
        shader = self._shader("farneback", key, entry_point="polynomial_expansion")
        template = self._buffers[f"template coefficients {k}"] if relative else self._placeholder
        set_constants_and_resources(
            shader,
            {
                "height": height,
                "width": width,
                "relative": relative,
                "ig11": ig11,
                "ig03": ig03,
                "ig33": ig33,
                "ig55": ig55,
            },
            {0: levels, 1: out, 2: template, 3: self._buffers["expansion weights"]},
        )
        shader.set_uniform(10, np.array([n, 0, 0, 0], dtype=np.uint32))
        shader.encode(encoder, *dispatch_grid(n * -(-height // 16) * -(-width // 16)))

    def _compute_template_levels(self):
        """
        the level images of the template, and their polynomial expansions: those of the level images minus their means,
        since a constant does not change the coefficients
        """
        device = pygfx.renderers.wgpu.get_shared().device
        template = create_buffer(device, self._template)
        row_blurs = create_buffer(device, np.zeros_like(self._template))
        encoder = self._new_encoder()
        for k, (height, width) in enumerate(self._sizes):
            level = self._buffer(f"template level {k}", 4 * height * width)
            self._encode_level(encoder, ("template", k), k, template, row_blurs, level, 1, relative=False)
        self._submit(encoder)
        centered = []
        encoder = self._new_encoder()
        for k, (height, width) in enumerate(self._sizes):
            values = read_buffer(self._buffers[f"template level {k}"], np.float32, (height, width)).astype(np.float64)
            centered.append(create_buffer(device, (values - values.mean()).astype(np.float32)))
            out = self._buffer(f"template coefficients {k}", 4 * 5 * height * width)
            self._encode_expansion(encoder, ("template", k), k, centered[-1], out, 1, relative=False)
        self._submit(encoder)
        read_buffer(self._buffers[f"template coefficients {len(self._sizes) - 1}"], np.float32, (1,))
        for buffer in (template, row_blurs, *centered):
            buffer.destroy()
