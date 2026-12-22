"""
masknmf's trend (MaximinSplineDetrend) in the out-of-core compression (docs/out_of_core/out_of_core_svd.pdf): the
detrender's basis and pieces of frames (OutOfCoreDetrender), and the sums of the first read by function of the basis
(TrendSums)
"""

from collections.abc import Sequence

import numpy as np
import pygfx
import scipy.linalg
import torch
from masknmf.compression.preprocessing import MaximinSplineDetrend

from ..core._detrend import CAPACITY_MULTIPLE, SEGMENT_CAPACITY, get_line_anchor, get_maximin_sizes, get_spline_basis
from ..core._gpu import round_up

# the bytes of the workgroup memory of trend_products.wgsl besides its two arrays: the sums of the invocations, the
# two lines and the segment
REDUCTION_BYTES = 16 * 256 + 8 + 8
# the most bytes of the workgroup memory of trend_products.wgsl, those that the browser version assumes
TREND_WORKGROUP_BYTES = 32768


class OutOfCoreDetrender:
    """
    masknmf's MaximinSplineDetrend for the out-of-core compression, with the parameters of SplineDetrender: the trend of
    each pixel is the least squares fit of its lower envelope by a B-spline basis B [n_frames, rank], 4 functions
    nonzero at each frame. Holds masknmf's window, Gaussian and basis, the pieces of frames of trend_products.wgsl
    (pieces) and the most frames of its segments of consecutive pieces (max_segment), the band of the Cholesky factor
    of B^T B in float64 (factor) and the band of D^T D for the differences D[t] = B[t] - B[t - 1] of the frames t >= 1
    (difference_band).

    Parameters
    ----------
    n_frames, num_knots, knot_positions, degree, window, sigma, edge_mode:
        masknmf's parameters of the same names, see SplineDetrender
    """

    def __init__(
        self,
        n_frames: int,
        num_knots: int,
        knot_positions: Sequence[float] | None = None,
        degree: int = 3,
        window: int = 600,
        sigma: float = 10.0,
        edge_mode: str = "mirror",
    ):
        if num_knots < 1:
            raise ValueError(f"num_knots must be >= 1, got {num_knots}")
        if window < 3:
            raise ValueError(f"window must be >= 3, got {window}")
        if sigma <= 0:
            raise ValueError(f"sigma must be > 0, got {sigma}")
        if edge_mode not in ("mirror", "line"):
            raise ValueError(f'edge_mode must be "mirror" or "line", got {edge_mode!r}')
        if n_frames < 4:
            raise ValueError(f"MaximinSplineDetrend needs at least 4 frames, got {n_frames}")
        if degree != 3:
            raise ValueError(f"trend_products.wgsl takes a basis of degree 3, got {degree}")
        window, sigma, self.radius = get_maximin_sizes(n_frames, window, sigma, edge_mode)
        self.n_frames = n_frames
        self.window = window
        self.edge_mode = edge_mode
        self.half_window = window // 2
        # the frames of the halo of a piece on each side
        self.reach = 2 * self.half_window + self.radius
        # with "line" edges the pad on each side of the traces, and the intercept weights of their lines
        self.padding = self.reach if edge_mode == "line" else 0
        self.n_anchor = max(1, min(max(2, self.half_window), n_frames)) if edge_mode == "line" else 1
        self.anchor = get_line_anchor(self.n_anchor)
        # masknmf's Gaussian, computed by torch in float32
        t = torch.arange(2 * self.radius + 1, dtype=torch.float32) - self.radius
        gauss = torch.exp(-(t**2) / (2 * sigma**2))
        self.weights = (gauss / gauss.sum()).numpy()

        # masknmf's basis by the 4 functions that can be nonzero at each frame, from first on
        self.first, self.values, self.rank = get_spline_basis(
            n_frames, MaximinSplineDetrend._resolve_interior_knots(num_knots, knot_positions), degree
        )
        if np.any(np.diff(self.first) > 1):
            raise ValueError("the knots of the basis must be more than a frame apart")
        rank = self.rank
        # the sum of each function over the frames, and the band of B^T B by diagonals, lower[d, j] = (B^T B)[j + d, j]
        self.basis_sums = np.zeros(rank)
        lower = np.zeros((4, rank))
        for i in range(4):
            self.basis_sums += np.bincount(self.first + i, weights=self.values[:, i], minlength=rank)
            for j in range(i + 1):
                weights = self.values[:, i] * self.values[:, j]
                lower[i - j] += np.bincount(self.first + j, weights=weights, minlength=rank)
        self.factor = scipy.linalg.cholesky_banded(lower, lower=True)
        # D^T D by diagonals, difference_band[d, k] = entry (k, k + d), from the differences of the frames t >= 1 at
        # the 5 functions first(t) - 1:first(t) + 4 that can be nonzero; function k at index k + 1 of the sums, so that
        # the function -1 of first(t) = 0 has an index
        differences = self._get_differences(np.arange(1, n_frames))
        bands = np.zeros((5, rank + 1))
        for i in range(5):
            for j in range(i, 5):
                weights = differences[:, i] * differences[:, j]
                bands[j - i] += np.bincount(self.first[1:] + i, weights=weights, minlength=rank + 1)
        self.difference_band = bands[:, 1:]

        # the pieces: the runs of frames with the same first function, split to the frames that the workgroup memory
        # holds with their halo; a workgroup takes a segment of consecutive pieces of at most as many frames together,
        # so that the pieces share the halo
        n_extended = n_frames + 2 * self.padding
        device = pygfx.renderers.wgpu.get_shared().device
        workgroup_bytes = min(device.limits["max-compute-workgroup-storage-size"], TREND_WORKGROUP_BYTES)
        max_capacity = min(SEGMENT_CAPACITY, (workgroup_bytes - REDUCTION_BYTES) // 8)
        max_piece = max_capacity - 4 * self.half_window - 2 * self.radius
        if max_piece < 1:
            raise ValueError(
                f"trend_products.wgsl holds 4 half windows and 2 Gaussian radii of at most {max_capacity} frames in "
                f"{workgroup_bytes} bytes of workgroup memory, got {window} and {2 * self.radius + 1} frames"
            )
        starts = np.concatenate([[0], np.flatnonzero(np.diff(self.first)) + 1])
        ends = np.concatenate([starts[1:], [n_frames]])
        pieces = []
        for start, end in zip(starts.tolist(), ends.tolist()):
            for f0 in range(start, end, max_piece):
                pieces.append((f0, min(f0 + max_piece, end), int(self.first[start])))
        self.pieces = np.array(pieces, dtype=np.int64)
        self.longest_piece = int((self.pieces[:, 1] - self.pieces[:, 0]).max())
        self.max_segment = max_piece
        # the largest extent of the stages of a segment
        extent = max(
            min(n_extended, max_piece + 4 * self.half_window + 2 * self.radius),
            min(n_extended, max_piece + 2 * self.half_window) + 2 * self.half_window,
        )
        self.capacity = max(extent, min(max_capacity, round_up(extent, CAPACITY_MULTIPLE)))
        # the frame after the last one of each run of the same first function, the end of the frames of its interval
        self.interval_ends = np.zeros(rank - 3, dtype=np.int64)
        self.interval_ends[self.first[starts]] = ends

    def _get_differences(self, t: np.ndarray) -> np.ndarray:
        """[len(t), 5], the values of B[t] - B[t - 1] at the functions first(t) - 1:first(t) + 4, for frames t >= 1"""
        differences = np.zeros((len(t), 5))
        differences[:, 1:] = self.values[t]
        # function first(t) - 1 + i is function i - 1 + shift from first(t - 1)
        shift = self.first[t] - self.first[t - 1]
        for i in range(5):
            index = i - 1 + shift
            rows = np.flatnonzero((index >= 0) & (index <= 3))
            differences[rows, i] -= self.values[t[rows] - 1, index[rows]]
        return differences

    def get_table(self, first_frame: int, last_frame: int) -> np.ndarray:
        """
        [last_frame - first_frame, 3, 4] float32, the basis of trend_products.wgsl for the frames
        first_frame:last_frame: the values of the functions first(t):first(t) + 4 at frame t, then those of B[t] -
        B[t - 1] for the functions first(t) - 1:first(t) + 7, 0 at frame 0
        """
        t = np.arange(first_frame, last_frame)
        table = np.zeros((len(t), 3, 4))
        table[:, 0] = self.values[t]
        differences = np.zeros((len(t), 8))
        later = np.flatnonzero(t >= 1)
        differences[later, :5] = self._get_differences(t[later])
        table[:, 1:] = differences.reshape(-1, 2, 4)
        return table.astype(np.float32)

    def get_frame_basis(self, first_frame: int, last_frame: int) -> tuple[np.ndarray, np.ndarray]:
        """the first nonzero function at each of the frames first_frame:last_frame and the values of the 4 from it"""
        return self.first[first_frame:last_frame], self.values[first_frame:last_frame]

    def get_basis(self) -> np.ndarray:
        """[n_frames, rank] float32, masknmf's basis, as SplineDetrender.get_basis gives it"""
        basis = np.zeros((self.n_frames, self.rank), dtype=np.float32)
        basis[np.arange(self.n_frames)[:, None], self.first[:, None] + np.arange(4)] = self.values
        return basis


class TrendSums:
    """
    The sums of the first read for masknmf's trend by function k of the basis B of detrender, in float64, from the
    products of the pieces (add_pieces, see trend_products.wgsl and omega_basis.wgsl): for each pixel the sums a_k of
    e[t] B[t, k], m_k of y[t] B[t, k] and g_k of (y[t] - y[t - 1]) (B[t, k] - B[t - 1, k]), y the values less the
    offset and e their envelope, and for each block the sums w_k of omega[t] B[t, k], omega the rows of the random
    matrix of its start sketch. With the Cholesky factor L of B^T B, the trend coefficients are gamma = L^-T L^-1 a.
    Each function, once its sums are complete, gives the row k of L^-1 a, L^-1 m, L^-1 g and L^-1 w by forward
    substitution, in the order of the functions, so that only the functions of the current pieces are held:

    - the detrended values d = y - B gamma have the Gram matrix y y^T - (L^-1 m)(L^-1 m)^T + u u^T, u = L^-1 a - L^-1 m,
      summed over the functions: add_pieces returns the rows of u and of L^-1 m of the completed functions, which
      FirstRead adds to and subtracts from the Gram matrices;
    - the start sketch of d is that of y less the sum of (L^-1 a)_k (L^-1 w)_k^T of the pixels of each block;
    - the sums of d, d^2 and (d[t] - d[t - 1])^2 of each pixel are those of y with the sums of the functions.

    finish completes the remaining functions and computes gamma by back substitution into coefficients [rank, n_pixels],
    float32, with the sums that need gamma. block_pixels [n_blocks, pixels of a block] holds the pixels of each block,
    and coefficients, if given, the array of the coefficients, e.g. a memmap.
    """

    def __init__(
        self,
        detrender: OutOfCoreDetrender,
        n_pixels: int,
        block_pixels: np.ndarray,
        n_columns: int,
        coefficients: np.ndarray | None = None,
    ):
        self._detrender = detrender
        self._block_pixels = block_pixels
        rank = detrender.rank
        self._pending = {}
        # the rows of L^-1 a, L^-1 m, L^-1 g, L^-1 w of the last three completed functions, the last one first
        self._previous = []
        # L^-1 B^T 1, L in the lower banded form of scipy.linalg.solve_banded
        self.basis_sums = scipy.linalg.solve_banded((3, 0), detrender.factor, detrender.basis_sums)
        if coefficients is None:
            coefficients = np.zeros((rank, n_pixels), dtype=np.float32)
        self.coefficients = coefficients
        # per pixel: the sums of (L^-1 m)_k^2, of u_k^2, of (L^-1 a)_k (L^-1 g)_k and of (L^-1 a)_k (L^-1 B^T 1)_k
        self.squared_m = np.zeros(n_pixels)
        self.squared_u = np.zeros(n_pixels)
        self.a_dot_g = np.zeros(n_pixels)
        self.a_dot_sums = np.zeros(n_pixels)
        self.sketch_corrections = np.zeros((len(block_pixels), block_pixels.shape[1], n_columns))
        self.n_completed = 0
        # the frames of the pieces added so far, from frame 0 on
        self.n_frames_added = 0
        # after finish: the sum of the squared differences of the trend of each pixel over the frames, and the trend at
        # the first and at the last frame
        self.difference_trend = None
        self.first_trend = None
        self.last_trend = None

    def add_pieces(self, pieces: np.ndarray, products: np.ndarray, omega_products: np.ndarray):
        """
        adds the products of the next pieces, (f0, f1, first) each, in order: products [n, n_pixels, 16] of
        trend_products.wgsl and omega_products [n, n_blocks, n_columns, 4] of omega_basis.wgsl. Returns the rows of u
        and of L^-1 m [completed, n_pixels], float32, of the functions completed by them.
        """
        rank = self._detrender.rank
        for (f0, f1, first), piece, omega in zip(pieces.tolist(), products, omega_products):
            if f0 != self.n_frames_added:
                raise ValueError(f"the pieces must come in order, got frame {f0} after {self.n_frames_added}")
            piece = piece.astype(np.float64)
            for j in range(4):
                sums = self._get_pending(first + j)
                sums["a"] += piece[:, 12 + j]
                sums["m"] += piece[:, j]
                sums["w"] += omega[:, :, j]
            # B[t] - B[t - 1] is nonzero for the functions first - 1:first + 4 at most
            for j in range(5):
                k = first - 1 + j
                if k >= 0:
                    self._get_pending(k)["g"] += piece[:, 4 + j]
            self.n_frames_added = f1
        # function k is complete once the frames of the interval of first function k + 1 are added
        intervals = self._detrender.interval_ends
        completed = []
        while self.n_completed < rank:
            interval = min(self.n_completed + 1, len(intervals) - 1)
            if self.n_frames_added < intervals[interval]:
                break
            completed.append(self._complete(self.n_completed))
        if not completed:
            n_pixels = self.coefficients.shape[1]
            return np.zeros((0, n_pixels), dtype=np.float32), np.zeros((0, n_pixels), dtype=np.float32)
        return tuple(np.stack(rows).astype(np.float32) for rows in zip(*completed))

    def _get_pending(self, k: int) -> dict:
        if k not in self._pending:
            n_pixels = self.coefficients.shape[1]
            self._pending[k] = {
                "a": np.zeros(n_pixels),
                "m": np.zeros(n_pixels),
                "g": np.zeros(n_pixels),
                "w": np.zeros(self.sketch_corrections.shape[::2]),
            }
        return self._pending[k]

    def _complete(self, k: int) -> tuple[np.ndarray, np.ndarray]:
        """the forward substitution of function k, returns its rows of u and of L^-1 m"""
        factor = self._detrender.factor
        sums = self._pending.pop(k)
        rows = {}
        for name, value in sums.items():
            row = value.copy()
            for d, previous in enumerate(self._previous, start=1):
                row -= factor[d, k - d] * previous[name]
            rows[name] = row / factor[0, k]
        self._previous = [rows] + self._previous[:2]
        a, m, g, w = rows["a"], rows["m"], rows["g"], rows["w"]
        u = a - m
        self.squared_m += m * m
        self.squared_u += u * u
        self.a_dot_g += a * g
        self.a_dot_sums += a * self.basis_sums[k]
        self.sketch_corrections += a[self._block_pixels][:, :, None] * w[:, None, :]
        self.coefficients[k] = a
        self.n_completed += 1
        return u, m

    def finish(self) -> tuple[np.ndarray, np.ndarray]:
        """
        completes the remaining functions, then computes the coefficients gamma by back substitution, the sum of the
        squared differences of the trend, gamma^T D^T D gamma for the difference band of the detrender, and the trend at
        the first and at the last frame of each pixel. Returns the rows of u and L^-1 m of the functions completed here,
        as add_pieces.
        """
        detrender = self._detrender
        rank = detrender.rank
        if self.n_frames_added != detrender.n_frames:
            raise ValueError(f"the pieces of {self.n_frames_added} of {detrender.n_frames} frames were added")
        completed = [self._complete(k) for k in range(self.n_completed, rank)]
        factor = detrender.factor
        band = detrender.difference_band
        n_pixels = self.coefficients.shape[1]
        self.difference_trend = np.zeros(n_pixels)
        # gamma of the functions k + 1:k + 5
        later = []
        gammas = {}
        for k in range(rank - 1, -1, -1):
            gamma = self.coefficients[k].astype(np.float64)
            for d, value in enumerate(later[:3], start=1):
                gamma -= factor[d, k] * value
            gamma /= factor[0, k]
            self.difference_trend += band[0, k] * gamma * gamma
            for d, value in enumerate(later[:4], start=1):
                self.difference_trend += 2 * band[d, k] * gamma * value
            later = [gamma] + later[:3]
            self.coefficients[k] = gamma
            if k < 4 or k >= rank - 4:
                gammas[k] = gamma
        first, values = detrender.get_frame_basis(0, 1)
        self.first_trend = sum(values[0, j] * gammas[int(first[0]) + j] for j in range(4))
        first, values = detrender.get_frame_basis(detrender.n_frames - 1, detrender.n_frames)
        self.last_trend = sum(values[0, j] * gammas[int(first[0]) + j] for j in range(4))
        if not completed:
            return np.zeros((0, n_pixels), dtype=np.float32), np.zeros((0, n_pixels), dtype=np.float32)
        return tuple(np.stack(rows).astype(np.float32) for rows in zip(*completed))

    def get_detrended_sums(
        self, pixel_sums: np.ndarray, first_frame: np.ndarray, last_frame: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """
        after finish, the sums of the detrended values d of each pixel from those of the values y less the offset
        (pixel_sums [3, n_pixels]: of y, y^2 and (y[t] - y[t - 1])^2), and the first and the last frame of d
        """
        total, squares, differences = pixel_sums
        detrended = np.stack(
            [
                total - self.a_dot_sums,
                squares - self.squared_m + self.squared_u,
                differences - 2 * self.a_dot_g + self.difference_trend,
            ]
        )
        return detrended, first_frame - self.first_trend, last_frame - self.last_trend
