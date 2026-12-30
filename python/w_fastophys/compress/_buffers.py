"""The compression results on the GPU: CompressionBuffers and the cell tiles of U"""

import copy
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
import wgpu
import pygfx

from masknmf.utils._serialization import load_dict

from ..core._gpu import create_storage_buffer


def load_compression(path: str | Path) -> dict:
    """
    Load the compression results from a demixing results file, masknmf's DemixingResults.

    Returns a dict with the keys "shape", "u", "v", "mean_img", "var_img", "u_local_projector", and
    "spatial_trend_basis" and "temporal_trend_basis", None without a trend
    """
    d = load_dict(path, "DemixingResults")

    return {
        "shape": tuple(int(i) for i in d["shape"]),
        "u": d["spatial_compressed"],
        "v": d["temporal_compressed"],
        "mean_img": d["mean_image"],
        "var_img": d["noise_variance_image"],
        "u_local_projector": d["spatial_compressed_local_projector"],
        "spatial_trend_basis": d.get("spatial_trend_basis"),
        "temporal_trend_basis": d.get("temporal_trend_basis"),
    }


def get_compression(compression_array) -> dict:
    """the compression results of a masknmf CompressionArray, as load_compression returns them"""
    return {
        "shape": tuple(int(i) for i in compression_array.shape),
        "u": compression_array.spatial_compressed,
        "v": compression_array.temporal_compressed,
        "mean_img": compression_array.mean_image,
        "var_img": compression_array.noise_variance_image,
        "u_local_projector": compression_array.spatial_compressed_local_projector,
        "spatial_trend_basis": compression_array.spatial_trend_basis,
        "temporal_trend_basis": compression_array.temporal_trend_basis,
    }


def get_column_blocks(u: torch.Tensor, fov_shape: tuple[int, int]) -> np.ndarray:
    """
    Each column of U is supported on one rectangular block of pixels.

    Returns
    -------
    np.ndarray
        [rank, 4] (row, col, row_end, col_end) of the block that supports each column of U, ends are exclusive
    """
    height, width = fov_shape
    rank = u.shape[1]

    u = u.coalesce()
    rows, cols = u.indices().cpu().numpy()
    pixel_rows, pixel_cols = rows // width, rows % width

    rects = np.zeros((rank, 4), dtype=np.int64)
    rects[:, 0], rects[:, 1] = height, width
    np.minimum.at(rects[:, 0], cols, pixel_rows)
    np.minimum.at(rects[:, 1], cols, pixel_cols)
    np.maximum.at(rects[:, 2], cols, pixel_rows + 1)
    np.maximum.at(rects[:, 3], cols, pixel_cols + 1)

    return rects


def compute_blocks(
    u: torch.Tensor, fov_shape: tuple[int, int]
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Group the columns of U by the block that supports them.

    Returns
    -------
    block_col_ptr: np.ndarray
        [n_blocks + 1] uint32, the columns of block b are ``block_col_ptr[b]:block_col_ptr[b + 1]``

    col_block: np.ndarray
        [rank] uint32, block of each column of U

    block_rects: np.ndarray
        [n_blocks, 4] uint32, (row, col, row_end, col_end) of each block, ends are exclusive

    """
    col_rects = get_column_blocks(u, fov_shape)

    # blocks numbered in order of their first column
    _, first_cols, col_block = np.unique(
        col_rects, axis=0, return_index=True, return_inverse=True
    )
    order = np.argsort(first_cols)
    rank_of_block = np.empty_like(order)
    rank_of_block[order] = np.arange(order.size)
    col_block = rank_of_block[col_block.ravel()]

    if not np.all(np.diff(col_block) >= 0):
        raise ValueError("the columns of U that belong to one block must be contiguous")

    block_col_ptr = np.searchsorted(col_block, np.arange(order.size + 1)).astype(
        np.uint32
    )
    block_rects = col_rects[block_col_ptr[:-1]].astype(np.uint32)

    return block_col_ptr, col_block.astype(np.uint32), block_rects


def compute_cell_tiles(
    u: torch.Tensor, fov_shape: tuple[int, int]
) -> tuple[int, np.ndarray, np.ndarray, np.ndarray]:
    """
    Store the sparse spatial matrix U as one dense tile per cell.

    Each column of U is supported on one block of pixels and the blocks overlap. Every pixel of a
    cell, a square whose side is the gcd of the block starts, block sizes and fov dimensions, lies
    in the same set of blocks, so all pixels of a cell are supported on the same columns of U.

    Parameters
    ----------
    u: torch.Tensor
        sparse COO tensor of shape [n_pixels, rank], pixels flattened in row-major order

    fov_shape: (int, int)
        (height, width) of the field of view

    Returns
    -------
    cell_size: int
        side length of a cell in pixels

    cell_col_ptr: np.ndarray
        [n_cells + 1] uint32, start of each cell's columns in ``cell_cols``

    cell_cols: np.ndarray
        [n_tile_cols] uint32, the column of U for each tile column

    tiles: np.ndarray
        [n_tile_cols * cell_size**2] float32, the values of each tile column are contiguous,
        pixels within a cell are in row-major order

    """
    height, width = fov_shape
    rank = u.shape[1]

    u = u.coalesce()
    rows, cols = u.indices().cpu().numpy()
    values = u.values().cpu().numpy()

    pixel_rows, pixel_cols = rows // width, rows % width

    col_rects = get_column_blocks(u, fov_shape)
    cell_size = int(
        np.gcd.reduce(
            np.concatenate(
                [
                    col_rects[:, 0],
                    col_rects[:, 1],
                    col_rects[:, 2] - col_rects[:, 0],
                    col_rects[:, 3] - col_rects[:, 1],
                    [height, width],
                ]
            )
        )
    )

    n_cells_x = width // cell_size
    n_cells = (height // cell_size) * n_cells_x
    n_cell_pixels = cell_size**2

    cells = (pixel_rows // cell_size) * n_cells_x + pixel_cols // cell_size
    cell_pixels = (pixel_rows % cell_size) * cell_size + pixel_cols % cell_size

    # one tile column for each unique (cell, column of U) pair, sorted by cell
    tile_cols, tile_col_indices, counts = np.unique(
        cells * rank + cols, return_inverse=True, return_counts=True
    )

    if not np.all(counts == n_cell_pixels):
        raise ValueError(
            "the pixels of a cell are not supported on the same set of columns of U"
        )

    cell_col_ptr = np.searchsorted(tile_cols // rank, np.arange(n_cells + 1)).astype(
        np.uint32
    )
    cell_cols = (tile_cols % rank).astype(np.uint32)

    tiles = np.zeros(tile_cols.size * n_cell_pixels, dtype=np.float32)
    tiles[tile_col_indices * n_cell_pixels + cell_pixels] = values

    return cell_size, cell_col_ptr, cell_cols, tiles


@dataclass
class CellTiles:
    """spatial matrix stored as one dense tile per cell, see ``compute_cell_tiles``"""

    cell_col_ptr: wgpu.GPUBuffer
    cell_cols: wgpu.GPUBuffer
    tiles: wgpu.GPUBuffer


class CompressionBuffers:
    """
    The compression results on the GPU

    Parameters
    ----------
    compression: str | Path | dict
        path to the demixing results file, or the compression results as load_compression returns them (see also
        get_compression). With "v" None, the buffers hold U, its local projector and the images without V, for the
        products of U of the out-of-core filters (OutOfCoreFilters).

    """

    def __init__(self, compression: str | Path | dict):
        if not isinstance(compression, dict):
            compression = load_compression(compression)
        device = pygfx.renderers.wgpu.get_shared().device

        n_frames, height, width = compression["shape"]
        self._fov_shape = (height, width)
        self._n_frames = n_frames
        self._rank = compression["u"].shape[1]

        cell_size, cell_col_ptr, cell_cols, tiles = compute_cell_tiles(
            compression["u"], self.fov_shape
        )

        # the kernels process 4 horizontally adjacent pixels of a cell per invocation
        if cell_size % 4 != 0:
            raise ValueError(f"cell size must be a multiple of 4, got: {cell_size}")

        _, projector_col_ptr, projector_cols, projector_tiles = compute_cell_tiles(
            compression["u_local_projector"], self.fov_shape
        )

        if not (
            np.array_equal(projector_col_ptr, cell_col_ptr)
            and np.array_equal(projector_cols, cell_cols)
        ):
            raise ValueError("u_local_projector must have the same sparsity as u")

        self._cell_size = cell_size
        self._max_cell_cols = int(np.diff(cell_col_ptr).max())

        block_col_ptr, col_block, block_rects = compute_blocks(
            compression["u"], self.fov_shape
        )

        # the columns of a cell are all columns of each block that contains the cell, a block's columns consecutive and
        # in order: spatial_hals walks the columns of a cell one block at a time, temporal_hals_w reads a block's
        # columns from where the first one is
        tile_blocks = col_block[cell_cols].astype(np.int64)
        tile_cells = np.repeat(np.arange(cell_col_ptr.size - 1), np.diff(cell_col_ptr.astype(np.int64)))
        run_starts = np.flatnonzero((np.diff(tile_blocks, prepend=-1) != 0) | (np.diff(tile_cells, prepend=-1) != 0))
        run_lengths = np.diff(np.append(run_starts, tile_blocks.size))
        run_blocks = tile_blocks[run_starts]
        run_cols = np.repeat(block_col_ptr[run_blocks].astype(np.int64) - run_starts, run_lengths) + np.arange(
            tile_blocks.size
        )
        if not (
            np.array_equal(run_lengths, np.diff(block_col_ptr.astype(np.int64))[run_blocks])
            and np.array_equal(cell_cols.astype(np.int64), run_cols)
        ):
            raise ValueError("the columns of U of a block must all be columns of each cell of the block")

        # kept on the host to build the signal structures
        self._cell_structure = (cell_col_ptr, cell_cols)
        self._block_structure = (block_col_ptr, col_block, block_rects)
        self._max_block_cols = int(np.diff(block_col_ptr).max())
        block_sizes = (block_rects[:, 2:] - block_rects[:, :2]).astype(np.int64) // cell_size
        self._max_block_cells = int((block_sizes[:, 0] * block_sizes[:, 1]).max())

        self._block_col_ptr = create_storage_buffer(device, block_col_ptr)
        self._col_block = create_storage_buffer(device, col_block)
        self._block_rects = create_storage_buffer(device, block_rects)

        # both matrices share the cell structure
        self._cell_col_ptr = create_storage_buffer(device, cell_col_ptr)
        self._cell_cols = create_storage_buffer(device, cell_cols)

        self._spatial_compressed = CellTiles(
            self._cell_col_ptr, self._cell_cols, create_storage_buffer(device, tiles)
        )
        self._spatial_compressed_local_projector = CellTiles(
            self._cell_col_ptr,
            self._cell_cols,
            create_storage_buffer(device, projector_tiles),
        )

        # pad time to a multiple of 4 so rows of V can be read with vec4 loads
        self._n_frames_padded = -(-n_frames // 4) * 4
        self._temporal_compressed = None
        if compression["v"] is not None:
            v = np.zeros((self.rank, self.n_frames_padded), dtype=np.float32)
            v[:, :n_frames] = compression["v"].numpy()
            self._temporal_compressed = create_storage_buffer(device, v)

        self._mean_image = create_storage_buffer(
            device, np.ascontiguousarray(compression["mean_img"].numpy(), np.float32)
        )
        self._noise_variance_image = create_storage_buffer(
            device, np.ascontiguousarray(compression["var_img"].numpy(), np.float32)
        )

    @property
    def fov_shape(self) -> tuple[int, int]:
        """(height, width) of the field of view"""
        return self._fov_shape

    @property
    def n_frames(self) -> int:
        return self._n_frames

    @property
    def n_frames_padded(self) -> int:
        """number of frames rounded up to a multiple of 4, the row stride of the temporal buffers"""
        return self._n_frames_padded

    @property
    def rank(self) -> int:
        """number of columns of U"""
        return self._rank

    @property
    def cell_size(self) -> int:
        return self._cell_size

    @property
    def n_cells(self) -> tuple[int, int]:
        """number of cells along (height, width)"""
        return self.fov_shape[0] // self.cell_size, self.fov_shape[1] // self.cell_size

    @property
    def max_cell_cols(self) -> int:
        """max number of columns of U that support a cell"""
        return self._max_cell_cols

    def get_cell_structure(self) -> tuple[np.ndarray, np.ndarray]:
        """host copies of (cell_col_ptr, cell_cols), see ``compute_cell_tiles``"""
        return self._cell_structure

    def get_block_structure(self) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """host copies of (block_col_ptr, col_block, block_rects), see ``compute_blocks``"""
        return self._block_structure

    @property
    def n_blocks(self) -> int:
        """number of blocks that support the columns of U"""
        return self._block_structure[2].shape[0]

    @property
    def max_block_cols(self) -> int:
        """max number of columns of U in one block"""
        return self._max_block_cols

    @property
    def max_block_cells(self) -> int:
        """max number of cells in one block"""
        return self._max_block_cells

    @property
    def block_col_ptr(self) -> wgpu.GPUBuffer:
        """[n_blocks + 1], the columns of block b are ``block_col_ptr[b]:block_col_ptr[b + 1]``"""
        return self._block_col_ptr

    @property
    def col_block(self) -> wgpu.GPUBuffer:
        """[rank], block of each column of U"""
        return self._col_block

    @property
    def block_rects(self) -> wgpu.GPUBuffer:
        """[n_blocks, 4], (row, col, row_end, col_end) of each block, ends are exclusive"""
        return self._block_rects

    @property
    def spatial_compressed(self) -> CellTiles:
        return self._spatial_compressed

    @property
    def spatial_compressed_local_projector(self) -> CellTiles:
        return self._spatial_compressed_local_projector

    @property
    def temporal_compressed(self) -> wgpu.GPUBuffer | None:
        """V, [rank, n_frames_padded], None without V"""
        return self._temporal_compressed

    @property
    def mean_image(self) -> wgpu.GPUBuffer:
        return self._mean_image

    @property
    def noise_variance_image(self) -> wgpu.GPUBuffer:
        return self._noise_variance_image

    def with_temporal(
        self,
        temporal_compressed: wgpu.GPUBuffer,
        mean_image: np.ndarray,
        noise_variance_image: np.ndarray,
        n_frames: int | None = None,
    ) -> "CompressionBuffers":
        """the compression with U, its local projector and their structures of this one, the temporal buffer
        temporal_compressed [rank, n_frames_padded] and the images [height, width], as the compression filters make
        them, of n_frames frames if given, else of the frames of this one"""
        device = pygfx.renderers.wgpu.get_shared().device
        compression = copy.copy(self)
        compression._temporal_compressed = temporal_compressed
        if n_frames is not None:
            compression._n_frames = n_frames
            compression._n_frames_padded = -(-n_frames // 4) * 4
        compression._mean_image = create_storage_buffer(device, np.ascontiguousarray(mean_image, np.float32))
        compression._noise_variance_image = create_storage_buffer(
            device, np.ascontiguousarray(noise_variance_image, np.float32)
        )
        return compression
