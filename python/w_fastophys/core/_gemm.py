"""The matrix products of the computations: GEMM, Gram and GEMMNN"""

import numpy as np
import wgpu
import pygfx

from ._gpu import check_buffer_size, dispatch_grid, get_fitting_constant, load_shader, set_constants_and_resources
from ._kernel_config import get_kernel_config


def compute_split_k(
    m: int, n: int, k: int, target_workgroups: int = 512, n_splits: int | None = None
) -> tuple[int, int]:
    """
    GEMM's split of k for out [m, n]: ``n_splits``, or as many as give about ``target_workgroups`` workgroups of
    128 x 128, of at least 256 columns each. Returns the number of splits and the columns per split, a multiple of 32
    """
    tiles = -(-m // 128) * -(-n // 128)
    n_splits = n_splits if n_splits is not None else target_workgroups // tiles
    n_splits = int(min(max(1, n_splits), max(1, k // 256)))
    k_per_split = -(-(-(-k // n_splits)) // 32) * 32
    return -(-k // k_per_split), k_per_split


class GEMM:
    """
    out = a @ b^T with gemm_nt.wgsl, a is [m, k] and b is [n, k], both row-major. Split-K is chosen to reach
    ``target_workgroups``, or ``n_splits`` if given (shorter sums in each split, for accuracy), gemm_nt_reduce sums the
    partial products of the splits. With ``accumulate_splits`` the splits are dispatched one after another and each
    adds its partial product into out, the same additions in the same order, without the buffer of partial products.
    """

    def __init__(
        self, label: str, target_workgroups: int = 512, n_splits: int | None = None, accumulate_splits: bool = False
    ):
        self._target_workgroups = target_workgroups
        self._n_splits = n_splits
        self._accumulate_splits = accumulate_splits

        self._gemm = load_shader("gemm_nt.wgsl", entry_point="gemm_nt", label=f"gemm_nt {label}")
        self._gemm.set_constant("accumulate", accumulate_splits)
        self._reduce = load_shader(
            "gemm_nt.wgsl", entry_point="gemm_nt_reduce", label=f"gemm_nt_reduce {label}"
        )
        # the k of a chunk in workgroup memory, for both entry points of the module
        tile_k = get_fitting_constant("gemm_nt.wgsl", {}, "tile_k", (32, 16, 8))
        self._gemm.set_constant("tile_k", tile_k)
        self._reduce.set_constant("tile_k", tile_k)

        # partial products of the splits
        self._partial = None
        self._gemm_grid = None
        self._n_dispatches = 1
        self._reduce_grid = None

    def set_arguments(
        self,
        a: wgpu.GPUBuffer,
        b: wgpu.GPUBuffer,
        out: wgpu.GPUBuffer,
        m: int,
        n: int,
        k: int,
    ):
        """n and k must be multiples of 4"""
        n_splits, k_per_split = compute_split_k(m, n, k, self._target_workgroups, self._n_splits)

        # consecutive workgroups use the same tile of the larger operand, so that each of its tiles is read from
        # memory once instead of once per workgroup
        m_fastest = n > m

        # M, N, K, lda, ldb, ldc, k_per_split, n_splits, m_fastest, first_split: one row, or with accumulate_splits
        # one row per split and dispatch
        self._n_dispatches = n_splits if self._accumulate_splits else 1
        row = np.array([m, n, k, k, k, n, k_per_split, n_splits, m_fastest, 0], dtype=np.uint32)
        params = np.tile(row, (self._n_dispatches, 1))
        params[:, 9] = np.arange(self._n_dispatches)
        self._gemm.set_uniform(4, params)

        self._gemm.set_resource(0, a)
        self._gemm.set_resource(1, b)
        m_tiles, n_tiles = -(-m // 128), -(-n // 128)
        n_z = 1 if self._accumulate_splits else n_splits
        self._gemm_grid = (m_tiles, n_tiles, n_z) if m_fastest else (n_tiles, m_tiles, n_z)

        if n_splits == 1 or self._accumulate_splits:
            self._gemm.set_resource(2, out)
            self._reduce_grid = None
            return

        self._partial = check_buffer_size(self._partial, 4 * n_splits * m * n)
        self._gemm.set_resource(2, self._partial)
        self._reduce.set_uniform(4, params)
        self._reduce.set_resource(2, self._partial)
        self._reduce.set_resource(3, out)
        self._reduce_grid = (*dispatch_grid(-(-(m * n // 4) // 256)), 1)

    def encode(self, command_encoder: wgpu.GPUCommandEncoder):
        for split in range(self._n_dispatches):
            self._gemm.encode(command_encoder, *self._gemm_grid, uniform_entry=split)
        if self._reduce_grid is not None:
            self._reduce.encode(command_encoder, *self._reduce_grid)

    def destroy(self):
        """frees the partial products now, instead of when they are collected; ``set_arguments`` creates them again"""
        if self._partial is not None:
            self._partial.destroy()
        self._partial = None


class Gram:
    """
    out = x @ x^T with gram.wgsl, x is [n_rows, n_cols] row-major, n_rows a multiple of 8 and n_cols a multiple of 4.
    The columns are split as GEMM splits k and gemm_nt_reduce sums the partial products, so out is bitwise equal to
    GEMM's with a = b = x, from about half the FMAs. For more rows than ``supports`` takes, use GEMM.
    """

    def __init__(self, label: str, target_workgroups: int = 512):
        self._target_workgroups = target_workgroups
        self._gram = load_shader("gram.wgsl", label=f"gram {label}")
        self._reduce = load_shader("gemm_nt.wgsl", entry_point="gemm_nt_reduce", label=f"gemm_nt_reduce {label}")
        self._reduce.set_constant("tile_k", get_fitting_constant("gemm_nt.wgsl", {}, "tile_k", (32, 16, 8)))

        # partial products of the splits
        self._partial = None
        self._gram_grid = None
        self._reduce_grid = None

    @staticmethod
    def supports(n_rows: int) -> bool:
        """
        whether gram.wgsl takes n_rows on the shared device: one invocation per tile of the upper triangle, at least
        n_rows, at most the device limit and gram_max_invocations of the kernel config, and 2 * n_tiles slots of 33
        vec4s in workgroup memory. Up to 352 rows on the 780M
        """
        limits = pygfx.renderers.wgpu.get_shared().device.limits
        max_invocations = limits["max-compute-invocations-per-workgroup"]
        if get_kernel_config().gram_max_invocations is not None:
            max_invocations = min(max_invocations, get_kernel_config().gram_max_invocations)
        return (
            Gram.get_workgroup_size(n_rows) <= max_invocations
            and 2 * (n_rows // 8) * 33 * 16 <= limits["max-compute-workgroup-storage-size"]
        )

    @staticmethod
    def get_workgroup_size(n_rows: int) -> int:
        """the invocations of the workgroups of gram.wgsl for n_rows rows: one per tile of the upper triangle, at least
        n_rows, a multiple of 64"""
        n_tiles = n_rows // 8
        return -(-max(n_tiles * (n_tiles + 1) // 2, n_rows) // 64) * 64

    def set_arguments(self, x: wgpu.GPUBuffer, out: wgpu.GPUBuffer, n_rows: int, n_cols: int):
        n_splits, k_per_split = compute_split_k(n_rows, n_rows, n_cols, self._target_workgroups)
        self._gram_grid = (n_splits, 1, 1)
        if n_splits == 1:
            partial = out
            self._reduce_grid = None
        else:
            self._partial = check_buffer_size(self._partial, 4 * n_splits * n_rows * n_rows)
            partial = self._partial
            # gemm_nt's M, N, K, lda, ldb, ldc, k_per_split, n_splits, m_fastest, first_split
            row = np.array(
                [n_rows, n_rows, n_cols, n_cols, n_cols, n_rows, k_per_split, n_splits, 0, 0], dtype=np.uint32
            )
            self._reduce.set_uniform(4, row)
            self._reduce.set_resource(2, partial)
            self._reduce.set_resource(3, out)
            self._reduce_grid = (*dispatch_grid(-(-(n_rows * n_rows // 4) // 256)), 1)
        set_constants_and_resources(
            self._gram, {"n_rows": n_rows, "n_cols": n_cols, "cols_per_split": k_per_split}, {0: x, 1: partial}
        )

    def encode(self, command_encoder: wgpu.GPUCommandEncoder):
        self._gram.encode(command_encoder, *self._gram_grid)
        if self._reduce_grid is not None:
            self._reduce.encode(command_encoder, *self._reduce_grid)


class GEMMNN:
    """
    out = a @ b with gemm_nn.wgsl, a is [m, k] and b is [k, n], both row-major. Only for subgroups of 64, see
    ``get_subgroup_size``
    """

    def __init__(self, label: str):
        device = pygfx.renderers.wgpu.get_shared().device
        self._gemm = load_shader("gemm_nn.wgsl", label=f"gemm_nn {label}")
        self._params = device.create_buffer(
            size=16, usage=wgpu.BufferUsage.UNIFORM | wgpu.BufferUsage.COPY_DST
        )
        self._gemm.set_resource(3, self._params)
        self._grid = None

    def set_arguments(
        self,
        a: wgpu.GPUBuffer,
        b: wgpu.GPUBuffer,
        out: wgpu.GPUBuffer,
        m: int,
        n: int,
        k: int,
    ):
        """n and k must be multiples of 4"""
        device = pygfx.renderers.wgpu.get_shared().device
        # M, N, K
        device.queue.write_buffer(self._params, 0, np.array([m, n, k, 0], dtype=np.uint32))
        self._gemm.set_resource(0, a)
        self._gemm.set_resource(1, b)
        self._gemm.set_resource(2, out)
        # tiles of 32 rows and 512 columns
        self._grid = (-(-m // 32), -(-n // 512), 1)

    def encode(self, command_encoder: wgpu.GPUCommandEncoder):
        self._gemm.encode(command_encoder, *self._grid)
