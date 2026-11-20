"""
Factorizations of one dense matrix at a time on the GPU, for the ring model of the demixer: the Q of a QR (qr.wgsl)
and the eigendecomposition of a symmetric matrix (jacobi_eigh.wgsl). Each is set up with ``set_arguments`` and recorded
with ``encode``, as GEMM.
"""

import numpy as np
import pygfx
import wgpu

from ._hals import load_shader, set_constants_and_resources, create_empty_buffer, dispatch_grid


class QR:
    """
    Q of the reduced QR of Y [n_cols, n_rows] in place, given as x = Y^T [n_rows, stride] whose row j is column j of
    Y, by block classical Gram-Schmidt run twice (qr.wgsl): one dispatch per panel of 8 rows. The rows from
    min(n_rows, n_cols) on are set to 0. stride is a multiple of 4 and the columns of x from n_cols on are 0. n_cols and
    stride are pipeline constants, n_rows a uniform: a matrix with another number of rows only rewrites the uniform, which
    the queue writes at once, so the commands of ``encode`` must be submitted before the next ``set_arguments``.
    """

    panel_rows = 8

    def __init__(self, label: str = "qr"):
        self._shader = load_shader("qr.wgsl", label=label)
        self._x = None

    def set_arguments(self, x: wgpu.GPUBuffer, n_rows: int, n_cols: int, stride: int):
        if stride % 4:
            raise ValueError(f"the stride of x must be a multiple of 4, got {stride}")
        n_used = min(n_rows, n_cols)
        set_constants_and_resources(self._shader, {"n_cols4": -(-n_cols // 4), "stride4": stride // 4}, {0: x})
        self._n_panels = -(-n_used // self.panel_rows)
        # a row for each panel that n_cols rows have, the same number for every n_rows
        self._shader.set_uniform(
            1,
            np.array(
                [[self.panel_rows * p, n_used, 0, 0] for p in range(-(-n_cols // self.panel_rows))], dtype=np.uint32
            ),
        )
        self._x = x
        # the bytes of the rows from n_used on
        self._cleared = (4 * n_used * stride, 4 * (n_rows - n_used) * stride)

    def encode(self, encoder: wgpu.GPUCommandEncoder):
        for p in range(self._n_panels):
            self._shader.encode(encoder, 1, uniform_entry=p)
        if self._cleared[1] > 0:
            encoder.clear_buffer(self._x, *self._cleared)


class BlockJacobiEigh:
    """
    The eigenvalues, descending, and the eigenvectors of a symmetric matrix A [n, n], the top left of a buffer of row
    stride a_stride, by two-sided block Jacobi (jacobi_eigh.wgsl): the eigenvalues into values [n], the eigenvectors as
    the rows of vectors [n, vectors_stride]. A sweep is n_blocks - 1 rounds of a dispatch of jacobi_local and one of
    jacobi_update; the dispatches of the sweeps after the first sweep without a rotation do nothing, at most max_sweeps.
    The sizes are uniforms and the buffers of the iteration have the size of the largest matrix: a matrix of another
    size only rewrites the uniforms, which the queue writes at once, so the commands of ``encode`` must be submitted
    before the next ``set_arguments``.

    Parameters
    ----------
    max_sweeps: int
        sweeps recorded by ``encode``
    local_sweeps: int
        Jacobi sweeps over the submatrix of a pair in each round
    """

    entry_points = ("jacobi_init", "jacobi_local", "jacobi_update", "jacobi_sort")
    # the bindings of each entry point
    bindings = {
        "jacobi_init": (0, 1, 2, 4, 7),
        "jacobi_local": (1, 3, 4, 7),
        "jacobi_update": (1, 2, 3, 4, 7),
        "jacobi_sort": (1, 2, 5, 6, 7),
    }

    # the rows of a block, and the rows of the largest matrix with its padding, as jacobi_eigh.wgsl
    block_size = 32
    max_n_pad = 512
    # rounds of a sweep of the largest matrix: the uniform row of round t of a sweep is at max_rounds sweep + t
    max_rounds = max_n_pad // block_size - 1

    def __init__(self, max_sweeps: int = 12, local_sweeps: int = 1, label: str = "eigh"):
        self._max_sweeps = max_sweeps
        self._local_sweeps = local_sweeps
        self._shaders = {
            name: load_shader("jacobi_eigh.wgsl", entry_point=name, label=f"{label} {name}") for name in self.entry_points
        }
        self._n = None
        self._buffers = {}

    def _buffer(self, name: str, nbytes: int) -> wgpu.GPUBuffer:
        buffer = self._buffers.get(name)
        if buffer is None or buffer.size < nbytes:
            buffer = create_empty_buffer(pygfx.renderers.wgpu.get_shared().device, nbytes)
            self._buffers[name] = buffer
        return buffer

    def set_arguments(
        self,
        a: wgpu.GPUBuffer,
        n: int,
        a_stride: int,
        values: wgpu.GPUBuffer,
        vectors: wgpu.GPUBuffer,
        vectors_stride: int,
    ):
        b = self.block_size
        n_blocks = 2 * -(-n // (2 * b))
        n_pad = n_blocks * b
        if n_pad > self.max_n_pad:
            raise ValueError(
                f"jacobi_eigh.wgsl sorts at most {self.max_n_pad} eigenvalues, got {n_pad} rows with the padding"
            )
        self._n_blocks = n_blocks
        self._n_pad = n_pad
        resources = {
            0: a,
            1: self._buffer("a", 4 * self.max_n_pad**2),
            2: self._buffer("vt", 4 * self.max_n_pad**2),
            3: self._buffer("rotations", 4 * (self.max_n_pad // (2 * b)) * (2 * b) ** 2),
            4: self._buffer("state", 4 * (1 + self._max_sweeps)),
            5: values,
            6: vectors,
        }
        sizes = [n, n_blocks, a_stride, vectors_stride, 0, 0]
        steps = np.array(
            [[sweep, t, *sizes] for sweep in range(self._max_sweeps) for t in range(self.max_rounds)], dtype=np.uint32
        )
        for name, shader in self._shaders.items():
            set_constants_and_resources(
                shader, {"local_sweeps": self._local_sweeps}, {i: resources[i] for i in self.bindings[name] if i < 7}
            )
            # the rounds, or one row for jacobi_init and jacobi_sort
            shader.set_uniform(7, steps if name in ("jacobi_local", "jacobi_update") else steps[0])
        self._state = resources[4]
        self._n = n

    def encode(self, encoder: wgpu.GPUCommandEncoder):
        n_pairs = self._n_blocks // 2
        encoder.clear_buffer(self._state)
        # one compute pass for the hundreds of dispatches
        compute_pass = encoder.begin_compute_pass(label="eigh")
        self._shaders["jacobi_init"].encode_in_pass(compute_pass, *dispatch_grid(-(-self._n_pad * self._n_pad // 256)))
        for sweep in range(self._max_sweeps):
            for t in range(self._n_blocks - 1):
                entry = self.max_rounds * sweep + t
                self._shaders["jacobi_local"].encode_in_pass(compute_pass, n_pairs, uniform_entry=entry)
                self._shaders["jacobi_update"].encode_in_pass(compute_pass, 2 * n_pairs * n_pairs, uniform_entry=entry)
        self._shaders["jacobi_sort"].encode_in_pass(compute_pass, 1)
        compute_pass.end()

    @property
    def state(self) -> wgpu.GPUBuffer:
        """[1 + max_sweeps] u32: the bits of the largest diagonal entry of A, then whether each sweep of the last
        ``encode`` rotated"""
        return self._state
