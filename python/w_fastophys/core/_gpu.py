"""The buffers, the kernels and the dispatches of the computations on the shared device"""

import functools
from collections.abc import Iterable, Iterator
from contextlib import contextmanager
from pathlib import Path

import numpy as np
import wgpu
import pygfx

from ._shader import ComputeShader, get_workgroup_storage_size
from ._kernel_config import SHADER_DIR, get_kernel_config

# the sets of the WGSL files that load_shader reads, of each active record_kernel_files
_kernel_records: list[set[str]] = []


@contextmanager
def record_kernel_files() -> Iterator[set[str]]:
    """the names of the WGSL files of SHADER_DIR that load_shader reads in the block, in a set"""
    files = set()
    _kernel_records.append(files)
    try:
        yield files
    finally:
        # by identity: two records can hold equal sets
        _kernel_records[:] = [record for record in _kernel_records if record is not files]


def create_empty_buffer(device: wgpu.GPUDevice, nbytes: int) -> wgpu.GPUBuffer:
    """
    zero-initialized storage buffer that can also be read back and copied to, at least 16 bytes so empty
    arrays can be bound
    """
    return device.create_buffer(
        size=max(-(-nbytes // 16) * 16, 16),
        usage=wgpu.BufferUsage.STORAGE
        | wgpu.BufferUsage.COPY_DST
        | wgpu.BufferUsage.COPY_SRC,
    )


def create_buffer(device: wgpu.GPUDevice, data: np.ndarray) -> wgpu.GPUBuffer:
    """storage buffer with the given data, see ``create_empty_buffer``"""
    buffer = create_empty_buffer(device, data.nbytes)
    if data.nbytes > 0:
        device.queue.write_buffer(buffer, 0, np.ascontiguousarray(data))
    return buffer


def create_storage_buffer(device, array: np.ndarray) -> wgpu.GPUBuffer:
    """helper function to create our storage buffers on the GPU"""
    buf = device.create_buffer(
        size=array.nbytes,
        usage=wgpu.BufferUsage.STORAGE | wgpu.BufferUsage.COPY_DST,
    )
    device.queue.write_buffer(buf, 0, array)
    return buf


def check_buffer_size(buffer: wgpu.GPUBuffer | None, nbytes: int) -> wgpu.GPUBuffer:
    """
    buffer if it has at least nbytes, otherwise a new empty buffer: of nbytes if buffer is None, otherwise of
    1.5 * nbytes so that a buffer whose size changes often is not reallocated every time, but not more than a binding
    holds (a binding takes all of a buffer)
    """
    if buffer is not None and buffer.size >= nbytes:
        return buffer
    device = pygfx.renderers.wgpu.get_shared().device
    binding_bytes = device.limits["max-storage-buffer-binding-size"]
    return create_empty_buffer(device, nbytes if buffer is None else max(nbytes, min(3 * nbytes // 2, binding_bytes)))


def read_buffer(buffer: wgpu.GPUBuffer, dtype, shape, offset: int = 0) -> np.ndarray:
    """download the values [shape] of a buffer from the GPU, from the byte offset on (a multiple of 4)"""
    device = pygfx.renderers.wgpu.get_shared().device
    n = int(np.prod(shape))
    if n == 0:
        return np.empty(shape, dtype=dtype)
    nbytes = round_up(n * np.dtype(dtype).itemsize, 4)
    return np.frombuffer(device.queue.read_buffer(buffer, offset, nbytes), dtype=dtype)[:n].reshape(shape)


def read_buffers(reads: list[tuple[wgpu.GPUBuffer, type, tuple]]) -> list[np.ndarray]:
    """download the values [shape] of each (buffer, dtype, shape) of reads from the start of the buffer in one
    transfer, as read_buffer: all copied into one buffer that is then mapped for reading (encode_readback,
    read_mapped_values)"""
    device = pygfx.renderers.wgpu.get_shared().device
    encoder = device.create_command_encoder()
    staging, offsets = encode_readback(encoder, reads)
    device.queue.submit([encoder.finish()])
    staging.map_sync(wgpu.MapMode.READ)
    return read_mapped_values(staging, offsets, reads)


def encode_readback(
    encoder: wgpu.GPUCommandEncoder, reads: list[tuple[wgpu.GPUBuffer, type, tuple]]
) -> tuple[wgpu.GPUBuffer, np.ndarray]:
    """copies of the values [shape] of each (buffer, dtype, shape) of reads from the start of the buffer into one new
    buffer that maps for reading, encoded into encoder: returns the buffer and the byte offsets of the values in it"""
    device = pygfx.renderers.wgpu.get_shared().device
    sizes = [round_up(int(np.prod(shape)) * np.dtype(dtype).itemsize, 4) for _, dtype, shape in reads]
    offsets = np.concatenate([[0], np.cumsum(sizes, dtype=np.int64)])
    staging = device.create_buffer(
        size=max(int(offsets[-1]), 4), usage=wgpu.BufferUsage.MAP_READ | wgpu.BufferUsage.COPY_DST
    )
    for (buffer, _, _), offset, nbytes in zip(reads, offsets, sizes):
        if nbytes > 0:
            encoder.copy_buffer_to_buffer(buffer, 0, staging, int(offset), nbytes)
    return staging, offsets


def read_mapped_values(
    staging: wgpu.GPUBuffer, offsets: np.ndarray, reads: list[tuple[wgpu.GPUBuffer, type, tuple]]
) -> list[np.ndarray]:
    """the values of reads from the buffer of encode_readback at offsets, mapped for reading, which is then
    destroyed"""
    data = staging.read_mapped()
    staging.destroy()
    return [
        np.frombuffer(data, dtype=dtype, count=int(np.prod(shape)), offset=int(offset)).reshape(shape)
        if np.prod(shape) > 0
        else np.empty(shape, dtype=dtype)
        for (_, dtype, shape), offset in zip(reads, offsets)
    ]


def load_shader(
    filename: str,
    entry_point: str | None = None,
    reductions: bool = False,
    label: str | None = None,
    random: bool = False,
    fft: bool = False,
) -> ComputeShader:
    """
    ComputeShader from a wgsl file of SHADER_DIR, or from the file that the kernel config replaces it with, with the
    entry point of filename, optionally with the workgroup_sum and workgroup_max helpers, with the standard_normal
    generator of random.wgsl and with the FFTs of fft.wgsl. fft.wgsl comes after the kernel, whose declarations it uses:
    naga 29 panics on an override that a function uses before its declaration. The names of the files go to the sets
    of record_kernel_files.
    """
    # the files in the order of their text: the helpers before the kernel, then fft.wgsl after it
    names = [
        *(["random.wgsl"] if random else []),
        *(["reductions.wgsl"] if reductions else []),
        get_kernel_config().shaders.get(filename, filename),
        *(["fft.wgsl"] if fft else []),
    ]
    wgsl = "".join(SHADER_DIR.joinpath(name).read_text() for name in names)
    for record in _kernel_records:
        record.update(names)

    return ComputeShader(wgsl, entry_point=entry_point or Path(filename).stem, label=label)


def get_fitting_constant(filename: str, constants: dict, name: str, values: Iterable[int]) -> int:
    """
    the first of values of the override constant name of filename whose workgroup memory, with the other constants,
    fits the device: for kernels whose workgroup memory grows with a constant that does not change their results, such
    as the frames or the pairs that they stage at once
    """
    wgsl = SHADER_DIR.joinpath(get_kernel_config().shaders.get(filename, filename)).read_text()
    limit = pygfx.renderers.wgpu.get_shared().device.limits["max-compute-workgroup-storage-size"]
    for value in values:
        if get_workgroup_storage_size(wgsl, {**constants, name: value}) <= limit:
            return value
    raise ValueError(f"{filename} needs more workgroup memory than the {limit} bytes that the device allows")


def set_constants_and_resources(
    shader: ComputeShader,
    constants: dict[str, int | bool],
    resources: dict[int, wgpu.GPUBuffer],
):
    """the pipeline is only recreated if a constant changed, the bind group if a resource changed"""
    for name, value in constants.items():
        shader.set_constant(name, value)
    for index, resource in resources.items():
        shader.set_resource(index, resource)


def dispatch_grid(n: int, limit: int = 65535) -> tuple[int, int]:
    """2D dispatch for n workgroups, index them with wid.y * nwg.x + wid.x"""
    nx = min(n, limit)
    return nx, -(-n // nx)


def next_power_of_two(n: int) -> int:
    """smallest power of two >= n, for n >= 1"""
    return 1 << (n - 1).bit_length()


def round_up(n: int, m: int) -> int:
    """n rounded up to a multiple of m"""
    return -(-n // m) * m


@functools.cache
def get_subgroup_size() -> int | None:
    """
    subgroup size of compute shaders on the shared device, None if the device does not have the subgroups feature (see
    ``select_adapter``). With 64 (RDNA on RADV) the ring term uses gemm_nn.wgsl instead of gemm_nt.wgsl
    """
    device = pygfx.renderers.wgpu.get_shared().device
    if not {"subgroup", "subgroups"} & set(device.features):
        return None
    shader = ComputeShader(
        """
        @group(0) @binding(0) var<storage, read_write> out: array<u32>;
        @compute @workgroup_size(64)
        fn subgroup_size(@builtin(subgroup_size) size: u32) {
            out[0] = size;
        }
        """,
        entry_point="subgroup_size",
    )
    out = create_empty_buffer(device, 4)
    shader.set_resource(0, out)
    shader.dispatch(1)
    return int(read_buffer(out, np.uint32, (1,))[0])
