"""
Runs the dispatch of a kernel file (store.py) again, alone: the kernel of the current files of kernels/, composed as
load_shader composes it (or generated again by its generator), with the override constants of the file, on buffers that
hold its inputs, with its grid. Returns the values of the bindings that the kernel can write, after the dispatch, to
compare with the expected outputs of the file (compare_outputs).
"""

import hashlib

import numpy as np
import pygfx
import wgpu

from w_fastophys.core import ComputeShader
from w_fastophys.demix import _background

from kernel_data import REPOSITORY
from store import TEXEL_FORMATS, Dispatch

KERNELS_DIR = REPOSITORY / "kernels"
# the largest difference of floats from the captured values, relative to the largest magnitude of the captured values
# of the binding: the float32 rounding of a run, which differs between devices
RELATIVE_TOLERANCE = 1e-4
# the fraction of the values of a binding that may differ beyond RELATIVE_TOLERANCE: the rounding of a device can move a
# maximum to another of nearly equal values, or round a value near a half integer the other way
DIFFERING_FRACTION = 1e-3
# the kernels whose outputs are properties of the device, which another device does not have
DEVICE_KERNELS = ("generated.subgroup_size",)
# the subgroup size that a kernel needs, which another device may not have: HALS runs gemm_nn.wgsl only with 64
SUBGROUP_SIZES = {"gemm_nn.gemm_nn": 64}


def compose(kernel: dict) -> str:
    """
    the WGSL code of a captured kernel from the current files: its composition, files of kernels/ or, for the test
    kernels, paths relative to the repository, or its generator
    """
    if kernel["file"] != "generated":
        paths = [REPOSITORY / name if "/" in name else KERNELS_DIR / name for name in kernel["composition"]]
        return "".join(path.read_text() for path in paths)
    generator = kernel.get("generator") or {}
    if generator.get("function") == "ring_wgsl":
        return _background.ring_wgsl(generator["radius"], tuple(generator["tile"]))
    return kernel["wgsl"]


def is_changed(kernel: dict) -> bool:
    """whether the code of the kernel differs from the captured code"""
    return hashlib.sha256(compose(kernel).encode()).hexdigest() != kernel["wgsl_sha256"]


def replay(dispatch: Dispatch) -> dict[int, np.ndarray]:
    """the values of the writable bindings of dispatch, by index, after a run of its kernel alone on its inputs"""
    device = pygfx.renderers.wgpu.get_shared().device
    shader = ComputeShader(
        compose(dispatch.kernel), entry_point=dispatch.kernel["entry_point"], label=dispatch.kernel["label"]
    )
    for name, value in dispatch.constants.items():
        shader.set_constant(name, value)
    resources = {}
    for binding in dispatch.bindings.values():
        if binding.alias is not None:
            shader.set_resource(binding.index, resources[binding.alias])
            continue
        if binding.kind == "storage texture":
            width, height, layers = binding.texture_size
            resource = device.create_texture(
                size=(width, height, layers),
                format=binding.format,
                usage=wgpu.TextureUsage.STORAGE_BINDING | wgpu.TextureUsage.COPY_SRC | wgpu.TextureUsage.COPY_DST,
            )
        else:
            usage = wgpu.BufferUsage.COPY_DST | wgpu.BufferUsage.COPY_SRC
            usage |= wgpu.BufferUsage.UNIFORM if binding.kind == "uniform" else wgpu.BufferUsage.STORAGE
            resource = device.create_buffer(size=binding.nbytes, usage=usage)
            if binding.before is not None:
                data = np.zeros(binding.nbytes, dtype=np.uint8)
                values = np.ascontiguousarray(binding.before).view(np.uint8)
                data[: values.size] = values
                device.queue.write_buffer(resource, 0, data)
        shader.set_resource(binding.index, resource, clear=binding.clear)
        resources[binding.index] = resource

    encoder = device.create_command_encoder()
    shader.encode(encoder, *dispatch.grid)
    device.queue.submit([encoder.finish()])

    outputs = {}
    for binding in dispatch.bindings.values():
        if not binding.writable:
            continue
        resource = resources[binding.index]
        if binding.kind == "storage texture":
            outputs[binding.index] = read_texture(device, resource, binding.format)
        else:
            dtype = binding.after.dtype if binding.after is not None else np.dtype(np.uint32)
            data = np.frombuffer(device.queue.read_buffer(resource), dtype=np.uint8)[: binding.nbytes]
            outputs[binding.index] = data[: data.size // dtype.itemsize * dtype.itemsize].view(dtype).copy()
    for resource in resources.values():
        resource.destroy()
    return outputs


def compare(
    values: np.ndarray,
    expected: np.ndarray,
    tolerance: float,
    scales: np.ndarray | None = None,
    fraction: float = 0.0,
) -> str | None:
    """
    why values differ from expected, or None: integers by their values, floats by their differences, at most tolerance
    times scales, by default the largest magnitude of the finite expected values. At most fraction of the values may
    differ beyond that
    """
    if values.shape != expected.shape:
        return f"{values.shape} values, {expected.shape} expected"
    # the indices of the reasons are those of the flat arrays
    values, expected = values.ravel(), expected.ravel()
    scales = None if scales is None else np.ravel(scales)
    floats = values.dtype.kind == "f"
    if not floats:
        differing = values != expected
    else:
        finite = np.isfinite(expected)
        if scales is None:
            scales = np.full(values.shape, np.abs(expected[finite]).max() if finite.any() else 0.0)
        differences = np.where(finite, np.abs(values.astype(np.float64) - np.where(finite, expected, 0)), 0)
        with np.errstate(divide="ignore", invalid="ignore"):
            ratios = np.where(differences > 0, differences / scales, 0.0)
        differing = (finite != np.isfinite(values)) | (ratios > tolerance)
    indices = np.flatnonzero(differing)
    if indices.size <= fraction * values.size:
        return None
    if not floats:
        first = indices[0]
        return f"{indices.size} of {values.size} values differ, at {first} {values[first]} for {expected[first]}"
    largest = indices[np.argmax(ratios[indices])]
    return (
        f"{indices.size} of {values.size} values differ, the most at {largest}: {values[largest]:.7g} for "
        f"{expected[largest]:.7g}, by {differences[largest]:.3e}, {ratios[largest]:.2e} of the scale "
        f"{scales[largest]:.3e}"
    )


def compare_outputs(values: np.ndarray, expected: np.ndarray, tolerance: float) -> str | None:
    """
    why the values of a binding after a run of a kernel differ from the captured ones, or None: by compare with
    tolerance and DIFFERING_FRACTION, and 32-bit integers also as float32, for the float32 values that a kernel writes
    into an array<u32> with bitcast
    """
    reason = compare(values, expected, tolerance, fraction=DIFFERING_FRACTION)
    if reason is None or values.dtype.kind not in "iu" or values.dtype.itemsize != 4:
        return reason
    floats = compare(values.view(np.float32), expected.view(np.float32), tolerance, fraction=DIFFERING_FRACTION)
    return None if floats is None else reason


def read_texture(device, texture, texture_format: str) -> np.ndarray:
    """the texels of a texture, flat, in the dtype of its format"""
    width, height, layers = texture.size
    texel_bytes, dtype = TEXEL_FORMATS[texture_format]
    bytes_per_row = -(-width * texel_bytes // 256) * 256
    copy = device.create_buffer(
        size=bytes_per_row * height * layers, usage=wgpu.BufferUsage.COPY_DST | wgpu.BufferUsage.COPY_SRC
    )
    encoder = device.create_command_encoder()
    encoder.copy_texture_to_buffer(
        {"texture": texture, "mip_level": 0, "origin": (0, 0, 0)},
        {"buffer": copy, "offset": 0, "bytes_per_row": bytes_per_row, "rows_per_image": height},
        (width, height, layers),
    )
    device.queue.submit([encoder.finish()])
    data = np.frombuffer(device.queue.read_buffer(copy), dtype=np.uint8)
    copy.destroy()
    rows = data.reshape(layers * height, bytes_per_row)[:, : width * texel_bytes]
    return np.ascontiguousarray(rows).reshape(-1).view(dtype).copy()
