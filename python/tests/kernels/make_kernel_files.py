"""
Makes the files of the kernel tests on the crop of a test movie in a set (kernel_data.py) from a run of the Python
pipeline on the raw frames of the crop: the HDF5 file of each kernel, with the inputs and the expected outputs of one of
its dispatches (store.py), and the expected final output of the pipeline, masknmf's DemixingResults, for the end-to-end
test (test_pipeline.py).

A first run, with the kernel config of the adapter, writes the final output. The runs that capture use the original
kernel files (no variants), gram.wgsl up to the limit of the device and subtract_trend_rows.wgsl for traces in rows, so
that they run these kernels too. A run that counts the dispatches of each kernel and the bytes of their copies comes
first, and the next one captures the middle one of the dispatches whose copies hold at most MAX_PENDING_BYTES. The first
dispatch of a kernel can be degenerate, as the first HALS update, whose signals have one pixel each. Copies of the bound
buffers, recorded into the command encoder of the dispatch around its compute pass, hold exactly what the kernel read
and wrote, and are read back after the submit.

A computation can record many dispatches into command encoders before it submits them, and the copies wait in GPU
memory until then: a dispatch whose copies would bring those of all the encoders not submitted above MAX_PENDING_BYTES,
or that the device has no memory for, is not captured, and a later run captures it, without the copies of the kernels
captured before.

The capture changes nothing in the package: it wraps ComputeShader.encode, adds COPY_SRC to the usage of the storage
and uniform buffers so that they can be copied, records the arguments of ring_wgsl for the generated ring kernel, and
records the dispatches of BlockJacobiEigh in a compute pass each, in the same order, so that copies can go between them.

Usage, from the root of the repository, with python/ on PYTHONPATH:
    python python/tests/kernels/make_kernel_files.py --set ci --movie 2p [--adapter 0]
"""

import argparse
import gc
import hashlib
import sys
import traceback
import weakref
from collections import defaultdict
from dataclasses import replace
from pathlib import Path

import numpy as np
import pygfx
import tifffile
import wgpu

import fastplotlib as fpl

from w_fastophys.core import ComputeShader, select_adapter
from w_fastophys.core._gpu import dispatch_grid, get_subgroup_size
from w_fastophys.core._kernel_config import get_kernel_config, set_kernel_config
from w_fastophys.core._linalg import BlockJacobiEigh
from w_fastophys.compress import UVImage
from w_fastophys.demix import DemixingFrames
from w_fastophys.demix import _background
from w_fastophys.motion_correct import MotionCorrectedFrames

from kernel_data import (
    MOVIES,
    REPOSITORY,
    SETS,
    get_crop_path,
    get_gpu_name,
    get_kernel_path,
    get_pipeline_path,
    list_kernel_files,
)
from extra_steps import run_crop_steps, run_pipeline_steps
from pipeline_run import run_pipeline
from replay import compose
from store import TEXEL_FORMATS, Binding, Dispatch, KernelFile, get_dtype, get_kernel_name, parse_bindings

KERNELS_DIR = REPOSITORY / "kernels"
PACKAGE_DIR = REPOSITORY / "python" / "w_fastophys"
# the word in the keys of the shader objects (see get_shader_key) of the simulated noise blocks of the roughness
# thresholds of the compression, which are not movie data: a kernel that runs on movie data is captured on movie data
SIMULATION = "simulation"
# the bytes of the copies that wait in the command encoders and command buffers not submitted, at most
MAX_PENDING_BYTES = 1 << 30
# the runs of the pipeline that capture, after the run that counts, at most: until each kernel that ran is captured
MAX_RUNS = 3
# the kernels whose captured dispatch a step after the pipeline uses (extra_steps.py)
KEPT_KERNELS = ("temporal_hals.temporal_hals",)


def get_shader_key(shader: ComputeShader) -> str:
    """
    the key of shader in the _shaders of the computation that owns it, as text, "" without one: for example
    "('block_sketch', 'movie')" for a decomposition of the compression
    """
    frame = sys._getframe(1)
    while frame is not None:
        owner = frame.f_locals.get("self")
        shaders = getattr(owner, "_shaders", None)
        if isinstance(shaders, dict):
            for key, value in shaders.items():
                if value is shader:
                    return str(key)
        frame = frame.f_back
    return ""


def get_call_site() -> str:
    """the call in the package that encodes a dispatch: its file, line and function"""
    for frame in reversed(traceback.extract_stack()):
        path = Path(frame.filename)
        if PACKAGE_DIR in path.parents and path.name != "_shader.py":
            return f"{path.relative_to(PACKAGE_DIR)}:{frame.lineno} {frame.name}"
    return ""


class KernelCapture:
    """
    the capture of the dispatches of a run into the files of the kernels on the crop of movie_name in the set set_name,
    with the attributes attrs added to those of each kernel
    """

    def __init__(self, set_name: str, movie_name: str, attrs: dict):
        self._set_name = set_name
        self._movie_name = movie_name
        self._attrs = attrs
        self._device = pygfx.renderers.wgpu.get_shared().device
        self._files = {path.read_text(): path.name for path in sorted(KERNELS_DIR.glob("*.wgsl"))}
        self._includes = {
            name: (KERNELS_DIR / name).read_text() for name in ("random.wgsl", "reductions.wgsl", "fft.wgsl")
        }
        # the arguments of ring_wgsl of each generated code, and the file and the composition of each test kernel
        self._generators = {}
        self._registered = {}
        # the captured dispatches of KEPT_KERNELS, with their arrays, for the steps after the pipeline (extra_steps.py)
        self.kept = {}
        # the kernel and the key (get_shader_key) of each shader object, and the kernels captured
        self._kernels = weakref.WeakKeyDictionary()
        self._keys = weakref.WeakKeyDictionary()
        self._captured = set()
        # the dispatches of each kernel in the current run, on movie data and on simulated data, by (kernel, simulated),
        # and the dispatch of each kernel to capture, (simulated, index, dispatches of the kernel), from the run that
        # counts (set_targets)
        self._counts = defaultdict(int)
        self._targets = {}
        # whether the current run only counts the dispatches, and the bytes of the copies of each dispatch that it
        # counts, by (kernel, simulated), with the declarations of the bindings of each shader object
        self._counting = False
        self._copy_bytes = defaultdict(list)
        self._declarations = weakref.WeakKeyDictionary()
        # the captures of each command encoder and command buffer, and their bytes, by id, until the submit
        self._encoders = {}
        self._command_buffers = {}

    def get_kernel(self, shader: ComputeShader) -> dict:
        """the attributes of the kernel of shader: its file, its composition and the hash of its code"""
        kernel = self._kernels.get(shader)
        if kernel is not None:
            return kernel
        code = shader._wgsl
        rest = code
        before, after = [], []
        for name in ("random.wgsl", "reductions.wgsl"):
            if rest.startswith(self._includes[name]):
                before.append(name)
                rest = rest[len(self._includes[name]) :]
        if rest.endswith(self._includes["fft.wgsl"]):
            after.append("fft.wgsl")
            rest = rest[: -len(self._includes["fft.wgsl"])]
        kernel = {
            "entry_point": shader._entry_point,
            "label": shader._label,
            "wgsl_sha256": hashlib.sha256(code.encode()).hexdigest(),
            **self._attrs,
        }
        file = self._files.get(rest)
        if code in self._registered:
            file, composition = self._registered[code]
            kernel |= {"file": file, "variant": file, "composition": composition}
        elif file is None:
            kernel |= {"file": "generated", "variant": "generated", "composition": [], "wgsl": code}
            kernel["generator"] = self._generators.get(code, {})
        else:
            kernel |= {"file": file, "variant": file, "composition": [*before, file, *after]}
        self._kernels[shader] = kernel
        return kernel

    def install(self):
        """wraps the functions of the package and of wgpu that the capture needs"""
        capture = self
        encode = ComputeShader.encode

        def encode_with_capture(shader, command_encoder, nx, ny=1, nz=1, uniform_entry=0):
            capture.encode(shader, encode, command_encoder, (int(nx), int(ny), int(nz)), uniform_entry)

        ComputeShader.encode = encode_with_capture

        device_type = type(self._device)
        create_buffer = device_type.create_buffer
        mapped = wgpu.BufferUsage.MAP_READ | wgpu.BufferUsage.MAP_WRITE
        bound = wgpu.BufferUsage.STORAGE | wgpu.BufferUsage.UNIFORM

        def create_buffer_with_copies(device, **kwargs):
            usage = kwargs["usage"]
            if usage & bound and not usage & mapped:
                kwargs["usage"] = usage | wgpu.BufferUsage.COPY_SRC
            return create_buffer(device, **kwargs)

        device_type.create_buffer = create_buffer_with_copies

        encoder_type = type(self._device.create_command_encoder())
        finish = encoder_type.finish

        def finish_with_captures(encoder, **kwargs):
            command_buffer = finish(encoder, **kwargs)
            captures = capture._encoders.pop(id(encoder), None)
            if captures is not None:
                capture._command_buffers[id(command_buffer)] = (command_buffer, *captures[1:])
            return command_buffer

        encoder_type.finish = finish_with_captures

        queue_type = type(self._device.queue)
        submit = queue_type.submit

        def submit_and_write(queue, command_buffers):
            submit(queue, command_buffers)
            for command_buffer in command_buffers:
                captures = capture._command_buffers.pop(id(command_buffer), None)
                for dispatch, snapshots in [] if captures is None else captures[1]:
                    capture.write(dispatch, snapshots)

        queue_type.submit = submit_and_write

        ring_wgsl = _background.ring_wgsl

        def ring_wgsl_with_arguments(radius, tile):
            code = ring_wgsl(radius, tile)
            capture._generators[code] = {"function": "ring_wgsl", "radius": int(radius), "tile": [int(n) for n in tile]}
            return code

        _background.ring_wgsl = ring_wgsl_with_arguments
        BlockJacobiEigh.encode = encode_eigh_in_passes

    def create_copy(self, nbytes: int) -> wgpu.GPUBuffer:
        """a buffer of nbytes, rounded up to 4, to copy into"""
        return self._device.create_buffer(
            size=max(-(-nbytes // 4) * 4, 4), usage=wgpu.BufferUsage.COPY_DST | wgpu.BufferUsage.COPY_SRC
        )

    def encode(self, shader: ComputeShader, encode, encoder, grid: tuple[int, int, int], uniform_entry: int):
        """encode of shader, and its capture if it is the dispatch of its kernel to capture (set_targets)"""
        kernel = self.get_kernel(shader)
        key = get_kernel_name(kernel)
        if shader not in self._keys:
            self._keys[shader] = get_shader_key(shader)
        simulated = SIMULATION in self._keys[shader]
        dispatch_index = self._counts[key, simulated]
        self._counts[key, simulated] += 1
        if self._counting:
            self._copy_bytes[key, simulated].append(self.get_copy_bytes(shader))
        # a kernel that the run that counts did not run, such as temporal_hals_cumulator: its first dispatch
        target_simulated, target_index, n_dispatches = self._targets.get(key, (False, 0, 0))
        if self._counting or key in self._captured or simulated != target_simulated or dispatch_index != target_index:
            encode(shader, encoder, *grid, uniform_entry)
            return
        site = f"{get_call_site()} {self._keys[shader]}".rstrip()

        # what encode does before the pass: the pipeline, the bind groups and the uploads of pygfx resources
        shader._check_bind_groups()
        for resource, _, _ in shader._resources.values():
            if isinstance(resource, pygfx.Resource):
                pygfx.renderers.wgpu.engine.update.update_resource(resource)
        declarations = parse_bindings(shader._wgsl)
        dispatch = Dispatch(
            kernel=kernel,
            grid=grid,
            uniform_entry=uniform_entry,
            constants=dict(shader._constants),
            site=site,
            index=dispatch_index,
            n_dispatches=n_dispatches,
        )
        # the source and the range of each binding to copy before the pass, and the bindings to copy after it; the first
        # binding of each buffer bound whole, by the id of the buffer
        before, after = [], []
        sources = {}
        for index, (resource, clear, kind) in sorted(shader._resources.items()):
            native = shader._get_native_resource(resource)
            name, type_, binding_kind = declarations.get(index, (f"binding_{index}", "", "storage"))
            if isinstance(native, wgpu.GPUTexture):
                width, height, layers = native.size
                texture_bytes = TEXEL_FORMATS[native.format][0] * width * height * layers
                binding = Binding(
                    index, name, type_, "storage texture", texture_bytes, format=native.format, texture_size=native.size
                )
            elif kind == "uniform":
                n_rows, stride, row_size = shader._uniform_rows[index]
                binding = Binding(index, name, type_, "uniform", row_size)
                before.append((binding, native, stride * uniform_entry if n_rows > 1 else 0))
            else:
                binding = Binding(index, name, type_, binding_kind, native.size, clear=clear)
                if not clear:
                    # a buffer that a lower binding holds too is copied once
                    binding.alias = sources.get(id(native))
                    if binding.alias is None:
                        sources[id(native)] = index
                        before.append((binding, native, 0))
            dispatch.bindings[index] = binding
            if binding.writable:
                after.append((binding, native))
        nbytes = sum(binding.nbytes for binding, _, _ in before) + sum(binding.nbytes for binding, _ in after)
        pending_bytes = self.get_pending_bytes()
        if pending_bytes > 0 and pending_bytes + nbytes > MAX_PENDING_BYTES:
            encode(shader, encoder, *grid, uniform_entry)
            return

        # the buffers to copy into: the device may have no memory for them
        created = []
        try:
            for binding, _, _ in before:
                created.append(self.create_copy(binding.nbytes))
            after_rows = []
            for binding, native in after:
                bytes_per_row = None
                copy_bytes = binding.nbytes
                if isinstance(native, wgpu.GPUTexture):
                    width, height, layers = native.size
                    bytes_per_row = -(-width * TEXEL_FORMATS[native.format][0] // 256) * 256
                    copy_bytes = bytes_per_row * height * layers
                created.append(self.create_copy(copy_bytes))
                after_rows.append(bytes_per_row)
        except wgpu.GPUError:
            for copy in created:
                copy.destroy()
            encode(shader, encoder, *grid, uniform_entry)
            return
        copies = created[: len(before)]
        after_copies = list(zip(created[len(before) :], after_rows))

        # (binding, "before" or "after", copy, bytes per row of a texture or None)
        snapshots = []

        for (binding, native, offset), copy in zip(before, copies):
            encoder.copy_buffer_to_buffer(native, offset, copy, 0, copy.size)
            snapshots.append((binding, "before", copy, None))
        encode(shader, encoder, *grid, uniform_entry)
        for (binding, native), (copy, bytes_per_row) in zip(after, after_copies):
            if bytes_per_row is None:
                encoder.copy_buffer_to_buffer(native, 0, copy, 0, copy.size)
            else:
                width, height, layers = native.size
                encoder.copy_texture_to_buffer(
                    {"texture": native, "mip_level": 0, "origin": (0, 0, 0)},
                    {"buffer": copy, "offset": 0, "bytes_per_row": bytes_per_row, "rows_per_image": height},
                    (width, height, layers),
                )
            snapshots.append((binding, "after", copy, bytes_per_row))
        self._captured.add(key)
        pending = self._encoders.setdefault(id(encoder), (encoder, [], [0]))
        pending[1].append((dispatch, snapshots))
        pending[2][0] += nbytes

    def write(self, dispatch: Dispatch, snapshots: list):
        """reads back the copies of a submitted dispatch and writes it to the file of its kernel"""
        for binding, which, copy, bytes_per_row in snapshots:
            data = np.frombuffer(self._device.queue.read_buffer(copy), dtype=np.uint8)
            copy.destroy()
            if bytes_per_row is None:
                dtype = get_dtype(self.get_code(dispatch), binding.type)
                values = data[: binding.nbytes]
                values = values[: values.size // dtype.itemsize * dtype.itemsize].view(dtype)
            else:
                width, height, layers = binding.texture_size
                texel_bytes, dtype = TEXEL_FORMATS[binding.format]
                rows = data.reshape(layers * height, bytes_per_row)[:, : width * texel_bytes]
                values = np.ascontiguousarray(rows).reshape(-1).view(dtype)
            setattr(binding, which, values.copy())
        for binding in dispatch.bindings.values():
            if binding.alias is not None:
                binding.before = dispatch.bindings[binding.alias].before
        name = get_kernel_name(dispatch.kernel)
        kernel_file = KernelFile(get_kernel_path(self._set_name, self._movie_name, name))
        kernel_file.write(dispatch)
        kernel_file.close()
        if name in KEPT_KERNELS:
            self.kept[name] = dispatch

    def get_code(self, dispatch: Dispatch) -> str:
        """the WGSL code of the kernel of dispatch: of a generated kernel, or the files of its composition"""
        if dispatch.kernel["file"] == "generated":
            return dispatch.kernel["wgsl"]
        return compose(dispatch.kernel)

    def register(self, code: str, file: str, composition: list[str]):
        """the file and the composition of a test kernel of code, which capture finds in no file of kernels/"""
        self._registered[code] = (file, composition)

    def get_copy_bytes(self, shader: ComputeShader) -> int:
        """
        the bytes of the copies of a capture of a dispatch of shader, as encode makes them: each bound buffer before the
        dispatch, once, and each binding that the kernel can write after it; without the uniforms and the textures,
        which are small
        """
        if shader not in self._declarations:
            self._declarations[shader] = parse_bindings(shader._wgsl)
        declarations = self._declarations[shader]
        nbytes, sources = 0, set()
        for index, (resource, clear, kind) in shader._resources.items():
            size = resource.nbytes if isinstance(resource, pygfx.Buffer) else getattr(resource, "size", None)
            if kind == "uniform" or not isinstance(size, int):
                continue
            if not clear and id(resource) not in sources:
                sources.add(id(resource))
                nbytes += size
            if declarations.get(index, ("", "", "storage"))[2] == "storage":
                nbytes += size
        return nbytes

    def get_pending_bytes(self) -> int:
        """the bytes of the copies in the command encoders and command buffers not submitted"""
        captures = [*self._encoders.values(), *self._command_buffers.values()]
        return sum(nbytes[0] for _, _, nbytes in captures)

    def start_run(self, counting: bool):
        """starts a run of the pipeline: one that only counts the dispatches of each kernel, or one that captures"""
        self._counting = counting
        self._counts.clear()
        # the probe of the subgroup size runs once per process (functools.cache): in each run, to be captured
        get_subgroup_size.cache_clear()

    def set_targets(self):
        """
        the dispatch of each kernel to capture: the middle one of its dispatches in the run that counted them whose
        copies hold at most MAX_PENDING_BYTES, or of all of them if none does; on movie data, else on simulated data
        """
        for (key, simulated), copy_bytes in self._copy_bytes.items():
            if not simulated or (key, False) not in self._copy_bytes:
                fitting = [index for index, nbytes in enumerate(copy_bytes) if nbytes <= MAX_PENDING_BYTES]
                candidates = fitting or list(range(len(copy_bytes)))
                self._targets[key] = (simulated, candidates[len(candidates) // 2], len(copy_bytes))

    def get_summary(self) -> tuple[list, list]:
        """the kernels captured, and those that ran in the current run but were not captured"""
        ran = {key for key, _ in self._counts}
        return sorted(self._captured), sorted(ran - self._captured)


def encode_eigh_in_passes(eigh: BlockJacobiEigh, encoder):
    """
    BlockJacobiEigh.encode with a compute pass per dispatch, in the same order, so that captures can go between them
    """
    n_pairs = eigh._n_blocks // 2
    encoder.clear_buffer(eigh._state)
    eigh._shaders["jacobi_init"].encode(encoder, *dispatch_grid(-(-eigh._n_pad * eigh._n_pad // 256)))
    for sweep in range(eigh._max_sweeps):
        for t in range(eigh._n_blocks - 1):
            entry = eigh.max_rounds * sweep + t
            eigh._shaders["jacobi_local"].encode(encoder, n_pairs, uniform_entry=entry)
            eigh._shaders["jacobi_update"].encode(encoder, 2 * n_pairs * n_pairs, uniform_entry=entry)
    eigh._shaders["jacobi_sort"].encode(encoder, 1)


def run_steps(movie, frames: np.ndarray, capture: KernelCapture):
    """
    the pipeline of movie on frames (pipeline_run.py), the frames of the views, and the steps after the pipeline for
    the kernels that it does not run (extra_steps.py)
    """
    pipeline = run_pipeline(movie, frames)
    t = frames.shape[0] // 2
    corrected = MotionCorrectedFrames(pipeline.registration)
    corrected.t = t
    uv = UVImage(pipeline.compression[0])
    uv.t = t
    demixing = DemixingFrames(pipeline.compression[0])
    demixing.set_signals(pipeline.demixer.signals)
    demixing.t = t
    run_pipeline_steps(pipeline, capture.kept)
    # the GPU memory of the pipeline is freed before the steps that use only the crop
    del pipeline, corrected, uv, demixing
    gc.collect()
    run_crop_steps(movie, frames, capture)


def run(set_name: str, movie_name: str, adapter_index: int):
    """
    the final output of the pipeline of movie_name on its crop of set_name and the files of its kernels, on adapter
    adapter_index
    """
    adapter = fpl.enumerate_adapters()[adapter_index]
    select_adapter(adapter)
    movie = MOVIES[movie_name]
    frames = tifffile.imread(get_crop_path(movie_name, set_name))
    print(f"{adapter.info['device']}: {movie_name} {set_name}, {frames.shape[0]} frames of {frames.shape[1:]}")

    # the final output, with the kernel config of the adapter
    path = get_pipeline_path(set_name, movie_name)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.unlink(missing_ok=True)
    pipeline = run_pipeline(movie, frames)
    pipeline.export(path)
    del pipeline
    gc.collect()

    # the files of an earlier run, of kernels that this run may not capture, are removed
    for kernel in list_kernel_files(set_name, movie_name):
        get_kernel_path(set_name, movie_name, kernel).unlink()
    set_kernel_config(
        replace(get_kernel_config(), gram_max_invocations=None, subtract_trend_traces_per_invocation=4, shaders={})
    )
    attrs = {"movie": movie_name, "set": set_name, "gpu": get_gpu_name(adapter), "frames": frames.shape[0]}
    capture = KernelCapture(set_name, movie_name, attrs)
    capture.install()
    # a run that counts the dispatches of each kernel, then the runs that capture: a kernel whose target waited with too
    # many other copies, or did not fit in GPU memory, is captured in a later run, which skips the kernels captured
    capture.start_run(counting=True)
    run_steps(movie, frames, capture)
    capture.set_targets()
    for _ in range(MAX_RUNS):
        capture.start_run(counting=False)
        run_steps(movie, frames, capture)
        captured, missing = capture.get_summary()
        if not missing:
            break
    print(f"{len(captured)} kernel files, final output in {path}")
    if missing:
        print(f"ran but not captured: {', '.join(missing)}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--set", choices=list(SETS), required=True)
    parser.add_argument("--movie", choices=list(MOVIES), required=True)
    parser.add_argument("--adapter", type=int, default=0)
    arguments = parser.parse_args()
    run(arguments.set, arguments.movie, arguments.adapter)
