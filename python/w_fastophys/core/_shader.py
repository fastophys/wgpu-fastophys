"""ComputeShader, a compute shader with its constants, resources and uniforms"""

import numpy as np
import wgpu

import re
import time

from typing import Optional, Union
import pygfx as gfx


# size and alignment of the WGSL types of workgroup variables other than arrays
TYPE_SIZE_AND_ALIGNMENT = {
    "f32": (4, 4),
    "u32": (4, 4),
    "i32": (4, 4),
    "atomic<u32>": (4, 4),
    "atomic<i32>": (4, 4),
    "vec2<f32>": (8, 8),
    "vec2<u32>": (8, 8),
    "vec4<f32>": (16, 16),
    "vec4<u32>": (16, 16),
}


def get_workgroup_storage_size(wgsl: str, constants: dict[str, bool | int | float]) -> int:
    """
    Workgroup memory of a shader module with the given override constants, in bytes, counted as the WebGPU spec does:
    the size of each var<workgroup> rounded up to 16, for all of them, whether the entry point uses them or not.
    wgpu-native does not check it against max-compute-workgroup-storage-size, and a pipeline over that limit can hang
    the GPU.
    """
    code = re.sub(r"//.*", "", wgsl)
    expressions = dict(re.findall(r"\b(?:const|override)\s+(\w+)[^=;]*=([^;]*);", code))
    values = dict(constants)

    def evaluate(expression: str) -> int:
        # the constants that the expression refers to first, from their own expressions
        for name in re.findall(r"\b[A-Za-z_]\w*", expression):
            if name not in values and name in expressions:
                values[name] = evaluate(expressions[name])
        # integer literals without their suffix, integer division
        python = re.sub(r"\b(\d+)[iu]\b", r"\1", expression).replace("/", "//")
        return eval(python, {"__builtins__": {}, "max": max, "min": min}, values)

    def get_size_and_alignment(type_: str) -> tuple[int, int]:
        if not type_.startswith("array<"):
            return TYPE_SIZE_AND_ALIGNMENT[type_]
        # array<element, count>, split at the first comma outside of brackets
        inner = type_[len("array<") : -1]
        depth = 0
        for split, char in enumerate(inner):
            depth += (char in "<(") - (char in ">)")
            if char == "," and depth == 0:
                break
        size, alignment = get_size_and_alignment(inner[:split].strip())
        return -(-size // alignment) * alignment * evaluate(inner[split + 1 :]), alignment

    types = re.findall(r"var<workgroup>\s+\w+\s*:([^;]+);", code)
    return sum(-(-get_size_and_alignment(type_.strip())[0] // 16) * 16 for type_ in types)


# `ComputeShader` helper class adapted from pygfx to add uniform buffer support, recording several dispatches into one
# command encoder, and return timing information for benchmarks
# TODO: move this into wgpu/pygfx/new lib
class ComputeShader:
    """Abstraction for a compute shader.

    Parameters
    ----------
    wgsl : str
        The compute shader's code as WGSL.
    entry_point : str | None
        The name of the wgsl function that must be called.
        If the wgsl code has only one entry-point (a function marked with ``@compute``)
        this argument can be omitted.
    label : str | None
        The label for this shader. Used to set labels of underlying wgpu objects,
        and in debugging messages. If not set, use the entry_point.
    report_time : bool
        When set to True, will print the spent time to run the shader.
    """

    def __init__(
        self,
        wgsl,
        *,
        entry_point: Optional[str] = None,
        label: Optional[str] = None,
        report_time: bool = False,
    ):
        # Fixed
        self._wgsl = wgsl
        self._entry_point = entry_point
        self._label = label or entry_point or ""
        self._report_time = report_time

        # Things that can be changed via the API
        self._resources = {}
        self._constants = {}
        # (number of rows, stride between rows in bytes, row size in bytes) of each uniform
        self._uniform_rows = {}
        # the bytes of the last write of each uniform, which set_uniform does not write again
        self._uniform_bytes = {}

        # Flag to keep track whether this object changed.
        # Note that this says nothing about the contents of buffers/textures used as input.
        self._changed = True

        # Internal variables
        self._device = gfx.renderers.wgpu.Shared.get_instance().device
        self._shader_module = None
        self._pipeline = None
        # one bind group per row of the uniforms that have a row per dispatch, and per buffer of the resources that
        # have a buffer per dispatch
        self._bind_groups = None

    @property
    def changed(self) -> bool:
        """Whether the shader has been changed.

        This can be a new value for a constant, or a different resource.
        Note that this says nothing about the values inside a buffer or texture resource.
        This value is reset when ``encode()`` or ``dispatch()`` is called.
        """
        return self._changed

    def set_resource(
        self,
        index: int,
        resource: Union[gfx.Buffer, gfx.Texture, wgpu.GPUBuffer, wgpu.GPUTexture, list[wgpu.GPUBuffer]],
        *,
        clear=False,
    ):
        """Set a resource.

        Parameters
        ----------
        index : int
            The binding index to connect this resource to. (The group is hardcoded to zero for now.)
        resource : buffer | texture | list of buffers
            The buffer or texture to attach. Can be a wgpu or pygfx resource. A list of wgpu buffers holds one buffer
            per dispatch: ``encode()`` and ``dispatch()`` bind the one given by ``uniform_entry``, as the row of a
            uniform with a row per dispatch.
        clear : bool
            When set to True (only possible for a buffer), the resource is cleared to zeros
            right before running the shader.
        """
        # Check
        if not isinstance(index, int):
            raise TypeError(f"ComputeShader resource index must be int, not {index!r}.")
        if isinstance(resource, (list, tuple)):
            if not resource or not all(isinstance(buffer, wgpu.GPUBuffer) for buffer in resource):
                raise TypeError("a resource with one buffer per dispatch must be a list of wgpu.GPUBuffer")
            if clear:
                raise ValueError("Can only clear a single buffer.")
            resource = tuple(resource)
        elif not isinstance(
            resource, (gfx.Buffer, gfx.Texture, wgpu.GPUBuffer, wgpu.GPUTexture)
        ):
            raise TypeError(
                f"ComputeShader resource value must be gfx.Buffer, gfx.Texture, wgpu.GPUBuffer, or wgpu.GPUTexture, not {resource!r}"
            )
        clear = bool(clear)
        if clear and not isinstance(
            resource, (gfx.Buffer, gfx.Texture, wgpu.GPUBuffer)
        ):
            raise ValueError("Can only clear a buffer, not a texture.")

        old_value = self._resources.get(index)
        if old_value is not None and old_value[2] == "uniform":
            raise ValueError(
                f"Binding index {index} is already used as a uniform; choose a different index."
            )

        # Value to store
        new_value = (resource, bool(clear), "resource")

        # Update if different
        if new_value != old_value:
            if resource is None:
                self._resources.pop(index, None)
            else:
                self._resources[index] = new_value
            self._bind_groups = None
            self._changed = True

    def set_uniform(self, index: int, data: np.ndarray):
        """
        Set a uniform buffer from a 1D array, or from a 2D array with one row per dispatch: ``encode()`` and
        ``dispatch()`` bind the row given by ``uniform_entry``.
        """
        rows = np.atleast_2d(data)
        n_rows = rows.shape[0]

        # rows of at least 16 bytes, at offsets that are multiples of the uniform buffer offset alignment
        row_size = max(-(-rows[0].nbytes // 16) * 16, 16)
        alignment = self._device.limits["min-uniform-buffer-offset-alignment"]
        stride = -(-row_size // alignment) * alignment
        size = (n_rows - 1) * stride + row_size

        old_value = self._resources.get(index)
        if old_value is not None and old_value[2] != "uniform":
            raise ValueError

        # create GPU buffer and write value, similar to set_resource()
        data = np.ascontiguousarray(rows).tobytes()
        if old_value is None or self._uniform_rows[index] != (n_rows, stride, row_size):
            buffer = self._device.create_buffer(
                size=size,
                usage=wgpu.BufferUsage.UNIFORM | wgpu.BufferUsage.COPY_DST,
            )
            self._resources[index] = (buffer, False, "uniform")
            self._uniform_rows[index] = (n_rows, stride, row_size)
            self._bind_groups = None
            self._changed = True
        elif self._uniform_bytes.get(index) == data:
            # the buffer holds these values: each write_buffer costs a staging buffer and waits for the queue
            return
        else:
            buffer = old_value[0]
        self._uniform_bytes[index] = data

        padded = np.zeros((n_rows, stride), dtype=np.uint8)
        padded[:, : rows[0].nbytes] = np.frombuffer(data, dtype=np.uint8).reshape(n_rows, -1)
        self._device.queue.write_buffer(buffer, 0, padded.reshape(-1)[:size])

    def set_constant(self, name: str, value: Union[bool, int, float, None]):
        """Set override constant.

        Setting override constants don't require shader recompilation, but does
        require re-creating the pipeline object. So it's less suited for things
        that change on every draw.
        """
        # NOTE: we could also provide support for uniform variables.
        # The override constants are nice and simple, but require the pipeline
        # to be re-created whenever a contant changes.

        # Check
        if not isinstance(name, str):
            raise TypeError(f"ComputeShader constant name must be str, not {name!r}.")
        if not (value is None or isinstance(value, (bool, int, float))):
            raise TypeError(
                f"ComputeShader constant value must be bool, int, float, or None, not {value!r}."
            )

        # Update if different
        old_value = self._constants.get(name)
        if value != old_value:
            if value is None:
                self._constants.pop(name, None)
            else:
                self._constants[name] = value
            self._pipeline = None
            self._changed = True

    def _get_native_resource(self, resource):
        if isinstance(resource, gfx.Resource):
            return gfx.renderers.wgpu.engine.update.ensure_wgpu_object(resource)
        return resource

    def _get_bindings_from_resources(self, entry: int = 0):
        bindings = []
        for index, (resource, _, kind) in self._resources.items():
            # Get wgpu.GPUBuffer or wgpu.GPUTexture; buffer `entry` of a resource with one buffer per dispatch
            wgpu_object = self._get_native_resource(resource)
            if isinstance(wgpu_object, tuple):
                wgpu_object = wgpu_object[entry if len(wgpu_object) > 1 else 0]
            if kind == "uniform":
                # row `entry` of a uniform with a row per dispatch, otherwise its only row
                n_rows, stride, row_size = self._uniform_rows[index]
                bindings.append(
                    {
                        "binding": index,
                        "resource": {
                            "buffer": wgpu_object,
                            "offset": stride * entry if n_rows > 1 else 0,
                            "size": row_size,
                        },
                    }
                )
            elif isinstance(wgpu_object, wgpu.GPUBuffer):
                bindings.append(
                    {
                        "binding": index,
                        "resource": {
                            "buffer": wgpu_object,
                            "offset": 0,
                            "size": wgpu_object.size,
                        },
                    }
                )
            elif isinstance(wgpu_object, wgpu.GPUTexture):
                bindings.append(
                    {
                        "binding": index,
                        "resource": wgpu_object.create_view(
                            usage=wgpu.TextureUsage.STORAGE_BINDING
                        ),
                    }
                )
            else:
                raise RuntimeError(f"Unexpected resource: {resource}")
        return bindings

    def _check_bind_groups(self) -> list[wgpu.GPUBindGroup]:
        """compile the shader, create the pipeline and the bind groups if needed"""
        # Get device
        if self._device is None:
            self._shader_module = None
            self._device = gfx.renderers.wgpu.Shared.get_instance().device
        device = self._device

        # Compile the shader
        if self._shader_module is None:
            self._pipeline = None
            self._shader_module = device.create_shader_module(
                label=self._label, code=self._wgsl
            )

        # Get the pipeline object
        if self._pipeline is None:
            self._bind_groups = None
            size = get_workgroup_storage_size(self._wgsl, self._constants)
            limit = device.limits["max-compute-workgroup-storage-size"]
            if size > limit:
                raise ValueError(f"{self._label} needs {size} bytes of workgroup memory, the device allows {limit}")
            self._pipeline = device.create_compute_pipeline(
                label=self._label,
                layout="auto",
                compute={
                    "module": self._shader_module,
                    "entry_point": self._entry_point,
                    "constants": self._constants,
                },
            )

        # Get the bind group objects, one per row of the uniforms that have a row per dispatch and per buffer of the
        # resources that have a buffer per dispatch
        if self._bind_groups is None:
            n_entries = {n_rows for n_rows, _, _ in self._uniform_rows.values() if n_rows > 1}
            n_entries |= {
                len(resource)
                for resource, _, _ in self._resources.values()
                if isinstance(resource, tuple) and len(resource) > 1
            }
            if len(n_entries) > 1:
                raise ValueError(
                    "uniforms with a row per dispatch and resources with a buffer per dispatch must have the same "
                    "number of rows and buffers"
                )
            bind_group_layout = self._pipeline.get_bind_group_layout(0)
            self._bind_groups = [
                device.create_bind_group(
                    label=self._label,
                    layout=bind_group_layout,
                    entries=self._get_bindings_from_resources(entry),
                )
                for entry in range(max(n_entries, default=1))
            ]

        return self._bind_groups

    def encode(
        self,
        command_encoder: wgpu.GPUCommandEncoder,
        nx,
        ny=1,
        nz=1,
        uniform_entry: int = 0,
    ):
        """
        Record the dispatch into a command encoder as one compute pass, so that several dispatches can be
        submitted together. ``uniform_entry`` is the row of the uniforms that have a row per dispatch, and the buffer
        of the resources that have a buffer per dispatch.
        """
        nx, ny, nz = int(nx), int(ny), int(nz)

        # Reset
        self._changed = False

        bind_group = self._check_bind_groups()[uniform_entry]

        # Make sure that all used resources have a wgpu-representation, and are synced
        for resource, _, _ in self._resources.values():
            if isinstance(resource, gfx.Resource):
                gfx.renderers.wgpu.engine.update.update_resource(resource)

        # Maybe clear some buffers
        for resource, clear, _ in self._resources.values():
            if clear:
                command_encoder.clear_buffer(self._get_native_resource(resource))

        # Do the compute pass
        compute_pass = command_encoder.begin_compute_pass(label=self._label)
        compute_pass.set_pipeline(self._pipeline)
        compute_pass.set_bind_group(0, bind_group)
        compute_pass.dispatch_workgroups(nx, ny, nz)
        compute_pass.end()

    def encode_in_pass(self, compute_pass: wgpu.GPUComputePassEncoder, nx, ny=1, nz=1, uniform_entry: int = 0):
        """
        Record the dispatch into a compute pass that the caller begins and ends, for kernels of many dispatches: a
        compute pass per dispatch costs more to record. Without the clears and the pygfx resources of ``encode``.
        """
        bind_group = self._check_bind_groups()[uniform_entry]
        self._changed = False
        compute_pass.set_pipeline(self._pipeline)
        compute_pass.set_bind_group(0, bind_group)
        compute_pass.dispatch_workgroups(int(nx), int(ny), int(nz))

    def dispatch(self, nx, ny=1, nz=1, uniform_entry: int = 0) -> None | float:
        """
        Dispatch the workgroups, i.e. run the shader.


        """
        # compile the shader and create the pipeline before the timing starts
        self._check_bind_groups()

        t0 = time.perf_counter()

        # Start!
        command_encoder = self._device.create_command_encoder(label=self._label)
        self.encode(command_encoder, nx, ny, nz, uniform_entry)

        # Submit!
        self._device.queue.submit([command_encoder.finish()])

        # Timeit
        if self._report_time:
            self._device._poll_wait()  # wait for the GPU to finish
            t1 = time.perf_counter()
            return (t1 - t0) * 1000.0
