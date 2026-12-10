"""
The HDF5 file of a kernel on the crop of a test movie (make_kernel_files.py, kernel_data.get_kernel_path): the inputs
and the expected outputs of one of its dispatches in the pipeline, which the tests run again (replay.py) and the viewers
show.

The kernel is the group "kernels/<file stem>.<entry point>" with these attributes: "file", the WGSL file that the code
loads, "variant", the file that ran instead of it if the kernel config replaced it (else equal), "entry_point",
"composition", the files of the module in the order of their text (reductions.wgsl or random.wgsl before the kernel,
fft.wgsl after it, see load_shader; the test kernels of the files that only other kernels include are paths relative to
the repository), "wgsl_sha256", the hash of the module, "label", and "movie", "set", "gpu" (the GPU of the expected
outputs), "frames". A generated kernel, whose file is "generated", has its code in "wgsl" and the arguments of its
generator in "generator" (JSON).

The dispatch is the group "dispatch_<k>" of the kernel with the attributes "grid" (the workgroups in x, y, z),
"uniform_entry", "constants" (the override constants, JSON), "site" (the call in the package that encoded it), and
"index" and "n_dispatches" (the dispatch among the dispatches of the kernel in the run). It has a group "binding_<n>"
per binding n with the attributes "name" and "type" (the WGSL declaration), "kind" ("storage", "read-only storage",
"uniform" or "storage texture"), "nbytes", "clear", "alias" (the lower binding of the same buffer, if any), for a
texture "format" and "texture_size", and the arrays "before", the input that the dispatch read, and "after", the
expected output, for the bindings that the dispatch can write. They are soft links to "blobs/<sha256>", so that an
array that several bindings hold is stored once. The arrays are flat, of the scalar type of the declaration (f32, u32,
i32), or of its 32-bit words if the type mixes scalar types.
"""

import hashlib
import json
import re
from dataclasses import dataclass, field
from pathlib import Path

import h5py
import numpy as np

# the numpy dtype of each WGSL scalar type
SCALAR_DTYPES = {"f32": np.float32, "u32": np.uint32, "i32": np.int32, "f16": np.float16}
# the bytes of a texel and the dtype of the formats of storage textures
TEXEL_FORMATS = {
    "r32float": (4, np.float32),
    "r32uint": (4, np.uint32),
    "rgba8unorm": (4, np.uint8),
    "rgba16float": (8, np.float16),
    "rgba32float": (16, np.float32),
}

# compression of the arrays: deflate with the shuffle filter, which h5wasm also reads
DATASET_OPTIONS = {"compression": "gzip", "compression_opts": 1, "shuffle": True}


@dataclass
class Binding:
    """a binding of a dispatch: its WGSL declaration, its input before the dispatch and its expected output after it"""

    index: int
    name: str
    type: str
    kind: str
    nbytes: int
    clear: bool = False
    format: str | None = None
    texture_size: tuple[int, int, int] | None = None
    before: np.ndarray | None = None
    after: np.ndarray | None = None
    # the lower binding that the same range of the same buffer is bound to, if any: a kernel that takes a movie in
    # parts binds a movie of one part to all of them
    alias: int | None = None

    @property
    def writable(self) -> bool:
        """whether the dispatch can write the binding"""
        return self.kind in ("storage", "storage texture")


@dataclass
class Dispatch:
    """a dispatch of a kernel: the attributes of its kernel and of its group, and its bindings by index"""

    kernel: dict
    grid: tuple[int, int, int]
    uniform_entry: int
    constants: dict
    site: str
    index: int
    bindings: dict[int, Binding] = field(default_factory=dict)
    # the dispatches of the kernel in the run that counted them, of which index is the one of the file
    n_dispatches: int = 0


def parse_bindings(wgsl: str) -> dict[int, tuple[str, str, str]]:
    """(name, type, kind) of each binding of group 0 of a WGSL module, by binding index"""
    code = re.sub(r"//.*", "", wgsl)
    bindings = {}
    pattern = r"@group\(\s*0\s*\)\s*@binding\(\s*(\d+)\s*\)\s*var\s*(<[^>]*>)?\s*(\w+)\s*:\s*([^;]+);"
    for index, space, name, type_ in re.findall(pattern, code):
        space = space.replace(" ", "")
        if space == "<uniform>":
            kind = "uniform"
        elif space == "<storage,read_write>":
            kind = "storage"
        elif space.startswith("<storage"):
            kind = "read-only storage"
        elif type_.strip().startswith("texture_storage"):
            kind = "storage texture"
        else:
            kind = "texture"
        bindings[int(index)] = (name, " ".join(type_.split()), kind)
    return bindings


def get_dtype(wgsl: str, type_: str) -> np.dtype:
    """the dtype of the arrays of a binding of type type_: its scalar type, or uint32 for mixed scalar types"""
    code = re.sub(r"//.*", "", wgsl)
    scalars = set(re.findall(r"\b(f32|u32|i32|f16)\b", type_))
    # the fields of the structs that the type names
    for struct in re.findall(r"\b([A-Z]\w*)\b", type_):
        match = re.search(rf"struct\s+{struct}\s*\{{([^}}]*)\}}", code)
        if match is not None:
            scalars |= set(re.findall(r"\b(f32|u32|i32|f16)\b", match.group(1)))
    return np.dtype(SCALAR_DTYPES[scalars.pop()] if len(scalars) == 1 else np.uint32)


def get_kernel_name(kernel: dict) -> str:
    """the name of the group of kernel: <file stem>.<entry point>"""
    return f"{Path(kernel['file']).stem}.{kernel['entry_point']}"


class KernelFile:
    """the HDF5 file path of a kernel, created anew"""

    def __init__(self, path: Path):
        path.parent.mkdir(parents=True, exist_ok=True)
        self._file = h5py.File(path, "w")

    def write(self, dispatch: Dispatch):
        """adds dispatch to the group of its kernel, which it creates with the attributes of the kernel"""
        kernels = self._file.require_group("kernels")
        name = get_kernel_name(dispatch.kernel)
        if name not in kernels:
            group = kernels.create_group(name)
            for key, value in dispatch.kernel.items():
                group.attrs[key] = json.dumps(value) if isinstance(value, (list, dict)) else value
        group = kernels[name].create_group(f"dispatch_{dispatch.index}")
        group.attrs["grid"] = np.asarray(dispatch.grid, dtype=np.int64)
        group.attrs["uniform_entry"] = dispatch.uniform_entry
        group.attrs["constants"] = json.dumps(dispatch.constants)
        group.attrs["site"] = dispatch.site
        group.attrs["index"] = dispatch.index
        group.attrs["n_dispatches"] = dispatch.n_dispatches
        for binding in dispatch.bindings.values():
            subgroup = group.create_group(f"binding_{binding.index}")
            for key in ("name", "type", "kind", "nbytes", "clear"):
                subgroup.attrs[key] = getattr(binding, key)
            if binding.format is not None:
                subgroup.attrs["format"] = binding.format
                subgroup.attrs["texture_size"] = np.asarray(binding.texture_size, dtype=np.int64)
            if binding.alias is not None:
                subgroup.attrs["alias"] = binding.alias
            for which in ("before", "after"):
                values = getattr(binding, which)
                if values is None:
                    continue
                blobs = self._file.require_group("blobs")
                blob = f"{values.dtype.str}_{hashlib.sha256(np.ascontiguousarray(values).view(np.uint8)).hexdigest()}"
                if blob not in blobs:
                    options = DATASET_OPTIONS if values.size > 1024 else {}
                    blobs.create_dataset(blob, data=values, **options)
                subgroup[which] = h5py.SoftLink(f"/blobs/{blob}")

    def close(self):
        self._file.close()


def read_dispatches(path: Path, name: str, arrays: bool = True) -> list[Dispatch]:
    """
    the dispatches of the kernel name of the file path, in the order of their index, with their arrays if arrays: a
    blob that several bindings link to is read once, into one read-only array
    """
    dispatches = []
    blobs = {}
    with h5py.File(path, "r") as file:
        group = file["kernels"][name]
        kernel = {key: group.attrs[key] for key in group.attrs}
        for key in ("composition", "generator"):
            if key in kernel:
                kernel[key] = json.loads(kernel[key])
        for dispatch_group in group.values():
            dispatch = Dispatch(
                kernel=kernel,
                grid=tuple(int(n) for n in dispatch_group.attrs["grid"]),
                uniform_entry=int(dispatch_group.attrs["uniform_entry"]),
                constants=json.loads(dispatch_group.attrs["constants"]),
                site=str(dispatch_group.attrs["site"]),
                index=int(dispatch_group.attrs["index"]),
                n_dispatches=int(dispatch_group.attrs.get("n_dispatches", 0)),
            )
            for subgroup in dispatch_group.values():
                attrs = subgroup.attrs
                binding = Binding(
                    index=int(subgroup.name.rsplit("_", 1)[1]),
                    name=str(attrs["name"]),
                    type=str(attrs["type"]),
                    kind=str(attrs["kind"]),
                    nbytes=int(attrs["nbytes"]),
                    clear=bool(attrs["clear"]),
                    format=str(attrs["format"]) if "format" in attrs else None,
                    texture_size=tuple(int(n) for n in attrs["texture_size"]) if "texture_size" in attrs else None,
                    alias=int(attrs["alias"]) if "alias" in attrs else None,
                )
                for which in ("before", "after"):
                    if arrays and which in subgroup:
                        blob = subgroup.get(which, getlink=True).path
                        if blob not in blobs:
                            blobs[blob] = subgroup[which][()]
                            blobs[blob].flags.writeable = False
                        setattr(binding, which, blobs[blob])
                dispatch.bindings[binding.index] = binding
            dispatch.bindings = dict(sorted(dispatch.bindings.items()))
            dispatches.append(dispatch)
    return sorted(dispatches, key=lambda dispatch: dispatch.index)
