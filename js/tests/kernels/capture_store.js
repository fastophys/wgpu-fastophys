// The end of a capture of ../kernel_capture.mjs, in the page: the dispatches that gpu_capture.js captured
// (kernelCapture.records), each written into a kernel file of the format of python/tests/kernels/store.py with h5wasm
// in its memory file system, and downloaded. The arrays are compressed with gzip, without the shuffle filter of
// store.py, which h5wasm's create_dataset does not offer; readers do not see the difference.

import h5wasm from "h5wasm";

// the typed array, the numpy dtype (the prefix of the names of blobs, as store.py) and the h5wasm dtype of each WGSL
// scalar type and texture format
const SCALAR_TYPES = {
    f32: [Float32Array, "<f4", "<f"],
    u32: [Uint32Array, "<u4", "<I"],
    i32: [Int32Array, "<i4", "<i"],
};
const TEXEL_TYPES = { r32float: "f32", r32uint: "u32", rgba32float: "f32" };
// the values of a chunk of a compressed dataset, and the values of the datasets that are not compressed, at most
const CHUNK_VALUES = 2 ** 20;
const UNCOMPRESSED_VALUES = 1024;

/** the WGSL scalar type of the values of a binding of type, as store.get_dtype: u32 for a struct of several types */
function getScalarType(wgsl, type) {
    const code = wgsl.replace(/\/\/.*/g, "");
    const scalars = new Set(type.match(/\b(f32|u32|i32|f16)\b/g) ?? []);
    for (const [struct] of type.matchAll(/\b[A-Z]\w*\b/g)) {
        const fields = new RegExp(`struct\\s+${struct}\\s*\\{([^}]*)\\}`).exec(code);
        for (const scalar of fields?.[1].match(/\b(f32|u32|i32|f16)\b/g) ?? []) {
            scalars.add(scalar);
        }
    }
    return scalars.size === 1 ? [...scalars][0] : "u32";
}

/** the hex SHA-256 of bytes */
async function getSha256(bytes) {
    const digest = await crypto.subtle.digest("SHA-256", bytes);
    return Array.from(new Uint8Array(digest), (byte) => byte.toString(16).padStart(2, "0")).join("");
}

/** the values of the bytes of a binding as the typed array of its type, whole values only */
function getValues(bytes, ArrayType) {
    return new ArrayType(bytes, 0, Math.floor(bytes.byteLength / ArrayType.BYTES_PER_ELEMENT));
}

/**
 * the dispatch of a record of gpu_capture.js as store.py takes it: its kernel attributes, its dispatch attributes, and
 * its bindings with their attributes and their values before and after as typed arrays
 */
async function getDispatch(record, attrs) {
    const kernel = {
        file: record.kernel.file,
        variant: record.kernel.variant,
        entry_point: record.kernel.entry_point,
        composition: JSON.stringify(record.kernel.composition),
        wgsl_sha256: await getSha256(new TextEncoder().encode(record.kernel.wgsl)),
        label: record.kernel.label,
        ...attrs,
    };
    const bindings = [];
    for (const binding of record.bindings) {
        const texture = binding.format !== undefined;
        const scalar = texture ? TEXEL_TYPES[binding.format] : getScalarType(record.kernel.wgsl, binding.type);
        const [ArrayType] = SCALAR_TYPES[scalar];
        const bindingAttrs = { name: binding.name, type: binding.type, kind: binding.kind, nbytes: binding.nbytes };
        bindingAttrs.clear = binding.clear;
        if (binding.format !== undefined) {
            Object.assign(bindingAttrs, { format: binding.format, texture_size: binding.textureSize });
        }
        if (binding.alias !== undefined) {
            bindingAttrs.alias = binding.alias;
        }
        const before = binding.before === undefined ? null : getValues(binding.before, ArrayType);
        const after = binding.after === undefined ? null : getValues(binding.after, ArrayType);
        bindings.push({ index: binding.index, attrs: bindingAttrs, scalar, before, after });
    }
    // an alias holds the values before of its lower binding
    for (const binding of bindings) {
        if (binding.attrs.alias !== undefined) {
            binding.before = bindings.find(({ index }) => index === binding.attrs.alias).before;
        }
    }
    const dispatchAttrs = {
        grid: record.grid,
        uniform_entry: record.uniformEntry,
        constants: JSON.stringify(record.constants),
        site: record.site,
        index: record.index,
        n_dispatches: record.nDispatches,
    };
    return { kernel, attrs: dispatchAttrs, bindings };
}

/** sets an attribute of an h5wasm group: int64 for integers and arrays of them, as store.py writes them */
function setAttribute(group, name, value) {
    if (typeof value === "boolean" || Number.isInteger(value)) {
        group.create_attribute(name, BigInt(Number(value)), [], "<q");
    } else if (Array.isArray(value)) {
        group.create_attribute(name, BigInt64Array.from(value, BigInt), [value.length], "<q");
    } else {
        group.create_attribute(name, value);
    }
}

/** the values in the dataset of /blobs named by their dtype and hash, once per array, and its path */
async function writeBlob(blobs, values, scalar) {
    const [, numpyDtype, dtype] = SCALAR_TYPES[scalar];
    const bytes = new Uint8Array(values.buffer, values.byteOffset, values.byteLength);
    const name = `${numpyDtype}_${await getSha256(bytes)}`;
    if (!blobs.keys().includes(name)) {
        const options = { name, data: values, shape: [values.length], dtype };
        if (values.length > UNCOMPRESSED_VALUES) {
            Object.assign(options, { chunks: [Math.min(values.length, CHUNK_VALUES)], compression: "gzip" });
            options.compression_opts = 1;
        }
        blobs.create_dataset(options);
    }
    return `/blobs/${name}`;
}

/** the kernel file of a record with the kernel attributes attrs, in the memory file system: its bytes */
async function writeKernelFile(record, attrs) {
    const { FS } = await h5wasm.ready;
    const name = `${record.name}.h5`;
    const file = new h5wasm.File(name, "w");
    try {
        const dispatch = await getDispatch(record, attrs);
        const kernel = file.create_group("kernels").create_group(record.name);
        const blobs = file.create_group("blobs");
        Object.entries(dispatch.kernel).forEach(([key, value]) => setAttribute(kernel, key, value));
        const group = kernel.create_group(`dispatch_${record.index}`);
        Object.entries(dispatch.attrs).forEach(([key, value]) => setAttribute(group, key, value));
        for (const binding of dispatch.bindings) {
            const subgroup = group.create_group(`binding_${binding.index}`);
            Object.entries(binding.attrs).forEach(([key, value]) => setAttribute(subgroup, key, value));
            for (const which of ["before", "after"]) {
                if (binding[which] !== null) {
                    subgroup.create_soft_link(await writeBlob(blobs, binding[which], binding.scalar), which);
                }
            }
        }
    } finally {
        file.close();
    }
    const bytes = FS.readFile(name);
    FS.unlink(name);
    return bytes;
}

/** downloads bytes as the file name */
function download(bytes, name) {
    const url = URL.createObjectURL(new Blob([bytes], { type: "application/x-hdf5" }));
    const link = document.createElement("a");
    link.href = url;
    link.download = name;
    document.body.append(link);
    link.click();
    link.remove();
    setTimeout(() => URL.revokeObjectURL(url), 60000);
}

/**
 * waits for the readbacks of the captures, and downloads the kernel file of each captured kernel, <kernel>.h5, with the
 * kernel attributes attrs ({ movie, set, gpu, frames }). Returns the names of the kernels
 */
export async function writeKernelFiles(attrs) {
    const capture = globalThis.kernelCapture;
    while (capture.pending > 0) {
        await new Promise((resolve) => setTimeout(resolve, 100));
    }
    const records = [...capture.records].sort((a, b) => a.name.localeCompare(b.name));
    for (const record of records) {
        download(await writeKernelFile(record, attrs), `${record.name}.h5`);
    }
    return records.map(({ name }) => name);
}
