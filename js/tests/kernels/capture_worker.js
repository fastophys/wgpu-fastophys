// A reader of a kernel file of the kernel tests (python/tests/kernels/store.py), in a module worker: h5wasm mounts the
// File with WORKERFS, so that it reads only the bytes of the arrays that a message asks for. The import map of a page
// does not reach a worker, so h5wasm comes by its path. Messages { id, type, ... }, each answered with { id, ... } or
// { id, error }:
//
//     open { file }:                      the kernels of the file, { kernels: [{ name, attrs, dispatches }] }: attrs
//                                         the attributes of the group of the kernel, dispatches the names of the
//                                         groups of its dispatches
//     read { kernel, dispatch, arrays }:  a dispatch, { attrs, bindings: [{ index, attrs, before, after }] }, by
//                                         binding index: before and after the values of the binding, transferred, null
//                                         if the file has none or arrays is false
//
// An attribute of int64 values is a number or an array of numbers, a boolean the number 0 or 1, the others as h5wasm
// gives them.

import h5wasm from "../../node_modules/h5wasm/dist/esm/hdf5_hl.js";

// the values of a read of a dataset at most: h5wasm reads each slice into its WebAssembly memory
const SLICE_VALUES = 2 ** 24;

let file = null;

/** the File as an h5wasm File, the file of WORKERFS in /work */
async function mount(source) {
    if (file === null) {
        const { FS } = await h5wasm.ready;
        FS.mkdir("/work");
        FS.mount(FS.filesystems.WORKERFS, { files: [source] }, "/work");
        file = new h5wasm.File(`/work/${source.name}`, "r");
    }
    return file;
}

/** the attributes of an h5wasm group or dataset, with numbers for int64 values */
function getAttributes(item) {
    const attributes = {};
    for (const [name, attribute] of Object.entries(item.attrs)) {
        const value = attribute.value;
        if (typeof value === "bigint") {
            attributes[name] = Number(value);
        } else if (value instanceof BigInt64Array || value instanceof BigUint64Array) {
            attributes[name] = Array.from(value, Number);
        } else {
            attributes[name] = value;
        }
    }
    return attributes;
}

/** the values of a dataset of one dimension, read in slices of SLICE_VALUES values into one typed array */
function readValues(dataset) {
    const length = dataset.shape[0];
    const first = dataset.slice([[0, Math.min(length, SLICE_VALUES)]]);
    if (length <= SLICE_VALUES) {
        return first;
    }
    const values = new first.constructor(length);
    values.set(first, 0);
    for (let start = SLICE_VALUES; start < length; start += SLICE_VALUES) {
        values.set(dataset.slice([[start, Math.min(length, start + SLICE_VALUES)]]), start);
    }
    return values;
}

const handlers = {
    async open({ file: source }) {
        const kernels = (await mount(source)).get("kernels");
        return {
            kernels: kernels.keys().map((name) => {
                const group = kernels.get(name);
                return { name, attrs: getAttributes(group), dispatches: group.keys() };
            }),
        };
    },
    async read({ kernel, dispatch, arrays }) {
        const group = file.get(`kernels/${kernel}/${dispatch}`);
        const bindings = [];
        const transfer = [];
        for (const name of group.keys()) {
            const item = group.get(name);
            const index = Number(name.split("_").at(-1));
            const binding = { index, attrs: getAttributes(item), before: null, after: null };
            for (const which of arrays ? item.keys() : []) {
                const values = readValues(item.get(which));
                // the values in a buffer of their own, which is transferred
                const own = values.byteOffset === 0 && values.byteLength === values.buffer.byteLength;
                binding[which] = own ? values : values.slice();
                transfer.push(binding[which].buffer);
            }
            bindings.push(binding);
        }
        bindings.sort((a, b) => a.index - b.index);
        return { attrs: getAttributes(group), bindings, transfer };
    },
};

onmessage = async ({ data }) => {
    try {
        const { transfer = [], ...reply } = await handlers[data.type](data);
        postMessage({ id: data.id, ...reply }, transfer);
    } catch (error) {
        postMessage({ id: data.id, error: error.message });
    }
};
