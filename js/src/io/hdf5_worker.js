// A reader of an HDF5 file for ArrayMovie (array_movie.js), in a module worker: h5wasm mounts the File with WORKERFS,
// so that it reads only the bytes that a read needs. The import map of index.html does not reach a worker, so h5wasm
// comes by its path. Messages { id, type, ... }, each answered with { id, ... } or { id, error }:
//
//     list { source }:           the datasets of 3 dimensions of supported values, { arrays: [{ path, shape, dtype }],
//                                motionCorrection }, motionCorrection whether the file holds a motion correction of
//                                masknmf (see loadMotionCorrection in motion_correction.js)
//     open { source, path }:     the dataset at path, { shape, dtype, chunkFrames }, chunkFrames the frames of a chunk,
//                                null for a contiguous dataset
//     read { start, stop, firstRow, lastRow }: the rows firstRow:lastRow of the frames start:stop of the open dataset,
//                                { buffer }, row-major, transferred
//
// source is { file }, the File of the HDF5 file.

import h5wasm from "../../node_modules/h5wasm/dist/esm/hdf5_hl.js";

// the dtype of h5wasm's dtype of a dataset, without its byte order: h5wasm reads the values in the byte order of the
// typed arrays
const DTYPES = { b: "int8", B: "uint8", h: "int16", H: "uint16", f: "float32" };
// the groups of masknmf's HDF5 files of a motion correction
const MOTION_CORRECTION_GROUPS = ["RigidRegistrationArray", "PiecewiseRigidRegistrationArray"];

let file = null;
let dataset = null;

/** the File as an h5wasm File, the file of WORKERFS in /work */
async function mount(source) {
    if (file === null) {
        const { FS } = await h5wasm.ready;
        FS.mkdir("/work");
        FS.mount(FS.filesystems.WORKERFS, { files: [source.file] }, "/work");
        file = new h5wasm.File(`/work/${source.file.name}`, "r");
    }
    return file;
}

/** the dtype of a dataset, null for values that ArrayMovie does not read */
function getDtype(item) {
    return DTYPES[item.dtype.replace(/^[<>|=]/, "")] ?? null;
}

/** the datasets of 3 dimensions with a dtype below group, with their paths from the root */
function listArrays(group, path) {
    const arrays = [];
    for (const name of group.keys()) {
        const item = group.get(name);
        const itemPath = `${path}/${name}`;
        if (item instanceof h5wasm.Group) {
            arrays.push(...listArrays(item, itemPath));
        } else if (item instanceof h5wasm.Dataset && item.shape?.length === 3 && getDtype(item) !== null) {
            arrays.push({ path: itemPath, shape: item.shape, dtype: getDtype(item) });
        }
    }
    return arrays;
}

const handlers = {
    async list({ source }) {
        const h5 = await mount(source);
        const motionCorrection = MOTION_CORRECTION_GROUPS.some((name) => h5.get(name) instanceof h5wasm.Group);
        return { arrays: listArrays(h5, ""), motionCorrection };
    },
    async open({ source, path }) {
        dataset = (await mount(source)).get(path);
        return { shape: dataset.shape, dtype: getDtype(dataset), chunkFrames: dataset.metadata.chunks?.[0] ?? null };
    },
    async read({ start, stop, firstRow, lastRow }) {
        const values = dataset.slice([[start, stop], [firstRow, lastRow], []]);
        // the values in a buffer of their own, which is transferred
        const own = values.byteOffset === 0 && values.byteLength === values.buffer.byteLength ? values : values.slice();
        return { buffer: own.buffer, transfer: [own.buffer] };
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
