// A reader of a zarr folder for ArrayMovie (array_movie.js), in a module worker: zarrita, from the bundle of
// build_vendor.mjs, reads zarr v2 and v3 arrays, also sharded, and decompresses their chunks with numcodecs. A store
// gives zarrita the bytes of the Files of the dropped folder. The messages are those of hdf5_worker.js, with source
// { files }, the Files of the folder by their paths in it, [path, File] each, and chunkFrames the frames of a chunk
// (of an inner chunk of a sharded array).

import * as zarr from "../../vendor/zarrita.js";

// the dtypes that ArrayMovie reads
const DTYPES = new Set(["int8", "uint8", "int16", "uint16", "float32"]);

let store = null;
let array = null;

/** zarrita's store of the Files of a folder: get and getRange of the bytes of a key, its path from the root */
class FolderStore {
    constructor(files) {
        this._files = new Map(files);
    }

    /** the bytes of the File of key, undefined if there is none */
    async get(key) {
        const file = this._files.get(key.slice(1));
        return file === undefined ? undefined : new Uint8Array(await file.arrayBuffer());
    }

    /** the bytes of range of the File of key: { offset, length } or { suffixLength } */
    async getRange(key, range) {
        const file = this._files.get(key.slice(1));
        if (file === undefined) {
            return undefined;
        }
        const start = "suffixLength" in range ? file.size - range.suffixLength : range.offset;
        const stop = "suffixLength" in range ? file.size : range.offset + range.length;
        return new Uint8Array(await file.slice(start, stop).arrayBuffer());
    }
}

/** the zarr array at path of the folder */
function openArray(path) {
    return zarr.open(zarr.root(store).resolve(path), { kind: "array" });
}

/**
 * the frames of the chunks that a read decompresses whole, of the array at path: of the inner chunks of a sharded zarr
 * v3 array, from its zarr.json, else of its chunks
 */
async function getChunkFrames(path, chunks) {
    const metadata = await store.get(`/${path === "" ? "" : `${path}/`}zarr.json`);
    const sharding = metadata && JSON.parse(new TextDecoder().decode(metadata)).codecs?.[0];
    return sharding?.name === "sharding_indexed" ? sharding.configuration.chunk_shape[0] : chunks[0];
}

const handlers = {
    async list({ source }) {
        store ??= new FolderStore(source.files);
        // the folders with the metadata of an array: .zarray of zarr v2, zarr.json of zarr v3 (also of groups)
        const folders = source.files
            .map(([path]) => /^(.*?)\/?(\.zarray|zarr\.json)$/.exec(path)?.[1])
            .filter((folder) => folder !== undefined);
        const arrays = [];
        for (const folder of new Set(folders)) {
            try {
                const candidate = await openArray(folder);
                if (candidate.shape.length === 3 && DTYPES.has(candidate.dtype)) {
                    arrays.push({ path: `/${folder}`, shape: candidate.shape, dtype: candidate.dtype });
                }
            } catch {
                // a group, or an array that zarrita does not read
            }
        }
        return { arrays, motionCorrection: false };
    },
    async open({ source, path }) {
        store ??= new FolderStore(source.files);
        array = await openArray(path.slice(1));
        const chunkFrames = await getChunkFrames(path.slice(1), array.chunks);
        return { shape: array.shape, dtype: array.dtype, chunkFrames };
    },
    async read({ start, stop, firstRow, lastRow }) {
        const { data } = await zarr.get(array, [zarr.slice(start, stop), zarr.slice(firstRow, lastRow), null]);
        // the values in a buffer of their own, which is transferred
        const own = data.byteOffset === 0 && data.byteLength === data.buffer.byteLength ? data : data.slice();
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
