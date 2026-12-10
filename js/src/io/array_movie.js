// A movie [n_frames, height, width] in an array of an HDF5 file (Hdf5Movie) or of a zarr folder (ZarrMovie), or in the
// AVI files of a folder (AviMovie), read lazily by a pool of module workers (hdf5_worker.js, zarr_worker.js,
// avi_worker.js), each with its own reader of the file or folder: the frames of a read are split between the workers.
// It gives the members of TiffMovie: an array of 8-bit or 16-bit integers is a raw movie, which the motion correction
// reads with readRowsPerFrame, and a float32 array is a motion corrected movie. The compression reads either with
// getRows, in float32. HDF5 and zarr give no frame rate, the AVI files of a Miniscope that of their metaData.json.

// the workers of a movie, at most
const MAX_WORKERS = 4;
// the typed array of each dtype that the workers read
const ARRAY_TYPES = {
    int8: Int8Array,
    uint8: Uint8Array,
    int16: Int16Array,
    uint16: Uint16Array,
    float32: Float32Array,
};

/**
 * a module worker of url, { request(message), terminate() }: request posts the message with an id and returns a
 * promise of the reply, which rejects with the error of the worker, or when terminate stops the worker
 */
function startWorker(url) {
    const worker = new Worker(url, { type: "module" });
    const requests = new Map();
    let nextId = 0;
    worker.onmessage = ({ data }) => {
        const { resolve, reject } = requests.get(data.id);
        requests.delete(data.id);
        if (data.error === undefined) {
            resolve(data);
        } else {
            reject(new Error(data.error));
        }
    };
    worker.onerror = (event) => {
        requests.forEach(({ reject }) => reject(new Error(event.message)));
        requests.clear();
    };
    return {
        request: (message) =>
            new Promise((resolve, reject) => {
                const id = nextId++;
                requests.set(id, { resolve, reject });
                worker.postMessage({ id, ...message });
            }),
        terminate: () => {
            worker.terminate();
            requests.forEach(({ reject }) => reject(new Error("the reads of the movie stopped")));
            requests.clear();
        },
    };
}

class ArrayMovie {
    /** see Hdf5Movie.open, ZarrMovie.open and AviMovie.open */
    constructor(name, workers, path, [nFrames, height, width], dtype, chunkFrames, frameRate) {
        // the name of the file or folder, as the File of a TiffMovie gives it
        this.file = { name };
        // the path of the array in the file or folder
        this.path = path;
        this.nFrames = nFrames;
        this.height = height;
        this.width = width;
        // "uint8", "int8", "uint16" or "int16" for a raw movie, "float32" for a motion corrected movie
        this.dtype = dtype;
        // the frames per second that the file or folder gives, null if it gives none
        this.frameRate = frameRate;
        this._arrayType = ARRAY_TYPES[dtype];
        this._workers = workers;
        // the frames of the chunks that a worker decompresses whole, null for a contiguous array
        this._chunkFrames = chunkFrames;
    }

    /**
     * the arrays of 3 dimensions of source, of a dtype of ARRAY_TYPES, and whether source holds a motion correction of
     * masknmf: { arrays: [{ path, shape, dtype }], motionCorrection }, from a worker of url
     */
    static async _list(url, source) {
        const worker = startWorker(url);
        try {
            const { arrays, motionCorrection } = await worker.request({ type: "list", source });
            return { arrays, motionCorrection };
        } finally {
            worker.terminate();
        }
    }

    /** the movie of the array at path of source, read by workers of url */
    static async _open(url, name, source, path) {
        const nWorkers = Math.min(MAX_WORKERS, navigator.hardwareConcurrency ?? MAX_WORKERS);
        const workers = Array.from({ length: nWorkers }, () => startWorker(url));
        try {
            const replies = await Promise.all(workers.map((worker) => worker.request({ type: "open", source, path })));
            const { shape, dtype, chunkFrames, frameRate = null } = replies[0];
            return new this(name, workers, path, shape, dtype, chunkFrames, frameRate);
        } catch (error) {
            workers.forEach((worker) => worker.terminate());
            throw error;
        }
    }

    /** stops the workers */
    destroy() {
        this._workers.forEach((worker) => worker.terminate());
    }

    /** frame t, [height * width] row-major float32 values */
    async getFrame(t) {
        const [frame] = await this.readRowsPerFrame(t, t + 1, 0, this.height);
        return this.dtype === "float32" ? frame : Float32Array.from(frame);
    }

    /**
     * the rows firstRow:lastRow of each frame start:stop, [lastRow - firstRow, width] row-major in a typed array of the
     * dtype each, as ScanImageTiff.readRowsPerFrame: the frames in consecutive parts, about one per worker, each read
     * with one request, the arrays of a part views of the buffer that its worker transferred. The parts of a chunked
     * array end at the chunks of the frames, so that no two parts decompress the same chunk.
     */
    async readRowsPerFrame(start, stop, firstRow, lastRow) {
        const nWorkers = this._workers.length;
        const chunk = this._chunkFrames ?? 1;
        const framesPerPart = Math.ceil(Math.ceil((stop - start) / nWorkers) / chunk) * chunk;
        const parts = [];
        for (let partStart = start, p = 0; partStart < stop; p++) {
            const partStop = Math.min(stop, Math.floor(partStart / chunk) * chunk + framesPerPart);
            const message = { type: "read", start: partStart, stop: partStop, firstRow, lastRow };
            const nPartFrames = partStop - partStart;
            parts.push(this._workers[p % nWorkers].request(message).then(({ buffer }) => [nPartFrames, buffer]));
            partStart = partStop;
        }
        const frameValues = (lastRow - firstRow) * this.width;
        const frameBytes = frameValues * this._arrayType.BYTES_PER_ELEMENT;
        const frames = [];
        for (const [nPartFrames, buffer] of await Promise.all(parts)) {
            for (let i = 0; i < nPartFrames; i++) {
                frames.push(new this._arrayType(buffer, i * frameBytes, frameValues));
            }
        }
        return frames;
    }

    /**
     * the rows firstRow:lastRow of the frames start:stop in float32, one Float32Array per frame, as TiffMovie.getRows:
     * the integers of a raw movie converted
     */
    async getRows(start, stop, firstRow, lastRow) {
        const frames = await this.readRowsPerFrame(start, stop, firstRow, lastRow);
        return this.dtype === "float32" ? frames : frames.map((rows) => Float32Array.from(rows));
    }
}

/** A movie in a dataset of an HDF5 file, read with h5wasm, see ArrayMovie and hdf5_worker.js */
export class Hdf5Movie extends ArrayMovie {
    /** the datasets of the File of an HDF5 file, and whether it holds a motion correction, see ArrayMovie._list */
    static list(file) {
        return this._list(new URL("./hdf5_worker.js", import.meta.url), { file });
    }

    /** the movie of the dataset at path of the File of an HDF5 file */
    static open(file, path) {
        return this._open(new URL("./hdf5_worker.js", import.meta.url), file.name, { file }, path);
    }
}

/** A movie in an array of a zarr folder, read with zarrita, see ArrayMovie and zarr_worker.js */
export class ZarrMovie extends ArrayMovie {
    /** the arrays of a folder, its Files by their paths in it ([path, File] each), see ArrayMovie._list */
    static list(files) {
        return this._list(new URL("./zarr_worker.js", import.meta.url), { files });
    }

    /** the movie of the array at path of the folder name, its Files by their paths in it */
    static open(name, files, path) {
        return this._open(new URL("./zarr_worker.js", import.meta.url), name, { files }, path);
    }
}

/** A movie in the AVI files of a folder, as a Miniscope writes them, see ArrayMovie and avi_worker.js */
export class AviMovie extends ArrayMovie {
    /**
     * the folders with AVI files of a folder, its Files by their paths in it ([path, File] each), as arrays, see
     * ArrayMovie._list
     */
    static list(files) {
        return this._list(new URL("./avi_worker.js", import.meta.url), { files });
    }

    /** the movie of the AVI files of the folder at path of the folder name, its Files by their paths in it */
    static open(name, files, path) {
        return this._open(new URL("./avi_worker.js", import.meta.url), name, { files }, path);
    }
}
