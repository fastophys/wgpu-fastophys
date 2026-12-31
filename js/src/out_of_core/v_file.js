// The files of V of the out-of-core compression and of its filters in the page, which have no Python version (numpy's
// memmap there): files of the browser's origin private file system (OPFS), which a worker writes and reads
// (v_file_worker.js). They are in a folder of the page, FOLDER_PREFIX and a random UUID, which a Web Lock of the same
// name holds while the page lives. The first use of the files removes the folders whose lock no page holds: those of
// pages that are gone, after a reload, a close or a crash. The browser keeps up to 10 GiB for a site in Firefox, and
// up to half of the disk once the user allows persistent storage (requestPersistentStorage).

// the worker of the files, the start of the names of the folders of the pages, and the most writes of a file that wait
// in the worker
const WORKER_URL = new URL("./v_file_worker.js", import.meta.url);
const FOLDER_PREFIX = "fastophys-v-";
const MAX_PENDING_WRITES = 2;

// the worker, the id of the next message, the resolve and reject of the answer of each message by id, and the promise
// of the name of the folder of the page
let worker = null;
let nextId = 0;
const answers = new Map();
let folder = null;

/** the answer of the worker to message, with the transfer of the buffers of transfer */
function request(message, transfer = []) {
    if (worker === null) {
        worker = new Worker(WORKER_URL);
        worker.addEventListener("message", ({ data }) => {
            const [resolve, reject] = answers.get(data.id);
            answers.delete(data.id);
            if (data.error === undefined) {
                resolve(data.result);
            } else {
                reject(Object.assign(new Error(data.error.message || data.error.name), { name: data.error.name }));
            }
        });
    }
    const id = nextId++;
    return new Promise((resolve, reject) => {
        answers.set(id, [resolve, reject]);
        worker.postMessage({ id, ...message }, transfer);
    });
}

/**
 * the name of the folder of the files of the page, once its Web Lock is held and the folders of pages that are gone
 * are removed (removeStaleFolders); an error in a window without the browser storage, as a private window
 */
export function checkVFolder() {
    folder ??= (async () => {
        try {
            await navigator.storage.getDirectory();
        } catch {
            throw new Error("This window cannot store the V file: browser storage is off, as in a private window.");
        }
        const name = `${FOLDER_PREFIX}${crypto.randomUUID()}`;
        // the lock is granted at once, as its name is new, and held until the page goes away
        await new Promise((resolve, reject) =>
            navigator.locks
                .request(name, () => {
                    resolve();
                    return new Promise(() => {});
                })
                .catch(reject)
        );
        await removeStaleFolders();
        return name;
    })();
    folder.catch(() => (folder = null));
    return folder;
}

/**
 * removes the folders of the files of V of the pages that are gone: those whose Web Lock no page holds. Nothing in a
 * window without the browser storage
 */
export async function removeStaleFolders() {
    let root;
    try {
        root = await navigator.storage.getDirectory();
    } catch {
        return;
    }
    const held = new Set((await navigator.locks.query()).held.map(({ name }) => name));
    const stale = [];
    for await (const [name, handle] of root.entries()) {
        if (handle.kind === "directory" && name.startsWith(FOLDER_PREFIX) && !held.has(name)) {
            stale.push(name);
        }
    }
    for (const name of stale) {
        await request({ type: "removeFolder", folder: name });
    }
}

/**
 * Asks the browser to keep the files of the page as persistent storage, which allows them more space: Firefox shows a
 * prompt the first time, in the click of the user that calls this function, and keeps up to half of the disk once the
 * user allows it, else 10 GiB. The answer comes when the user gives it, so nothing waits for it.
 */
export function requestPersistentStorage() {
    navigator.storage
        ?.persist?.()
        .then((persisted) => console.log(`persistent storage: ${persisted}`))
        .catch((error) => console.warn("persistent storage:", error));
}

/** removes all files of V of the page, the open ones closed first */
export async function removeVFiles() {
    if (folder === null) {
        return;
    }
    let name;
    try {
        name = await folder;
    } catch {
        return;
    }
    await request({ type: "removeFolder", folder: name });
}

/**
 * The error of a failed creation or write of a file of bytes bytes: if the browser storage lacks the space, a message
 * with the space that it has left for the page, else error. Firefox gives NS_ERROR_FILE_NO_DEVICE_SPACE, not
 * QuotaExceededError, when a file goes past the quota.
 */
async function getStorageError(error, bytes) {
    const { quota, usage } = await navigator.storage.estimate();
    const free = quota - usage;
    if (error.name !== "QuotaExceededError" && bytes <= free) {
        return error;
    }
    const gib = (value) => (Math.max(value, 0) / 2 ** 30).toFixed(1);
    return new Error(
        `The V file needs ${gib(bytes)} GiB of browser storage, but this site can store only ${gib(free)} GiB more. ` +
            "Allow this site to use persistent storage, or free disk space, then run the step again."
    );
}

/**
 * A file of V in the folder of the page: float32 values [nFrames, nColumns], a frame per row. create makes it with
 * all its bytes, as numpy's memmap; write(first, rows) writes the rows of the frames from first on, read(first, last)
 * reads those of the frames first:last, compact keeps some columns, as compact_v_file of the Python version, and
 * remove deletes the file.
 */
export class VFile {
    constructor(folderName, name, nFrames, nColumns) {
        this._folder = folderName;
        this.name = name;
        this.nFrames = nFrames;
        this.nColumns = nColumns;
        // the writes that the worker has not answered
        this._writes = [];
    }

    /** the file name in the folder of the page, nFrames rows of nColumns float32 values, in place of a file before */
    static async create(name, nFrames, nColumns) {
        const file = new VFile(await checkVFolder(), name, nFrames, nColumns);
        try {
            await request({ type: "create", folder: file._folder, name, bytes: file.bytes });
        } catch (error) {
            throw await getStorageError(error, file.bytes);
        }
        return file;
    }

    /** the bytes of the file */
    get bytes() {
        return 4 * this.nFrames * this.nColumns;
    }

    /**
     * the rows [n, nColumns] of the frames from first on, a Float32Array, whose buffer goes to the worker without a
     * copy if rows spans all of it; returns once at most MAX_PENDING_WRITES writes wait in the worker (flush waits for
     * all)
     */
    async write(first, rows) {
        const whole = rows.byteOffset === 0 && rows.byteLength === rows.buffer.byteLength;
        const buffer = whole ? rows.buffer : rows.buffer.slice(rows.byteOffset, rows.byteOffset + rows.byteLength);
        const message = { type: "write", folder: this._folder, name: this.name, at: 4 * first * this.nColumns, buffer };
        const written = request(message, [buffer]);
        // an error of a write that waits shows at the await of it, not as an unhandled rejection before
        written.catch(() => {});
        this._writes.push(written);
        while (this._writes.length > MAX_PENDING_WRITES) {
            await this._waitForWrite(this._writes.shift());
        }
    }

    /** waits for the writes, then for the browser to store them */
    async flush() {
        while (this._writes.length > 0) {
            await this._waitForWrite(this._writes.shift());
        }
        await request({ type: "flush", folder: this._folder, name: this.name });
    }

    /**
     * the rows of the frames first:last, [last - first, nColumns] float32, at the start of buffer, an ArrayBuffer of at
     * least their bytes, if given, else of a new ArrayBuffer. The buffer goes to the worker and comes back with the
     * rows, so that a caller can read into the same buffers again, without a new buffer for each read
     */
    async read(first, last, buffer = null) {
        const bytes = 4 * (last - first) * this.nColumns;
        const message = {
            type: "read",
            folder: this._folder,
            name: this.name,
            at: 4 * first * this.nColumns,
            bytes,
            buffer,
        };
        return new Float32Array(await request(message, buffer === null ? [] : [buffer]), 0, bytes / 4);
    }

    /**
     * the columns of the file at its start, [nFrames, columns.length], in place, and the file truncated to them, in
     * chunks of chunkFrames frames, as compact_v_file of the Python version
     */
    async compact(columns, chunkFrames) {
        await this.flush();
        await request({
            type: "compact",
            folder: this._folder,
            name: this.name,
            nFrames: this.nFrames,
            nColumns: this.nColumns,
            columns: Uint32Array.from(columns),
            chunkFrames,
        });
        this.nColumns = columns.length;
    }

    /** deletes the file */
    async remove() {
        await request({ type: "remove", folder: this._folder, name: this.name });
    }

    /** the end of a write, with the space left in the browser storage if it failed for lack of it */
    async _waitForWrite(written) {
        try {
            await written;
        } catch (error) {
            throw await getStorageError(error, this.bytes);
        }
    }
}
