// The worker of the files of V of v_file.js: it holds a FileSystemSyncAccessHandle of each open file of the origin
// private file system (OPFS), which only a dedicated worker can create, and runs the messages of the page one after
// the other, in their order: create, write, read, flush, compact, remove and removeFolder. Each answer has the id of
// its message, with the bytes of a read transferred, or the name and the message of an error.

// the access handle of each open file by its path, "<folder>/<name>"
const handles = new Map();
// the end of the message before
let queue = Promise.resolve();

self.addEventListener("message", ({ data }) => {
    queue = queue.then(() => run(data));
});

/** the operation of message, then its answer */
async function run(message) {
    try {
        const [result, transfer] = await OPERATIONS[message.type](message);
        self.postMessage({ id: message.id, result }, transfer);
    } catch (error) {
        self.postMessage({ id: message.id, error: { name: error.name, message: error.message } });
    }
}

const OPERATIONS = {
    /** the file name of folder, of bytes bytes at once, as numpy's memmap creates it, in place of a file before */
    async create({ folder, name, bytes }) {
        await closeHandle(folder, name);
        const root = await navigator.storage.getDirectory();
        const directory = await root.getDirectoryHandle(folder, { create: true });
        const handle = await (await directory.getFileHandle(name, { create: true })).createSyncAccessHandle();
        try {
            await handle.truncate(0);
            await handle.truncate(bytes);
        } catch (error) {
            await handle.close();
            await directory.removeEntry(name);
            throw error;
        }
        handles.set(`${folder}/${name}`, handle);
        return [null, []];
    },

    /** the bytes of buffer at the byte at of the file */
    write({ folder, name, at, buffer }) {
        writeAll(getHandle(folder, name), new Uint8Array(buffer), at);
        return [null, []];
    },

    /**
     * the bytes bytes from the byte at of the file, at the start of buffer, an ArrayBuffer of at least these bytes, if
     * given, else in a new ArrayBuffer
     */
    read({ folder, name, at, bytes, buffer }) {
        const target = buffer ?? new ArrayBuffer(bytes);
        readAll(getHandle(folder, name), new Uint8Array(target, 0, bytes), at);
        return [target, [target]];
    },

    async flush({ folder, name }) {
        await getHandle(folder, name).flush();
        return [null, []];
    },

    /**
     * the columns of the file [nFrames, nColumns] of float32 values at its start, [nFrames, columns.length], in place,
     * then the file truncated to them, as compact_v_file of the Python version: chunk by chunk of chunkFrames frames,
     * the compact rows of a chunk end before the rows of the next chunk in the file
     */
    async compact({ folder, name, nFrames, nColumns, columns, chunkFrames }) {
        const handle = getHandle(folder, name);
        const rank = columns.length;
        const rows = new Float32Array(chunkFrames * nColumns);
        const compact = new Float32Array(chunkFrames * rank);
        for (let start = 0; start < nFrames; start += chunkFrames) {
            const n = Math.min(chunkFrames, nFrames - start);
            readAll(handle, new Uint8Array(rows.buffer, 0, 4 * n * nColumns), 4 * start * nColumns);
            for (let t = 0; t < n; t++) {
                for (let j = 0; j < rank; j++) {
                    compact[t * rank + j] = rows[t * nColumns + columns[j]];
                }
            }
            writeAll(handle, new Uint8Array(compact.buffer, 0, 4 * n * rank), 4 * start * rank);
        }
        await handle.truncate(4 * nFrames * rank);
        await handle.flush();
        return [null, []];
    },

    /** the file name of folder, closed first if it is open; nothing if it does not exist */
    async remove({ folder, name }) {
        await closeHandle(folder, name);
        const root = await navigator.storage.getDirectory();
        try {
            await (await root.getDirectoryHandle(folder)).removeEntry(name);
        } catch (error) {
            if (error.name !== "NotFoundError") {
                throw error;
            }
        }
        return [null, []];
    },

    /** the folder and its files, the open ones closed first; nothing if it does not exist */
    async removeFolder({ folder }) {
        for (const path of [...handles.keys()]) {
            if (path.startsWith(`${folder}/`)) {
                await closeHandle(folder, path.slice(folder.length + 1));
            }
        }
        const root = await navigator.storage.getDirectory();
        try {
            await root.removeEntry(folder, { recursive: true });
        } catch (error) {
            if (error.name !== "NotFoundError") {
                throw error;
            }
        }
        return [null, []];
    },
};

/** the access handle of the open file name of folder */
function getHandle(folder, name) {
    const handle = handles.get(`${folder}/${name}`);
    if (handle === undefined) {
        throw new Error(`the file ${name} of V is not open`);
    }
    return handle;
}

/** closes the access handle of the file name of folder, if it is open */
async function closeHandle(folder, name) {
    const path = `${folder}/${name}`;
    const handle = handles.get(path);
    if (handle !== undefined) {
        handles.delete(path);
        await handle.close();
    }
}

/** bytes into handle from the byte at on: a write can write fewer bytes than it gets */
function writeAll(handle, bytes, at) {
    for (let done = 0; done < bytes.length; ) {
        const n = handle.write(bytes.subarray(done), { at: at + done });
        if (n === 0) {
            throw new Error("the browser storage did not write the file of V");
        }
        done += n;
    }
}

/** bytes from handle from the byte at on: a read can read fewer bytes than it asks for */
function readAll(handle, bytes, at) {
    for (let done = 0; done < bytes.length; ) {
        const n = handle.read(bytes.subarray(done), { at: at + done });
        if (n === 0) {
            throw new Error("the file of V ends before the bytes that the page reads");
        }
        done += n;
    }
}
