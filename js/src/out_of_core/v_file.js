// The file of V of the out-of-core compression in the page, which has no Python version (numpy's memmap there): written
// into a folder that the user chooses where the browser allows it (Chromium's showDirectoryPicker, FolderVWriter),
// else streamed as a download through a service worker (Firefox and Safari, DownloadVWriter, v_download_worker.js),
// which the user opens again so that the page can read it. The browser storage is never used.

// the service worker of the downloads, the time between its keepalive messages from prepare to the end of the download
// (the browser stops a service worker that gets no event for about 30 s, and a stopped worker loses its downloads),
// and the longest wait for its answer to a new download
const WORKER_URL = new URL("./v_download_worker.js", import.meta.url);
const KEEPALIVE_MS = 10000;
const READY_TIMEOUT_MS = 30000;

/** whether the browser lets the page write into a folder that the user chooses */
export function canWriteFolders() {
    return typeof globalThis.showDirectoryPicker === "function";
}

/** the folder of the files of V, which the user chooses; call it while a click of the user is handled */
export function chooseFolder() {
    return globalThis.showDirectoryPicker({ id: "out-of-core-v", mode: "readwrite" });
}

/**
 * Writes V into the file name of the folder directory (a FileSystemDirectoryHandle): write(rows) for the rows of the
 * next frames in order, the first one creates the file, then close; file is then the File of V, which the page reads
 */
export class FolderVWriter {
    constructor(directory, name) {
        this._directory = directory;
        this._name = name;
        this._writable = null;
        this.file = null;
    }

    async write(rows) {
        if (this._writable === null) {
            this._handle = await this._directory.getFileHandle(this._name, { create: true });
            this._writable = await this._handle.createWritable();
        }
        await this._writable.write(rows);
    }

    async close() {
        if (this._writable !== null) {
            await this._writable.close();
            this.file = await this._handle.getFile();
        }
    }

    /** stops the write, the file keeps what was written */
    async abort() {
        await this._writable?.abort();
    }
}

/** the active service worker of registration, once it is activated */
function getActiveWorker(registration) {
    if (registration.active !== null) {
        return Promise.resolve(registration.active);
    }
    const worker = registration.installing ?? registration.waiting;
    return new Promise((resolve) => {
        worker.addEventListener("statechange", () => {
            if (worker.state === "activated") {
                resolve(worker);
            }
        });
    });
}

/**
 * Streams V as a download of the file name, through the service worker v_download_worker.js: write(rows) gives the
 * rows of the next frames, each once the browser asks for more data, the first one starts the download (open), and
 * close ends the file. The user then opens the downloaded file, whose bytes are those written. A cancellation of the
 * download in the browser makes the next write throw.
 */
export class DownloadVWriter {
    constructor(name) {
        this._name = name;
        // the chunks not yet sent, [rows, resolve, reject] each, and whether the service worker waits for a chunk
        this._queue = [];
        this._pulling = false;
        this._closing = null;
        this._error = null;
        this._port = null;
        this._keepalive = null;
        this._frame = null;
        this._worker = null;
    }

    /**
     * the service worker of the downloads, registered and active, before the compression: a window without service
     * workers then stops at once, not at the first write after the first read. Its keepalive messages start here, so
     * that it does not stop during the first read
     */
    async prepare() {
        if (navigator.serviceWorker === undefined) {
            throw new Error("This window cannot save the V file: service workers are off, as in a private window.");
        }
        const registration = await navigator.serviceWorker.register(WORKER_URL, { type: "classic" });
        const worker = await getActiveWorker(registration);
        this._worker = worker;
        this._keepalive = setInterval(() => worker.postMessage({ type: "keepalive" }), KEEPALIVE_MS);
    }

    async open() {
        if (this._worker === null) {
            await this.prepare();
        }
        const channel = new MessageChannel();
        const id = crypto.randomUUID();
        this._port = channel.port1;
        // the answer of the service worker once it holds the port of the download, before the frame asks for it
        let onReady = null;
        const ready = new Promise((resolve, reject) => {
            onReady = resolve;
            const error = new Error("the service worker of the download of V did not answer");
            setTimeout(() => reject(error), READY_TIMEOUT_MS);
        });
        this._port.onmessage = ({ data }) => {
            if (data.type === "ready") {
                onReady();
            } else if (data.type === "pull") {
                this._pulling = true;
                this._send();
            } else if (data.type === "cancel") {
                this._fail(new Error("the download of the file of V was canceled"));
            }
        };
        this._worker.postMessage({ type: "download", id, name: this._name }, [channel.port2]);
        await ready;
        // the download starts with the navigation of a hidden frame to the URL of the stream of the service worker
        this._frame = document.createElement("iframe");
        this._frame.hidden = true;
        this._frame.src = new URL(`download/${id}/${encodeURIComponent(this._name)}`, WORKER_URL).href;
        document.body.append(this._frame);
    }

    /** the rows of the next frames, a typed array, a copy of whose bytes goes to the service worker */
    async write(rows) {
        if (this._port === null) {
            await this.open();
        }
        if (this._error !== null) {
            throw this._error;
        }
        await new Promise((resolve, reject) => {
            this._queue.push([rows, resolve, reject]);
            this._send();
        });
    }

    async close() {
        if (this._port === null) {
            return;
        }
        await new Promise((resolve, reject) => {
            this._closing = [resolve, reject];
            this._send();
        });
        this._stop();
    }

    /** ends the download with an error, so that the browser marks it as failed */
    async abort() {
        this._port?.postMessage({ type: "abort" });
        this._fail(new Error("the write of the file of V was aborted"));
    }

    /** the next chunk, or the end after the last one, to the service worker if it waits for data */
    _send() {
        if (!this._pulling) {
            return;
        }
        if (this._queue.length > 0) {
            const [rows, resolve] = this._queue.shift();
            const buffer = rows.buffer.slice(rows.byteOffset, rows.byteOffset + rows.byteLength);
            this._pulling = false;
            this._port.postMessage({ type: "chunk", buffer }, [buffer]);
            resolve();
        } else if (this._closing !== null) {
            this._pulling = false;
            this._port.postMessage({ type: "end" });
            this._closing[0]();
        }
    }

    _fail(error) {
        this._error = error;
        this._queue.forEach(([, , reject]) => reject(error));
        this._queue = [];
        this._closing?.[1](error);
        this._stop();
    }

    _stop() {
        clearInterval(this._keepalive);
        this._port?.close();
        // the frame of a finished download can go: the browser holds the download
        setTimeout(() => this._frame?.remove(), KEEPALIVE_MS);
    }
}
