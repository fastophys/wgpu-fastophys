// A download that the page writes part by part (DownloadWriter), for files larger than the memory of the page, such as
// the HDF5 file of the results of an out-of-core demixing. No Python version. The parts go through a service worker
// (download_worker.js) to the browser, which saves them where the user chooses. Without service workers, as in a
// private window, the parts stay in the memory of the page until the end, then go to the browser as one Blob
// (MemoryDownloadWriter).

// the service worker of the downloads, the time between its keepalive messages from prepare to the end of the download
// (the browser stops a service worker that gets no event for about 30 s, and a stopped worker loses its downloads),
// and the longest wait for its answer to a new download
const WORKER_URL = new URL("./download_worker.js", import.meta.url);
const KEEPALIVE_MS = 10000;
const READY_TIMEOUT_MS = 30000;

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
 * the writer of a download of the file name: a DownloadWriter through the service worker, or without service workers a
 * MemoryDownloadWriter
 */
export function createDownloadWriter(name) {
    return navigator.serviceWorker === undefined ? new MemoryDownloadWriter(name) : new DownloadWriter(name);
}

/**
 * Streams a download of the file name, through the service worker download_worker.js: write(bytes) gives the next
 * bytes, each once the browser asks for more data, the first one starts the download (open), and close ends the file.
 * A cancellation of the download in the browser makes the next write throw.
 */
export class DownloadWriter {
    constructor(name) {
        this._name = name;
        // the parts not yet sent, [bytes, resolve, reject] each, and whether the service worker waits for a part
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
     * the service worker of the downloads, registered and active, with its keepalive messages from here on, so that it
     * does not stop before the first part
     */
    async prepare() {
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
            const error = new Error("the service worker of the download did not answer");
            setTimeout(() => reject(error), READY_TIMEOUT_MS);
        });
        this._port.onmessage = ({ data }) => {
            if (data.type === "ready") {
                onReady();
            } else if (data.type === "pull") {
                this._pulling = true;
                this._send();
            } else if (data.type === "cancel") {
                this._fail(new Error("the download was canceled"));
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

    /** the next bytes, a Uint8Array that the writer keeps, which goes to the service worker without a copy if it spans
     * its buffer */
    async write(bytes) {
        if (this._port === null) {
            await this.open();
        }
        if (this._error !== null) {
            throw this._error;
        }
        await new Promise((resolve, reject) => {
            this._queue.push([bytes, resolve, reject]);
            this._send();
        });
    }

    async close() {
        if (this._port === null) {
            await this.open();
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
        this._fail(new Error("the download was aborted"));
    }

    /** the next part, or the end after the last one, to the service worker if it waits for data */
    _send() {
        if (!this._pulling) {
            return;
        }
        if (this._queue.length > 0) {
            const [bytes, resolve] = this._queue.shift();
            const { byteOffset, byteLength } = bytes;
            const whole = byteOffset === 0 && byteLength === bytes.buffer.byteLength;
            const buffer = whole ? bytes.buffer : bytes.buffer.slice(byteOffset, byteOffset + byteLength);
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

/** DownloadWriter in a window without service workers: the parts in the memory of the page until close */
export class MemoryDownloadWriter {
    constructor(name) {
        this._name = name;
        this._parts = [];
    }

    async write(bytes) {
        this._parts.push(bytes);
    }

    async close() {
        const url = URL.createObjectURL(new Blob(this._parts, { type: "application/octet-stream" }));
        this._parts = [];
        const link = Object.assign(document.createElement("a"), { href: url, download: this._name });
        link.click();
        setTimeout(() => URL.revokeObjectURL(url), 60000);
    }

    async abort() {
        this._parts = [];
    }
}
