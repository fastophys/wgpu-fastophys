// The service worker of the downloads of the files of V of the out-of-core compression, see DownloadVWriter of
// v_file.js. The page sends a MessagePort for each download; the navigation of a frame of the page to
// download/<id>/<name> under the scope of this worker gets a response whose body is a stream of the chunks that the
// page sends through that port, one each time the stream needs more data, with a Content-Disposition that makes the
// browser save it as the file name.

// the MessagePort and the name of each download that has not started, by id
const downloads = new Map();

self.addEventListener("install", () => self.skipWaiting());
self.addEventListener("activate", (event) => event.waitUntil(self.clients.claim()));

// a download: its port, then "ready" through it, after which the page starts the download
self.addEventListener("message", (event) => {
    if (event.data.type === "download") {
        downloads.set(event.data.id, { port: event.ports[0], name: event.data.name });
        event.ports[0].postMessage({ type: "ready" });
    }
});

self.addEventListener("fetch", (event) => {
    const match = new URL(event.request.url).pathname.match(/\/download\/([^/]+)\/[^/]*$/);
    if (match === null || !downloads.has(match[1])) {
        return;
    }
    const { port, name } = downloads.get(match[1]);
    downloads.delete(match[1]);
    // the resolve of the promise of the last pull, which the next chunk or the end settles, and the end of the
    // download, until which the browser keeps this worker running (waitUntil)
    let resolvePull = null;
    let finish = null;
    const done = new Promise((resolve) => (finish = resolve));
    const stream = new ReadableStream({
        start(controller) {
            port.onmessage = ({ data }) => {
                if (data.type === "chunk") {
                    controller.enqueue(new Uint8Array(data.buffer));
                } else if (data.type === "end") {
                    controller.close();
                    port.close();
                    finish();
                } else if (data.type === "abort") {
                    controller.error(new Error("the page aborted the download"));
                    port.close();
                    finish();
                }
                resolvePull?.();
                resolvePull = null;
            };
        },
        pull() {
            return new Promise((resolve) => {
                resolvePull = resolve;
                port.postMessage({ type: "pull" });
            });
        },
        cancel() {
            port.postMessage({ type: "cancel" });
            port.close();
            finish();
        },
    });
    const headers = {
        "Content-Type": "application/octet-stream",
        "Content-Disposition": `attachment; filename="${name.replace(/"/g, "")}"`,
    };
    event.respondWith(new Response(stream, { headers }));
    event.waitUntil(done);
});
