// The measurement of the upload memory of an adapter for the tuner (measureUploadBytes of tuning.js), in a module
// worker that the page terminates after it. Firefox keeps the GPU memory of a destroyed device of a page until it
// collects the objects of the page: 33 MiB of the small MAP_WRITE heap of an RTX 3080 after this measurement, which the
// first motion correction then lacked. It frees the GPU memory of a terminated worker at once. A message
// { powerPreference } gets the answer { uploadBytes }, without uploadBytes if the worker has no WebGPU, or { error }.

// the bytes of a MAP_WRITE buffer of the uploads of the compression (compressor.js) and of a round of them, and the
// most bytes, those of a row group of its movie
const UPLOAD_BUFFER_BYTES = 2 ** 23;
const UPLOAD_ROUND_BYTES = 2 ** 26;
const MAX_UPLOAD_BYTES = 2 ** 31;

/** until promise settles, an empty submit to device every ms, so that Firefox polls the device */
async function pollDevice(device, promise) {
    let settled = false;
    promise.then(
        () => {
            settled = true;
        },
        () => {
            settled = true;
        }
    );
    while (!settled) {
        device.queue.submit([]);
        await new Promise((resolve) => setTimeout(resolve, 1));
    }
    return promise;
}

/**
 * the bytes of MAP_WRITE buffers of 8 MiB, which the compression uploads its movie through, that a device of adapter
 * allocates, in rounds of 64 MiB up to 2 GiB: those before the first round with an error or the loss of the device.
 * Firefox puts these buffers into a small memory heap on some GPUs, 96 MiB on an RTX 3080, and loses the device when
 * they do not fit, so the measurement has a device of its own. It destroys each buffer before its device: Firefox frees
 * a buffer without references only when it collects it, and on an RTX 3080 a device requested right after the
 * measurement then failed with an OperationError, "Not enough memory left."
 */
async function measureUploadBytes(adapter) {
    const device = await adapter.requestDevice();
    let lost = false;
    device.lost.then(() => {
        lost = true;
    });
    let total = 0;
    const buffers = [];
    while (total < MAX_UPLOAD_BYTES && !lost) {
        device.pushErrorScope("out-of-memory");
        const usage = GPUBufferUsage.MAP_WRITE | GPUBufferUsage.COPY_SRC;
        for (let bytes = 0; bytes < UPLOAD_ROUND_BYTES; bytes += UPLOAD_BUFFER_BYTES) {
            buffers.push(device.createBuffer({ size: UPLOAD_BUFFER_BYTES, usage }));
        }
        const error = await device.popErrorScope();
        // the device notices at a submit that it lacks the memory
        await pollDevice(device, Promise.race([device.queue.onSubmittedWorkDone(), device.lost]));
        if (error !== null || lost) {
            break;
        }
        total += UPLOAD_ROUND_BYTES;
    }
    // frees the buffers now
    buffers.forEach((buffer) => buffer.destroy());
    device.destroy();
    return total;
}

onmessage = async ({ data: { powerPreference } }) => {
    try {
        const adapter = await navigator.gpu?.requestAdapter({ powerPreference });
        if (adapter === undefined || adapter === null) {
            postMessage({});
            return;
        }
        postMessage({ uploadBytes: await measureUploadBytes(adapter) });
    } catch (error) {
        postMessage({ error: error.message });
    }
};
