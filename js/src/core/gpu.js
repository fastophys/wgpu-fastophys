// The WebGPU helpers of python/w_fastophys/core/ for the ported computations: the shared device, buffers, shaders from
// the WGSL files of kernels/, ComputeShader, GPUComputation and GEMM

import { getKernelConfig } from "./kernel_config.js";

let device = null;

/** the device that the computations and three.js share, set once before any computation */
export function setDevice(value) {
    device = value;
    // the submissions in flight and the measured times belong to the device before
    inFlight.length = 0;
    msPerUnit.clear();
}

export function getDevice() {
    return device;
}

// The GPU buffers and textures of the computations, as WeakRefs, which destroyComputations destroys: the UI frees the
// GPU memory of a movie at once when it opens another one, since Firefox frees a buffer without references only when
// it collects it. A WeakRef keeps no resource alive. The WeakRefs of collected resources are dropped when the set
// reaches pruneSize. The resources that are destroyed, for getComputationBytes.
const computationResources = new Set();
let pruneSize = 1024;
const destroyedResources = new WeakSet();

// the GPU memory in bytes that the computations may use, set by the user, or null to measure the free GPU memory
// (measureDeviceMemory in compress/compressor.js)
let memoryLimit = null;

/**
 * the GPU memory that the computations may use, bytes or null: with a limit, the free GPU memory is the limit less the
 * buffers of the computations (getComputationBytes), with nothing measured. Safari reloads a tab whose memory grows
 * too large, also when the computer has memory left, and on a Mac the GPU memory is that memory
 */
export function setMemoryLimit(bytes) {
    memoryLimit = bytes;
}

/** the GPU memory that the computations may use, bytes, or null to measure the free GPU memory */
export function getMemoryLimit() {
    return memoryLimit;
}

/**
 * the bytes of the buffers of the computations that are not destroyed: those of createEmptyBuffer, createBuffer,
 * createUploadBuffer and createReadbackBuffer and the uniforms of ComputeShader. Textures are not counted.
 */
export function getComputationBytes() {
    let bytes = 0;
    for (const reference of computationResources) {
        const resource = reference.deref();
        if (resource instanceof GPUBuffer && !destroyedResources.has(resource)) {
            bytes += resource.size;
        }
    }
    return bytes;
}

/** resource, a GPUBuffer or GPUTexture of the computations, kept for destroyComputations and getComputationBytes */
function trackResource(resource) {
    const destroy = resource.destroy.bind(resource);
    resource.destroy = () => {
        destroyedResources.add(resource);
        destroy();
    };
    computationResources.add(new WeakRef(resource));
    if (computationResources.size >= pruneSize) {
        for (const reference of computationResources) {
            if (reference.deref() === undefined) {
                computationResources.delete(reference);
            }
        }
        pruneSize = 2 * computationResources.size + 1024;
    }
    return resource;
}

/**
 * destroys the GPU buffers and textures of the computations that still exist now: those of createEmptyBuffer,
 * createBuffer, createUploadBuffer, createTexture and the uniforms of ComputeShader. three.js creates its own.
 */
export function destroyComputations() {
    computationResources.forEach((reference) => reference.deref()?.destroy());
    computationResources.clear();
}

/** a texture of the device, which destroyComputations destroys */
export function createTexture(descriptor) {
    return trackResource(device.createTexture(descriptor));
}

/** a MAP_WRITE buffer of nbytes, mapped at its creation, for uploads, which destroyComputations destroys */
export function createUploadBuffer(nbytes) {
    return trackResource(
        device.createBuffer({
            size: nbytes,
            usage: GPUBufferUsage.MAP_WRITE | GPUBufferUsage.COPY_SRC,
            mappedAtCreation: true,
        })
    );
}

/** a buffer of nbytes that the GPU copies to and the CPU maps for reading, for readbacks that reuse their buffer */
export function createReadbackBuffer(nbytes) {
    return trackResource(
        device.createBuffer({ size: nbytes, usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST })
    );
}

const shaderSources = new Map();

/**
 * fetches the WGSL files of kernels/ that loadShader takes, so that loadShader is synchronous like the Python one.
 * The browser asks the server whether its cached copy of each file is current: a server without Cache-Control headers,
 * such as Python's http.server, lets the browser keep a copy of a file that changed, which can lack the constants of
 * the JavaScript that sets them
 */
export async function preloadShaders(filenames) {
    await Promise.all(
        filenames
            .filter((filename) => !shaderSources.has(filename))
            .map(async (filename) => {
                const url = new URL(`../../../kernels/${filename}`, import.meta.url);
                const response = await fetch(url, { cache: "no-cache" });
                if (!response.ok) {
                    throw new Error(`could not load ${filename}: ${response.status}`);
                }
                shaderSources.set(filename, await response.text());
            })
    );
}

/** the text of the preloaded WGSL file filename, a path in kernels/ (preloadShaders) */
export function getShaderSource(filename) {
    const source = shaderSources.get(filename);
    if (source === undefined) {
        throw new Error(`${filename} was not preloaded, see preloadShaders`);
    }
    return source;
}

/**
 * the first 12 hex digits of the SHA-256 of the preloaded WGSL files filenames: of each name and its text, a line
 * break after each, in the order of the names, as get_kernel_hash of the Python version. A kernel config holds that of
 * the kernels of its tuning, see kernel_config.js
 */
export async function hashShaders(filenames) {
    const text = [...filenames]
        .sort()
        .map((filename) => `${filename}\n${getShaderSource(filename)}\n`)
        .join("");
    const digest = await crypto.subtle.digest("SHA-256", new TextEncoder().encode(text));
    return Array.from(new Uint8Array(digest), (byte) => byte.toString(16).padStart(2, "0"))
        .join("")
        .slice(0, 12);
}

/** n rounded up to a multiple of m */
export function roundUp(n, m) {
    return Math.ceil(n / m) * m;
}

/** the smallest power of two of at least n, for n >= 1 */
export function nextPowerOfTwo(n) {
    return 2 ** (32 - Math.clz32(n - 1));
}

// the movie is stored in tiles of TILE_WIDTH pixels of a row, see python/w_fastophys/core/_tiles.py
export const TILE_WIDTH = 16;

/** the pixels of a row of a movie in tiles, width rounded up to a multiple of TILE_WIDTH */
export function getTiledWidth(width) {
    return roundUp(width, TILE_WIDTH);
}

/** 2D dispatch for n workgroups, index them with wid.y * nwg.x + wid.x */
export function dispatchGrid(n, limit = 65535) {
    const nx = Math.min(n, limit);
    return [nx, Math.ceil(n / nx)];
}

/** zero-initialized storage buffer that can also be read back and copied to, at least 16 bytes so empty arrays can be bound */
export function createEmptyBuffer(nbytes) {
    return trackResource(
        device.createBuffer({
            size: Math.max(roundUp(nbytes, 16), 16),
            usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST | GPUBufferUsage.COPY_SRC,
        })
    );
}

// the most bytes of a write of createBuffer: Firefox stages the writes in a small memory heap on some GPUs (96 MiB on
// an RTX 3080) and loses the device when a write does not fit
export const MAX_WRITE_BYTES = 2 ** 24;

/**
 * storage buffer with the data of a typed array, see createEmptyBuffer, written in pieces of at most MAX_WRITE_BYTES,
 * each submitted at once so that the GPU frees its staging memory
 */
export function createBuffer(data) {
    const buffer = createEmptyBuffer(data.byteLength);
    writeBuffer(buffer, data);
    return buffer;
}

/**
 * the data of a typed array (a multiple of 4 bytes) into buffer from the byte offset on, in pieces of at most
 * MAX_WRITE_BYTES, each submitted at once so that the GPU frees its staging memory
 */
export function writeBuffer(buffer, data, offset = 0) {
    const bytes = new Uint8Array(data.buffer, data.byteOffset, data.byteLength);
    for (let start = 0; start < bytes.length; start += MAX_WRITE_BYTES) {
        device.queue.writeBuffer(buffer, offset + start, bytes, start, Math.min(MAX_WRITE_BYTES, bytes.length - start));
        if (bytes.length > MAX_WRITE_BYTES) {
            device.queue.submit([]);
        }
    }
}

// the bytes of the MAP_WRITE buffers of an UploadPool, the most bytes of them without a measurement of the adapter (see
// measureUploadBytes in tuning.js), and the time between the empty submits while the pool waits for a buffer
export const UPLOAD_CHUNK_BYTES = 2 ** 23;
export const DEFAULT_UPLOAD_BYTES = 2 ** 26;
const UPLOAD_POLL_MS = 2;

/**
 * Uploads of large data into GPU buffers through a pool of MAP_WRITE buffers of UPLOAD_CHUNK_BYTES, as the compressor
 * uploads its movie (_writeTiledMovie in compressor.js): a buffer of the pool is mapped again once the GPU has copied
 * it, and one is created while none is mapped, up to the most bytes in all. Firefox puts MAP_WRITE buffers and the
 * staging memory of writes into a small memory heap on some GPUs (96 MiB on an RTX 3080) and loses the device when they
 * do not fit. The most bytes are the MAP_WRITE memory that the tuner measured on the adapter (uploadBytes of the
 * hardware values of the kernel config), or DEFAULT_UPLOAD_BYTES, less a write of createBuffer, and at most maxBytes.
 * MAP_WRITE buffers can take GPU memory: on an RTX A1000, a pool of 2 GiB beside the movie of the compression lost the
 * device, so MotionCorrection gives a maxBytes that the compression counts, and RigidMotionCorrector one part of a
 * batch (MAX_PART_BYTES). writeBuffer is slower in Firefox: about
 * 1.6 GB/s for the raw movie of the motion correction.
 */
export class UploadPool {
    constructor(maxBytes = Infinity) {
        const configBytes = (getKernelConfig().hardware.uploadBytes ?? DEFAULT_UPLOAD_BYTES) - MAX_WRITE_BYTES;
        this._maxBuffers = Math.max(1, Math.floor(Math.min(configBytes, maxBytes) / UPLOAD_CHUNK_BYTES));
        // { buffer, mapped, mapping } of each buffer of the pool
        this._buffers = [];
    }

    /** the most bytes of the buffers of the pool */
    get maxBytes() {
        return this._maxBuffers * UPLOAD_CHUNK_BYTES;
    }

    /**
     * the bytes of data into destination from the byte offset on, a copy and a submit per buffer of the pool, so that
     * the copies come before the GPU work that the caller submits after it. data is a typed array of a multiple of 4
     * bytes, or a list of typed arrays whose bytes one after the other have a multiple of 4: they go into the buffers
     * of the pool with no copy into one array.
     */
    async write(destination, data, offset = 0) {
        const pieces = (ArrayBuffer.isView(data) ? [data] : data).map(
            (piece) => new Uint8Array(piece.buffer, piece.byteOffset, piece.byteLength)
        );
        const nTotal = pieces.reduce((total, piece) => total + piece.length, 0);
        // the next piece to copy and its next byte
        let index = 0;
        let within = 0;
        for (let start = 0; start < nTotal; start += UPLOAD_CHUNK_BYTES) {
            const nBytes = Math.min(UPLOAD_CHUNK_BYTES, nTotal - start);
            const entry = await this._getBuffer();
            entry.mapped = false;
            const mapped = new Uint8Array(entry.buffer.getMappedRange(0, nBytes));
            for (let filled = 0; filled < nBytes; ) {
                const n = Math.min(pieces[index].length - within, nBytes - filled);
                mapped.set(pieces[index].subarray(within, within + n), filled);
                filled += n;
                within += n;
                if (within === pieces[index].length) {
                    index++;
                    within = 0;
                }
            }
            entry.buffer.unmap();
            const encoder = device.createCommandEncoder();
            encoder.copyBufferToBuffer(entry.buffer, 0, destination, offset + start, nBytes);
            device.queue.submit([encoder.finish()]);
            entry.mapping = entry.buffer.mapAsync(GPUMapMode.WRITE).then(
                () => {
                    entry.mapped = true;
                    entry.mapping = null;
                },
                () => {
                    entry.mapping = null;
                }
            );
        }
    }

    /**
     * a mapped buffer of the pool: one that is mapped, a new one while there are fewer than the most, or else the
     * first one that the GPU frees. Firefox resolves a mapAsync when it polls the device, which an empty submit makes
     * it do.
     */
    async _getBuffer() {
        for (;;) {
            const free = this._buffers.find((entry) => entry.mapped);
            if (free !== undefined) {
                return free;
            }
            if (this._buffers.length < this._maxBuffers) {
                const created = { buffer: createUploadBuffer(UPLOAD_CHUNK_BYTES), mapped: true, mapping: null };
                this._buffers.push(created);
                return created;
            }
            const mappings = this._buffers.map((entry) => entry.mapping).filter((mapping) => mapping !== null);
            if (mappings.length === 0) {
                throw new Error("no upload buffer is waiting to be mapped again");
            }
            let mapped = false;
            Promise.race(mappings).then(() => {
                mapped = true;
            });
            while (!mapped) {
                device.queue.submit([]);
                await new Promise((resolve) => setTimeout(resolve, UPLOAD_POLL_MS));
            }
        }
    }

    /** frees the buffers of the pool now */
    destroy() {
        this._buffers.forEach((entry) => entry.buffer.destroy());
        this._buffers = [];
    }
}

/**
 * buffer if it has at least nbytes, otherwise a new empty buffer: of nbytes if buffer is null, otherwise of
 * 1.5 * nbytes so that a buffer whose size changes often is not reallocated every time, at most the storage binding
 * size, since buffers are bound whole
 */
export function checkBufferSize(buffer, nbytes) {
    if (buffer && buffer.size >= nbytes) {
        return buffer;
    }
    const grown = Math.min(Math.floor((3 * nbytes) / 2), device.limits.maxStorageBufferBindingSize);
    return createEmptyBuffer(buffer ? Math.max(grown, nbytes) : nbytes);
}

// the time between the empty submits of pollUntil
const SUBMIT_PERIOD_MS = 0.2;

/**
 * The result of promise, with an empty submit every SUBMIT_PERIOD_MS while it has not settled: Firefox resolves a
 * mapAsync or an onSubmittedWorkDone only when it polls the device, every 100 ms or at a submit, so that a readback
 * took about 100 ms, 0.55 ms with these submits. The loop keeps the main thread busy, between its yields to the event
 * loop, so it is for waits during which the main thread has nothing else to do: a busy main thread slows the reads of
 * the movie.
 */
export async function pollUntil(promise) {
    let settled = false;
    const result = promise.finally(() => {
        settled = true;
    });
    const channel = new MessageChannel();
    let lastSubmit = -Infinity;
    while (!settled) {
        if (performance.now() - lastSubmit >= SUBMIT_PERIOD_MS) {
            device.queue.submit([]);
            lastSubmit = performance.now();
        }
        await new Promise((resolve) => {
            channel.port1.onmessage = resolve;
            channel.port2.postMessage(null);
        });
    }
    channel.port1.close();
    return result;
}

// whether the browser is Safari: its navigator.vendor is "Apple Computer, Inc.", Chrome's "Google Inc." and Firefox's
// empty. The other browsers of iOS run Safari's engine, WebKit, and have its vendor
const IS_SAFARI = globalThis.navigator?.vendor === "Apple Computer, Inc.";
// The backpressure of the queue, in Safari only: a loop that submits much work waits after each submission until at
// most MAX_SUBMISSIONS_IN_FLIGHT submissions of submitCommands have not completed (waitForQueue). Safari 27.2 lost the
// device when a submission waited about 3 s from its submit to its completion, which loops that submitted all their
// work at once reached: the bands of the local correlation image and the stages of the compression. With 2, the GPU
// runs one submission while the next one waits, so it does not idle, and no submission waits behind more than one.
// Chrome and Firefox did not lose the device. In Firefox, which sees the completion of a submission only when it polls
// the device, the waits and the sizes of getSubmissionUnits made the compression of the 2p test crop 15% slower on an
// RTX 3080 (1.63 s to 1.88 s)
export const MAX_SUBMISSIONS_IN_FLIGHT = IS_SAFARI ? 2 : Infinity;
// the time from the submit to the completion that getSubmissionUnits gives a submission in Safari, at least its GPU
// time: far below the about 3 s of Safari 27.2 (the longest measured with it was 1.1 s) and the 2 s of GPU time after
// which Windows resets the GPU, and above the time of submissions large enough to keep the GPU busy. With 100 ms, the
// decompositions of the compression had one block per submission on an Apple M4, whose 2 workgroups of block_sketch
// left most of its 10 GPU cores idle: the compression of the raw test movie took 84 s instead of 31 s.
export const SUBMISSION_BUDGET_MS = 1000;

// the submissions of submitCommands that have not completed, oldest first
const inFlight = [];
// the time per unit of work of each kind of submission, from its submit to its completion, ms (see submitCommands)
const msPerUnit = new Map();

/**
 * Submits commandBuffers at once and keeps the submission among those in flight until it completes. The submit is not
 * deferred, so the queue has the order of the calls. With measure, [kind, units], records the time per unit of work of
 * the submission for getSubmissionUnits: from its submit to its completion, which is at least its GPU time and at most
 * that of the submission before it more (WebKit resolved several completions at once, so the time from the completion
 * before read 0). A slower submission counts at once, a faster one by half.
 */
export function submitCommands(commandBuffers, measure = null) {
    device.queue.submit(commandBuffers);
    const entry = { submitted: performance.now(), completed: null };
    entry.completed = device.queue.onSubmittedWorkDone().then(() => {
        if (measure !== null && measure[1] > 0) {
            const [kind, units] = measure;
            const ms = (performance.now() - entry.submitted) / units;
            const before = msPerUnit.get(kind);
            msPerUnit.set(kind, before === undefined ? ms : Math.max(ms, (before + ms) / 2));
        }
        const index = inFlight.indexOf(entry);
        if (index >= 0) {
            inFlight.splice(index, 1);
        }
    });
    inFlight.push(entry);
}

/**
 * Waits until at most MAX_SUBMISSIONS_IN_FLIGHT submissions of submitCommands have not completed, polling the device
 * (see pollUntil) if poll: not while other work runs on the main thread, such as the reads of the movie, whose submits
 * then resolve the wait.
 */
export async function waitForQueue({ poll = true } = {}) {
    while (inFlight.length > MAX_SUBMISSIONS_IN_FLIGHT) {
        const oldest = inFlight[0].completed;
        await (poll ? pollUntil(oldest) : oldest);
    }
}

/** the measured time per unit of work of each kind of submission in ms, and the submissions in flight: for tests */
export function getQueueStats() {
    return { msPerUnit: Object.fromEntries(msPerUnit), inFlight: inFlight.length };
}

/**
 * The units of work (traces, blocks, frames) of the next submission of kind, for work whose results do not depend on
 * how it is split into submissions. In Safari: as many as take SUBMISSION_BUDGET_MS at the time per unit that
 * submitCommands measured for kind, from minUnits to maxUnits. Before a measurement of kind, an eighth of maxUnits, so
 * that also on a slow GPU the first submission is short. A submission too small to fill the GPU takes more time per
 * unit, so a budget below the time of the submissions that fill it shrinks them to minUnits. In other browsers
 * maxUnits, at least minUnits: without the waits of MAX_SUBMISSIONS_IN_FLIGHT, a measured time also counts the
 * submissions before it in the queue, and the sizes shrank to minUnits.
 */
export function getSubmissionUnits(kind, maxUnits, minUnits = 1) {
    if (!IS_SAFARI) {
        return Math.max(minUnits, maxUnits);
    }
    const ms = msPerUnit.get(kind);
    let units = maxUnits;
    if (ms === undefined) {
        units = Math.ceil(maxUnits / 8);
    } else if (ms > 0) {
        units = Math.floor(SUBMISSION_BUDGET_MS / ms);
    }
    return Math.max(minUnits, Math.min(maxUnits, units));
}

/**
 * length values of buffer from offset (bytes, a multiple of 4) as an arrayType (Float32Array, Uint32Array, ...), copied
 * back from the GPU, polling the device until then (see pollUntil) if poll
 */
export async function readBuffer(buffer, arrayType, length, { poll = true, offset = 0 } = {}) {
    if (length === 0) {
        return new arrayType(0);
    }
    const nbytes = roundUp(length * arrayType.BYTES_PER_ELEMENT, 4);
    const staging = device.createBuffer({ size: nbytes, usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST });
    const encoder = device.createCommandEncoder();
    encoder.copyBufferToBuffer(buffer, offset, staging, 0, nbytes);
    device.queue.submit([encoder.finish()]);
    const mapping = staging.mapAsync(GPUMapMode.READ);
    await (poll ? pollUntil(mapping) : mapping);
    const data = new arrayType(staging.getMappedRange().slice(0), 0, length);
    staging.destroy();
    return data;
}

/**
 * the first length values of each [buffer, arrayType, length] of reads, copied back from the GPU through one buffer, the
 * copies submitted before the first await, so that they follow the commands submitted before the call; polling the
 * device until then (see pollUntil) if poll, not while other work runs on the main thread, such as the reads of the
 * movie: the submits of that work then resolve the readback
 */
export async function readBuffers(reads, { poll = true } = {}) {
    const encoder = device.createCommandEncoder();
    const [staging, offsets] = encodeReadback(encoder, reads);
    device.queue.submit([encoder.finish()]);
    const mapping = staging.mapAsync(GPUMapMode.READ);
    await (poll ? pollUntil(mapping) : mapping);
    return readMappedValues(staging, offsets, reads);
}

/** the bytes of the buffer of encodeReadback for reads, [buffer, arrayType, length] each */
export function getReadbackBytes(reads) {
    return reads.reduce((total, [, type, length]) => total + roundUp(length * type.BYTES_PER_ELEMENT, 4), 0);
}

/**
 * copies of the values of each [buffer, arrayType, length] of reads from the start of the buffer into one buffer that
 * maps for reading, encoded into encoder: staging if given, unmapped and of at least getReadbackBytes(reads), else a
 * new one. Returns [the buffer, the byte offsets of the values in it]
 */
export function encodeReadback(encoder, reads, staging = null) {
    const sizes = reads.map(([, arrayType, length]) => roundUp(length * arrayType.BYTES_PER_ELEMENT, 4));
    const offsets = sizes.map((_, i) => sizes.slice(0, i).reduce((total, size) => total + size, 0));
    const total = offsets.length === 0 ? 0 : offsets.at(-1) + sizes.at(-1);
    staging ??= device.createBuffer({
        size: Math.max(total, 4),
        usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST,
    });
    reads.forEach(([buffer], i) => {
        if (sizes[i] > 0) {
            encoder.copyBufferToBuffer(buffer, 0, staging, offsets[i], sizes[i]);
        }
    });
    return [staging, offsets];
}

/**
 * the values of reads from the buffer of encodeReadback at offsets, mapped for reading, which is then destroyed, or
 * with keep unmapped, for a later readback
 */
export function readMappedValues(staging, offsets, reads, { keep = false } = {}) {
    const mapped = staging.getMappedRange();
    const data = reads.map(
        ([, arrayType, length], i) =>
            new arrayType(mapped.slice(offsets[i], offsets[i] + length * arrayType.BYTES_PER_ELEMENT))
    );
    if (keep) {
        staging.unmap();
    } else {
        staging.destroy();
    }
    return data;
}

/**
 * ComputeShader from a wgsl file of kernels/, or from the file that the kernel config replaces it with, with the entry
 * point of filename, optionally with the workgroup_sum and workgroup_max helpers of reductions.wgsl, with the
 * standard_normal generator of random.wgsl and with the FFTs of fft.wgsl. fft.wgsl comes after the kernel, whose
 * declarations it uses: naga 29 panics on an override that a function uses before its declaration.
 */
export function loadShader(
    filename,
    { entryPoint = null, reductions = false, label = null, random = false, fft = false } = {}
) {
    let wgsl = getShaderSource(getKernelConfig().shaders[filename] ?? filename);
    if (reductions) {
        wgsl = getShaderSource("reductions.wgsl") + wgsl;
    }
    if (random) {
        wgsl = getShaderSource("random.wgsl") + wgsl;
    }
    if (fft) {
        wgsl = wgsl + getShaderSource("fft.wgsl");
    }
    // the entry point of the file's name without its folder, as the stem of the Python version
    const stem = filename.replace(/^.*\//, "").replace(/\.wgsl$/, "");
    return new ComputeShader(wgsl, { entryPoint: entryPoint ?? stem, label });
}

/**
 * the first of values of the override constant name of filename whose workgroup memory, with the other constants, fits
 * the device: for kernels whose workgroup memory grows with a constant that does not change their results, such as the
 * frames or the pairs that they stage at once
 */
export function getFittingConstant(filename, constants, name, values) {
    const wgsl = getShaderSource(getKernelConfig().shaders[filename] ?? filename);
    const limit = device.limits.maxComputeWorkgroupStorageSize;
    const fits = (candidate) => getWorkgroupStorageSize(wgsl, { ...constants, [name]: candidate }) <= limit;
    const value = values.find(fits);
    if (value === undefined) {
        throw new Error(`${filename} needs more workgroup memory than the ${limit} bytes that the device allows`);
    }
    return value;
}

/** the pipeline is only recreated if a constant changed, the bind group if a resource changed */
export function setConstantsAndResources(shader, constants, resources) {
    for (const [name, value] of Object.entries(constants)) {
        shader.setConstant(name, value);
    }
    for (const [index, resource] of Object.entries(resources)) {
        shader.setResource(Number(index), resource);
    }
}

// size and alignment of the WGSL types of workgroup variables other than arrays
const TYPE_SIZE_AND_ALIGNMENT = {
    f32: [4, 4],
    u32: [4, 4],
    i32: [4, 4],
    "atomic<u32>": [4, 4],
    "atomic<i32>": [4, 4],
    "vec2<f32>": [8, 8],
    "vec2<u32>": [8, 8],
    "vec4<f32>": [16, 16],
    "vec4<u32>": [16, 16],
};

/**
 * workgroup memory of a shader module with the given override constants, in bytes, counted as the WebGPU spec does:
 * the size of each var<workgroup> rounded up to 16, for all of them, whether the entry point uses them or not
 */
export function getWorkgroupStorageSize(wgsl, constants) {
    const code = wgsl.replace(/\/\/.*/g, "");
    const expressions = new Map(
        [...code.matchAll(/\b(?:const|override)\s+(\w+)[^=;]*=([^;]*);/g)].map((match) => [match[1], match[2]])
    );
    const values = new Map(Object.entries(constants).map(([name, value]) => [name, Number(value)]));

    // the integer expressions of array sizes: + - * /, parentheses, max, min, constants and integer literals
    const evaluate = (expression) => {
        const tokens = expression.match(/\d+[iu]?|\w+|[-+*/(),]/g);
        let position = 0;
        const parseSum = () => {
            let value = parseProduct();
            while (tokens[position] === "+" || tokens[position] === "-") {
                value = tokens[position++] === "+" ? value + parseProduct() : value - parseProduct();
            }
            return value;
        };
        const parseProduct = () => {
            let value = parseFactor();
            while (tokens[position] === "*" || tokens[position] === "/") {
                value = tokens[position++] === "*" ? value * parseFactor() : Math.trunc(value / parseFactor());
            }
            return value;
        };
        const parseFactor = () => {
            const token = tokens[position++];
            if (token === "(") {
                const value = parseSum();
                position++;
                return value;
            }
            if (/^\d/.test(token)) {
                return parseInt(token, 10);
            }
            if (token === "max" || token === "min") {
                position++;
                const first = parseSum();
                position++;
                const second = parseSum();
                position++;
                return Math[token](first, second);
            }
            if (!values.has(token)) {
                if (!expressions.has(token)) {
                    throw new Error(`the array size uses ${token}, which is not a constant`);
                }
                values.set(token, evaluate(expressions.get(token)));
            }
            return values.get(token);
        };
        return parseSum();
    };

    const getSizeAndAlignment = (type) => {
        if (!type.startsWith("array<")) {
            if (!(type in TYPE_SIZE_AND_ALIGNMENT)) {
                throw new Error(`unknown workgroup variable type ${type}`);
            }
            return TYPE_SIZE_AND_ALIGNMENT[type];
        }
        // array<element, count>, split at the first comma outside of brackets
        const inner = type.slice("array<".length, -1);
        let depth = 0;
        let split = 0;
        for (; split < inner.length; split++) {
            depth += ("<(".includes(inner[split]) ? 1 : 0) - (">)".includes(inner[split]) ? 1 : 0);
            if (inner[split] === "," && depth === 0) {
                break;
            }
        }
        const [size, alignment] = getSizeAndAlignment(inner.slice(0, split).trim());
        return [roundUp(size, alignment) * evaluate(inner.slice(split + 1)), alignment];
    };

    let total = 0;
    for (const match of code.matchAll(/var<workgroup>\s+\w+\s*:([^;]+);/g)) {
        total += roundUp(getSizeAndAlignment(match[1].trim())[0], 16);
    }
    return total;
}

/** a compute shader, its pipeline created when a constant changed, its bind groups when a resource changed */
export class ComputeShader {
    constructor(wgsl, { entryPoint = null, label = null } = {}) {
        this._wgsl = wgsl;
        this._entryPoint = entryPoint;
        this._label = label ?? entryPoint ?? "";
        // binding index -> { resource, clear, kind }
        this._resources = new Map();
        this._constants = {};
        // binding index -> { nRows, stride, rowSize } of each uniform, stride and rowSize in bytes
        this._uniformRows = new Map();
        this._shaderModule = null;
        this._pipeline = null;
        // one bind group per row of the uniforms that have a row per dispatch, and per buffer of the resources that
        // have a buffer per dispatch
        this._bindGroups = null;
    }

    /**
     * a GPUBuffer or GPUTexture at a binding of group 0, a buffer with clear cleared to zeros before each encode; or an
     * array of GPUBuffers with one per dispatch: encode binds the one given by uniformEntry, as the row of a uniform
     * with a row per dispatch
     */
    setResource(index, resource, { clear = false } = {}) {
        const old = this._resources.get(index);
        if (old?.kind === "uniform") {
            throw new Error(`binding index ${index} is already used as a uniform, choose a different index`);
        }
        if (Array.isArray(resource)) {
            if (resource.length === 0 || !resource.every((buffer) => buffer instanceof GPUBuffer)) {
                throw new Error("a resource with one buffer per dispatch must be an array of GPUBuffers");
            }
            if (clear) {
                throw new Error("can only clear a single buffer");
            }
        } else if (clear && !(resource instanceof GPUBuffer)) {
            throw new Error("can only clear a buffer, not a texture");
        }
        const same = (a, b) =>
            a === b || (Array.isArray(a) && Array.isArray(b) && a.length === b.length && a.every((x, i) => x === b[i]));
        if (same(old?.resource, resource) && old?.clear === clear) {
            return;
        }
        if (Array.isArray(resource)) {
            resource = [...resource];
        }
        if (resource == null) {
            this._resources.delete(index);
        } else {
            this._resources.set(index, { resource, clear, kind: "resource" });
        }
        this._bindGroups = null;
    }

    /**
     * a uniform buffer from a typed array, or from an array of typed arrays with one row per dispatch: encode binds
     * the row given by uniformEntry
     */
    setUniform(index, data) {
        const rows = ArrayBuffer.isView(data) ? [data] : data;
        const nRows = rows.length;

        // rows of at least 16 bytes, at offsets that are multiples of the uniform buffer offset alignment
        const rowSize = Math.max(roundUp(rows[0].byteLength, 16), 16);
        const stride = roundUp(rowSize, device.limits.minUniformBufferOffsetAlignment);
        const size = (nRows - 1) * stride + rowSize;

        const old = this._resources.get(index);
        if (old && old.kind !== "uniform") {
            throw new Error(`binding index ${index} is already used as a resource, choose a different index`);
        }
        const layout = this._uniformRows.get(index);
        let buffer;
        if (!old || layout.nRows !== nRows || layout.stride !== stride || layout.rowSize !== rowSize) {
            const usage = GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST;
            buffer = trackResource(device.createBuffer({ size, usage }));
            this._resources.set(index, { resource: buffer, clear: false, kind: "uniform" });
            this._uniformRows.set(index, { nRows, stride, rowSize });
            this._bindGroups = null;
        } else {
            buffer = old.resource;
        }

        const padded = new Uint8Array(size);
        rows.forEach((row, i) => padded.set(new Uint8Array(row.buffer, row.byteOffset, row.byteLength), i * stride));
        device.queue.writeBuffer(buffer, 0, padded);
    }

    /** an override constant: changing it recreates the pipeline, not the shader module */
    setConstant(name, value) {
        if (this._constants[name] === value) {
            return;
        }
        if (value == null) {
            delete this._constants[name];
        } else {
            this._constants[name] = value;
        }
        this._pipeline = null;
    }

    _getBindings(entry) {
        const bindings = [];
        for (const [index, { resource: value, kind }] of this._resources) {
            // buffer `entry` of a resource with one buffer per dispatch
            const resource = Array.isArray(value) ? value[value.length > 1 ? entry : 0] : value;
            if (kind === "uniform") {
                // row `entry` of a uniform with a row per dispatch, otherwise its only row
                const { nRows, stride, rowSize } = this._uniformRows.get(index);
                bindings.push({
                    binding: index,
                    resource: { buffer: resource, offset: nRows > 1 ? stride * entry : 0, size: rowSize },
                });
            } else if (resource instanceof GPUBuffer) {
                bindings.push({ binding: index, resource: { buffer: resource, offset: 0, size: resource.size } });
            } else if (resource instanceof GPUTexture) {
                bindings.push({ binding: index, resource: resource.createView() });
            } else {
                throw new Error(`unexpected resource at binding ${index}: ${resource}`);
            }
        }
        return bindings;
    }

    /** compile the shader, create the pipeline and the bind groups if needed */
    _checkBindGroups() {
        if (this._shaderModule === null) {
            this._pipeline = null;
            this._shaderModule = device.createShaderModule({ label: this._label, code: this._wgsl });
        }

        if (this._pipeline === null) {
            this._bindGroups = null;
            const size = getWorkgroupStorageSize(this._wgsl, this._constants);
            const limit = device.limits.maxComputeWorkgroupStorageSize;
            if (size > limit) {
                throw new Error(`${this._label} needs ${size} bytes of workgroup memory, the device allows ${limit}`);
            }
            this._pipeline = device.createComputePipeline({
                label: this._label,
                layout: "auto",
                compute: {
                    module: this._shaderModule,
                    entryPoint: this._entryPoint,
                    // booleans as numbers
                    constants: Object.fromEntries(
                        Object.entries(this._constants).map(([name, value]) => [name, Number(value)])
                    ),
                },
            });
        }

        // one bind group per row of the uniforms that have a row per dispatch and per buffer of the resources that have
        // a buffer per dispatch
        if (this._bindGroups === null) {
            const nEntries = new Set([
                ...[...this._uniformRows.values()].map(({ nRows }) => nRows).filter((n) => n > 1),
                ...[...this._resources.values()]
                    .filter(({ resource }) => Array.isArray(resource) && resource.length > 1)
                    .map(({ resource }) => resource.length),
            ]);
            if (nEntries.size > 1) {
                throw new Error(
                    "uniforms with a row per dispatch and resources with a buffer per dispatch must have the same " +
                        "number of rows and buffers"
                );
            }
            const layout = this._pipeline.getBindGroupLayout(0);
            this._bindGroups = Array.from({ length: nEntries.size === 0 ? 1 : [...nEntries][0] }, (_, entry) =>
                device.createBindGroup({ label: this._label, layout, entries: this._getBindings(entry) })
            );
        }
        return this._bindGroups;
    }

    /**
     * record the dispatch into a command encoder as one compute pass, so that several dispatches can be submitted
     * together. uniformEntry is the row of the uniforms that have a row per dispatch, and the buffer of the resources
     * that have a buffer per dispatch.
     */
    encode(encoder, nx, ny = 1, nz = 1, uniformEntry = 0) {
        const bindGroup = this._checkBindGroups()[uniformEntry];
        for (const { resource, clear } of this._resources.values()) {
            if (clear) {
                encoder.clearBuffer(resource);
            }
        }
        const pass = encoder.beginComputePass({ label: this._label });
        pass.setPipeline(this._pipeline);
        pass.setBindGroup(0, bindGroup);
        pass.dispatchWorkgroups(nx, ny, nz);
        pass.end();
    }

    /**
     * record the dispatch into a compute pass that the caller begins and ends, for kernels of many dispatches: a
     * compute pass per dispatch costs more to record. Without the clears of encode.
     */
    encodeInPass(computePass, nx, ny = 1, nz = 1, uniformEntry = 0) {
        const bindGroup = this._checkBindGroups()[uniformEntry];
        computePass.setPipeline(this._pipeline);
        computePass.setBindGroup(0, bindGroup);
        computePass.dispatchWorkgroups(nx, ny, nz);
    }
}

/**
 * GEMM's split of k for out [m, n]: nSplits, or as many as give about targetWorkgroups workgroups of 128 x 128, of at
 * least 256 columns each. Returns the number of splits and the columns per split, a multiple of 32
 */
export function computeSplitK(m, n, k, targetWorkgroups = 512, nSplits = null) {
    const tiles = Math.ceil(m / 128) * Math.ceil(n / 128);
    let splits = nSplits ?? Math.floor(targetWorkgroups / tiles);
    splits = Math.min(Math.max(1, splits), Math.max(1, Math.floor(k / 256)));
    const kPerSplit = roundUp(Math.ceil(k / splits), 32);
    return [Math.ceil(k / kPerSplit), kPerSplit];
}

/**
 * out = a @ b^T with gemm_nt.wgsl, a is [m, k] and b is [n, k], both row-major. Split-K is chosen to reach
 * targetWorkgroups, or nSplits if given (shorter sums in each split, for accuracy), gemm_nt_reduce sums the partial
 * products of the splits. With accumulateSplits the splits are dispatched one after another and each adds its partial
 * product into out, the same additions in the same order, without the buffer of partial products.
 */
export class GEMM {
    constructor(label, { targetWorkgroups = 512, nSplits = null, accumulateSplits = false } = {}) {
        this._targetWorkgroups = targetWorkgroups;
        this._nSplits = nSplits;
        this._accumulateSplits = accumulateSplits;

        this._gemm = loadShader("gemm_nt.wgsl", { entryPoint: "gemm_nt", label: `gemm_nt ${label}` });
        this._gemm.setConstant("accumulate", accumulateSplits);
        this._reduce = loadShader("gemm_nt.wgsl", { entryPoint: "gemm_nt_reduce", label: `gemm_nt_reduce ${label}` });
        // the k of a chunk in workgroup memory, for both entry points of the module
        const tileK = getFittingConstant("gemm_nt.wgsl", {}, "tile_k", [32, 16, 8]);
        this._gemm.setConstant("tile_k", tileK);
        this._reduce.setConstant("tile_k", tileK);

        // partial products of the splits
        this._partial = null;
        this._gemmGrid = null;
        this._nDispatches = 1;
        this._reduceGrid = null;
    }

    /** n and k must be multiples of 4 */
    setArguments(a, b, out, m, n, k) {
        const [nSplits, kPerSplit] = computeSplitK(m, n, k, this._targetWorkgroups, this._nSplits);

        // consecutive workgroups use the same tile of the larger operand, so that each of its tiles is read from
        // memory once instead of once per workgroup
        const mFastest = n > m;

        // M, N, K, lda, ldb, ldc, k_per_split, n_splits, m_fastest, first_split: one row, or with accumulateSplits one
        // row per split and dispatch
        this._nDispatches = this._accumulateSplits ? nSplits : 1;
        const params = Array.from(
            { length: this._nDispatches },
            (_, split) => new Uint32Array([m, n, k, k, k, n, kPerSplit, nSplits, Number(mFastest), split])
        );
        this._gemm.setUniform(4, params);

        this._gemm.setResource(0, a);
        this._gemm.setResource(1, b);
        const mTiles = Math.ceil(m / 128);
        const nTiles = Math.ceil(n / 128);
        const nZ = this._accumulateSplits ? 1 : nSplits;
        this._gemmGrid = mFastest ? [mTiles, nTiles, nZ] : [nTiles, mTiles, nZ];

        if (nSplits === 1 || this._accumulateSplits) {
            this._gemm.setResource(2, out);
            this._reduceGrid = null;
            return;
        }

        this._partial = checkBufferSize(this._partial, 4 * nSplits * m * n);
        this._gemm.setResource(2, this._partial);
        this._reduce.setUniform(4, params);
        this._reduce.setResource(2, this._partial);
        this._reduce.setResource(3, out);
        this._reduceGrid = [...dispatchGrid(Math.ceil(Math.floor((m * n) / 4) / 256)), 1];
    }

    encode(encoder) {
        for (let split = 0; split < this._nDispatches; split++) {
            this._gemm.encode(encoder, ...this._gemmGrid, split);
        }
        if (this._reduceGrid !== null) {
            this._reduce.encode(encoder, ...this._reduceGrid);
        }
    }

    /** frees the partial products now, instead of when they are collected; setArguments creates them again */
    destroy() {
        this._partial?.destroy();
        this._partial = null;
    }
}

/**
 * out = x @ x^T with gram.wgsl, x is [n_rows, n_cols] row-major, n_rows a multiple of 8 and n_cols a multiple of 4. The
 * columns are split as GEMM splits k and gemm_nt_reduce sums the partial products, so out is bitwise equal to GEMM's
 * with a = b = x, from about half the FMAs. For more rows than supports takes, use GEMM.
 */
export class Gram {
    constructor(label, { targetWorkgroups = 512 } = {}) {
        this._targetWorkgroups = targetWorkgroups;
        this._gram = loadShader("gram.wgsl", { label: `gram ${label}` });
        this._reduce = loadShader("gemm_nt.wgsl", { entryPoint: "gemm_nt_reduce", label: `gemm_nt_reduce ${label}` });
        this._reduce.setConstant("tile_k", getFittingConstant("gemm_nt.wgsl", {}, "tile_k", [32, 16, 8]));
        // partial products of the splits
        this._partial = null;
        this._gramGrid = null;
        this._reduceGrid = null;
    }

    /**
     * whether gram.wgsl takes nRows on the device: one invocation per tile of the upper triangle, at least nRows, at
     * most the device limit and gramMaxInvocations of the kernel config, and 2 * n_tiles slots of 33 vec4s in
     * workgroup memory. Up to 352 rows on the 780M
     */
    static supports(nRows) {
        let maxInvocations = device.limits.maxComputeInvocationsPerWorkgroup;
        if (getKernelConfig().gramMaxInvocations !== null) {
            maxInvocations = Math.min(maxInvocations, getKernelConfig().gramMaxInvocations);
        }
        return (
            Gram.getWorkgroupSize(nRows) <= maxInvocations &&
            2 * Math.floor(nRows / 8) * 33 * 16 <= device.limits.maxComputeWorkgroupStorageSize
        );
    }

    /**
     * the invocations of the workgroups of gram.wgsl for nRows rows: one per tile of the upper triangle, at least
     * nRows, a multiple of 64
     */
    static getWorkgroupSize(nRows) {
        const nTiles = Math.floor(nRows / 8);
        return Math.ceil(Math.max((nTiles * (nTiles + 1)) / 2, nRows) / 64) * 64;
    }

    setArguments(x, out, nRows, nCols) {
        const [nSplits, kPerSplit] = computeSplitK(nRows, nRows, nCols, this._targetWorkgroups);
        this._gramGrid = [nSplits, 1, 1];
        let partial = out;
        if (nSplits === 1) {
            this._reduceGrid = null;
        } else {
            this._partial = checkBufferSize(this._partial, 4 * nSplits * nRows * nRows);
            partial = this._partial;
            // gemm_nt's M, N, K, lda, ldb, ldc, k_per_split, n_splits, m_fastest, first_split
            this._reduce.setUniform(
                4,
                new Uint32Array([nRows, nRows, nCols, nCols, nCols, nRows, kPerSplit, nSplits, 0, 0])
            );
            this._reduce.setResource(2, partial);
            this._reduce.setResource(3, out);
            this._reduceGrid = [...dispatchGrid(Math.ceil((nRows * nRows) / 4 / 256)), 1];
        }
        setConstantsAndResources(
            this._gram,
            { n_rows: nRows, n_cols: nCols, cols_per_split: kPerSplit },
            { 0: x, 1: partial }
        );
    }

    encode(encoder) {
        this._gram.encode(encoder, ...this._gramGrid);
        if (this._reduceGrid !== null) {
            this._reduce.encode(encoder, ...this._reduceGrid);
        }
    }
}

/**
 * base of the computations of several kernels: their shaders, GEMMs and buffers by name, created when first used, the
 * command encoders they record into, and the small kernels they share
 */
export class GPUComputation {
    constructor() {
        this._shaders = new Map();
        this._gemms = new Map();
        this._grams = new Map();
        this._buffers = new Map();
    }

    /**
     * one shader object per kernel and key, so that sets of constants that alternate (e.g. for the sketch and the
     * rank of the background) do not recreate each other's pipelines; the kernel is the entry point name of name.wgsl,
     * or entryPoint if given
     */
    _shader(name, key = null, { reductions = false, random = false, entryPoint = null, fft = false } = {}) {
        const id = `${name}|${entryPoint}|${key}`;
        if (!this._shaders.has(id)) {
            this._shaders.set(id, loadShader(`${name}.wgsl`, { entryPoint, reductions, random, fft }));
        }
        return this._shaders.get(id);
    }

    _gemm(name, { targetWorkgroups = 512, nSplits = null, accumulateSplits = false } = {}) {
        if (!this._gemms.has(name)) {
            this._gemms.set(name, new GEMM(name, { targetWorkgroups, nSplits, accumulateSplits }));
        }
        return this._gemms.get(name);
    }

    /** one Gram per name and number of rows, whose constants they are, see _shader */
    _gram(name, nRows) {
        const id = `${name}|${nRows}`;
        if (!this._grams.has(id)) {
            this._grams.set(id, new Gram(name));
        }
        return this._grams.get(id);
    }

    _buffer(name, nbytes) {
        this._buffers.set(name, checkBufferSize(this._buffers.get(name), nbytes));
        return this._buffers.get(name);
    }

    /**
     * frees the buffers by name and the partial products of the GEMMs now, instead of when they are collected; they
     * are created again when used
     */
    destroy() {
        this._buffers.forEach((buffer) => buffer.destroy());
        this._buffers.clear();
        this._gemms.forEach((gemm) => gemm.destroy());
    }

    /** out = x - y[::yStride] over n entries, see x_sub_y.wgsl */
    _encodeXSubY(encoder, key, x, y, out, n, yStride) {
        const shader = this._shader("x_sub_y", key);
        setConstantsAndResources(shader, {}, { 0: x, 1: y, 2: out });
        shader.setUniform(3, new Uint32Array([n, yStride, 0, 0]));
        shader.encode(encoder, ...dispatchGrid(Math.ceil(n / 256)));
    }

    /** dst [nCols, dstStride] = src^T for src [nRows, nCols], see transpose.wgsl */
    _encodeTranspose(encoder, key, src, nRows, nCols, dst, dstStride) {
        const shader = this._shader("transpose", key);
        setConstantsAndResources(shader, { n_rows: nRows, n_cols: nCols, dst_stride: dstStride }, { 0: src, 1: dst });
        shader.encode(encoder, Math.ceil(nCols / 16), Math.ceil(nRows / 16));
    }

    /** out [nRows] = sums of the rows of x [nRows, stride] over the columns first:last, see row_sums.wgsl */
    _encodeRowSums(encoder, key, x, stride, first, last, out, nRows) {
        const shader = this._shader("row_sums", key, { reductions: true });
        setConstantsAndResources(shader, { x_stride4: stride / 4, first, last }, { 0: x, 1: out });
        shader.setUniform(2, new Uint32Array([nRows, 0, 0, 0]));
        shader.encode(encoder, ...dispatchGrid(nRows));
    }

    _newEncoder() {
        return device.createCommandEncoder();
    }

    /** submits encoder (submitCommands), with measure [kind, units] if given (see getSubmissionUnits) */
    _submit(encoder, measure = null) {
        submitCommands([encoder.finish()], measure);
    }

    /**
     * _submit, then a promise that resolves once at most MAX_SUBMISSIONS_IN_FLIGHT submissions are in flight
     * (waitForQueue), or null if no more are in flight already: the loops that submit much work await it when it is not
     * null, so that no submission waits seconds behind the others. Null, so that a loop that need not wait does not
     * yield to the event loop: the tuner records LocalCorrelationImage.compute into one encoder
     */
    _submitAndWait(encoder, measure = null, { poll = true } = {}) {
        this._submit(encoder, measure);
        return inFlight.length > MAX_SUBMISSIONS_IN_FLIGHT ? waitForQueue({ poll }) : null;
    }
}
