// The kernel files of the kernel tests (python/tests/kernels/store.py) in the browser, for the kernel test and the
// viewer: the device, a kernel file that capture_worker.js reads, the WGSL of a kernel as replay.py composes it, a run
// of the dispatch of a kernel file alone on the device of gpu.js, and the comparison of its outputs with the expected
// ones.

import { ComputeShader, getDevice, readBuffer, roundUp, setDevice, writeBuffer } from "../../src/core/gpu.js";
import { ringWgsl } from "../../src/demix/background.js";

// the bytes of a texel of each format of the storage textures (store.TEXEL_FORMATS)
const TEXEL_BYTES = { r32float: 4, r32uint: 4, rgba8unorm: 4, rgba16float: 8, rgba32float: 16 };
// the largest difference of floats from the expected values, relative to the largest magnitude of the expected values,
// for a kernel without the attribute "tolerance" (write_views.py): the float32 rounding of a run, which differs
// between devices (replay.RELATIVE_TOLERANCE)
export const RELATIVE_TOLERANCE = 1e-4;
// the fraction of the values of a binding that may differ beyond the tolerance: the rounding of a device can move a
// maximum to another of nearly equal values, or round a value near a half integer the other way
// (replay.DIFFERING_FRACTION)
const DIFFERING_FRACTION = 1e-3;

/**
 * the device of the adapter of powerPreference with all of its limits and features, as createDevice of main.js, set as
 * the device of gpu.js. Returns the adapter and the device
 */
export async function createDevice(powerPreference) {
    const adapter = await navigator.gpu?.requestAdapter({ powerPreference });
    if (adapter == null) {
        throw new Error(`no WebGPU adapter for ${powerPreference}`);
    }
    const requiredLimits = {};
    for (const name in adapter.limits) {
        requiredLimits[name] = adapter.limits[name];
    }
    const device = await adapter.requestDevice({ requiredLimits, requiredFeatures: [...adapter.features] });
    device.addEventListener("uncapturederror", (event) => console.error(event.error.message));
    setDevice(device);
    return { adapter, device };
}

/** a kernel file of the kernel tests, read by a capture_worker.js of its own */
export class KernelFile {
    constructor(file) {
        this._file = file;
        this._worker = new Worker(new URL("./capture_worker.js", import.meta.url), { type: "module" });
        this._requests = new Map();
        this._nextId = 0;
        this._worker.onmessage = ({ data }) => {
            const { resolve, reject } = this._requests.get(data.id);
            this._requests.delete(data.id);
            if (data.error !== undefined) {
                reject(new Error(data.error));
            } else {
                resolve(data);
            }
        };
    }

    _request(type, message = {}) {
        const id = this._nextId++;
        return new Promise((resolve, reject) => {
            this._requests.set(id, { resolve, reject });
            this._worker.postMessage({ id, type, ...message });
        });
    }

    /** the kernels of the file, [{ name, attrs, dispatches }], see capture_worker.js */
    async open() {
        return (await this._request("open", { file: this._file })).kernels;
    }

    /** a dispatch of kernel, { attrs, bindings }, with the values before and after of each binding if arrays */
    async readDispatch(kernel, dispatch, { arrays = true } = {}) {
        const { attrs, bindings } = await this._request("read", { kernel, dispatch, arrays });
        return { attrs, bindings };
    }

    /** ends the worker */
    close() {
        this._worker.terminate();
    }
}

const sources = new Map();

/** the text of a file of the composition of a kernel: a file of kernels/, or a path from the root of the repository */
async function fetchSource(name) {
    if (!sources.has(name)) {
        const path = name.includes("/") ? name : `kernels/${name}`;
        const response = await fetch(new URL(`../../../${path}`, import.meta.url), { cache: "no-cache" });
        if (!response.ok) {
            throw new Error(`could not load ${path}: ${response.status}`);
        }
        sources.set(name, await response.text());
    }
    return sources.get(name);
}

/**
 * the WGSL of a kernel from the current files, as replay.compose: the files of its composition, or for a generated
 * kernel its stored code, else the ring generator of background.js with the arguments of ring_wgsl. The stored code
 * first: the ring kernel of ringWgsl has an override image_stride that ring_wgsl of the Python version, whose
 * dispatches the kernel files hold, does not have
 */
export async function composeWgsl(kernel) {
    if (kernel.file !== "generated") {
        return (await Promise.all(JSON.parse(kernel.composition).map(fetchSource))).join("");
    }
    const generator = JSON.parse(kernel.generator ?? "{}");
    if (kernel.wgsl === undefined && generator.function === "ring_wgsl") {
        return ringWgsl(generator.radius, generator.tile);
    }
    return kernel.wgsl;
}

/** whether a kernel of the WGSL code wgsl needs the subgroups feature, which the device may not have */
export function needsSubgroups(wgsl) {
    const code = wgsl.replace(/\/\/.*/g, "");
    return /\bsubgroup(_size|_invocation_id|Add|Max|Min|Broadcast\w*|Shuffle\w*|Ballot|All|Any)\b/.test(code);
}

/** the texels of a texture, flat, without the padding of the rows of a copy */
async function readTexture(texture, format) {
    const device = getDevice();
    const { width, height, depthOrArrayLayers: layers } = texture;
    const rowBytes = width * TEXEL_BYTES[format];
    const bytesPerRow = roundUp(rowBytes, 256);
    const copy = device.createBuffer({
        size: bytesPerRow * height * layers,
        usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.COPY_SRC,
    });
    const encoder = device.createCommandEncoder();
    encoder.copyTextureToBuffer(
        { texture },
        { buffer: copy, bytesPerRow, rowsPerImage: height },
        [width, height, layers]
    );
    device.queue.submit([encoder.finish()]);
    const data = await readBuffer(copy, Uint8Array, copy.size);
    copy.destroy();
    const texels = new Uint8Array(rowBytes * height * layers);
    for (let row = 0; row < height * layers; row++) {
        texels.set(data.subarray(row * bytesPerRow, row * bytesPerRow + rowBytes), row * rowBytes);
    }
    return texels;
}

/**
 * the bytes of the writable bindings of the dispatch of a kernel file after a run of the kernel alone, as
 * replay.replay: the composed kernel with the override constants of the file, on buffers that hold the values before
 * the dispatch (a uniform its row, an alias the buffer of its lower binding), with the grid of the file. Returns a Map
 * from binding index to bytes; throws the WebGPU errors of the run
 */
export async function replayDispatch(kernel, dispatch) {
    const device = getDevice();
    const wgsl = await composeWgsl(kernel);
    const shader = new ComputeShader(wgsl, { entryPoint: kernel.entry_point, label: kernel.label });
    for (const [name, value] of Object.entries(JSON.parse(dispatch.attrs.constants))) {
        shader.setConstant(name, value);
    }
    const resources = new Map();
    device.pushErrorScope("out-of-memory");
    device.pushErrorScope("validation");
    let scopes = 2;
    try {
        for (const { index, attrs, before } of dispatch.bindings) {
            if (attrs.alias !== undefined) {
                shader.setResource(index, resources.get(attrs.alias));
            } else if (attrs.kind === "uniform") {
                shader.setUniform(index, before);
                resources.set(index, shader._resources.get(index).resource);
            } else if (attrs.kind === "storage texture") {
                const usage = GPUTextureUsage.STORAGE_BINDING | GPUTextureUsage.COPY_SRC | GPUTextureUsage.COPY_DST;
                resources.set(index, device.createTexture({ size: attrs.texture_size, format: attrs.format, usage }));
                shader.setResource(index, resources.get(index));
            } else {
                const usage = GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST | GPUBufferUsage.COPY_SRC;
                const buffer = device.createBuffer({ size: attrs.nbytes, usage });
                if (before !== null) {
                    writeBuffer(buffer, before);
                }
                resources.set(index, buffer);
                shader.setResource(index, buffer, { clear: Boolean(attrs.clear) });
            }
        }
        const encoder = device.createCommandEncoder();
        shader.encode(encoder, ...dispatch.attrs.grid);
        device.queue.submit([encoder.finish()]);
        const errors = [];
        for (; scopes > 0; scopes--) {
            errors.push(await device.popErrorScope());
        }
        if (errors.some((error) => error !== null)) {
            throw new Error(errors.filter((error) => error !== null).map((error) => error.message).join("; "));
        }

        const outputs = new Map();
        for (const { index, attrs } of dispatch.bindings) {
            const resource = resources.get(attrs.alias ?? index);
            if (attrs.kind === "storage texture") {
                outputs.set(index, await readTexture(resource, attrs.format));
            } else if (attrs.kind === "storage") {
                outputs.set(index, await readBuffer(resource, Uint8Array, attrs.nbytes));
            }
        }
        return outputs;
    } finally {
        // the scopes of a run that threw before the submit
        for (; scopes > 0; scopes--) {
            await device.popErrorScope();
        }
        resources.forEach((resource) => resource.destroy());
    }
}

/**
 * the comparison of values with the expected values, typed arrays of the same type, as replay.compare: { within,
 * relative, differing, at, value, expected, scale }. Integers by their values, floats by their differences, at most
 * tolerance times scale, the largest magnitude of the finite expected values; a value whose finiteness differs from
 * that of its expected value differs. within: at most DIFFERING_FRACTION of the values differ. relative: the largest
 * difference relative to scale, at the index at. -0 and 0 are the same value
 */
function compareArrays(values, expected, tolerance) {
    const floats = expected instanceof Float32Array;
    let scale = 0;
    for (const value of expected) {
        if (Number.isFinite(value)) {
            scale = Math.max(scale, Math.abs(value));
        }
    }
    let [relative, at, differing] = [0, -1, 0];
    for (let i = 0; i < expected.length; i++) {
        const [value, target] = [Number(values[i]), Number(expected[i])];
        if (value === target || (Number.isNaN(value) && Number.isNaN(target))) {
            continue;
        }
        const finite = Number.isFinite(value) && Number.isFinite(target);
        const ratio = finite ? Math.abs(value - target) / scale : Infinity;
        // a float whose expected value is not finite, as replay.compare: only its finiteness counts
        if (floats && !Number.isFinite(target) && !Number.isFinite(value)) {
            continue;
        }
        if (!floats || !finite || ratio > tolerance) {
            differing += 1;
        }
        if (at < 0 || ratio > relative) {
            [relative, at] = [ratio, i];
        }
    }
    const within = differing <= DIFFERING_FRACTION * expected.length;
    return { within, relative, differing, at, value: Number(values[at]), expected: Number(expected[at]), scale };
}

/**
 * the comparison of the bytes of a binding after a run with its expected values, a typed array of their type, as
 * replay.compare_outputs: compareArrays with tolerance, and 32-bit integers also as float32, for the float32 values
 * that a kernel writes into an array<u32> with bitcast
 */
export function compareValues(bytes, expected, tolerance = RELATIVE_TOLERANCE) {
    const values = new expected.constructor(bytes.slice(0, expected.byteLength).buffer);
    const comparison = compareArrays(values, expected, tolerance);
    if (comparison.within || !(expected instanceof Int32Array || expected instanceof Uint32Array)) {
        return comparison;
    }
    const asFloats = (array) => new Float32Array(array.buffer, array.byteOffset, array.length);
    const floats = compareArrays(asFloats(values), asFloats(expected), tolerance);
    return floats.within ? floats : comparison;
}
