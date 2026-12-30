// The sums over the chunks of frames of the reads of OutOfCoreDemixer, as python/w_fastophys/out_of_core/_sums.py:
// addToSums adds the values that a read downloads for each chunk in the page, as the Python version adds large arrays
// on threads, each value once, so the sums are the same; GpuSums adds them on the GPU in float32 instead, and a read
// downloads them once.

import { checkBufferSize, dispatchGrid, loadShader, readBuffers, setConstantsAndResources } from "../core/gpu.js";

/**
 * numpy's np.add(sums, values, out=sums): values (float32) added to sums (float64). Only for float32 values, see
 * addFloat64ToSums: Firefox ran a loop that got both float32 and float64 arrays several times slower
 */
export function addToSums(sums, values) {
    for (let i = 0; i < sums.length; i++) {
        sums[i] += values[i];
    }
}

/** addToSums of float64 values */
export function addFloat64ToSums(sums, values) {
    for (let i = 0; i < sums.length; i++) {
        sums[i] += values[i];
    }
}

/**
 * Sums over the chunks of frames of a read on the GPU, in float32, in place of addToSums of the values that a read
 * downloads for each chunk: encodeAdd copies the values of a buffer of the first chunk of a read into the sum of its
 * name, and adds those of the next chunks (add_into.wgsl); read gives the sums of the read by name, float64 arrays,
 * from one readback. One object for each kind of read, whose next reads use its shaders and buffers again.
 */
export class GpuSums {
    constructor() {
        // by name: { sums, length, shader }, the buffer of the sum and its length, and the shader of the additions
        this._entries = new Map();
        // the names of the sums of the current read
        this._names = new Set();
    }

    /**
     * the first length values of the buffer values of a chunk into the sum of name, encoded into encoder after the
     * commands that write them: copied for the first chunk of a read (firstChunk), else added
     */
    encodeAdd(encoder, name, values, length, firstChunk) {
        let entry = this._entries.get(name);
        if (entry === undefined) {
            entry = { sums: null, length: 0, shader: loadShader("out_of_core/add_into.wgsl", { label: name }) };
            this._entries.set(name, entry);
        }
        if (firstChunk) {
            this._names.add(name);
            entry.sums = checkBufferSize(entry.sums, 4 * length);
            entry.length = length;
            if (length > 0) {
                encoder.copyBufferToBuffer(values, 0, entry.sums, 0, 4 * length);
            }
            return;
        }
        if (length > 0) {
            setConstantsAndResources(entry.shader, { n: length }, { 0: values, 1: entry.sums });
            entry.shader.encode(encoder, ...dispatchGrid(Math.ceil(length / 256)));
        }
    }

    /** the buffer of the sum of name of the current read on the GPU, [its length] values */
    getBuffer(name) {
        return this._entries.get(name).sums;
    }

    /**
     * the sums of names of the current read, by default all of them, by name: float64 arrays, read back once. The next
     * encodeAdd of a first chunk starts a new read; the sums stay in their buffers until then (getBuffer)
     */
    async read(names = [...this._names]) {
        this._names.clear();
        const entries = names.map((name) => this._entries.get(name));
        const values = await readBuffers(entries.map(({ sums, length }) => [sums, Float32Array, length]));
        return Object.fromEntries(names.map((name, i) => [name, Float64Array.from(values[i])]));
    }

    /** frees the buffers of the sums now */
    destroy() {
        this._entries.forEach((entry) => entry.sums?.destroy());
        this._entries.clear();
        this._names.clear();
    }
}
