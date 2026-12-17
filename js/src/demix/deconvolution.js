// SPDX-License-Identifier: GPL-3.0-only
// Part of the deconvolution, a port of oasis 0.3.2 by Johannes Friedrich, under the GPL-3.0: see NOTICE.
//
// oasis's deconvolve with its defaults (oasis 0.3.2) for the traces of the signals of a demixing: with an AR(1) process
// on the GPU (trace_noise.wgsl, trace_decay.wgsl and oasis_ar1.wgsl), with an AR(2) process in float64 by the WASM
// module of the Rust crate js/oasis in Web Workers (oasis_worker.js). No Python version.

import {
    GPUComputation,
    createEmptyBuffer,
    getDevice,
    getSubmissionUnits,
    readBuffer,
    readBuffers,
    setConstantsAndResources,
    writeBuffer,
} from "../core/gpu.js";

export const DECONVOLUTION_SHADERS = ["oasis_ar1.wgsl", "reductions.wgsl", "trace_decay.wgsl", "trace_noise.wgsl"];

// scipy's welch: segments of at most 256 frames
const MAX_SEGMENT_LENGTH = 256;
// the frames of a workgroup of frame_sums and lag_sums of trace_decay.wgsl, of the radix select of oasis_ar1.wgsl, and
// of its other kernels of the frames
const DECAY_BLOCK_FRAMES = 1024;
const SELECT_FRAMES = 1024;
const BLOCK_FRAMES = 256;
// the lags of the autocovariance of trace_decay.wgsl
const N_LAGS = 12;
// the invocations of a workgroup of decay_estimate, and of the kernels of oasis_ar1.wgsl with an invocation per signal
const DECAY_WG_SIZE = 64;
const SIGNAL_WG_SIZE = 32;
// the most bytes of the pools of a group of signals, 16 bytes per frame of each signal
const MAX_POOL_BYTES = 2 ** 28;
// the most signals of a group: the kernels of the frames have one workgroup per signal in y
const MAX_GROUP_SIGNALS = 65535;
// the words of the State of a signal in oasis_ar1.wgsl, and those of its pools and of its flag of the updates
const STATE_WORDS = 16;
const STATE_COUNT = 9;
const STATE_WORKING = 12;
// oasis's max_iter: the most updates of b and lam
const MAX_ITERATIONS = 5;
// the standard deviation of the normal deviate that oasis's estimate_time_constant adds to a root of g out of range
const ROOT_DEVIATION = 0.01;
// the WASM module of the AR(2) deconvolution (build_oasis.mjs), the most Web Workers that run it, the traces of a batch
// of a worker, and the most bytes of the traces that one readback copies from the GPU
const OASIS_URL = new URL("../../vendor/oasis.wasm", import.meta.url);
const MAX_WORKERS = 8;
const BATCH_TRACES = 16;
const MAX_READ_BYTES = 2 ** 26;
// the passes of the radix select, 8 bits each
const SELECT_PASSES = 4;

// the buffer at each binding of each kernel, by file and entry point: "group" is the uniform of the group of signals
// and of the chunk, "pass" the uniform of the pass of the radix select
const BINDINGS = {
    trace_noise: {
        noise_segments: { 0: "traces", 1: "tables", 2: "power", 4: "group" },
        noise_totals: { 2: "power", 3: "noise", 4: "group" },
    },
    trace_decay: {
        frame_sums: { 0: "traces", 1: "sums", 5: "group" },
        lag_sums: { 0: "traces", 1: "sums", 2: "products", 5: "group" },
        decay_estimate: { 2: "products", 3: "noise", 4: "decay", 5: "group", 6: "deviates" },
    },
    oasis_ar1: {
        select_counts: { 0: "traces", 1: "state", 3: "histogram", 12: "group", 13: "pass" },
        select_digit: { 1: "state", 3: "histogram", 13: "pass" },
        select_next: { 0: "traces", 1: "state", 4: "above", 12: "group" },
        initial_baseline: { 1: "state", 4: "above", 6: "decay", 7: "noise", 12: "group" },
        merge_frames: { 0: "traces", 1: "state", 2: "pools", 12: "group" },
        merge_pools: { 1: "state", 2: "pools", 12: "group" },
        residual_sums: { 0: "traces", 1: "state", 2: "pools", 5: "partials", 12: "group" },
        fit_sums: { 0: "traces", 1: "state", 2: "pools", 5: "partials", 12: "group" },
        shift_sums: { 0: "traces", 1: "state", 2: "pools", 5: "partials", 12: "group" },
        update_baseline: { 1: "state", 2: "pools", 5: "partials" },
        check_fit: { 1: "state", 5: "partials" },
        update_shift: { 1: "state", 5: "partials" },
        outputs: { 1: "state", 2: "pools", 8: "calcium", 9: "spikes", 10: "baseline", 11: "lam", 12: "group" },
    },
};

/**
 * scipy's welch with its defaults for traces of nFrames frames, as oasis's GetSn calls it: the length of the segments,
 * the frames from one segment to the next, the segments, the bins of the frequencies above 0.25 and below 0.5 of the
 * frame rate (from firstBin on, nBins) as scipy compares their frequencies, the periodic Hann window, and the sum of
 * the squares of the window
 */
export function getWelchSegments(nFrames) {
    const length = Math.min(MAX_SEGMENT_LENGTH, nFrames);
    const step = length - Math.floor(length / 2);
    const nSegments = Math.floor((nFrames - length) / step) + 1;
    // scipy's rfftfreq: the frequency of bin k is k * (1 / length)
    const bins = [];
    for (let k = 0; k <= Math.floor(length / 2); k++) {
        const frequency = k * (1 / length);
        if (frequency > 0.25 && frequency < 0.5) {
            bins.push(k);
        }
    }
    // scipy's get_window("hann", length): 0.5 + 0.5 cos of the first length values of numpy's linspace(-pi, pi,
    // length + 1)
    const angleStep = (2 * Math.PI) / length;
    const window = Array.from({ length }, (_, n) => 0.5 + 0.5 * Math.cos(n * angleStep - Math.PI));
    const windowPower = window.reduce((sum, value) => sum + value * value, 0);
    return { length, step, nSegments, firstBin: bins[0], nBins: bins.length, window, windowPower };
}

/**
 * n normal deviates of standard deviation sd, without a seed, as numpy's np.random.normal draws them: the Box-Muller
 * transform of Math.random
 */
function getNormalDeviates(n, sd) {
    const draw = () => Math.sqrt(-2 * Math.log(1 - Math.random())) * Math.cos(2 * Math.PI * Math.random());
    return Float64Array.from({ length: n }, () => sd * draw());
}

/** the reply of worker to message with transfer, the next message that it posts; an error of the worker rejects it */
function requestWorker(worker, message, transfer) {
    return new Promise((resolve, reject) => {
        worker.onmessage = ({ data }) => resolve(data);
        worker.onerror = (event) => reject(new Error(event.message || "the worker of the AR(2) deconvolution failed"));
        worker.postMessage(message, transfer);
    });
}

/**
 * numpy's virtual index of the 15th percentile of nFrames values with linear interpolation (nanpercentile), oasis's
 * first baseline: the rank of the lower value and the fraction toward the value of the next rank
 */
export function getPercentileIndex(nFrames) {
    const index = (nFrames - 1) * (15 / 100);
    const rank = Math.floor(index);
    return { rank, fraction: index - rank };
}

/**
 * oasis's deconvolve with its defaults: for the trace y of each signal, the spikes s >= 0 and the calcium c of an AR(1)
 * process, c[t] = g c[t - 1] + s[t], and the baseline b >= 0, with |y - b - c|^2 = sn^2 n_frames and the least sum of
 * s: constrained_oasisAR1 with penalty 1, optimize_b and b_nonneg, and at most 5 updates of b and of the Lagrange
 * multiplier lam. sn is GetSn's noise of the trace. g is estimate_time_constant's for p = 1 with the fudge factor 0.98,
 * a g above 1 or below 0 replaced with 0.95 or 0.15 plus a normal deviate of standard deviation 0.01 without a seed, or
 * tau_to_ar1's exp(-1 / (decay time x frame rate)) for a given decay time. The signals run in groups whose pools fit
 * MAX_POOL_BYTES, and merge_frames and merge_pools in submissions whose results do not depend on their sizes
 * (getSubmissionUnits). With an AR(2) process, c[t] = g0 c[t - 1] + g1 c[t - 2] + s[t], oasis's deconvolve runs
 * constrained_onnlsAR2, in float64 by the WASM module of js/oasis in Web Workers: its NNLS needs float64. The outputs
 * stay on the GPU: calcium and spikes [n_signals, n_frames_padded], 0 at the padded frames; b, g, sn and lam of each
 * signal are on the CPU (parameters), g [n_signals] for AR(1) and [n_signals, 2] for AR(2).
 */
export class Deconvolver extends GPUComputation {
    constructor(nSignals, nFrames, nFramesPadded) {
        super();
        const { limits } = getDevice();
        const poolBytes = Math.min(MAX_POOL_BYTES, limits.maxStorageBufferBindingSize, limits.maxBufferSize);
        if (16 * nFrames > poolBytes) {
            throw new Error(`the deconvolution of ${nFrames} frames needs buffers of more than ${poolBytes} bytes`);
        }
        this._nSignals = nSignals;
        this._nFrames = nFrames;
        this._nFramesPadded = nFramesPadded;
        this._groupSize = Math.max(1, Math.min(nSignals, MAX_GROUP_SIGNALS, Math.floor(poolBytes / (16 * nFrames))));
        this._nBlocks = Math.ceil(nFrames / BLOCK_FRAMES);
        this._nDecayBlocks = Math.ceil(nFrames / DECAY_BLOCK_FRAMES);
        this._nSelectBlocks = Math.ceil(nFrames / SELECT_FRAMES);
        this._welch = getWelchSegments(nFrames);
        this.calcium = createEmptyBuffer(4 * nSignals * nFramesPadded);
        this.spikes = createEmptyBuffer(4 * nSignals * nFramesPadded);
        // b, g, sn and lam of each signal
        this._parameterBuffers = {
            baseline: createEmptyBuffer(4 * nSignals),
            decay: createEmptyBuffer(4 * nSignals),
            noise: createEmptyBuffer(4 * nSignals),
            lam: createEmptyBuffer(4 * nSignals),
        };
        this.parameters = null;
        // the order of the AR process of the last deconvolve
        this._order = 1;
        // the first signal and the signals of the group that runs
        this._group = [0, 0];
    }

    get nSignals() {
        return this._nSignals;
    }

    /**
     * The deconvolution of traces [n_signals, n_frames_padded], a storage buffer, with an AR process of order 1 or 2:
     * with g of decayTime in s at frameRate, and for order 2 of riseTime too (oasis's tau_d and tau_r), or with g
     * estimated for a decayTime of null. onProgress(done, total) after each wait for the GPU or for a batch of AR(2),
     * done of total signals: an exception that it throws stops the deconvolution.
     */
    async deconvolve(
        traces,
        { order = 1, decayTime = null, riseTime = null, frameRate = null, onProgress = () => {} } = {}
    ) {
        this._order = order;
        if (order === 2) {
            await this._deconvolveAr2(traces, decayTime, riseTime, frameRate, onProgress);
            return;
        }
        const n = this._nSignals;
        const estimate = decayTime === null;
        if (!estimate) {
            writeBuffer(this._parameterBuffers.decay, new Float32Array(n).fill(Math.exp(-1 / (decayTime * frameRate))));
        }
        this._setUp(traces);
        // the stages of a group for the progress: the estimates and merge_frames, the sums, and the updates
        const nStages = 2 + MAX_ITERATIONS;
        for (let first = 0; first < n; first += this._groupSize) {
            const nGroup = Math.min(this._groupSize, n - first);
            this._setGroup(first, nGroup);
            await this._send(this._encodeEstimates(estimate));
            await this._mergeChunks("merge_frames", this._nFrames);
            onProgress(first + nGroup / nStages, n);
            let { maxCount, working } = await this._checkFit();
            onProgress(first + (2 * nGroup) / nStages, n);
            for (let iteration = 0; iteration < MAX_ITERATIONS && working; iteration++) {
                const encoder = this._newEncoder();
                this._encodeSums(encoder, "shift_sums", "update_shift");
                await this._send(encoder);
                await this._mergeChunks("merge_pools", maxCount);
                ({ maxCount, working } = await this._checkFit());
                onProgress(first + ((3 + iteration) * nGroup) / nStages, n);
            }
            const encoder = this._newEncoder();
            this._kernel("oasis_ar1", "outputs").encode(encoder, Math.ceil(this._nFramesPadded / BLOCK_FRAMES), nGroup);
            await this._send(encoder);
            onProgress(first + nGroup, n);
        }
        const { baseline, decay, noise, lam } = this._parameterBuffers;
        const reads = [baseline, decay, noise, lam].map((buffer) => [buffer, Float32Array, n]);
        const [b, g, sn, multipliers] = await readBuffers(reads);
        this.parameters = { b, g, sn, lam: multipliers };
        // the buffers of the groups
        super.destroy();
    }

    /**
     * the results for the HDF5 file, as oasis's deconvolve gives them for each trace, with GetSn's sn, each { values,
     * shape }: c and s [n_frames, n_signals], as temporal_demixed of DemixingResults, g [n_signals] for AR(1) and
     * [n_signals, 2] for AR(2), and b, sn and lam [n_signals]
     */
    async getResults() {
        const n = this._nSignals;
        const { b, g, sn, lam } = this.parameters;
        return {
            c: { values: await this._readTraces(this.calcium), shape: [this._nFrames, n] },
            s: { values: await this._readTraces(this.spikes), shape: [this._nFrames, n] },
            b: { values: b, shape: [n] },
            g: { values: g, shape: this._order === 2 ? [n, 2] : [n] },
            sn: { values: sn, shape: [n] },
            lam: { values: lam, shape: [n] },
        };
    }

    /**
     * The AR(2) deconvolution of traces in Web Workers (oasis_worker.js), each with the compiled WASM module: the
     * traces read back in parts of at most MAX_READ_BYTES, in batches of BATCH_TRACES traces, the next batch to the
     * first idle worker, the calcium and the spikes of each batch written into their buffers, b, g, sn and lam into
     * parameters. Each trace takes 2 normal deviates for the roots of g out of range of an estimate.
     */
    async _deconvolveAr2(traces, decayTime, riseTime, frameRate, onProgress) {
        const [n, nFrames, nFramesPadded] = [this._nSignals, this._nFrames, this._nFramesPadded];
        const module = await WebAssembly.compile(await (await fetch(OASIS_URL, { cache: "no-cache" })).arrayBuffer());
        const nWorkers = Math.min(MAX_WORKERS, Math.max(1, (navigator.hardwareConcurrency ?? 2) - 1));
        const workers = Array.from(
            { length: Math.min(nWorkers, Math.ceil(n / BATCH_TRACES)) },
            () => new Worker(new URL("./oasis_worker.js", import.meta.url), { type: "module" })
        );
        const times = { tauD: decayTime ?? 0, tauR: riseTime ?? 0, frameRate: frameRate ?? 0 };
        const deviates = decayTime === null ? getNormalDeviates(2 * n, ROOT_DEVIATION) : new Float64Array(2 * n);
        const parameters = new Float64Array(5 * n);
        let done = 0;
        let stopped = false;
        try {
            for (const worker of workers) {
                worker.postMessage({ module });
            }
            const partSignals = Math.max(1, Math.floor(MAX_READ_BYTES / (4 * nFramesPadded)));
            for (let part = 0; part < n; part += partSignals) {
                const partCount = Math.min(partSignals, n - part);
                const padded = await readBuffer(traces, Float32Array, partCount * nFramesPadded, {
                    offset: 4 * part * nFramesPadded,
                });
                const batches = [];
                for (let start = 0; start < partCount; start += BATCH_TRACES) {
                    batches.push([part + start, Math.min(BATCH_TRACES, partCount - start)]);
                }
                // each worker takes the next batch until none is left
                let next = 0;
                const runWorker = async (worker) => {
                    while (next < batches.length && !stopped) {
                        const [first, count] = batches[next++];
                        const batch = new Float32Array(count * nFrames);
                        for (let i = 0; i < count; i++) {
                            const row = (first - part + i) * nFramesPadded;
                            batch.set(padded.subarray(row, row + nFrames), i * nFrames);
                        }
                        const message = {
                            traces: batch,
                            nFrames,
                            nFramesPadded,
                            ...times,
                            deviates: deviates.subarray(2 * first, 2 * (first + count)),
                        };
                        const reply = await requestWorker(worker, message, [batch.buffer]);
                        if (reply.error !== undefined) {
                            throw new Error(`the deconvolution of signal ${first + reply.trace}: ${reply.error}`);
                        }
                        writeBuffer(this.calcium, reply.calcium, 4 * first * nFramesPadded);
                        writeBuffer(this.spikes, reply.spikes, 4 * first * nFramesPadded);
                        parameters.set(reply.parameters, 5 * first);
                        done += count;
                        onProgress(done, n);
                    }
                };
                await Promise.all(workers.map(runWorker));
            }
        } catch (error) {
            stopped = true;
            throw error;
        } finally {
            for (const worker of workers) {
                worker.terminate();
            }
        }
        const column = (j) => Float32Array.from({ length: n }, (_, i) => parameters[5 * i + j]);
        const g = Float32Array.from({ length: 2 * n }, (_, e) => parameters[5 * (e >> 1) + 1 + (e & 1)]);
        this.parameters = { b: column(0), g, sn: column(3), lam: column(4) };
    }

    /** frees the GPU memory of the outputs and of the groups now, instead of when they are collected */
    destroy() {
        super.destroy();
        for (const buffer of [this.calcium, this.spikes, ...Object.values(this._parameterBuffers)]) {
            buffer.destroy();
        }
    }

    /** the shader of an entry point of a file of BINDINGS */
    _kernel(file, entryPoint) {
        return this._shader(file, null, { reductions: true, entryPoint });
    }

    /**
     * the constants and the buffers of all kernels, the buffers of the groups for a group of _groupSize signals, and
     * the uniform of the passes of the radix select
     */
    _setUp(traces) {
        const [groupSize, nFrames, nFramesPadded] = [this._groupSize, this._nFrames, this._nFramesPadded];
        const welch = this._welch;
        // the window, then cos and sin of 2 pi j / length for each j
        const tables = new Float32Array(3 * welch.length);
        tables.set(welch.window);
        for (let j = 0; j < welch.length; j++) {
            const angle = (2 * Math.PI * j) / welch.length;
            tables[welch.length + 2 * j] = Math.cos(angle);
            tables[welch.length + 2 * j + 1] = Math.sin(angle);
        }
        const buffers = {
            traces,
            tables: this._buffer("tables", tables.byteLength),
            power: this._buffer("power", 4 * groupSize * welch.nSegments),
            sums: this._buffer("sums", 4 * groupSize * this._nDecayBlocks),
            products: this._buffer("products", 4 * groupSize * this._nDecayBlocks * N_LAGS),
            deviates: this._buffer("deviates", 4 * groupSize),
            state: this._buffer("state", 4 * STATE_WORDS * groupSize),
            pools: this._buffer("pools", 16 * groupSize * nFrames),
            histogram: this._buffer("histogram", 4 * 256 * groupSize),
            above: this._buffer("above", 4 * groupSize),
            partials: this._buffer("partials", 4 * 3 * groupSize * this._nBlocks),
            calcium: this.calcium,
            spikes: this.spikes,
            ...this._parameterBuffers,
        };
        writeBuffer(buffers.tables, tables);
        const { rank, fraction } = getPercentileIndex(nFrames);
        const constants = {
            trace_noise: {
                n_frames_padded: nFramesPadded,
                segment_length: welch.length,
                segment_step: welch.step,
                n_segments: welch.nSegments,
                first_bin: welch.firstBin,
                n_bins: welch.nBins,
                power_scale: 1 / (welch.nBins * welch.nSegments * welch.windowPower),
            },
            trace_decay: { n_frames: nFrames, n_frames_padded: nFramesPadded, n_blocks: this._nDecayBlocks },
            oasis_ar1: {
                n_frames: nFrames,
                n_frames_padded: nFramesPadded,
                n_blocks: this._nBlocks,
                percentile_rank: rank,
                percentile_fraction: fraction,
            },
        };
        const passes = Array.from({ length: SELECT_PASSES }, (_, pass) => new Uint32Array([pass, 0, 0, 0]));
        for (const [file, entryPoints] of Object.entries(BINDINGS)) {
            for (const [entryPoint, bindings] of Object.entries(entryPoints)) {
                const resources = {};
                const shader = this._kernel(file, entryPoint);
                for (const [index, name] of Object.entries(bindings)) {
                    if (name === "pass") {
                        shader.setUniform(Number(index), passes);
                    } else if (name !== "group") {
                        resources[index] = buffers[name];
                    }
                }
                setConstantsAndResources(shader, constants[file], resources);
            }
        }
    }

    /** the group of signals that runs: nGroup signals from first on, in the uniform of each kernel that has it */
    _setGroup(first, nGroup) {
        this._group = [first, nGroup];
        for (const [file, entryPoints] of Object.entries(BINDINGS)) {
            for (const [entryPoint, bindings] of Object.entries(entryPoints)) {
                const index = Object.keys(bindings).find((key) => bindings[key] === "group");
                if (index !== undefined) {
                    this._kernel(file, entryPoint).setUniform(Number(index), new Uint32Array([first, nGroup, 0, 0]));
                }
            }
        }
    }

    /**
     * the encoder of the noise, of g if estimate, with new normal deviates for a g out of range, and of the first
     * baseline of the signals of the group: the radix select of the keys of rank percentile_rank, the next key, and
     * initial_baseline
     */
    _encodeEstimates(estimate) {
        const nGroup = this._group[1];
        const encoder = this._newEncoder();
        this._kernel("trace_noise", "noise_segments").encode(encoder, this._welch.nSegments, nGroup);
        this._kernel("trace_noise", "noise_totals").encode(encoder, nGroup);
        if (estimate) {
            writeBuffer(this._buffers.get("deviates"), Float32Array.from(getNormalDeviates(nGroup, ROOT_DEVIATION)));
            this._kernel("trace_decay", "frame_sums").encode(encoder, this._nDecayBlocks, nGroup);
            this._kernel("trace_decay", "lag_sums").encode(encoder, this._nDecayBlocks, nGroup);
            this._kernel("trace_decay", "decay_estimate").encode(encoder, Math.ceil(nGroup / DECAY_WG_SIZE));
        }
        const histogram = this._buffers.get("histogram");
        for (let pass = 0; pass < SELECT_PASSES; pass++) {
            encoder.clearBuffer(histogram);
            this._kernel("oasis_ar1", "select_counts").encode(encoder, this._nSelectBlocks, nGroup, 1, pass);
            this._kernel("oasis_ar1", "select_digit").encode(encoder, nGroup, 1, 1, pass);
        }
        encoder.clearBuffer(this._buffers.get("above"));
        this._kernel("oasis_ar1", "select_next").encode(encoder, this._nSelectBlocks, nGroup);
        this._kernel("oasis_ar1", "initial_baseline").encode(encoder, Math.ceil(nGroup / SIGNAL_WG_SIZE));
        return encoder;
    }

    /**
     * merge_frames over the frames or merge_pools over the first count pools of the signals of the group, in chunks of
     * the frames or pools of a submission (getSubmissionUnits): the state keeps the stack of each signal between them
     */
    async _mergeChunks(entryPoint, count) {
        const [first, nGroup] = this._group;
        const shader = this._kernel("oasis_ar1", entryPoint);
        for (let chunkFirst = 0; chunkFirst < count; ) {
            const units = getSubmissionUnits("oasis merges", nGroup * count, nGroup);
            const chunkLast = Math.min(count, chunkFirst + Math.floor(units / nGroup));
            shader.setUniform(12, new Uint32Array([first, nGroup, chunkFirst, chunkLast]));
            const encoder = this._newEncoder();
            shader.encode(encoder, Math.ceil(nGroup / SIGNAL_WG_SIZE));
            await this._send(encoder, ["oasis merges", nGroup * (chunkLast - chunkFirst)]);
            chunkFirst = chunkLast;
        }
    }

    /** encodes a kernel of the sums of the blocks of the signals of the group, then the kernel of a signal after it */
    _encodeSums(encoder, sums, update) {
        const nGroup = this._group[1];
        this._kernel("oasis_ar1", sums).encode(encoder, this._nBlocks, nGroup);
        this._kernel("oasis_ar1", update).encode(encoder, nGroup);
    }

    /**
     * the update of b and lam of the signals of the group, then RSS and whether their updates go on: the largest count
     * of pools of the signals whose updates go on, and whether any does
     */
    async _checkFit() {
        const nGroup = this._group[1];
        const encoder = this._newEncoder();
        this._encodeSums(encoder, "residual_sums", "update_baseline");
        this._encodeSums(encoder, "fit_sums", "check_fit");
        this._submit(encoder);
        const words = await readBuffer(this._buffers.get("state"), Uint32Array, STATE_WORDS * nGroup);
        let maxCount = 0;
        let working = false;
        for (let signal = 0; signal < nGroup; signal++) {
            if (words[signal * STATE_WORDS + STATE_WORKING] !== 0) {
                working = true;
                maxCount = Math.max(maxCount, words[signal * STATE_WORDS + STATE_COUNT]);
            }
        }
        return { maxCount, working };
    }

    /** submits encoder with measure (_submitAndWait), and waits while too many submissions are in flight */
    async _send(encoder, measure = null) {
        const waiting = this._submitAndWait(encoder, measure);
        if (waiting !== null) {
            await waiting;
        }
    }

    /** a buffer of the traces of all signals [n_signals, n_frames_padded] copied back as [n_frames, n_signals] */
    async _readTraces(buffer) {
        const [n, nFrames, nFramesPadded] = [this._nSignals, this._nFrames, this._nFramesPadded];
        const padded = await readBuffer(buffer, Float32Array, n * nFramesPadded);
        const values = new Float32Array(nFrames * n);
        for (let signal = 0; signal < n; signal++) {
            for (let t = 0; t < nFrames; t++) {
                values[t * n + signal] = padded[signal * nFramesPadded + t];
            }
        }
        return values;
    }
}
