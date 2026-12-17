// The tuner of the kernel config of the adapter (kernel_config.js), as python/w_fastophys/tuning.py. For each
// parameter, it runs the kernels of its candidate values on generated data, measures their GPU time with timestamp
// queries, and compares their outputs bit for bit with those of the default value. It keeps the fastest candidate with
// equal bits, so that the results do not depend on the tuning. It also measures hardware values that WebGPU does not
// give (hardware_probes.wgsl): the workgroups that run at the same time, the L2 size and the read bandwidth, and in a
// worker, on a device of its own, the memory of the buffers that the compression uploads through (measureUploadBytes).
// main.js runs it once per adapter, at the first visit of the page.

import {
    ComputeShader,
    GEMM,
    Gram,
    createBuffer,
    createEmptyBuffer,
    dispatchGrid,
    getDevice,
    getFittingConstant,
    getTiledWidth,
    hashShaders,
    loadShader,
    pollUntil,
    readBuffer,
    roundUp,
    setConstantsAndResources,
    writeBuffer,
} from "./core/gpu.js";
import { CompressionBuffers } from "./compress/compression.js";
import { Compressor, getSketchChunks } from "./compress/compressor.js";
import { DETRENDER_SHADERS, MAX_ENVELOPE_BYTES, SplineDetrender } from "./core/detrender.js";
import { KernelConfig, MOTION_CORRECTION_DEFAULTS, setKernelConfig } from "./core/kernel_config.js";
import { LOCAL_CORRELATION_SHADERS, LocalCorrelationImage } from "./demix/local_correlation.js";
import { ringWgsl } from "./demix/background.js";
import {
    MOTION_CORRECTION_SHADERS,
    MotionCorrection,
    PiecewiseRigidMotionCorrector,
    RigidMotionCorrector,
} from "./motion_correct/motion_correction.js";

// the WGSL files of the tuner, for preloadShaders
export const TUNING_SHADERS = [
    ...new Set([
        ...DETRENDER_SHADERS,
        ...LOCAL_CORRELATION_SHADERS,
        ...MOTION_CORRECTION_SHADERS,
        "block_products.wgsl",
        "cell_spmm_t_bounds.wgsl",
        "cell_spmm_t_unrolled_bounds.wgsl",
        "count_differences.wgsl",
        "gemm_nt.wgsl",
        "gram.wgsl",
        "gram_loop.wgsl",
        "hardware_probes.wgsl",
        "normal.wgsl",
        "random.wgsl",
    ]),
];

// the grid of maximin.wgsl, as python/w_fastophys/tuning.py: the windows in tiles, of the compression, are 40 s, and in
// rows, of the demixing, 20 s, for 10, 20 and 40 Hz, each with the Gaussian of its frame rate. The frame counts, and
// the segment lengths besides the default, bounded by the workgroup memory of the device
const MAXIMIN_WINDOWS = new Map([
    [true, [[401, 10.0], [801, 20.0], [1601, 40.0]]],
    [false, [[201, 10.0], [401, 20.0], [801, 40.0]]],
]);
const MAXIMIN_FRAME_COUNTS = [12000, 30000];
const MAXIMIN_SEGMENTS = [1024, 1536, 2048, 3072, 4096];
// rounds of the timings of maximin.wgsl, each times every candidate of a grid point once, so that a change of the GPU
// clocks affects all of them; the median time of a candidate is its time (see N_RUNS)
const N_ROUNDS = 3;
// the width of the movie of the traces in tiles
const TILED_WIDTH = 512;
// the frames of the other kernels and the rows of the Gram matrices
const FRAMES = 12000;
// the detrender of tuneDetrenderVariants: the demixing detrender of a long one-photon movie, 23,711 frames at 10 Hz, a
// knot every 10 s (rank 248), a window of 15 s
const VARIANT_FRAMES = 23711;
const VARIANT_DETRENDER = { numKnots: 244, window: 150, sigma: 3, edgeMode: "line" };
const GRAM_ROWS = [128, 192, 256, 320, 352];
// the blocks of tuneBlockProducts, a row of blocks of 32 x 32 pixels every 16 pixels, as many as a batch of the
// compressor (DECOMPOSITION_BLOCKS of compressor.js)
const PRODUCT_BLOCKS = 16;
// the kernels of the Gram matrices: gram.wgsl, and its variant for GPUs where the bits of gram.wgsl differ from
// those of the GEMM, gram_loop.wgsl, with the steps of a chunk as a loop (gram.wgsl gave wrong sums on an Apple M4)
const GRAM_KERNELS = ["gram.wgsl", "gram_loop.wgsl"];
// the FFT lengths at which the tuner measures the parameters of the motion correction kernels, those of the patches of
// patch_peaks, and the pixels of the frames of a measurement, as many frames of each length as hold them
const MOTION_CORRECTION_LENGTHS = [64, 128, 256, 512, 1024, 2048];
const PATCH_LENGTHS = [64, 128, 256];
const MOTION_CORRECTION_PIXELS = 2 ** 22;
// the candidates of each parameter of MOTION_CORRECTION_DEFAULTS besides its default, and the labels of the kernels
// whose times it changes
const MOTION_CORRECTION_CANDIDATES = {
    realFftRowsWorkgroup: [[64, 256], ["real_fft_rows"]],
    fftColumnsWorkgroup: [[64, 128, 512], ["fft_columns", "ifft_columns"]],
    subpixelSumsWorkgroup: [[128, 256], ["subpixel_sums"]],
    subpixelChunk: [[32, 128], ["subpixel_sums", "subpixel_step"]],
    shiftRowsWorkgroup: [[128, 512], ["shift_rows"]],
    patchPeaksWorkgroup: [[32, 128], ["patch_peaks"]],
};
// masknmf's sinc_margin, the rows and columns of the rigid window beyond those of the frame with shifts of 0
const SINC_MARGIN = 12;
// timed runs of a candidate after the run that compiles it, their median time is its time: WebKit 27.2 on an Apple M4
// sometimes read a compute pass far shorter than it ran (1.99 ms for 53 ms of maximin.wgsl), which the least of two
// times kept, so that the tuner chose a slow candidate. See also MAX_TIMING_ATTEMPTS
const N_RUNS = 3;
// the timings of encode in GPUTimer.time at most, until the timestamps of its passes are not far below the time from
// its submit to its readback
const MAX_TIMING_ATTEMPTS = 4;
// compute passes of one timing at most
const MAX_PASSES = 512;
// the parts of tuneKernelConfig, for onProgress
const N_PARTS = 8;
// the tiles of the ring kernel of the background (ringWgsl), [columns, rows], the default first, whose output is the
// reference; timed on RING_IMAGES images of 512 x 512 pixels with the default ring radius of the demixing
const RING_TILES = [
    [64, 16],
    [64, 8],
    [64, 4],
    [64, 2],
    [32, 8],
    [32, 4],
    [32, 2],
    [32, 1],
    [128, 2],
];
const RING_IMAGES = 32;
const RING_RADIUS = 10;

/** a command encoder whose compute passes write timestamps at their beginning and end, labels: those of the passes */
class TimedEncoder {
    constructor(encoder, querySet) {
        this._encoder = encoder;
        this._querySet = querySet;
        this.labels = [];
    }

    beginComputePass(descriptor = {}) {
        const index = this.labels.length;
        if (index >= MAX_PASSES) {
            throw new Error(`TimedEncoder times ${MAX_PASSES} compute passes at most`);
        }
        this.labels.push(descriptor.label ?? "");
        return this._encoder.beginComputePass({
            ...descriptor,
            timestampWrites: {
                querySet: this._querySet,
                beginningOfPassWriteIndex: 2 * index,
                endOfPassWriteIndex: 2 * index + 1,
            },
        });
    }

    clearBuffer(...args) {
        this._encoder.clearBuffer(...args);
    }

    copyBufferToBuffer(...args) {
        this._encoder.copyBufferToBuffer(...args);
    }
}

/**
 * the GPU times of the compute passes that a function encodes, by label, with timestamp queries, or without the
 * feature timestamp-query the time until the queue is done, under the empty label
 */
class GPUTimer {
    constructor() {
        const device = getDevice();
        this.timestamps = device.features.has("timestamp-query");
        if (this.timestamps) {
            this._querySet = device.createQuerySet({ type: "timestamp", count: 2 * MAX_PASSES });
            this._resolved = device.createBuffer({
                size: 16 * MAX_PASSES,
                usage: GPUBufferUsage.QUERY_RESOLVE | GPUBufferUsage.COPY_SRC,
            });
        }
    }

    /**
     * ms of the compute passes that encode records, summed by label; encode can return a promise. With timestamps, a
     * timing whose passes take less than half of the time from its submit to its readback, less 1 ms, is timed again,
     * MAX_TIMING_ATTEMPTS times at most: WebKit 27.2 on an Apple M4 sometimes read passes of maximin.wgsl of 23 to 164
     * ms as 2 to 7 ms, while the time from submit to completion stayed that of the pass. The GPU runs nothing else
     * during a timing, so this time bounds that of the passes from above.
     */
    async time(encode) {
        const device = getDevice();
        if (!this.timestamps) {
            const encoder = device.createCommandEncoder();
            await encode(encoder);
            const start = performance.now();
            device.queue.submit([encoder.finish()]);
            await pollUntil(device.queue.onSubmittedWorkDone());
            return { "": performance.now() - start };
        }
        let times = null;
        for (let attempt = 0; attempt < MAX_TIMING_ATTEMPTS; attempt++) {
            const encoder = device.createCommandEncoder();
            const timed = new TimedEncoder(encoder, this._querySet);
            await encode(timed);
            const n = timed.labels.length;
            encoder.resolveQuerySet(this._querySet, 0, 2 * n, this._resolved, 0);
            const start = performance.now();
            device.queue.submit([encoder.finish()]);
            // in ns
            const ticks = await readBuffer(this._resolved, BigUint64Array, 2 * n);
            const wallMs = performance.now() - start;
            times = {};
            let total = 0;
            timed.labels.forEach((label, i) => {
                const ms = Number(ticks[2 * i + 1] - ticks[2 * i]) / 1e6;
                times[label] = (times[label] ?? 0) + ms;
                total += ms;
            });
            if (total >= wallMs / 2 - 1) {
                break;
            }
        }
        return times;
    }

    /** the median ms by label of N_RUNS timings of encode, after one that compiles its kernels */
    async timeRuns(encode) {
        const runs = [];
        for (let run = 0; run <= N_RUNS; run++) {
            runs.push(await this.time(encode));
        }
        runs.shift();
        return Object.fromEntries(Object.keys(runs[0]).map((label) => [label, median(runs.map((run) => run[label]))]));
    }
}

/** the median of values; of an even count of values, the mean of the two in the middle */
function median(values) {
    const sorted = [...values].sort((a, b) => a - b);
    const middle = Math.floor(sorted.length / 2);
    return sorted.length % 2 === 1 ? sorted[middle] : (sorted[middle - 1] + sorted[middle]) / 2;
}

/** the ms of the labels of times that start with one of prefixes, the total of a timing without timestamps */
function sumLabels(times, prefixes = [""]) {
    if ("" in times) {
        return times[""];
    }
    return Object.entries(times)
        .filter(([label]) => prefixes.some((prefix) => label.startsWith(prefix)))
        .reduce((total, [, ms]) => total + ms, 0);
}

/** counts the 32-bit words that differ between two buffers on the GPU (count_differences.wgsl) */
class BitCheck {
    constructor() {
        this._shader = loadShader("count_differences.wgsl");
        this._count = createEmptyBuffer(16);
    }

    async count(a, b, nWords) {
        const device = getDevice();
        device.queue.writeBuffer(this._count, 0, new Uint32Array(4));
        setConstantsAndResources(this._shader, { n: nWords }, { 0: a, 1: b, 2: this._count });
        const encoder = device.createCommandEncoder();
        this._shader.encode(encoder, ...dispatchGrid(Math.ceil(nWords / 256)));
        device.queue.submit([encoder.finish()]);
        return (await readBuffer(this._count, Uint32Array, 1))[0];
    }
}

/** a buffer of nValues standard normal floats or more, drawn on the GPU from seed (normal.wgsl) */
function generateNormal(nValues, seed) {
    const device = getDevice();
    const nCols = 4096;
    const nRows = Math.ceil(nValues / nCols);
    const out = createEmptyBuffer(4 * nRows * nCols);
    const shader = loadShader("normal.wgsl", { random: true });
    setConstantsAndResources(shader, { n_rows: nRows, n_cols: nCols, n_used: nRows, n_cols_used: nCols }, { 0: out });
    shader.setUniform(1, new Uint32Array([seed, 0, 0, 0]));
    const encoder = device.createCommandEncoder();
    shader.encode(encoder, ...dispatchGrid(Math.ceil((nRows * nCols) / 256)));
    device.queue.submit([encoder.finish()]);
    return out;
}

/** a copy of source on the GPU */
function copyBuffer(source) {
    const device = getDevice();
    const out = createEmptyBuffer(source.size);
    const encoder = device.createCommandEncoder();
    encoder.copyBufferToBuffer(source, 0, out, 0, source.size);
    device.queue.submit([encoder.finish()]);
    return out;
}

/** the candidate with the least ms in times (a Map) of those not in differ, the first of equal times */
function getFastest(times, differ) {
    let fastest = null;
    for (const [candidate, ms] of times) {
        if (!differ.includes(candidate) && (fastest === null || ms < times.get(fastest))) {
            fastest = candidate;
        }
    }
    return fastest;
}

/**
 * the fastest segment length of maximin.wgsl for each layout, window and frame count of the grid, on a batch of traces
 * of SplineDetrender.encode, whose envelope is bitwise equal to that of the default length: the number of traces of a
 * batch changes the fastest length, as it changes how many workgroups run at the same time
 */
async function tuneMaximin(timer, bits) {
    const device = getDevice();
    const segments = [];
    const measurements = [];
    for (const nFrames of MAXIMIN_FRAME_COUNTS) {
        const nFramesPadded = roundUp(nFrames, 4);
        for (const tiled of [false, true]) {
            let nTraces = Math.floor(MAX_ENVELOPE_BYTES / (4 * nFramesPadded));
            let nValues = nTraces * nFramesPadded;
            const tiledWidth = tiled ? TILED_WIDTH : null;
            if (tiled) {
                nTraces = Math.floor(nTraces / TILED_WIDTH) * TILED_WIDTH;
                nValues = (nTraces / TILED_WIDTH) * getTiledWidth(TILED_WIDTH) * nFrames;
            }
            const traces = generateNormal(nValues, nFrames);
            const reference = createEmptyBuffer(4 * nTraces * nFramesPadded);
            for (const [window, frameRate] of MAXIMIN_WINDOWS.get(tiled)) {
                // a detrender per segment length, the default first, whose envelope is the reference
                const detrenders = new Map();
                for (const candidate of [null, ...MAXIMIN_SEGMENTS]) {
                    const segment = { tiled, window, nFrames, segmentFrames: candidate };
                    setKernelConfig(new KernelConfig({ maximinSegments: candidate === null ? [] : [segment] }));
                    const detrender = new SplineDetrender(nFrames, {
                        numKnots: 1,
                        window,
                        sigma: Math.max(2.0, 0.3 * frameRate),
                    });
                    const length = detrender.getSegmentFrames(tiled);
                    if (!detrenders.has(length)) {
                        detrenders.set(length, detrender);
                    }
                }
                const defaultLength = detrenders.keys().next().value;
                // the times of each length in the rounds, then their median
                const runs = new Map([...detrenders.keys()].map((length) => [length, []]));
                const differ = [];
                for (let round = 0; round < N_ROUNDS; round++) {
                    for (const [length, detrender] of detrenders) {
                        const encode = (encoder) => detrender.encodeMaximin(encoder, traces, nTraces, { tiledWidth });
                        runs.get(length).push(sumLabels(await timer.time(encode)));
                        if (round === 0 && length === defaultLength) {
                            const encoder = device.createCommandEncoder();
                            encoder.copyBufferToBuffer(detrender.envelope, 0, reference, 0, reference.size);
                            device.queue.submit([encoder.finish()]);
                        } else if (round === 0) {
                            if ((await bits.count(detrender.envelope, reference, reference.size / 4)) > 0) {
                                differ.push(length);
                            }
                        }
                        // frees the envelope, a later round creates it again
                        detrender.destroy();
                    }
                }
                const times = new Map([...runs].map(([length, ms]) => [length, median(ms)]));
                segments.push({ tiled, window, nFrames, segmentFrames: getFastest(times, differ) });
                measurements.push({ tiled, window, nFrames, times: Object.fromEntries(times), differ });
            }
            traces.destroy();
            reference.destroy();
        }
    }
    return [segments, measurements];
}

/**
 * the traces per invocation of the subtraction of the trends of traces in rows, the faster of the two with traces and
 * coefficients bitwise equal to those of the default, on the traces of one submission of VARIANT_DETRENDER
 * (SplineDetrender.getSubmissionTraces)
 */
async function tuneDetrenderVariants(timer, bits) {
    const nFramesPadded = roundUp(VARIANT_FRAMES, 4);
    setKernelConfig(new KernelConfig());
    const first = new SplineDetrender(VARIANT_FRAMES, VARIANT_DETRENDER);
    const nTraces = first.getSubmissionTraces();
    first.destroy();
    const source = generateNormal(nTraces * nFramesPadded, 1);
    const traces = createEmptyBuffer(source.size);
    const candidates = new Map([
        ["default", new KernelConfig()],
        ["4 traces per invocation", new KernelConfig({ subtractTrendTracesPerInvocation: 4 })],
    ]);
    const times = {};
    const outputs = new Map();
    for (const [name, config] of candidates) {
        setKernelConfig(config);
        const detrender = new SplineDetrender(VARIANT_FRAMES, VARIANT_DETRENDER);
        const coefficients = createEmptyBuffer(4 * nTraces * roundUp(detrender.splineRank, 4));
        const labelTimes = await timer.timeRuns((encoder) => {
            encoder.copyBufferToBuffer(source, 0, traces, 0, source.size);
            detrender.encode(encoder, traces, nTraces, { coefficients });
        });
        times[name] = { subtract: sumLabels(labelTimes, ["subtract_trend"]) };
        outputs.set(name, [copyBuffer(traces), coefficients]);
        detrender.destroy();
    }
    const differ = [];
    for (const [name, buffers] of outputs) {
        let count = 0;
        for (const [i, buffer] of buffers.entries()) {
            count += await bits.count(buffer, outputs.get("default")[i], buffer.size / 4);
        }
        if (count > 0) {
            differ.push(name);
        }
    }
    for (const buffer of [source, traces, ...[...outputs.values()].flat()]) {
        buffer.destroy();
    }
    const rows =
        !differ.includes("4 traces per invocation") &&
        times["4 traces per invocation"].subtract < times.default.subtract;
    return [rows ? 4 : 1, { times, differ }];
}

/**
 * the kernel of the Gram matrices and the invocations of its workgroups at most: the first of GRAM_KERNELS whose bits
 * equal those of the GEMM for each Gram matrix of GRAM_ROWS that the device takes, and the invocations of the largest
 * one that it computes faster than the GEMM, 0 if none or if the bits of each kernel differ. Returns [maxInvocations,
 * shaders, measurements], shaders the entry of gram_loop.wgsl if it is the kernel
 */
async function tuneGram(timer, bits) {
    const x = generateNormal(Math.max(...GRAM_ROWS) * FRAMES, 2);
    const times = {};
    const differ = Object.fromEntries(GRAM_KERNELS.map((kernel) => [kernel, []]));
    const kernelShaders = (kernel) => (kernel === "gram.wgsl" ? {} : { "gram.wgsl": kernel });
    for (const nRows of GRAM_ROWS) {
        // gram.wgsl up to the device limit, which the default config does not use
        setKernelConfig(new KernelConfig({ gramMaxInvocations: null }));
        if (!Gram.supports(nRows)) {
            continue;
        }
        const gemmOut = createEmptyBuffer(4 * nRows * nRows);
        const gemm = new GEMM("tune");
        gemm.setArguments(x, x, gemmOut, nRows, nRows, FRAMES);
        times[nRows] = { gemm: sumLabels(await timer.timeRuns((encoder) => gemm.encode(encoder))) };
        for (const kernel of GRAM_KERNELS) {
            setKernelConfig(new KernelConfig({ gramMaxInvocations: null, shaders: kernelShaders(kernel) }));
            const gramOut = createEmptyBuffer(4 * nRows * nRows);
            const gram = new Gram("tune");
            gram.setArguments(x, gramOut, nRows, FRAMES);
            times[nRows][kernel] = sumLabels(await timer.timeRuns((encoder) => gram.encode(encoder)));
            if ((await bits.count(gramOut, gemmOut, nRows * nRows)) > 0) {
                differ[kernel].push(nRows);
            }
            gramOut.destroy();
        }
        gemmOut.destroy();
    }
    x.destroy();
    const kernel = GRAM_KERNELS.find((candidate) => differ[candidate].length === 0) ?? null;
    let maxInvocations = 0;
    for (const [nRows, rowTimes] of Object.entries(times)) {
        if (kernel !== null && rowTimes[kernel] < rowTimes.gemm) {
            maxInvocations = Math.max(maxInvocations, Gram.getWorkgroupSize(Number(nRows)));
        }
    }
    return [maxInvocations, kernel === null ? {} : kernelShaders(kernel), { times, differ, kernel }];
}

/**
 * whether block_sketch and block_projection of block_products.wgsl load the words of the next step of frames or of the
 * next row of a block during the products of the current one (blockSketchPrefetch, blockProjectionPrefetch): for each
 * kernel the faster of the two with outputs bitwise equal to those of the default, on a row of PRODUCT_BLOCKS blocks of
 * a movie of random int16 values of FRAMES frames, with the most columns, 7 vec4s
 */
async function tuneBlockProducts(timer, bits) {
    setKernelConfig(new KernelConfig());
    const width = 16 * (PRODUCT_BLOCKS + 1);
    const nFramesPadded = roundUp(FRAMES, 4);
    const compressor = new Compressor();
    compressor._setMovieShape(FRAMES, [32, width]);
    // random bits as the int16 values of the movie in tiles, two per word
    const words = generateNormal((32 * getTiledWidth(width) * FRAMES) / 2, 4);
    const offsets = Uint32Array.from({ length: PRODUCT_BLOCKS }, (_, i) => 16 * i);
    const data = {
        nBlocks: PRODUCT_BLOCKS,
        noise: false,
        blockOffsets: createBuffer(offsets),
        chunks: compressor._createSketchDispatches(getSketchChunks(offsets, width, [32, 32], false)),
        movie: [words],
        pixelMean: createBuffer(new Float32Array(32 * width)),
        pixelNoiseStd: createBuffer(new Float32Array(32 * width).fill(1)),
        frameWidth: width,
        nRows: 32,
        int16Values: true,
    };
    // the parameter of each kernel, its w and the values of its output: the sketches of the pixels, the projections of
    // the frames
    const kernels = new Map([
        [
            "block_sketch",
            ["blockSketchPrefetch", generateNormal(PRODUCT_BLOCKS * 28 * nFramesPadded, 5), PRODUCT_BLOCKS * 1024 * 28],
        ],
        [
            "block_projection",
            [
                "blockProjectionPrefetch",
                generateNormal(PRODUCT_BLOCKS * 1024 * 28, 6),
                PRODUCT_BLOCKS * 28 * nFramesPadded,
            ],
        ],
    ]);
    const prefetch = {};
    const measurements = {};
    for (const [kernel, [parameter, w, nOut]] of kernels) {
        const candidates = new Map([
            ["default", new KernelConfig()],
            ["no prefetch", new KernelConfig({ [parameter]: false })],
        ]);
        const times = {};
        const outputs = new Map();
        for (const [name, config] of candidates) {
            setKernelConfig(config);
            const out = createEmptyBuffer(4 * nOut);
            const labelTimes = await timer.timeRuns((encoder) =>
                compressor._encodeBlockProducts(encoder, kernel, name, data, w, 7, out)
            );
            times[name] = sumLabels(labelTimes);
            outputs.set(name, out);
        }
        const differ = [];
        for (const [name, out] of outputs) {
            if ((await bits.count(out, outputs.get("default"), nOut)) > 0) {
                differ.push(name);
            }
        }
        for (const buffer of [...outputs.values(), w]) {
            buffer.destroy();
        }
        prefetch[kernel] = differ.includes("no prefetch") || times.default <= times["no prefetch"];
        measurements[kernel] = { times, differ };
    }
    const chunks = data.chunks.map(([buffer]) => buffer);
    for (const buffer of [words, data.blockOffsets, data.pixelMean, data.pixelNoiseStd, ...chunks]) {
        buffer.destroy();
    }
    compressor.destroy();
    setKernelConfig(new KernelConfig());
    return [prefetch.block_sketch, prefetch.block_projection, measurements];
}

/**
 * the compression of a random U whose columns lie in blocks of block x block pixels that overlap by half a block,
 * nBlockCols columns per block, as the compressor's, so that the cells have block / 2 pixels per side, and of a random
 * V, as Compressor.compress returns it
 */
async function makeCompression({ height = 256, width = 256, nFrames = 6000, block = 32, nBlockCols = 4 } = {}) {
    const step = block / 2;
    const nBlocksY = (height - block) / step + 1;
    const nBlocksX = (width - block) / step + 1;
    const rank = nBlocksY * nBlocksX * nBlockCols;
    // the entries of U by pixel, then column
    const nEntries = rank * block * block;
    const rows = new Int32Array(nEntries);
    const cols = new Int32Array(nEntries);
    let entry = 0;
    for (let y = 0; y < height; y++) {
        for (let x = 0; x < width; x++) {
            // the blocks that hold the pixel
            const lastY = Math.min(Math.floor(y / step), nBlocksY - 1);
            const lastX = Math.min(Math.floor(x / step), nBlocksX - 1);
            for (let by = Math.max(0, Math.ceil((y - block + 1) / step)); by <= lastY; by++) {
                for (let bx = Math.max(0, Math.ceil((x - block + 1) / step)); bx <= lastX; bx++) {
                    for (let j = 0; j < nBlockCols; j++) {
                        rows[entry] = y * width + x;
                        cols[entry] = (by * nBlocksX + bx) * nBlockCols + j;
                        entry++;
                    }
                }
            }
        }
    }
    const random = generateNormal(nEntries + rank * nFrames, 4);
    const values = await readBuffer(random, Float32Array, nEntries + rank * nFrames);
    random.destroy();
    return {
        shape: [nFrames, height, width],
        rank,
        u: { rows, cols, values: values.subarray(0, nEntries) },
        uLocalProjector: values.subarray(0, nEntries),
        v: values.subarray(nEntries),
        meanImage: new Float32Array(height * width),
        noiseStdImage: new Float32Array(height * width).fill(1),
    };
}

/** a LocalCorrelationImage whose compute records into encoder instead of a command encoder of its own */
class RecordingLocalCorrelationImage extends LocalCorrelationImage {
    constructor(compression) {
        super(compression);
        this.encoder = null;
    }

    _newEncoder() {
        return this.encoder;
    }

    _submit() {}

    // no wait, so that compute records all its bands into the encoder before it returns
    _submitAndWait() {
        return null;
    }
}

/**
 * the variants of cell_spmm_t_bounds.wgsl and of trace_statistics_workgroup.wgsl, each where it is faster than the
 * original with equal bits, on a random compression of 256 x 256 pixels
 */
async function tuneShaderVariants(timer, bits) {
    setKernelConfig(new KernelConfig());
    const comp = new CompressionBuffers(await makeCompression());
    const shaders = {};
    const measurements = {};

    // cell_spmm_t_bounds: the projection of 256 rows of x [256, n_pixels] onto the tiles of U, as background.js
    const nJ = 256;
    const [height, width] = comp.fovShape;
    const x = generateNormal(nJ * comp.nPixelsPadded, 5);
    const ones = createBuffer(new Float32Array(height * width).fill(1));
    const tiles = comp.spatialCompressed;
    const nTileCols = comp.getCellStructure()[1].length;
    const projection = "cell_spmm_t_bounds.wgsl";
    const projectionUnrolled = "cell_spmm_t_unrolled_bounds.wgsl";
    const [nCellsY, nCellsX] = comp.nCells;
    const nPixels = comp.nPixelsPadded;
    let times = new Map();
    const outputs = new Map();
    for (const variant of [null, projectionUnrolled]) {
        setKernelConfig(new KernelConfig({ shaders: variant === null ? {} : { [projection]: variant } }));
        const shader = loadShader(projection);
        const partial = createEmptyBuffer(4 * nTileCols * nJ);
        setConstantsAndResources(
            shader,
            { cell_size: comp.cellSize, n_cells_x: nCellsX, height, width, n_pixels: nPixels, n_j: nJ },
            { 0: tiles.cellColPtr, 1: tiles.tiles, 2: x, 3: ones, 4: partial }
        );
        const encode = (encoder) => shader.encode(encoder, Math.ceil(nJ / 64), nCellsX, nCellsY);
        const labelTimes = await timer.timeRuns(encode);
        times.set(variant ?? projection, sumLabels(labelTimes));
        outputs.set(variant ?? projection, partial);
    }
    let differ = [];
    for (const [name, partial] of outputs) {
        if ((await bits.count(partial, outputs.get(projection), nTileCols * nJ)) > 0) {
            differ.push(name);
        }
    }
    if (getFastest(times, differ) === projectionUnrolled) {
        shaders[projection] = projectionUnrolled;
    }
    measurements.cellSpmmT = { times: Object.fromEntries(times), differ };
    for (const buffer of [x, ones, ...outputs.values()]) {
        buffer.destroy();
    }

    // the trace statistics of the local correlation image of U V
    const original = "trace_statistics_workgroup.wgsl";
    const variant = "trace_statistics_workgroup_unrolled.wgsl";
    times = new Map();
    const images = new Map();
    for (const [name, config] of [
        [original, new KernelConfig()],
        [variant, new KernelConfig({ shaders: { [original]: variant } })],
    ]) {
        setKernelConfig(config);
        const local = new RecordingLocalCorrelationImage(comp);
        const labelTimes = await timer.timeRuns((encoder) => {
            local.encoder = encoder;
            local.compute(1.0, { madThreshold: 1, sign: "positive" });
        });
        times.set(name, sumLabels(labelTimes, ["trace_statistics"]));
        images.set(name, local.image);
    }
    differ = [];
    for (const [name, image] of images) {
        if ((await bits.count(image, images.get(original), height * width)) > 0) {
            differ.push(name);
        }
    }
    if (getFastest(times, differ) === variant) {
        shaders[original] = variant;
    }
    measurements.traceStatistics = { times: Object.fromEntries(times), differ };
    return [shaders, measurements];
}

/** a subclass of Base whose GPU work records into its member encoder instead of command encoders of its own */
function getRecordingClass(Base) {
    return class extends Base {
        constructor(...args) {
            super(...args);
            this.encoder = null;
        }

        _newEncoder() {
            return this.encoder;
        }

        _submit() {}
    };
}

/** n values of a linear congruential generator from seed, in [0, 1) as float32 or, with int16, in [0, 4096) */
function generateUniform(n, seed, { int16 = false } = {}) {
    const values = int16 ? new Int16Array(n) : new Float32Array(n);
    let x = seed >>> 0;
    for (let i = 0; i < n; i++) {
        x = (Math.imul(x, 1664525) + 1013904223) >>> 0;
        values[i] = int16 ? x >>> 20 : x / 2 ** 32;
    }
    return values;
}

/** whether a value of a parameter of MOTION_CORRECTION_DEFAULTS fits the limits of the device */
function fitsDevice(parameter, value) {
    if (parameter === "subpixelChunk") {
        try {
            getFittingConstant("subpixel_shifts.wgsl", {}, "chunk", [value]);
            return true;
        } catch {
            return false;
        }
    }
    const { limits } = getDevice();
    return value <= limits.maxComputeInvocationsPerWorkgroup && value <= limits.maxComputeWorkgroupSizeX;
}

/**
 * the fastest value of each parameter of MOTION_CORRECTION_DEFAULTS in parameters at the FFT length, of the values
 * whose outputs are bitwise equal to those of the defaults: run(encoder) records the kernels on generated data, and
 * getOutputs() gives the buffers that they write, [buffer, words] each. Each candidate changes one parameter from the
 * defaults. A run of the defaults first creates the buffers; then N_ROUNDS rounds time each config once, so that a
 * change of the GPU clocks affects all of them, and the median ms of a config is its ms. Returns the values by
 * parameter and the measurements, { length, parameter, times, differ } each.
 */
async function tuneAtLength(timer, bits, length, parameters, run, getOutputs) {
    // [parameter, value, motionCorrection of the KernelConfig] of the defaults, then of each candidate
    const configs = [[null, null, {}]];
    for (const parameter of parameters) {
        for (const value of MOTION_CORRECTION_CANDIDATES[parameter][0]) {
            if (fitsDevice(parameter, value)) {
                configs.push([parameter, value, { [parameter]: [[length, value]] }]);
            }
        }
    }
    setKernelConfig(new KernelConfig());
    await timer.time(run);
    const references = getOutputs().map(([buffer, nWords]) => [copyBuffer(buffer), nWords]);
    // the ms of each config by label in the rounds, and the configs whose outputs differ from the references
    const configRuns = configs.map(() => ({}));
    const differ = new Set();
    for (let round = 0; round < N_ROUNDS; round++) {
        for (const [i, [, , motionCorrection]] of configs.entries()) {
            setKernelConfig(new KernelConfig({ motionCorrection }));
            for (const [label, ms] of Object.entries(await timer.time(run))) {
                (configRuns[i][label] ??= []).push(ms);
            }
            if (round === 0 && i > 0) {
                let count = 0;
                for (const [j, [buffer, nWords]] of getOutputs().entries()) {
                    count += await bits.count(buffer, references[j][0], nWords);
                }
                if (count > 0) {
                    differ.add(i);
                }
            }
        }
    }
    references.forEach(([buffer]) => buffer.destroy());
    // the median ms of each config by label
    const configTimes = configRuns.map((runs) =>
        Object.fromEntries(Object.entries(runs).map(([label, ms]) => [label, median(ms)]))
    );
    const values = {};
    const measurements = [];
    for (const parameter of parameters) {
        const labels = MOTION_CORRECTION_CANDIDATES[parameter][1];
        const times = new Map([[MOTION_CORRECTION_DEFAULTS[parameter], sumLabels(configTimes[0], labels)]]);
        const parameterDiffer = [];
        configs.forEach(([configParameter, value], i) => {
            if (configParameter === parameter) {
                times.set(value, sumLabels(configTimes[i], labels));
                if (differ.has(i)) {
                    parameterDiffer.push(value);
                }
            }
        });
        values[parameter] = getFastest(times, parameterDiffer);
        measurements.push({ length, parameter, times: Object.fromEntries(times), differ: parameterDiffer });
    }
    return [values, measurements];
}

/**
 * the parameters of the kernels of the shift estimation of RigidMotionCorrector at the FFT length: the estimation of a
 * batch of generated raw frames of length x length pixels with a generated template, its spectra, peaks and shifts
 * compared
 */
async function tuneFrameKernels(timer, bits, length) {
    const nFrames = Math.max(1, Math.round(MOTION_CORRECTION_PIXELS / length ** 2));
    const movie = { nFrames, height: length, width: length, dtype: "int16" };
    const corrector = new (getRecordingClass(RigidMotionCorrector))({
        template: generateUniform(length ** 2, length),
        batchSize: nFrames,
    });
    corrector._setMovieFormat(movie);
    writeBuffer(corrector._buffer("template", 4 * length ** 2), corrector.template);
    const device = getDevice();
    corrector.encoder = device.createCommandEncoder();
    corrector._encodeTemplateSpectrum(corrector.encoder);
    device.queue.submit([corrector.encoder.finish()]);
    const frames = generateUniform(nFrames * length ** 2, length + 1, { int16: true });
    const out = createEmptyBuffer(8 * nFrames);
    const run = async (encoder) => {
        corrector.encoder = encoder;
        const read = async (first, last) => frames.subarray(first * length ** 2, last * length ** 2);
        await corrector._estimateShifts(read, nFrames, out, 0);
    };
    const nHalf = length / 2 + 1;
    const getOutputs = () => [
        [out, 2 * nFrames],
        [corrector._buffers.get("spectrum"), 2 * nFrames * length * nHalf],
        [corrector._buffers.get("peaks"), 4 * nFrames * length],
    ];
    const parameters = ["realFftRowsWorkgroup", "fftColumnsWorkgroup", "subpixelSumsWorkgroup", "subpixelChunk"];
    const result = await tuneAtLength(timer, bits, length, parameters, run, getOutputs);
    out.destroy();
    corrector.destroy();
    return result;
}

/**
 * the invocations along the rows of apply_rigid_shifts.wgsl at the FFT length: MotionCorrection of a band of all rows
 * of generated raw frames whose rigid window has length x length pixels, with shifts of 0, its int16 rows compared
 */
async function tuneShiftRows(timer, bits, length) {
    const side = length - 2 * SINC_MARGIN;
    const nFrames = Math.max(1, Math.round(MOTION_CORRECTION_PIXELS / side ** 2));
    const movie = { nFrames, height: side, width: side, dtype: "int16" };
    const correction = new (getRecordingClass(MotionCorrection))(movie, { shifts: new Float32Array(2 * nFrames) });
    const raw = createBuffer(generateUniform(nFrames * side ** 2, length + 2, { int16: true }));
    // the frames of one chunk at most, so that the rows hold the outputs of all frames
    let nChunk = nFrames;
    const run = (encoder) => {
        const band = correction._prepareBand(0, side, [0, nFrames], null, null);
        nChunk = Math.min(nFrames, band.chunkFrames);
        correction.encoder = encoder;
        band.correctChunk(raw, 0, 0, nChunk);
    };
    const getOutputs = () => [[correction._buffers.get("rows"), nChunk * side * Math.ceil(side / 2)]];
    const result = await tuneAtLength(timer, bits, length, ["shiftRowsWorkgroup"], run, getOutputs);
    raw.destroy();
    correction.destroy();
    return result;
}

/**
 * the invocations of a workgroup of patch_peaks at the patch length: the patch shifts of PiecewiseRigidMotionCorrector
 * on generated raw frames of 2.5 x length pixels per side, whose patches have length x length pixels, after their rigid
 * shifts, the patch shifts and the peaks compared
 */
async function tunePatchPeaks(timer, bits, length) {
    const side = (5 * length) / 2;
    const nFrames = Math.max(1, Math.round(MOTION_CORRECTION_PIXELS / side ** 2));
    const movie = { nFrames, height: side, width: side, dtype: "int16" };
    const corrector = new (getRecordingClass(PiecewiseRigidMotionCorrector))({
        minimumPatchSizes: [length, length],
        overlaps: [length / 4, length / 4],
        template: generateUniform(side ** 2, length + 3),
        batchSize: nFrames,
    });
    corrector._setMovieFormat(movie);
    const nPatches = corrector._patchWindows.nWindows;
    writeBuffer(corrector._buffer("template", 4 * side ** 2), corrector.template);
    // the template spectra and the rigid shifts of the frames, once
    const device = getDevice();
    corrector.encoder = device.createCommandEncoder();
    corrector._encodeTemplateSpectrum(corrector.encoder);
    const frames = generateUniform(nFrames * side ** 2, length + 4, { int16: true });
    const read = async (first, last) => frames.subarray(first * side ** 2, last * side ** 2);
    const rigidShifts = corrector._buffer("rigid_shifts", 8 * nFrames);
    const raw = await corrector._estimateShifts(read, nFrames, rigidShifts, 0);
    device.queue.submit([corrector.encoder.finish()]);
    const out = createEmptyBuffer(8 * nFrames * nPatches);
    const run = async (encoder) => {
        corrector.encoder = encoder;
        await corrector._estimatePatchShifts(read, raw, nFrames, rigidShifts, out, 0);
    };
    const getOutputs = () => [
        [out, 2 * nFrames * nPatches],
        [corrector._buffers.get("patch_peaks"), 4 * nFrames * nPatches],
    ];
    const result = await tuneAtLength(timer, bits, length, ["patchPeaksWorkgroup"], run, getOutputs);
    out.destroy();
    corrector.destroy();
    return result;
}

/**
 * the parameters of MOTION_CORRECTION_DEFAULTS at the FFT lengths of MOTION_CORRECTION_LENGTHS, those of patch_peaks at
 * the patch lengths of PATCH_LENGTHS, [length, value] each by parameter, and their measurements
 */
async function tuneMotionCorrection(timer, bits) {
    const values = Object.fromEntries(Object.keys(MOTION_CORRECTION_DEFAULTS).map((parameter) => [parameter, []]));
    const measurements = [];
    for (const length of MOTION_CORRECTION_LENGTHS) {
        const tunings = [tuneFrameKernels, tuneShiftRows, ...(PATCH_LENGTHS.includes(length) ? [tunePatchPeaks] : [])];
        for (const tune of tunings) {
            const [lengthValues, lengthMeasurements] = await tune(timer, bits, length);
            for (const [parameter, value] of Object.entries(lengthValues)) {
                values[parameter].push([length, value]);
            }
            measurements.push(...lengthMeasurements);
        }
    }
    setKernelConfig(new KernelConfig());
    return [values, measurements];
}

/**
 * with hardware_probes.wgsl: the workgroups that run at the same time with the largest workgroup memory, one or two per
 * compute unit, the L2 size as the power of two at or above it, the size read before the largest drop of the read
 * bandwidth, and the read bandwidth from memory
 */
async function measureHardware(timer) {
    const limits = getDevice().limits;
    const values = {
        maxWorkgroupMemory: limits.maxComputeWorkgroupStorageSize,
        maxInvocationsPerWorkgroup: limits.maxComputeInvocationsPerWorkgroup,
        timestamps: timer.timestamps,
    };
    const data = generateNormal((64 << 20) / 4, 6);
    const out = createEmptyBuffer(4 << 20);

    // read_sweep: 512 MiB read per size, from 256 KiB to 64 MiB
    const nWorkgroups = 2048;
    const reads = 64;
    const bandwidths = new Map();
    for (let k = 18; k < 27; k++) {
        const size = 2 ** k;
        const shader = loadShader("hardware_probes.wgsl", { entryPoint: "read_sweep" });
        const stride4 = Math.trunc((size / 16) * 0.6180339887) | 1;
        setConstantsAndResources(shader, { n4: size / 16, reads, stride4 }, { 0: data, 1: out });
        const ms = sumLabels(await timer.timeRuns((encoder) => shader.encode(encoder, nWorkgroups)));
        bandwidths.set(size, (nWorkgroups * 256 * reads * 16) / ms / 1e6);
    }
    values.readBandwidthGbPerS = Object.fromEntries(
        [...bandwidths].map(([size, bandwidth]) => [size >> 10, Number(bandwidth.toFixed(1))])
    );
    values.memoryBandwidthGbPerS = Number(bandwidths.get(64 << 20).toFixed(1));
    // the size before the largest drop of the bandwidth from one size to the next, twice as large
    const drop = (size) => bandwidths.get(size) / bandwidths.get(2 * size);
    const sizes = [...bandwidths.keys()].slice(0, -1);
    values.l2Bytes = sizes.reduce((best, size) => (drop(size) > drop(best) ? size : best));

    // occupy with the largest workgroup memory: the most workgroups whose time is at most 1.3 times that of one, by
    // doubling, then bisection. With less workgroup memory the time grows when the loops fill the compute units, before
    // the workgroups stop fitting
    const shader = loadShader("hardware_probes.wgsl", { entryPoint: "occupy" });
    const nFloats = limits.maxComputeWorkgroupStorageSize / 4;
    setConstantsAndResources(shader, { n_floats: nFloats, iterations: 20000 }, { 1: out });
    const time = async (n) => sumLabels(await timer.timeRuns((encoder) => shader.encode(encoder, ...dispatchGrid(n))));
    const single = await time(1);
    const fits = async (n) => (await time(n)) <= 1.3 * single;
    let low = 1;
    let high = 2;
    while (high * 256 * 4 <= out.size && (await fits(high))) {
        [low, high] = [high, 2 * high];
    }
    while (high - low > 1) {
        const middle = Math.floor((low + high) / 2);
        [low, high] = (await fits(middle)) ? [middle, high] : [low, middle];
    }
    values.concurrentWorkgroupsLargestMemory = low;
    data.destroy();
    out.destroy();
    return values;
}

/**
 * the bytes of MAP_WRITE buffers of 8 MiB, which the compression uploads its movie through, that a device of the
 * adapter of powerPreference allocates: measured in a module worker (upload_bytes_worker.js), which it terminates
 * after the measurement, so that Firefox frees the GPU memory of the measurement at once; undefined if the worker has
 * no WebGPU
 */
export async function measureUploadBytes(powerPreference) {
    const worker = new Worker(new URL("./upload_bytes_worker.js", import.meta.url), { type: "module" });
    try {
        const reply = await new Promise((resolve, reject) => {
            worker.onmessage = ({ data }) => resolve(data);
            worker.onerror = (event) => reject(new Error(`upload_bytes_worker.js: ${event.message}`));
            worker.postMessage({ powerPreference });
        });
        if (reply.error !== undefined) {
            throw new Error(reply.error);
        }
        return reply.uploadBytes;
    } finally {
        worker.terminate();
    }
}

/**
 * the tile of the ring kernel of the background (ringWgsl), [columns, rows]: the fastest of RING_TILES whose output has
 * the bits of the default's, on RING_IMAGES images of normal values. Each pixel adds its taps in the same order for
 * every tile, so the bits differ only where a GPU gets that wrong. Returns [tile, measurements]
 */
async function tuneRing(timer, bits) {
    const { limits } = getDevice();
    const [height, width] = [512, 512];
    const nValues = RING_IMAGES * height * width;
    const x = generateNormal(nValues, 8);
    const reference = createEmptyBuffer(4 * nValues);
    const wx = createEmptyBuffer(4 * nValues);
    const times = {};
    const differ = [];
    for (const [i, tile] of RING_TILES.entries()) {
        if (tile[0] > limits.maxComputeWorkgroupSizeX || tile[0] > limits.maxComputeInvocationsPerWorkgroup) {
            continue;
        }
        const name = `${tile[0]}x${tile[1]}`;
        const shader = new ComputeShader(ringWgsl(RING_RADIUS, tile), { entryPoint: "ring", label: "ring" });
        const out = i === 0 ? reference : wx;
        setConstantsAndResources(shader, { height, width, image_stride: height * width }, { 0: x, 1: out });
        const grid = [Math.ceil(width / tile[0]), Math.ceil(height / tile[1]), RING_IMAGES];
        times[name] = sumLabels(await timer.timeRuns((encoder) => shader.encode(encoder, ...grid)));
        if (i > 0 && (await bits.count(wx, reference, nValues)) > 0) {
            differ.push(name);
        }
    }
    for (const buffer of [x, reference, wx]) {
        buffer.destroy();
    }
    const fastest = Object.keys(times)
        .filter((name) => !differ.includes(name))
        .reduce((best, name) => (times[name] < times[best] ? name : best));
    return [fastest.split("x").map(Number), { times, differ, tile: fastest }];
}

/**
 * the kernel config of the device of gpu.js, measured, see the comment at the top of this file. Calls
 * onProgress(part, nParts, description) at the start of each part
 */
export async function tuneKernelConfig(onProgress = () => {}) {
    const start = performance.now();
    const timer = new GPUTimer();
    const bits = new BitCheck();
    const seconds = {};
    let part = 0;

    /** the result of tune, its seconds in seconds[name] */
    const run = async (name, description, tune) => {
        onProgress(part++, N_PARTS, description);
        const partStart = performance.now();
        const result = await tune();
        seconds[name] = Math.round((performance.now() - partStart) / 10) / 100;
        return result;
    };

    const hardware = await run("hardware", "the hardware values", () => measureHardware(timer));
    const [maximinSegments, maximin] = await run("maximin", "the segment lengths of maximin.wgsl", () =>
        tuneMaximin(timer, bits)
    );
    const [tracesPerInvocation, detrender] = await run("detrender", "the kernels of the detrender", () =>
        tuneDetrenderVariants(timer, bits)
    );
    const [gramMaxInvocations, gramShaders, gram] = await run("gram", "gram.wgsl and its variant", () =>
        tuneGram(timer, bits)
    );
    const [blockSketchPrefetch, blockProjectionPrefetch, blockProducts] = await run(
        "blockProducts",
        "block_sketch and block_projection",
        () => tuneBlockProducts(timer, bits)
    );
    const [ringTile, ring] = await run("ring", "the tile of the ring kernel", () => tuneRing(timer, bits));
    const [shaders, shaderMeasurements] = await run("shaders", "the shader variants", () =>
        tuneShaderVariants(timer, bits)
    );
    const [motionCorrection, motionCorrectionMeasurements] = await run(
        "motionCorrection",
        "the kernels of the motion correction",
        () => tuneMotionCorrection(timer, bits)
    );
    seconds.total = Math.round((performance.now() - start) / 100) / 10;
    setKernelConfig(new KernelConfig());
    return new KernelConfig({
        maximinSegments,
        subtractTrendTracesPerInvocation: tracesPerInvocation,
        gramMaxInvocations,
        blockSketchPrefetch,
        blockProjectionPrefetch,
        ringTile,
        motionCorrection,
        shaders: { ...shaders, ...gramShaders },
        hardware,
        measurements: {
            seconds,
            maximin,
            detrender,
            gram,
            blockSketch: blockProducts.block_sketch,
            blockProjection: blockProducts.block_projection,
            ring,
            ...shaderMeasurements,
            motionCorrection: motionCorrectionMeasurements,
        },
        kernelHash: await hashShaders(TUNING_SHADERS),
    });
}
